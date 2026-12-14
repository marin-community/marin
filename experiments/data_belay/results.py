# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Final eval metrics of Data Belay runs: answer BPB from their W&B summaries, choice loss from `data-belay score`."""

import dataclasses
import functools
import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import wandb
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.data_belay.judge import (
    CHOICE_METRIC_PREFIX,
    GROUP_METRICS,
    LAYOUT_METRICS,
    LayoutArm,
    group_values,
    layout_group_values,
    main_task_values,
)
from experiments.grug.fast_track.launch import Accelerator

# W&B projects of the runs, in lookup order. New runs log to the first. The runs of the Datakit sweep (#11582), which
# include the shared control and the dilution references, are in the second.
WANDB_ENTITY = "marin-community"
WANDB_PROJECT = "belay-data"
WANDB_PROJECTS = (f"{WANDB_ENTITY}/{WANDB_PROJECT}", f"{WANDB_ENTITY}/marin_moe")
# Run ids start with this, apart from the runs that trained the Belay `vanilla` model.
RUN_PREFIX = "dbelay-main"
# Seeds of the shared control runs on each accelerator at each rung; every candidate on the accelerator at the rung is
# compared with all of them. Each accelerator has its own controls: at d1024, CRUXEval-O is 4.4% lower on GB200.
CONTROL_SEEDS = {
    Accelerator.H100: {"d512": (0, 1, 2, 3, 4, 5), "d768": (0, 1, 2), "d1024": (0, 1, 2)},
    Accelerator.GB200: {"d512": (20, 21, 22, 23, 24, 25), "d768": (0, 1, 2), "d1024": (0, 1, 2)},
}
# Candidates whose text no eval measures, in scripts the English evals do not share: Japanese web text (ClimbLab) and
# Chinese, Thai and Arabic PDFs (FinePDFs), from the Datakit. Their cost against the control is what giving a
# candidate that share of the base mix costs on its own, and the judge measures harm against them. Keyed by the share
# that their runs trained at, which a candidate's runs must match. The H100 labels: a GB200 candidate is judged against
# the references' GB200 runs (`arm_label`).
DILUTION_REFERENCES = {
    0.2: (
        "dk-climblab-ja-p20-cb41c3",
        "dk-finepdfs-cmn_hani-p20-860b9c",
        "dk-finepdfs-tha_thai-p20-cd56ab",
        "dk-finepdfs-arb_arab-p20-567b60",
    )
}
REFERENCE_SEEDS = (0, 1, 2)
# The Datakit registry source of each dilution reference, by the label that `prepare-datakit` gives its runs.
DILUTION_REFERENCE_SOURCES = {
    "dk-climblab-ja": "climblab-ja",
    "dk-finepdfs-cmn_hani": "finepdfs/cmn_Hani",
    "dk-finepdfs-tha_thai": "finepdfs/tha_Thai",
    "dk-finepdfs-arb_arab": "finepdfs/arb_Arab",
}
# Choice loss and accuracy of each run's final checkpoint, one JSON per run id, in this directory under the training
# cluster's MARIN_PREFIX. Outside the runs' 30-day TTL root, so the verdicts can be recomputed after the checkpoints
# are gone.
CHOICE_DIR = "data_belay/choice"
# Each Eval Policy task's value in the second prompt layout on a run's final checkpoint, one JSON per run id, keyed by
# task name; `data-belay score` writes it with the choice loss, and the judge's layout guard reads it.
LAYOUT_DIR = "data_belay/layout"


@dataclasses.dataclass(frozen=True)
class TrainedMix:
    """The second cache that a run trained on, its share of the training tokens, and those tokens, as the run logged
    them."""

    share: float
    cache_root: str
    """The cache path that ``prepare`` printed, which holds the cache's manifest."""
    train_tokens: int
    """Tokens the run trained on: its steps times its batch of sequences."""


@dataclasses.dataclass(frozen=True)
class TaskScore:
    """One task's scores on a run's final checkpoint, from experiments.data_belay.accuracy."""

    acc: float
    acc_norm: float
    choice_bits: float
    questions: int


def arm_label(label: str, accelerator: Accelerator) -> str:
    """The run label of an arm on ``accelerator``. H100 runs keep the label; GB200 runs add ``-gb200``, so that
    `report --candidate <label>-gb200` judges them as an arm of their own."""
    return label if accelerator is Accelerator.H100 else f"{label}-{accelerator.value.lower()}"


def label_accelerator(label: str) -> Accelerator:
    """The accelerator of an arm's runs, from the suffix that `arm_label` gives its label."""
    return next(
        (a for a in Accelerator if a is not Accelerator.H100 and label.endswith(f"-{a.value.lower()}")),
        Accelerator.H100,
    )


def control_run_ids(rung: str, accelerator: Accelerator) -> list[str]:
    """The shared control's runs on ``accelerator`` at ``rung``."""
    return [treatment_run_id(rung, arm_label("control", accelerator), seed) for seed in CONTROL_SEEDS[accelerator][rung]]


def treatment_run_id(rung: str, candidate: str, seed: int) -> str:
    return f"{RUN_PREFIX}-{rung}-{candidate}-s{seed}"


def choice_path(choice_root: str, run_id: str) -> str:
    return prefix_join(choice_root, f"{run_id}.json")


def layout_path(layout_root: str, run_id: str) -> str:
    return prefix_join(layout_root, f"{run_id}.json")


def scores_json(scores: Mapping[str, TaskScore]) -> str:
    return json.dumps({task: dataclasses.asdict(score) for task, score in scores.items()}, indent=2)


def parse_scores(text: str) -> dict[str, TaskScore]:
    return {task: TaskScore(**score) for task, score in json.loads(text).items()}


def _run_project(run_id: str) -> str | None:
    """The first of WANDB_PROJECTS that has a run named ``run_id``, or None."""
    api = wandb.Api()
    return next((project for project in WANDB_PROJECTS if len(api.runs(project, filters={"name": run_id})) > 0), None)


def run_exists(run_id: str) -> bool:
    return _run_project(run_id) is not None


@functools.cache
def _wandb_run(run_id: str):
    project = _run_project(run_id)
    if project is None:
        raise ValueError(f"no run {run_id} in the W&B projects {', '.join(WANDB_PROJECTS)}")
    return wandb.Api().run(f"{project}/{run_id}")


def trained_mix(config: Mapping[str, Any]) -> TrainedMix | None:
    """The mix in a run's W&B config, or None for a run without one: on the base mix alone, or on a recipe, whose
    components replace the whole base mix."""
    data = config["data"]
    weights = data["train_weights"]
    if not isinstance(weights, Mapping) or "train" not in weights:
        return None
    share = weights.get("mix")
    if share is None:
        if weights["train"] != 1.0:
            raise ValueError(f"the run trains the base cache at a weight of {weights['train']} without a mix component")
        return None
    trainer = config["trainer"]["trainer"]
    tokens = trainer["num_train_steps"] * trainer["train_batch_size"] * config["model"]["max_seq_len"]
    return TrainedMix(float(share), data["components"]["mix"]["cache_dir"].removesuffix("/train"), tokens)


def arm_mix(run_ids: Sequence[str]) -> TrainedMix | None:
    """The mix that every run of one arm trained on; raises when the runs trained on different ones."""
    mixes = {trained_mix(_wandb_run(run_id).config) for run_id in run_ids}
    if len(mixes) != 1:
        raise ValueError(f"the runs {', '.join(run_ids)} trained on different mixes: {mixes}")
    return mixes.pop()


def arm_share(run_ids: Sequence[str]) -> float:
    """The share of the base mix that one arm's runs gave up: 0 for runs on the base mix alone."""
    mix = arm_mix(run_ids)
    return 0.0 if mix is None else mix.share


def run_scored(choice_root: str, run_id: str) -> bool:
    configure_coreweave_s3()
    return StoragePath(choice_path(choice_root, run_id)).exists()


def metrics_from(summary: Mapping[str, Any], scores: Mapping[str, TaskScore]) -> dict[str, float]:
    """Every metric in GROUP_METRICS, from a run's W&B summary and the scores that `data-belay score` wrote for it."""
    keys = [key for keys in GROUP_METRICS.values() for key in keys]
    return {
        key: (
            scores[key.removeprefix(CHOICE_METRIC_PREFIX)].choice_bits
            if key.startswith(CHOICE_METRIC_PREFIX)
            else float(summary[key])
        )
        for key in keys
    }


@functools.cache
def run_metrics(choice_root: str, run_id: str) -> dict[str, float]:
    """Every metric in GROUP_METRICS of a finished run; raises if the run did not finish or has no choice loss yet."""
    run = _wandb_run(run_id)
    if run.state != "finished":
        raise ValueError(f"run {run_id} is {run.state}, not finished")
    path = choice_path(choice_root, run_id)
    if not run_scored(choice_root, run_id):
        raise ValueError(f"run {run_id} has no choice loss at {path}; `data-belay score` writes it")
    return metrics_from(run.summary, parse_scores(StoragePath(path).read_text()))


def arm_metrics(choice_root: str, rung: str, accelerator: Accelerator, run_ids: list[str]) -> dict[str, list[float]]:
    """Per-group value of each run of one arm on ``accelerator`` at ``rung``, in ``run_ids`` order."""
    controls = [run_metrics(choice_root, run_id) for run_id in control_run_ids(rung, accelerator)]
    return _arm_group_values([run_metrics(choice_root, run_id) for run_id in run_ids], controls, group_values)


def _arm_group_values(
    runs: Sequence[Mapping[str, float]],
    controls: Sequence[Mapping[str, float]],
    run_group_values: Callable[[Mapping[str, float], Mapping[str, float]], dict[str, float]],
) -> dict[str, list[float]]:
    """``run_group_values(run, control_means)`` of each of ``runs``, transposed to one list per group in ``runs``
    order; ``control_means`` holds each key's mean over ``controls``."""
    control_means = {key: statistics.fmean(c[key] for c in controls) for key in controls[0]}
    per_run = [run_group_values(run, control_means) for run in runs]
    return {group: [values[group] for values in per_run] for group in per_run[0]}


def run_layout(layout_root: str, run_id: str) -> dict[str, float] | None:
    """A run's alt-layout task values, or None when `data-belay score` has not written them."""
    configure_coreweave_s3()
    path = StoragePath(layout_path(layout_root, run_id))
    if not path.exists():
        return None
    values = json.loads(path.read_text())
    return {task: float(values[task]) for keys in LAYOUT_METRICS.values() for task in keys}


def _run_layouts(layout_root: str, run_ids: list[str]) -> list[dict[str, float]] | None:
    """Each run's alt-layout task values, or None when some run has none."""
    out = []
    for run_id in run_ids:
        values = run_layout(layout_root, run_id)
        if values is None:
            return None
        out.append(values)
    return out


def arm_layout(
    choice_root: str, layout_root: str, rung: str, accelerator: Accelerator, run_ids: list[str]
) -> LayoutArm | None:
    """The layout guard's values of each run of one arm on ``accelerator`` at ``rung``, in ``run_ids`` order; None when
    a run or a control seed has no alt-layout values."""
    control_ids = control_run_ids(rung, accelerator)
    control_alt = _run_layouts(layout_root, control_ids)
    alt = _run_layouts(layout_root, run_ids)
    if control_alt is None or alt is None:
        return None
    control_main = [main_task_values(run_metrics(choice_root, run_id)) for run_id in control_ids]
    main = [main_task_values(run_metrics(choice_root, run_id)) for run_id in run_ids]
    return LayoutArm(
        _arm_group_values(main, control_main, layout_group_values),
        _arm_group_values(alt, control_alt, layout_group_values),
    )


def dilution_references(candidate: str, share: float) -> tuple[str, ...]:
    """The labels of the dilution references that ``candidate``, whose runs trained at ``share``, is judged against:
    their runs on the candidate's accelerator."""
    accelerator = label_accelerator(candidate)
    refs = (arm_label(ref, accelerator) for ref in DILUTION_REFERENCES.get(share, ()))
    return tuple(ref for ref in refs if ref != candidate)


def dilution_arm(choice_root: str, rung: str, candidate: str, share: float) -> dict[str, list[float]] | None:
    """Each dilution reference's mean group value at ``rung``, for a candidate whose runs trained at ``share``.

    One value per reference, not per seed: the references differ from each other by more than their seeds do, so
    pooling their seeds would narrow the interval. None when the share has no references. Raises when a reference is
    not scored at the rung, so that one ladder never mixes two harm baselines, or did not train at the share.
    """
    refs = dilution_references(candidate, share)
    if not refs:
        return None
    unscored = [
        ref for ref in refs if not all(run_scored(choice_root, treatment_run_id(rung, ref, s)) for s in REFERENCE_SEEDS)
    ]
    if unscored:
        raise ValueError(f"{candidate} at {rung}: dilution references not scored yet: {', '.join(unscored)}")
    for ref in refs:
        if (ref_share := arm_share([treatment_run_id(rung, ref, s) for s in REFERENCE_SEEDS])) != share:
            raise ValueError(f"dilution reference {ref} trained at a share of {ref_share:g} at {rung}, not {share:g}")
    accelerator = label_accelerator(candidate)
    arms = [
        arm_metrics(choice_root, rung, accelerator, [treatment_run_id(rung, ref, s) for s in REFERENCE_SEEDS])
        for ref in refs
    ]
    return {group: [statistics.fmean(arm[group]) for arm in arms] for group in GROUP_METRICS}
