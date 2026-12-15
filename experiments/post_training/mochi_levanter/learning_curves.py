# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare Mochi training trajectories and paired changes on the locked Eval Lite panel."""

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from finestore.rl.run_records import LaunchState, read_attempt_metrics
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap
from experiments.post_training.mochi_levanter.qualification import Backend, matched_preset
from experiments.post_training.rl_gate import _comparison_document
from experiments.post_training.rl_measurements import (
    evaluation_protocol,
    lineage_gpu_hours,
    read_answers,
    read_recorded_launch,
    read_recorded_task_set,
    training_invariants,
)
from experiments.post_training.rl_presets import MINIMUM_TASK_COVERAGE

_FAMILY_DRAWS = 1000


@dataclass(frozen=True)
class Curve:
    attempt: str
    protocol: dict
    scores: dict[int, dict[str, float]]
    training: list[dict]
    gpu_hours: float | None


def panel_scores(rows: list[dict], tasks: tuple[str, ...], steps: set[int]) -> dict[int, dict[str, float]]:
    """Retain scores only for verified, error-free answers. Check the full evaluation schedule."""
    task_ids = set(tasks)
    if not tasks or len(task_ids) != len(tasks):
        raise ValueError("Expected unique task IDs in the held-out panel")
    seen = set()
    scores = {step: {} for step in sorted(steps)}
    for row in rows:
        task, step = row["task_id"], row["step"]
        if step not in scores or task not in task_ids or (step, task) in seen:
            raise ValueError(f"Unexpected or duplicate answer at step {step} for {task}")
        seen.add((step, task))
        if row["scored"]:
            score = row["score"]
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid normalized verifier score for {task}")
            scores[step][task] = score
    if not all(scores.values()):
        raise ValueError("A planned evaluation has no verified answers")
    return scores


def _training_curve(metrics: dict[int, dict], updates: int) -> list[dict]:
    """Accumulate exposure after each successful update, including rollout and sync time."""
    training = []
    exposure: dict[str, float] = defaultdict(float)
    for step in range(1, updates + 1):
        row = metrics[step]
        if row["trainer/global_step"] != step or row["policy/policy_update_steps"] != 1:
            raise ValueError(f"Expected one successful optimizer update at step {step}")
        exposure["loss_tokens"] += row["async/performance/consumed_loss_tokens"]
        exposure["response_tokens"] += row["async/performance/consumed_response_tokens"]
        exposure["sequences"] += row["consumed/sequences"]
        exposure["step_wall_seconds"] += row["timing/step"]
        training.append(
            dict(
                step=step,
                reward=row["reward/avg_raw_reward"],
                domain_rewards={k: v for k, v in row.items() if k.startswith("reward/domain/")},
                entropy=row["policy/policy_entropy"],
                grad_norm=row["policy/raw_grad_norm"],
                mismatch_kl=row.get("policy/mismatch/staleness0/kl_k3"),
                seconds={
                    key.removeprefix("timing/"): value
                    for key, value in row.items()
                    if key
                    in (
                        "timing/step",
                        "timing/wait_for_generation_buffer",
                        "timing/fwd_logprobs_values_reward",
                        "timing/train_critic_and_policy",
                        "timing/sync_weights",
                        "timing/expert_block_sync/install_seconds",
                        "timing/verify_seconds",
                    )
                },
                **exposure,
            )
        )
    return training


def _task_families(rows: list[dict], tasks: tuple[str, ...]) -> dict[str, str]:
    families = {}
    for row in rows:
        task, family = row["task_id"], row["family"]
        if not family or families.setdefault(task, family) != family:
            raise ValueError(f"Inconsistent held-out family for {task}")
    if len(families) != len(tasks):
        raise ValueError("Cannot determine family membership for every held-out task")
    return families


def read_curve(output: str, backend: Backend) -> Curve:
    """Read the successful terminal attempt and its native recorded evidence."""
    attempt = read_stored_skyrl_attempt(output)
    if not attempt or not attempt.result or attempt.result.state != LaunchState.SUCCEEDED or not attempt.config:
        raise ValueError(f"Expected a successful recorded run at {output}")
    if not attempt.vllm_version:
        raise ValueError(f"Missing installed vLLM version at {output}")
    launch = read_recorded_launch(attempt)
    # Compare resolved inputs and sampling settings after accounting for per-attempt
    # run names, checkpoint destinations and local staging paths.
    document = _comparison_document(attempt.config, launch)
    recipe = document["skyrl"]
    trainer = recipe["trainer"]
    if trainer["strategy"] != backend.value or not launch.max_steps or launch.eval_n_samples_per_prompt != 1:
        raise ValueError(f"Expected single-answer {backend} qualification at {output}")
    preset = matched_preset(backend, launch.max_steps)
    (evaluation,) = preset.evaluations
    assert evaluation.every
    steps = set(range(0, launch.max_steps, evaluation.every)) | {launch.max_steps}
    panel = read_recorded_task_set(launch, evaluation.name)
    answers = read_answers(evaluation, output, launch=launch, attempt=attempt)
    rows = answers.to_pylist()
    scores = panel_scores(rows, panel.task_ids, steps)
    families = _task_families(rows, panel.task_ids)
    metrics = read_attempt_metrics(launch.export_root, attempt.attempt_id)
    failures = [test.name for test in training_invariants(preset, metrics) if not test.holds]
    if failures:
        raise ValueError(f"{backend} failed training invariants {failures}")
    training = _training_curve(metrics, launch.max_steps)
    protocol = dict(
        model=launch.model_identity,
        vllm_version=attempt.vllm_version,
        vllm_env={key: value for key, value in launch.task_env.items() if key.startswith("VLLM_")},
        seed=launch.seed,
        inputs=[s.identity for s in launch.train_data],
        validation=[s.identity for s in launch.validation_data],
        task_set=panel.task_set_sha256,
        tasks=len(panel.task_ids),
        families=families,
        evaluation=evaluation_protocol(launch, evaluation.name),
        updates=launch.max_steps,
        allocation=document["iris"]["allocation"],
        sources=document["inputs"],
        trainer={k: v for k, v in trainer.items() if k != "strategy"},
        rollout={k: v for k, v in recipe.items() if k not in ("trainer", "entrypoint")},
    )
    return Curve(attempt.attempt_id, protocol, scores, training, lineage_gpu_hours(attempt, launch))


def _gain_summary(means: np.ndarray) -> dict[str, float]:
    mb, mt, lb, lt = means.tolist()
    return dict(
        megatron_initial=mb,
        megatron=mt,
        levanter_initial=lb,
        levanter=lt,
        megatron_gain=mt - mb,
        levanter_gain=lt - lb,
        difference_in_gain=(lt - lb) - (mt - mb),
    )


def _gain_bounds(panels: list[dict[str, float]], weights: dict[str, float]) -> tuple[float, float]:
    """Allow each absent score to vary independently over the full verifier range."""
    lower = upper = 0.0
    for task, weight in weights.items():
        for sign, scores in zip((1, -1, -1, 1), panels, strict=True):
            if task in scores:
                lower += sign * weight * scores[task]
                upper += sign * weight * scores[task]
            elif sign > 0:
                upper += weight
            else:
                lower -= weight
    return lower, upper


def _family_gain(tasks: list[str], families: dict[str, str], data: np.ndarray, deltas: np.ndarray, seed: int) -> dict:
    """Weight each Eval Lite family equally and resample paired tasks within each family."""
    sizes = Counter(families.values())
    labels = np.array([families[task] for task in tasks])
    rng = np.random.default_rng(seed)
    means = []
    draws = []
    slices = {}
    for family, expected in sorted(sizes.items()):
        indices = np.flatnonzero(labels == family)
        if not len(indices):
            raise ValueError(f"No common scored tasks for held-out family {family}")
        values = data[indices].mean(axis=0)
        means.append(values)
        slices[family] = dict(expected=expected, matched=len(indices), **_gain_summary(values))
        sampled = rng.choice(indices, size=(_FAMILY_DRAWS, len(indices)))
        draws.append(deltas[sampled].mean(axis=1))
    return dict(
        **_gain_summary(np.mean(means, axis=0)),
        task_interval_95=np.percentile(np.mean(draws, axis=0), [2.5, 97.5]).tolist(),
        by_family=slices,
    )


def paired_gain(megatron: Curve, levanter: Curve) -> list[dict]:
    """Use identical tasks for both initial and later scores, resampling entire matched tasks."""
    if megatron.protocol != levanter.protocol:
        keys = sorted(
            k
            for k in megatron.protocol.keys() | levanter.protocol.keys()
            if k not in megatron.protocol or k not in levanter.protocol or megatron.protocol[k] != levanter.protocol[k]
        )
        raise ValueError(f"Different training or evaluation protocols: {keys}")
    if megatron.scores.keys() != levanter.scores.keys() or 0 not in megatron.scores:
        raise ValueError("Mismatched evaluation steps or missing baseline")
    families = megatron.protocol["families"]
    sizes = Counter(families.values())
    task_weights = dict.fromkeys(families, 1 / len(families))
    family_weights = {task: 1 / (len(sizes) * sizes[group]) for task, group in families.items()}
    series = []
    for step in sorted(megatron.scores):
        panels = [arm.scores[index] for arm in (megatron, levanter) for index in (0, step)]
        tasks = sorted(set.intersection(*(set(panel) for panel in panels)))
        if len(tasks) < 2:
            raise ValueError(f"Insufficient common scored tasks at step {step}")
        data = np.array([[panel[key] for panel in panels] for key in tasks])
        deltas = data[:, 3] - data[:, 2] - (data[:, 1] - data[:, 0])
        bootstrap = prompt_cluster_bootstrap(
            tasks,
            lambda idx, values=deltas: {"difference": float(values[idx].mean())},
            seed=megatron.protocol["seed"],
        )
        family = _family_gain(tasks, families, data, deltas, megatron.protocol["seed"])
        family["full_panel_gain_bounds"] = _gain_bounds(panels, family_weights) if step else (0.0, 0.0)
        expected = megatron.protocol["tasks"]
        series.append(
            dict(
                step=step,
                matched=len(tasks),
                expected=expected,
                adequate_coverage=len(tasks) >= math.ceil(MINIMUM_TASK_COVERAGE * expected),
                full_panel_gain_bounds=_gain_bounds(panels, task_weights) if step else (0.0, 0.0),
                scored_by_arm=[len(panel) for panel in panels],
                **_gain_summary(data.mean(axis=0)),
                task_interval_95=bootstrap.intervals["difference"],
                family_mean=family,
            )
        )
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megatron", required=True)
    parser.add_argument("--levanter", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    arms = {backend: read_curve(getattr(args, backend.value), backend) for backend in Backend}
    results = {
        "evaluation": paired_gain(arms[Backend.MEGATRON], arms[Backend.LEVANTER]),
        "training": {
            key: dict(attempt=arm.attempt, gpu_hours=arm.gpu_hours, trajectory=arm.training) for key, arm in arms.items()
        },
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
