# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The paper's fig:large-scale-target: the code-and-math target metric in the 67B run's recipe, out to the 67B run.

`plot_snowball_target_scaling_paper_20261129.py` draws it from the three forecast anchors of marin-community/marin#6044
(about 5,000 tokens per active parameter, in the 67B run's recipe), each trained on the optimized two-phase mixture and
on proportional mixing with only the mixture weights changed, and from the 67B run's final checkpoint. The scorer of
`score_snowball_logprob_targets_20261114.py` gave every final checkpoint a log-probability for each reference solution
of HumanEval (10-shot, 164 problems) and GSM8K (5-shot, 1,319 problems): a problem's BPB is its negative
log-likelihood in bits over the UTF-8 bytes of its whole target, a task's BPB the mean over its problems, and the target
metric `target_bpb` the mean of the two tasks'.

- `large_scale`: one row per scored checkpoint (seven): `model` names the anchors by their width (`anchor_d512`,
  `anchor_d768`, `anchor_d1024`) and the 67B run `run_67b`; `arm` is `optimized` or `proportional`. Parameter counts
  and tokens are the forecast record's (FORECAST, rounded to three significant digits): `total_parameters` adds the
  embeddings to the non-embedding parameters, and `active_non_embedding_parameters` counts the parameters active per
  token, without embeddings. An anchor's `train_tokens` and `compute_flops` scale the record's values at its 80% mark by
  its final step over that step (one batch size throughout); the 67B run's scale #6044's 1.19e23 FLOPs at 8.02T tokens
  to its final 9.97T tokens. Each arm's law `law_e + law_a * compute_flops ** -law_alpha` shares one floor `law_e`, set
  so that the optimized law passes through the 67B run's measured target metric; `law_a` and `law_alpha` are least
  squares on log(L - law_e) over the arm's three anchors. On the optimized rows, `proportional_compute_to_match` is
  the compute at which the proportional law reaches the row's target metric, and `multiplier` is that compute over the
  row's. The rows reproduce the figure's record (SUMMARY).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from experiments.domain_phase_mix.release import paths, tables

SOURCE = paths.RO / "snowball_scaling_20261113"
FORECAST = SOURCE / "forecast_points.csv"  # #6044's record: each model's size, and its tokens and FLOPs at a step
REQUESTS = SOURCE / "requests"
SCORES = SOURCE / "scores"
SUMMARY = SOURCE / "r_large_scale_target_summary.json"
# The scorer's tasks and their public column names.
TASKS = {"logprob_humaneval_10shot": "humaneval_10shot_bpb", "logprob_gsm8k_5shot": "gsm8k_5shot_bpb"}
# The anchors' final checkpoints and the 67B run's (`score_snowball_logprob_targets_20261114.py`), by the record's
# model names, and the public name of each model.
ANCHOR_FINAL_STEPS = {"d512": 90_122, "d768": 262_737, "d1024": 161_648}
RUN, RUN_FINAL_STEP = "d2560", 156_000
MODELS = {"d512": "anchor_d512", "d768": "anchor_d768", "d1024": "anchor_d1024", RUN: "run_67b"}
# #6044's compute at its forecast point, step 127,500, the tokens there, and the run's final tokens
# (`plot_snowball_extrapolation_20261113.py`).
RUN_COMPUTE_AT_FORECAST, RUN_TOKENS_AT_FORECAST, RUN_TOKENS_FINAL = 1.19e23, 8.02e12, 9.97e12
ARMS = {"optimized": "", "proportional": "prop_"}  # each arm's prefix of its score folders
MATCH_BRACKET = (19, 27)  # log10 FLOPs within which the proportional law reaches each optimized point, as the figure
COLUMNS = [
    "model",
    "arm",
    "total_parameters",
    "non_embedding_parameters",
    "active_non_embedding_parameters",
    "final_step",
    "train_tokens",
    "compute_flops",
    *TASKS.values(),
    "target_bpb",
    "law_e",
    "law_a",
    "law_alpha",
    "proportional_compute_to_match",
    "multiplier",
]


def _score_folders() -> list[tuple[str, str, int, str]]:
    """(model, arm, final step, score folder) of each scored checkpoint; the 67B run trained the optimized mixture."""
    folders = [
        (model, arm, step, f"{prefix}{model}_step{step}")
        for arm, prefix in ARMS.items()
        for model, step in ANCHOR_FINAL_STEPS.items()
    ]
    return [*folders, (RUN, "optimized", RUN_FINAL_STEP, f"{RUN}_step{RUN_FINAL_STEP}")]


def required_sources() -> list[Path]:
    requests = [REQUESTS / f"{task}{suffix}" for task in TASKS for suffix in (".json", "_rows.jsonl")]
    scores = [SCORES / folder / f"{task}.npz" for *_, folder in _score_folders() for task in TASKS]
    return [FORECAST, *requests, *scores, SUMMARY]


def _problem_bpb(task: str, folder: str) -> np.ndarray:
    """Each problem's BPB in a checkpoint's scores of `task`; the scores must be of the task's recorded requests."""
    meta = json.loads(paths.require(REQUESTS / f"{task}.json").read_text())
    rows = pd.read_json(paths.require(REQUESTS / f"{task}_rows.jsonl"), lines=True)
    with np.load(paths.require(SCORES / folder / f"{task}.npz")) as scored:
        digest, logprob = str(scored["digest"]), np.asarray(scored["logprob"], dtype=np.float64)
    if digest != meta["digest"] or not len(logprob) == len(rows) == meta["rows"]:
        raise ValueError(f"{folder}: its {task} scores are not of the recorded requests")
    if not (np.isfinite(logprob).all() and (logprob < 0).all()):
        raise ValueError(f"{folder}: a {task} log-probability is not finite and negative")
    return (-logprob / np.log(2) / rows.target_bytes).to_numpy()


def _law(compute: np.ndarray, loss: np.ndarray, floor: float) -> tuple[float, float]:
    """Amplitude and exponent of `floor + A C^-alpha`, by least squares in log space."""
    slope, intercept = np.polyfit(np.log(compute), np.log(loss - floor), 1)
    return float(np.exp(intercept)), float(-slope)


def _predict(law: tuple[float, float, float], compute: float | np.ndarray) -> float | np.ndarray:
    floor, amplitude, exponent = law
    return floor + amplitude * np.asarray(compute, dtype=float) ** (-exponent)


def _with_laws(points: pd.DataFrame) -> pd.DataFrame:
    """`points` with each arm's law and, on the optimized rows, the proportional compute to match each one."""
    anchors = points[points.model != MODELS[RUN]]
    run = points[points.model == MODELS[RUN]].iloc[0]
    curves = {arm: rows.sort_values("compute_flops") for arm, rows in anchors.groupby("arm")}
    compute = curves["optimized"].compute_flops.to_numpy()
    if not all((rows.compute_flops.to_numpy() == compute).all() for rows in curves.values()):
        raise ValueError("the two arms' anchors train for other compute")
    optimized = curves["optimized"].target_bpb.to_numpy()

    def through_run(floor: float) -> float:
        return _predict((floor, *_law(compute, optimized, floor)), run.compute_flops) - run.target_bpb

    floor = float(brentq(through_run, 0.0, optimized.min() - 1e-4))
    laws = {arm: (floor, *_law(compute, rows.target_bpb.to_numpy(), floor)) for arm, rows in curves.items()}
    out = points.copy()
    for column, position in (("law_e", 0), ("law_a", 1), ("law_alpha", 2)):
        out[column] = out.arm.map({arm: law[position] for arm, law in laws.items()})
    proportional = laws["proportional"]
    low, high = MATCH_BRACKET
    to_match = [
        10 ** float(brentq(lambda log_compute, y=y: _predict(proportional, 10**log_compute) - y, low, high))
        if arm == "optimized"
        else np.nan
        for arm, y in zip(out.arm, out.target_bpb, strict=True)
    ]
    out["proportional_compute_to_match"] = to_match
    out["multiplier"] = out.proportional_compute_to_match / out.compute_flops
    return out


def _check_summary(table: pd.DataFrame) -> None:
    """The figure's record must hold the same anchors, 67B point, floor, laws' values and multiples."""
    summary = json.loads(paths.require(SUMMARY).read_text())
    anchors = table[table.model != MODELS[RUN]].sort_values("compute_flops")
    run = table[table.model == MODELS[RUN]].iloc[0]
    optimized = anchors[anchors.arm == "optimized"]
    proportional_law = tuple(table.loc[table.arm == "proportional", ["law_e", "law_a", "law_alpha"]].iloc[0])
    recorded = {
        "floor": (summary["floor"], run.law_e),
        "run": ((summary["run_compute"], summary["measured_67b"]), (run.compute_flops, run.target_bpb)),
        "compute": (summary["compute"], optimized.compute_flops.tolist()),
        "multiples": (
            [*summary["proportional_compute_multiples_at_anchors"], summary["proportional_compute_multiple_at_67b"]],
            [*optimized.multiplier, run.multiplier],
        ),
        "proportional_at_run": (summary["proportional_at_67b"], _predict(proportional_law, run.compute_flops)),
        **{
            arm: (summary["anchors"][{"optimized": "mixture"}.get(arm, arm)], rows.target_bpb.tolist())
            for arm, rows in anchors.groupby("arm")
        },
    }
    for name, (expected, exported) in recorded.items():
        if not np.allclose(np.ravel(expected), np.ravel(exported), rtol=1e-12, atol=0):
            raise ValueError(f"{SUMMARY.name}: the figure's {name} differs from the export's")


def export() -> dict[str, pd.DataFrame]:
    forecast = tables.read_csv(paths.require(FORECAST)).set_index("model")
    rows = []
    for model, arm, final_step, folder in _score_folders():
        record = forecast.loc[model]
        if model == RUN:
            tokens, compute = RUN_TOKENS_FINAL, RUN_COMPUTE_AT_FORECAST * RUN_TOKENS_FINAL / RUN_TOKENS_AT_FORECAST
        else:  # an anchor's compute grows with its steps, which use one batch size throughout; as the figure computes it
            tokens = float(record.tokens) * final_step / int(record.step)
            compute = float(record.flops) * final_step / int(record.step)
        bpb = {column: _problem_bpb(task, folder).mean() for task, column in TASKS.items()}
        rows.append(
            {
                "model": MODELS[model],
                "arm": arm,
                "total_parameters": record.total_params + record.embedding_params,
                "non_embedding_parameters": record.total_params,
                "active_non_embedding_parameters": record.active_params,
                "final_step": final_step,
                "train_tokens": tokens,
                "compute_flops": compute,
                **bpb,
                "target_bpb": float(np.mean(list(bpb.values()))),
            }
        )
    table = _with_laws(pd.DataFrame(rows))[COLUMNS]
    counts = ["total_parameters", "non_embedding_parameters", "active_non_embedding_parameters"]
    if not (table[counts] == table[counts].round()).all().all():
        raise ValueError(f"{FORECAST.name} records fractional parameter counts")
    _check_summary(table)
    return {"large_scale": table.astype(dict.fromkeys(counts, "int64"))}
