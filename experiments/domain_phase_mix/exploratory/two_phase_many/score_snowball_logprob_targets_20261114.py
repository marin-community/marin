# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bits per byte on the optimized target's two tasks for the 67B run and the three anchors of its forecast.

``record_snowball_logprob_requests_20261114.py`` wrote the token rows the swarm pipeline scores for
``logprob_gsm8k_5shot`` and ``logprob_humaneval_10shot``; ``eval_67b_a2b_lm_eval_mcq.py`` (on
``origin/larry/67b-a2b-open-model-bpb-eval``) scored them with each checkpoint and wrote one summed log-probability
per row. This script joins the two and reproduces the pipeline's metric: per problem, the negative log-likelihood
of the scored target tokens in bits over the UTF-8 bytes of the whole target, averaged over problems.

The checkpoints are the 67B run's final one (step 156,000) and, for each anchor of the preregistered forecast
(issue #6044; same store, mixture and tokens per parameter as the 67B run), the 80%-mark and final ones.

Run from the repository root, after copying each scorer output folder's ``<task>.npz`` files into
``scores/<model>_step<step>/``::

    uv run --offline --no-sync python -m \
        experiments.domain_phase_mix.exploratory.two_phase_many.score_snowball_logprob_targets_20261114
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_extrapolation_20261113 import (
    COMPUTE_AT_8T,
    TOKENS_AT_8T,
    TOKENS_FINAL,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_objective_ladders_20261113 import (
    TARGET_TASKS,
)
from experiments.domain_phase_mix.exploratory.two_phase_many.plot_snowball_scaling_20261113 import OUTPUT

REQUESTS = OUTPUT / "requests"
SCORES = OUTPUT / "scores"
ANCHOR_FINAL_STEPS = {"d512": 90_122, "d768": 262_737, "d1024": 161_648}
SNOWBALL_FINAL_STEP = 156_000
MARK, FINAL = "80% mark", "final"
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261114


@dataclass(frozen=True)
class Checkpoint:
    model: str
    stage: str
    step: int
    flops: float

    @property
    def label(self) -> str:
        return f"{self.model}_step{self.step}"


def checkpoints() -> list[Checkpoint]:
    """The scored checkpoints; an anchor's compute grows with its steps, which use one batch size throughout."""
    points = pd.read_csv(OUTPUT / "forecast_points.csv")
    found = [Checkpoint("d2560", FINAL, SNOWBALL_FINAL_STEP, COMPUTE_AT_8T * TOKENS_FINAL / TOKENS_AT_8T)]
    for model, step, flops in zip(points.model, points.step, points.flops, strict=True):
        if model not in ANCHOR_FINAL_STEPS:
            continue
        final_step = ANCHOR_FINAL_STEPS[model]
        found.append(Checkpoint(model, MARK, int(step), float(flops)))
        found.append(Checkpoint(model, FINAL, final_step, float(flops) * final_step / int(step)))
    return found


def task_rows(task: str, requests: Path, scores: Path) -> pd.DataFrame:
    """One row per problem: the request's byte and token counts joined with the scorer's log-probability."""
    meta = json.loads((requests / f"{task}.json").read_text())
    scored = np.load(scores / f"{task}.npz")
    assert str(scored["digest"]) == meta["digest"], (task, str(scored["digest"]), meta["digest"])
    rows = pd.read_json(requests / f"{task}_rows.jsonl", lines=True)
    logprob = np.asarray(scored["logprob"], dtype=np.float64)
    assert len(logprob) == len(rows) == meta["rows"], (task, len(logprob), len(rows), meta["rows"])
    assert np.isfinite(logprob).all() and (logprob < 0).all(), task
    rows.insert(0, "task", task)
    rows["logprob"] = logprob
    rows["bpb"] = -logprob / np.log(2) / rows.target_bytes
    return rows


def bootstrap_means(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Means of ``BOOTSTRAP_DRAWS`` resamples of the problems, the unit the metric averages over."""
    picks = rng.integers(0, len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    return values[picks].mean(axis=1)


def interval(draws: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def checkpoint_summary(rows: pd.DataFrame, rng: np.random.Generator) -> dict:
    summary: dict = {"tasks": {}}
    draws = []
    for task, group in rows.groupby("task", sort=False):
        task_draws = bootstrap_means(group.bpb.to_numpy(), rng)
        draws.append(task_draws)
        summary["tasks"][task] = {
            "problems": len(group),
            "bpb": float(group.bpb.mean()),
            "bpb_ci95": interval(task_draws),
            "nll_per_scored_token": float(group.logprob.sum() / -group.scored_tokens.sum()),
            "scored_tokens": int(group.scored_tokens.sum()),
            "targets_cut_at_max_cont_len": int((group.target_tokens > group.scored_tokens).sum()),
        }
    summary["target_mean_bpb"] = float(np.mean([entry["bpb"] for entry in summary["tasks"].values()]))
    summary["target_mean_bpb_ci95"] = interval(np.mean(draws, axis=0))
    summary["interval"] = f"percentile bootstrap over problems within each task, {BOOTSTRAP_DRAWS} draws"
    return summary


def main() -> None:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    all_rows, table, summaries = [], [], {}
    for checkpoint in checkpoints():
        rows = pd.concat(
            [task_rows(task, REQUESTS, SCORES / checkpoint.label) for task in TARGET_TASKS], ignore_index=True
        )
        summary = checkpoint_summary(rows, rng)
        summaries[checkpoint.label] = summary
        rows.insert(0, "checkpoint", checkpoint.label)
        all_rows.append(rows)
        table.append(
            {
                "checkpoint": checkpoint.label,
                "model": checkpoint.model,
                "stage": checkpoint.stage,
                "step": checkpoint.step,
                "flops": checkpoint.flops,
                **{task: summary["tasks"][task]["bpb"] for task in TARGET_TASKS},
                "target_mean_bpb": summary["target_mean_bpb"],
                "target_mean_bpb_low": summary["target_mean_bpb_ci95"][0],
                "target_mean_bpb_high": summary["target_mean_bpb_ci95"][1],
            }
        )
    pd.concat(all_rows, ignore_index=True).to_csv(OUTPUT / "target_rows.csv", index=False)
    scores = pd.DataFrame(table)
    scores.to_csv(OUTPUT / "target_scores.csv", index=False)
    snowball = summaries[f"d2560_step{SNOWBALL_FINAL_STEP}"] | {"checkpoint_step": SNOWBALL_FINAL_STEP}
    (OUTPUT / "snowball_target_summary.json").write_text(json.dumps(snowball, indent=1))
    (OUTPUT / "target_summary.json").write_text(json.dumps(summaries, indent=1))
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
