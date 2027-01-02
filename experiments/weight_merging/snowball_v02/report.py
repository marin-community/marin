# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compute item-level paired confidence intervals from the December-policy archives in rno2a."""

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from evalrecords.records import RunStatus, read_record, record_path
from evalrecords.rollout_results import benchmark_scores
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.weight_merging.snowball_v02.evaluate import EVALUATION_TRIALS, EVALUATIONS, RECORDS
from experiments.weight_merging.snowball_v02.merge import (
    ACTIVE_EXPERTS,
    CONTROL_AUDIT,
    RECIPES,
    ROOT,
    V02,
    wait_for_artifact,
)

EXPECTED_TRIALS = EVALUATION_TRIALS
METHODS = {
    "control": "Pinned v0.2 re-serve",
    **{name: f"Rewind at {RECIPES[name].scale:.2f}" for name in ("m1-a", "m1-b")},
    **{name: f"Inverse Arm A at {RECIPES[name].scale:.2f}" for name in ("m1-c", "m1-d")},
    "m1-e": f"DARE-linear inverse Arm A, scale {RECIPES['m1-e'].scale:.2f}",
    **{
        name: f"Routing top {ACTIVE_EXPERTS}, inverse Arm A at {recipe.scale} / salient multiplier {recipe.salient}"
        for name, recipe in RECIPES.items()
        if recipe.salient > 1
    },
    "m1-ties": f"Two-delta DARE-TIES, scale {RECIPES['m1-ties'].scale:.2f}",
}
BOOTSTRAPS = 10000
BOOTSTRAP_BATCH = 100
type Trial = tuple[str, str, int]
type Trials = dict[Trial, tuple[float, float]]
type RunIndex = dict[str, tuple[str, str]]
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    items: int
    trials: int


def archive_trials(prefix: str, run_id: str, family: str, *, expected: int) -> tuple[Trials, float]:
    """Load scored trials and the archive's published primary metric for comparison."""
    record = read_record(record_path(prefix, run_id))
    if record.status != RunStatus.SUCCEEDED or not record.results_path.startswith("s3://marin-rno2a/"):
        raise ValueError(f"{run_id} lacks a succeeded rno2a evaluation record")
    (score,) = benchmark_scores(ReadView(record.results_path), include_trials=True).values()
    trials = score.primary_trials
    coverage = score.coverage
    if (
        not trials
        or coverage.n_benchmark != expected
        or coverage.n_attempted != expected
        or coverage.n_scored != len(trials)
        or len(trials) < math.ceil(0.98 * expected)
    ):
        raise ValueError(f"{run_id} lacks required coverage for {family}: {coverage}")
    return trials, score.metrics[score.protocol.primary_metric]


def bootstrap(trials: Trials, control: Trials | None) -> Estimate:
    """Estimate a score or a paired delta with item-clustered percentile intervals."""
    names = sorted(trials.keys() if control is None else trials.keys() & control.keys())
    if not names:
        raise ValueError("No common scored trials for paired inference")
    clusters = defaultdict(lambda: [0.0, 0.0])
    for key in names:
        value, weight = trials[key]
        if control is not None:
            baseline, baseline_weight = control[key]
            if baseline_weight != weight:
                raise ValueError(f"Policy metric weights differ for {key}")
            value -= baseline
        cluster = clusters[key[:2]]
        cluster[0] += value * weight
        cluster[1] += weight
    observations = np.asarray(list(clusters.values()))
    count = len(observations)
    rng = np.random.default_rng(20261226)
    samples = []
    for start in range(0, BOOTSTRAPS, BOOTSTRAP_BATCH):
        indices = rng.integers(0, count, size=(min(BOOTSTRAP_BATCH, BOOTSTRAPS - start), count))
        sums = observations[indices].sum(axis=1)
        samples.extend(sums[:, 0] / sums[:, 1])
    low, high = np.percentile(samples, [2.5, 97.5])
    return Estimate(
        float(observations[:, 0].sum() / observations[:, 1].sum()), float(low), float(high), count, len(names)
    )


def cell(score: Estimate, delta: Estimate | None, expected: int) -> str:
    text = f"{100 * score.value:.2f} [{100 * score.low:.2f}, {100 * score.high:.2f}]"
    if delta is not None:
        text += f"<br>Δ {100 * delta.value:+.2f} [{100 * delta.low:+.2f}, {100 * delta.high:+.2f}] pp"
        if delta.trials != expected:
            text += f"<br>{delta.trials}/{expected} paired trials"
    elif score.trials != expected:
        text += f"<br>{score.trials}/{expected} scored trials"
    return text


def read_json(url: str) -> dict | list:
    return json.loads(StoragePath(url).read_text())


def december_index(variant: str) -> RunIndex:
    url = prefix_join(RECORDS, f"launch/{variant}.json")
    if not StoragePath(url).exists():
        return {}
    return {
        name: (group["records_prefix"], run_id) for group in read_json(url) for name, run_id in group["runs"].items()
    }


def wait_for_run_indexes(
    expected: dict[str, set[str]],
    load_index: Callable[[str], RunIndex],
    *,
    retry_started_at: datetime | None = None,
) -> dict[str, RunIndex]:
    pending = set(expected)
    sealed = {}
    while pending:
        for variant in sorted(pending):
            index = load_index(variant)
            if index.keys() != expected[variant]:
                continue
            urls = {name: record_path(prefix, run_id) for name, (prefix, run_id) in index.items()}
            if not all(StoragePath(url).exists() for url in urls.values()):
                continue
            failed = {
                name: record for name, url in urls.items() if (record := read_record(url)).status != RunStatus.SUCCEEDED
            }
            unrecovered = {
                name: record.status
                for name, record in failed.items()
                if retry_started_at is None
                or record.status != RunStatus.INFRA_FAILED
                or datetime.fromisoformat(record.created_at) >= retry_started_at
            }
            if unrecovered:
                raise ValueError(f"{variant} has failed evaluation records: {unrecovered}")
            if failed:
                continue
            sealed[variant] = index
            pending.remove(variant)
            logger.info("%s has %d succeeded evaluation records", variant, len(index))
        if pending:
            time.sleep(60)
    return sealed


def verified_score(prefix: str, run_id: str, family: str, expected: int) -> tuple[Trials, Estimate]:
    trials, canonical = archive_trials(prefix, run_id, family, expected=expected)
    score = bootstrap(trials, None)
    if not math.isclose(score.value, canonical, abs_tol=1e-10):
        raise ValueError(f"{run_id} does not reproduce the canonical metric")
    return trials, score


def eligible_delta(deltas: dict[str, Estimate], targets: tuple[str, ...]) -> bool:
    """Require a positive target lower bound and nonnegative upper bounds on every benchmark."""
    return (
        bool(deltas)
        and any(deltas[name].low > 0 for name in targets)
        and all(delta.high >= 0 for delta in deltas.values())
    )


def summarize(variants: tuple[str, ...]) -> str:
    table = [
        "| Variant | Method | Changed fraction | GenomeQA | GPQA-Diamond | SWE-Bench Multilingual | DS-1000 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    sources = []
    control = {}
    candidates = []
    verified = read_json(CONTROL_AUDIT)
    if verified["revision"] != V02.revision or len(verified["files"]) != 50:
        raise ValueError("The control byte verification does not match the pinned checkpoint")
    for variant in ("control", *variants):
        run_index = december_index(variant)
        changed = (
            0.0
            if variant == "control"
            else read_json(prefix_join(ROOT, f"provenance/{variant}.json"))["changed_percent"]
        )
        cells = []
        deltas = {}
        for family in EVALUATIONS:
            prefix, run_id = run_index[family]
            trials, score = verified_score(prefix, run_id, family, EXPECTED_TRIALS[family])
            delta = None
            if variant == "control":
                control[family] = trials
            else:
                delta = bootstrap(trials, control[family])
                deltas[family] = delta
            cells.append(cell(score, delta, EXPECTED_TRIALS[family]))
        if eligible_delta(deltas, EVALUATIONS[:2]):
            candidates.append((deltas["genomeqa"].value, deltas["gpqa-diamond"].value, variant))
        table.append(f"| {variant} | {METHODS[variant]} | {changed:.4f}% | " + " | ".join(cells) + " |")
        sources.append(f"- **{variant}** " + ", ".join(f"`{run_index[name][1]}`" for name in EVALUATIONS))

    if candidates:
        winner = max(candidates)[2]
        recommendation = (
            f"Advance **{winner}**. It shows a positive 95% interval on a knowledge target, and all four "
            "intervals have nonnegative upper bounds. This was an exploratory comparison across the merge variants."
        )
    else:
        recommendation = "None beats noise while meeting the retention check."
    return "\n".join(
        [
            "# Snowball v0.2 knowledge merge results",
            "",
            recommendation,
            "",
            *table,
            "",
            "Scores are policy percentages with pointwise 95% bootstrap intervals. Deltas are percentage points "
            "with paired item bootstrap intervals. GPQA-Diamond repeats stay together within each resampled "
            "item. GenomeQA uses the policy's equal-cell weights. The selection rule ranks eligible candidates "
            "by GenomeQA delta, then GPQA-Diamond delta.",
            "",
            "## December-policy run IDs",
            "",
            *sources,
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", choices=tuple(RECIPES), nargs="*")
    parser.add_argument("--wait", action="store_true", help="Wait for all expected evaluation records")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    variants = tuple(args.variants or RECIPES)
    if args.wait:
        wait_for_artifact(CONTROL_AUDIT)
        wait_for_run_indexes({variant: set(EVALUATIONS) for variant in ("control", *variants)}, december_index)
    report = summarize(variants)
    StoragePath(prefix_join(RECORDS, "RESULTS.md")).write_text(report)
    for line in report.splitlines():
        print(f"RESULTS_MD {line}", flush=True)


if __name__ == "__main__":
    main()
