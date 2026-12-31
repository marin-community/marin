# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project trainer sessions and published evaluation records onto checkpoint series."""

import hashlib
import json
import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from statistics import mean
from typing import Literal

import pyarrow as pa
from evalrecords.records import CheckpointSamplingDefaults, EvalRunRecord, RunStatus, evaluation_identity, read_record
from finestore.rl.rl_progress import Comparison, ComparisonRole, Count, EvalPoint, Fraction
from pydantic import BaseModel, Field, FiniteFloat

from experiments.post_training.rl_scoring import score_answers, score_membership, score_slices
from vendor.skyrl.marinskyrl.checkpoint_paths import checkpoint_scores_path

logger = logging.getLogger(__name__)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def answer_points(
    suite: str,
    step: int,
    session: pa.Table,
    *,
    protocol: object,
    expected_tasks: str,
    tasks_match: bool,
    truncated: float | None,
    expected: int,
    status_rows: list[Comparison] | None = None,
) -> list[EvalPoint]:
    slices = score_slices(session)
    points = []
    n_scored = sum(session["scored"].to_pylist())
    for key, value in score_answers(session).items():
        statistic = key.removeprefix(suite + "/")
        rows = slices.get(key, ())
        if status_rows is not None:
            status_rows.append(
                Comparison(
                    metric=f"{suite}@{step}/{statistic}",
                    role=ComparisonRole.SLICE,
                    run=value,
                    n_run=1,
                    n_control=0,
                    tasks=len({row["task_id"] for row in rows}) if rows else None,
                )
            )
        if statistic in {"attempted", "scored", "scored_fraction", "aai_category_weight_coverage"} or statistic.endswith(
            "/weight"
        ):
            continue
        benchmark, _, metric = statistic.rpartition("/")
        points.append(
            EvalPoint(
                suite=suite,
                benchmark=benchmark or None,
                metric=metric,
                step=step,
                value=value,
                n_scored=len(rows) if benchmark else n_scored,
                n_expected=None if benchmark else expected,
                comparability=(
                    _digest((expected_tasks, protocol, score_membership(session, statistic))) if tasks_match else None
                ),
                truncated=None if benchmark else truncated,
            )
        )
    return points


class _ReceiptScore(BaseModel):
    run_id: str
    record_path: str
    metric: str = "score"
    value: FiniteFloat | None = None
    n_expected: Count | None = None
    n_attempted: Count | None = None
    n_scored: Count | None = None
    n_excused_outages: Count = 0
    length_stop_fraction: Fraction | None = None
    trial_reduction: tuple[str, int | None] | None = None
    trial_scores: dict[str, tuple[FiniteFloat, FiniteFloat]] | None = None


class _Receipt(BaseModel):
    attempt_id: str
    step: Count
    status: Literal["complete", "incomplete"]
    scores: dict[str, _ReceiptScore] = Field(default_factory=dict)
    pooled_score: FiniteFloat | None = None
    settings_key: str | None = None
    sampling_defaults: CheckpointSamplingDefaults | None = None
    min_trial_coverage: Fraction | None = None
    error: str | None = None


@cache
def _mini_rosters() -> tuple[str, frozenset[str], frozenset[str]]:
    from experiments.post_training.rl_mini import MINI_LITE_EVALUATIONS, MINI_VERSION, mini_evaluations  # noqa: PLC0415

    return (
        MINI_VERSION,
        frozenset(MINI_LITE_EVALUATIONS),
        frozenset(item.name for group in mini_evaluations("full") for item in group),
    )


def _receipts(run_output: str, attempt_id: str) -> Iterable[tuple[_Receipt, bool]]:
    root = checkpoint_scores_path(run_output)
    for final, folder in [(False, root), (True, root / "final")]:
        for path in sorted((folder / attempt_id / "[0-9]*.json").glob(), key=lambda p: p.name):
            step = path.name.removesuffix(".json")
            if not step.isdecimal():
                continue
            try:
                receipt = _Receipt.model_validate_json(path.read_text())
            except (FileNotFoundError, ValueError):
                continue
            if (receipt.attempt_id, receipt.step) == (attempt_id, int(step)):
                yield receipt, final


def checkpoint_points(
    run_output: str, attempt_id: str, native_run_id: str, cached: dict[str, EvalRunRecord] | None = None
) -> list[EvalPoint]:
    """Read the coordinator's score receipts and verify their EvalDash identities."""
    receipts = list(_receipts(run_output, attempt_id))
    if not receipts:
        return []
    from experiments.post_training.rl_mini_scoring import eligible_mini_coverage  # noqa: PLC0415

    version, lite, full = _mini_rosters()
    if cached is None:
        cached = {}
    paths = {score.record_path for receipt, _ in receipts for score in receipt.scores.values()}

    def load(path: str) -> tuple[str, EvalRunRecord | None]:
        try:
            return path, read_record(path)
        except (FileNotFoundError, ValueError):
            return path, None
        except OSError as error:
            logger.warning("Could not read a checkpoint evaluation record (%s)", type(error).__name__)
            return path, None

    records = {path: cached[path] for path in paths & cached.keys()}
    if paths - records.keys():
        with ThreadPoolExecutor(max_workers=8) as pool:
            for path, record in pool.map(load, paths - records.keys()):
                if record is not None:
                    records[path] = record
                    if record.status is RunStatus.SUCCEEDED:
                        cached[path] = record
    points = []
    for receipt, final in receipts:
        # The during-run producer scores lite checkpoints and writes its full terminal round to final/.
        roster = full if final else lite
        rows = {}
        for name, observed in receipt.scores.items():
            record = records.get(observed.record_path)
            ref = record.rl_attempt if record else None
            if (
                record is None
                or ref is None
                or (ref.run_id, ref.attempt_id, ref.step) != (native_run_id, attempt_id, receipt.step)
                or (record.run_id, record.evaluation.name) != (observed.run_id, name)
            ):
                continue
            defaults = ref.sampling_defaults or receipt.sampling_defaults
            if (
                ref.sampling_defaults
                and receipt.sampling_defaults
                and ref.sampling_defaults != receipt.sampling_defaults
            ):
                continue
            membership = (
                {trial: pair[1] for trial, pair in observed.trial_scores.items()} if observed.trial_scores else None
            )
            comparable = (
                evaluation_identity(record.evaluation),
                record.provenance.git_sha,
                defaults.model_dump() if defaults else None,
                observed.trial_reduction,
                membership,
            )
            if membership is None and (name in lite or observed.n_scored != observed.n_expected):
                comparable = (record.run_id,)
            rows[name] = EvalPoint(
                suite=record.version or version,
                panel="final" if final else None,
                benchmark=name,
                metric=observed.metric,
                step=receipt.step,
                value=observed.value,
                n_scored=observed.n_scored,
                n_expected=observed.n_expected,
                truncated=observed.length_stop_fraction,
                eligible=receipt.min_trial_coverage is not None
                and eligible_mini_coverage(
                    observed.n_expected,
                    observed.n_attempted,
                    observed.n_scored,
                    observed.n_excused_outages,
                    receipt.min_trial_coverage,
                ),
                comparability=_digest(comparable),
                record=record.run_id,
            )
        points.extend(rows.values())
        qualified = {name: rows[name] for name in roster & rows.keys() if rows[name].complete}
        releases = {row.suite for row in rows.values()}
        suite = next(iter(releases)) if len(releases) == 1 else version
        pooled = None
        if len(qualified) == len(roster) and len(releases) == 1 and receipt.status == "complete" and not receipt.error:
            measured = mean(row.value for row in qualified.values() if row.value is not None)
            if final or measured == receipt.pooled_score:
                pooled = measured
        comparability = _digest((receipt.settings_key, {name: row.comparability for name, row in qualified.items()}))
        points.append(
            EvalPoint(
                suite=suite,
                suite_name="Full mini" if final else "Mini-lite",
                panel="final" if final else None,
                metric="benchmark_mean",
                step=receipt.step,
                value=pooled,
                n_scored=len(qualified),
                n_expected=len(roster),
                comparability=comparability,
            )
        )
    return points
