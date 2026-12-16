# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check policy runs for compliance and select the newest compliant run."""

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from evalrecords.policy_runs import (
    PolicyRunId,
    Verdict,
    curated_archive_problems,
    is_dirty_run,
    json_differences,
    short_json,
)
from evalrecords.records import (
    EvalRunRecord,
    RunStatus,
    TaskCoverage,
    evaluation_identity,
    model_identity,
    record_path,
)
from evalrecords.rollout_results import score_curated_record
from rigging.filesystem.factory import open_url
from rigging.filesystem.storage_path import prefix_join

from experiments.evaluation.launch import POLICY_RECORDS_PREFIXES
from experiments.evaluation.policy.identity import FoundRun, PlannedEvaluation
from experiments.evaluation.policy.schema import ComplianceThresholds, Policy

INFRA_ERROR_KEY = "infra_error"
LENGTH_STOP_FRACTION_KEY = "length_stop_fraction"
LENGTH_STOP_COUNT_KEY = "length_stop_count"
TIMEOUT_STOP_FRACTION_KEY = "timeout_stop_fraction"
TIMEOUT_STOP_COUNT_KEY = "timeout_stop_count"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunCheck:
    """Scored record with its policy compliance verdict, problems, and warnings."""

    record: EvalRunRecord
    verdict: Verdict
    problems: tuple[str, ...]
    warnings: tuple[str, ...]


def check_record(
    record: EvalRunRecord,
    planned: PlannedEvaluation,
    policy: Policy,
    *,
    step_succeeded: bool,
) -> RunCheck:
    """Score a record from its archive and check every policy compliance rule."""
    if record.status is not RunStatus.SUCCEEDED:
        problems = _record_problems(record, planned, policy, step_succeeded=step_succeeded)
        return RunCheck(record=record, verdict=Verdict.INVALID, problems=problems, warnings=())
    scored = score_curated_record(record)
    problems = _record_problems(scored, planned, policy, step_succeeded=step_succeeded)
    warnings = _record_warnings(scored, policy)
    verdict = Verdict.INVALID if problems else Verdict.VALID
    return RunCheck(record=scored, verdict=verdict, problems=problems, warnings=warnings)


def _record_problems(
    record: EvalRunRecord,
    planned: PlannedEvaluation,
    policy: Policy,
    *,
    step_succeeded: bool,
) -> tuple[str, ...]:
    problems = [
        *json_differences(model_identity(planned.model_ref), model_identity(record.model), "model"),
        *json_differences(evaluation_identity(planned.eval_ref), evaluation_identity(record.evaluation), "eval"),
    ]
    if record.provenance.eval_runtime != planned.eval_runtime:
        problems.append(
            f"eval_runtime: ran {short_json(record.provenance.eval_runtime)}, "
            f"policy gives {short_json(planned.eval_runtime)}"
        )
    parsed = PolicyRunId.try_parse(record.run_id)
    if parsed is None or parsed.base != planned.base:
        problems.append(f"run_id: ran {record.run_id}, expected base {planned.base}")
    if is_dirty_run(record):
        problems.append("launched from a checkout with uncommitted changes")
    if record.version != policy.version:
        problems.append(f"version {record.version!r}, policy gives {policy.version!r}")
    planned_curated = planned.eval_ref.curated
    assert planned_curated is not None
    problems.extend(
        curated_archive_problems(
            record,
            expected_model_window=planned.model.serve.max_model_len,
            protocol_context_window=planned.protocol_context_window,
            full_run=planned_curated.settings.source_limit is None,
            expected_results_path=prefix_join(planned.records_prefix, f"{record.run_id}/results"),
            step_succeeded=step_succeeded,
            require_archive_window=True,
            max_infra_failure_fraction=policy.thresholds.max_infra_failure_fraction(
                agent=planned_curated.agent is not None
            ),
        )
    )
    return tuple(problems)


def task_warnings(
    task: str,
    metrics: Mapping[str, float],
    coverage: TaskCoverage | None,
    thresholds: ComplianceThresholds,
) -> tuple[str, ...]:
    """Return compliance warning strings for one task's metrics and coverage."""
    warnings: list[str] = []
    fraction = metrics.get(LENGTH_STOP_FRACTION_KEY)
    if fraction is not None and fraction > thresholds.max_length_stop_fraction:
        count = int(metrics.get(LENGTH_STOP_COUNT_KEY, 0))
        warnings.append(f"{task}: {fraction:.1%} ({count}) replies stopped at token limit")
    timeout_fraction = metrics.get(TIMEOUT_STOP_FRACTION_KEY)
    if timeout_fraction is not None and timeout_fraction > thresholds.max_timeout_stop_fraction:
        count = int(metrics.get(TIMEOUT_STOP_COUNT_KEY, 0))
        warnings.append(f"{task}: {timeout_fraction:.1%} ({count}) attempts hit total turn timeout")
    if coverage is not None:
        if infra_errors := coverage.errors.get(INFRA_ERROR_KEY, 0):
            warnings.append(
                f"{task}: partial coverage ({infra_errors} of {coverage.n_attempted} attempts ended in "
                f"{INFRA_ERROR_KEY})"
            )
        if (
            coverage.n_attempted is not None
            and coverage.n_attempted > 0
            and coverage.n_scored < thresholds.min_scored_fraction * coverage.n_attempted
        ):
            warnings.append(f"{task}: scored {coverage.n_scored} of {coverage.n_attempted} attempts")
    return tuple(warnings)


def partial_coverage_warnings(record: EvalRunRecord) -> tuple[str, ...]:
    """Return coverage-qualification warnings for any task with residual ``infra_error`` attempts."""
    return tuple(
        f"{task}: partial coverage ({infra_errors} of {coverage.n_attempted} attempts ended in {INFRA_ERROR_KEY})"
        for task, coverage in sorted(record.coverage.items())
        if (infra_errors := coverage.errors.get(INFRA_ERROR_KEY, 0))
    )


def _record_warnings(record: EvalRunRecord, policy: Policy) -> tuple[str, ...]:
    thresholds = policy.thresholds
    tasks = sorted(set(record.metrics) | set(record.coverage))
    warnings: list[str] = []
    for task in tasks:
        warnings.extend(task_warnings(task, record.metrics.get(task, {}), record.coverage.get(task), thresholds))
    return tuple(warnings)


def latest_attempts_by_checkout(runs: Iterable[FoundRun], *, include_dirty: bool = False) -> dict[str, FoundRun]:
    """Return the highest-attempt run for each checkout."""
    latest: dict[str, FoundRun] = {}
    for run in runs:
        if not include_dirty and run.parsed.dirty:
            continue
        existing = latest.get(run.parsed.checkout)
        if existing is None or run.parsed.attempt > existing.parsed.attempt:
            latest[run.parsed.checkout] = run
    return latest


def newest_compliant(
    runs: Iterable[FoundRun],
    planned: PlannedEvaluation,
    policy: Policy,
) -> tuple[FoundRun, RunCheck] | None:
    """Return the newest compliant run across commits, considering only the latest attempt per checkout."""
    latest_per_checkout = latest_attempts_by_checkout(runs, include_dirty=False)
    candidates = sorted(
        (run for run in latest_per_checkout.values() if run.record is not None and not run.record.provenance.git_dirty),
        key=lambda run: (run.record.created_at if run.record is not None else "", run.parsed.attempt),
        reverse=True,
    )
    for run in candidates:
        assert run.record is not None
        check = check_record(run.record, planned, policy, step_succeeded=run.step_succeeded)
        if check.verdict is Verdict.VALID:
            return run, check
    return None


def find_record(run_id: str, prefixes: tuple[str, ...] = POLICY_RECORDS_PREFIXES) -> tuple[EvalRunRecord, str]:
    """Read a run's record and return it with the records prefix that holds it."""
    read_errors: list[tuple[str, Exception]] = []
    for prefix in prefixes:
        try:
            with open_url(record_path(prefix, run_id), "rb") as handle:
                raw = handle.read()
        except FileNotFoundError:
            continue
        except Exception as error:
            logger.warning("Skipping unreadable records prefix %s for %s: %s", prefix, run_id, error)
            read_errors.append((prefix, error))
            continue
        return EvalRunRecord.model_validate_json(raw), prefix
    if read_errors:
        failed = ", ".join(f"{prefix} ({error})" for prefix, error in read_errors)
        raise FileNotFoundError(f"no record for {run_id} under {prefixes}; unreadable: {failed}") from read_errors[-1][1]
    raise FileNotFoundError(f"no record for {run_id} under {prefixes}")
