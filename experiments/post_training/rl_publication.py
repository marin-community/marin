# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish native RL attempts from stored outputs on the launcher."""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from typing import cast

import click
from evalrecords.records import EvalRunRecord
from finestore.commit import CommitConflict
from finestore.reader import ReadView
from finestore.rl.rl_progress import (
    GRADER_REPORT_FILENAME,
    GRADER_REPORTS_DIR,
    AttemptCompute,
    AttemptDiagnostics,
    AttemptSummary,
    ComparisonRole,
    EvalPoint,
    FailureReason,
    GateResult,
    GraderReport,
    ResumePoint,
    TrainingStep,
    config_values,
    iris_allocation,
    iris_window_seconds,
)
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from finestore.rl.run_records import (
    METRIC_ATTEMPT_IDS,
    AttemptRecord,
    read_attempt,
    read_attempt_metrics,
    read_attempts,
    run_records_root,
    update_attempt,
    write_attempt,
)
from finestore.store import DataStore
from iris.client.client import IrisClient
from marin.execution.artifact import read_record
from marin.rl.skyrl_records import (
    RecordedLaunch,
    attempt_tracking,
    read_stored_skyrl_attempts,
    recorded_launch,
)
from pydantic import BaseModel, Field, ValidationError
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.redaction import redact_string, redact_value

from experiments.post_training import rl_gate as gate
from experiments.post_training import rl_inference_activity
from experiments.post_training import rl_presets as presets
from experiments.post_training.rl_command import ISSUE_REPOSITORY, attempt_grafana_url, issue_number, visible_setting
from experiments.post_training.rl_eval_points import checkpoint_points
from experiments.post_training.rl_index import publish_result
from experiments.post_training.rl_measurements import (
    InvalidComparison,
    RunInputs,
    evaluation_protocol,
    evaluation_status,
    lineage_windows,
    read_measurements,
    read_run_inputs,
    recorded_lineage,
    training_invariants,
)

logger = logging.getLogger(__name__)


class ControlSubmission(BaseModel, frozen=True):
    job: str
    outputs: tuple[str, ...] = Field(min_length=1)


class PublicationOutcome(BaseModel):
    served_records: list[tuple[str, str]] = Field(default_factory=list)
    unserved_records: list[tuple[str, str] | str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    urls: dict[str, str] = Field(default_factory=dict)
    attempts: dict[str, AttemptRecord] = Field(default_factory=dict, exclude=True)
    ineligible_controls: list[AttemptRecord] = Field(default_factory=list, exclude=True)
    gate_path: str | None = Field(default=None, exclude=True)
    retry: str | None = None

    def to_dict(self) -> dict:
        return self.model_dump(mode="json", exclude={"urls"}, exclude_none=True)


def run_label(inputs: RunInputs) -> str:
    parts = [inputs.preset_name, *map(visible_setting, inputs.settings)]
    if inputs.tasks:
        parts.append(f"tasks={inputs.tasks}")
    if inputs.init:
        parts.append(f"init={inputs.init.artifact_name}@{inputs.init.artifact_version}")
    if inputs.draft:
        parts.append(f"draft={inputs.draft}")
    return " ".join(parts)


@dataclass(frozen=True)
class _TerminalMeasurements:
    failed_facts: list[str] = field(default_factory=list)
    evaluations: list[EvalPoint] = field(default_factory=list)
    optimizer_steps: int | None = None
    elapsed_seconds: float | None = None
    elapsed_excluding_eval_seconds: float | None = None
    compute: AttemptCompute | None = None
    diagnostics: AttemptDiagnostics = field(default_factory=AttemptDiagnostics)


def _failure_reason(state: str | None, error: str, code: int | None) -> FailureReason:
    evidence = error.lower()
    if state == "killed":
        return FailureReason.CANCELLED
    if state == "preempted" or (state in {None, "worker_failed"} and evidence == "task preempted"):
        return FailureReason.PREEMPTED
    if state in {"worker_failed", "unschedulable"}:
        return FailureReason.INFRASTRUCTURE
    if re.search(r"\b(?:oom[ -]?killed|out of memory|outofmemoryerror)\b", evidence):
        return FailureReason.OUT_OF_MEMORY
    if re.search(r"\b(?:timed out|timeouterror|deadline exceeded)\b", evidence):
        return FailureReason.TIMEOUT
    if code == 139 or re.search(r"\b(?:\w*(?:Error|Exception):|segmentation fault|panic:)", error, re.IGNORECASE):
        return FailureReason.CRASH
    return FailureReason.UNKNOWN


def _storage_bytes(root: str, attempt_id: str) -> int | None:
    path = StoragePath(root)
    if not path.is_remote:
        return None
    cache = path / "tracker-storage" / f"{attempt_id}.json"
    try:
        try:
            return int(cache.read_text())
        except FileNotFoundError:
            pass
        fs, prefix = url_to_fs(str(path))
        child = prefix.rstrip("/") + "/"
        size = sum(
            obj["size"]
            for name, obj in fs.find(prefix, detail=True).items()
            if name.startswith(child) and obj["type"] == "file" and not name.startswith(child + "tracker-storage/")
        )
        cache.write_text(str(size))
        return size
    except (OSError, KeyError, ValueError) as error:
        logger.warning("Cannot measure kept storage for attempt %s: %s", attempt_id, type(error).__name__)
        return None


def _own_metrics(metrics: Mapping[int, Mapping[str, object]], attempt_id: str) -> Iterator[tuple[int, dict[str, float]]]:
    for step, row in metrics.items():
        if isinstance(sources := row.get(METRIC_ATTEMPT_IDS), dict):
            yield step, {
                key: float(value)
                for key, value in row.items()
                if sources.get(key) == attempt_id
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            }


def _training_steps(attempt: AttemptRecord, metrics: Mapping[int, Mapping[str, object]]) -> list[TrainingStep]:
    steps = []
    for step, own in _own_metrics(metrics, attempt.attempt_id):
        if step <= (attempt.resumed_step or 0):
            continue
        reward = own.get("reward/avg_raw_reward")
        seconds = own.get(presets.UPDATE_SECONDS_METRIC, own.get("timing/step", -1))
        if reward is not None or seconds >= 0:
            steps.append(TrainingStep(step=step, reward=reward, update_seconds=seconds if seconds >= 0 else None))
    return steps


def _attempt_diagnostics(
    attempt: AttemptRecord, preset: presets.Preset, metrics: Mapping[int, Mapping[str, object]]
) -> AttemptDiagnostics:
    result = attempt.native.result
    diagnostics = AttemptDiagnostics()
    if result.state != "succeeded":
        error = next(
            (line.strip() for line in (result.iris_error or result.failure or "").splitlines() if line.strip()), ""
        )
        diagnostics.failure = _failure_reason(result.iris_job_state, error, result.iris_exit_code)
        if not error and diagnostics.failure == FailureReason.CRASH:
            error = f"Task exit code {result.iris_exit_code}"
        diagnostics.error_line = redact_string(error)[:512] if error else None
    timings = {
        "training": "timing/step_wall/policy_training",
        "weight sync": "timing/step_wall/weight_sync",
        "waiting": "timing/step_wall/group_admission",
    }
    observed: dict[str, list[float]] = {phase: [] for phase in timings}
    for step, own in _own_metrics(metrics, attempt.attempt_id):
        if isinstance(preset.recipe.layout.workload, presets.Training) and step in preset.measured:
            for phase, key in timings.items():
                if key in own and own[key] >= 0:
                    observed[phase].append(own[key])
    diagnostics.step_seconds.update({phase: statistics.median(values) for phase, values in observed.items() if values})
    return diagnostics


def _has_saved_rollouts(root: str, attempt: AttemptRecord) -> bool:
    if attempt.rollout_metadata is None:
        return False
    view = ReadView(run_records_root(root))
    with closing(
        view.iter_rows(
            ROLLOUT_ATTEMPTS_TABLE,
            columns=("attempt_id",),
            where=[("attempt_id", "==", attempt.attempt_id)],
        )
    ) as rows:
        return next(rows, None) is not None


def _attempt_compute(attempt: AttemptRecord, metrics: Mapping[int, Mapping[str, object]]) -> AttemptCompute | None:
    native = attempt.native
    compute = AttemptCompute.from_allocation(
        iris_allocation(native.config),
        reserved_seconds=iris_window_seconds(native.result.started_at, native.result.finished_at),
        training_seconds=attempt.elapsed_excluding_eval_seconds,
    )
    if compute is None:
        return None
    seconds = 0.0
    for step, own in sorted(_own_metrics(metrics, attempt.attempt_id)):
        if step > (attempt.resumed_step or 0) and (cycle := own.get("async/performance/cycle_seconds", -1)) >= 0:
            seconds += cycle
            compute.step_gpu_hours[step] = seconds * compute.devices / 3600
    return compute


def _terminal_measurements(
    run_output: str,
    preset: presets.Preset,
    attempt: AttemptRecord,
    launch: RecordedLaunch,
    evidence: list[str],
    inputs: RunInputs,
    metrics: Mapping[int, Mapping[str, float]],
) -> _TerminalMeasurements:
    result = attempt.native.result
    history = recorded_lineage(attempt, launch)
    complete_history = (
        bool(history)
        and all(entry.record.metrics_started_at is not None for entry in history)
        and history[-1].record.resumed_step in (None, 0)
    )
    invariants = training_invariants(preset, metrics) if attempt.metrics_started_at is not None else ()
    failed = [fact.name for fact in invariants if not fact.holds]
    evaluations = []
    has_evaluation = bool(launch.validation_data or launch.evaluation_data) or any(
        callback.type == "evaluation" for callback in launch.callbacks or ()
    )
    if attempt.index is not None and attempt.index.is_control and result.state == "succeeded":
        try:
            control = gate.read_control_measurements(run_output, preset, attempt, inputs)
        except (InvalidComparison, FileNotFoundError) as error:
            failed.append("control_measurements")
            evidence.append(str(error))
        else:
            evaluations = list(control.evaluations)
            failed = [fact.name for fact in control.invariants if not fact.holds]
    elif has_evaluation and (result.state == "succeeded" or attempt.metrics_started_at is not None):
        status = evaluation_status(run_output, preset, attempt, launch, inputs=inputs)
        evaluations = list(status.evaluations)
        failed.extend(fact.name for fact in status.evaluation_invariants if not fact.holds)
        if status.evaluation_error is not None:
            evidence.append(f"Evaluation evidence unavailable: {status.evaluation_error}")
    if result.state != "succeeded":
        failed.insert(0, "native_attempt")
    optimizer_steps = (
        next((int(fact.value) for fact in invariants if fact.name == "planned_updates"), None)
        if complete_history
        else None
    )
    if isinstance(preset.recipe.layout.workload, presets.Generation) and optimizer_steps is not None:
        optimizer_steps = 0
    windows = lineage_windows(history)
    elapsed = sum(window.seconds for window in windows) if windows is not None else None
    if windows is None:
        evidence.append(
            "Checkpoint lineage timing is unknown: a shared attempt record or native time window is missing."
        )
    trainer_durations = [entry.record.elapsed_excluding_eval_seconds for entry in history]
    elapsed_excluding_eval = (
        float(sum(duration for duration in trainer_durations if duration is not None))
        if windows is not None and all(duration is not None for duration in trainer_durations)
        else None
    )
    if elapsed_excluding_eval is None and isinstance(preset.recipe.layout.workload, presets.Training):
        evidence.append("Training time excluding evaluation is unknown for this checkpoint lineage.")
    return _TerminalMeasurements(
        failed,
        evaluations,
        optimizer_steps,
        elapsed,
        elapsed_excluding_eval,
        _attempt_compute(attempt, metrics),
        _attempt_diagnostics(attempt, preset, metrics),
    )


def _read_grader_report(launch: RecordedLaunch, attempt_id: str, evidence: list[str]) -> GraderReport | None:
    report_path = StoragePath(launch.export_root) / GRADER_REPORTS_DIR / attempt_id / GRADER_REPORT_FILENAME
    try:
        return GraderReport.model_validate_json(report_path.read_text())
    except FileNotFoundError:
        pass
    except ValidationError:
        evidence.append("Stored grader report failed validation.")
    return None


def _gate_result(report: gate.GateReport | None) -> GateResult | None:
    if report is None:
        return None
    decisions = report.rows(ComparisonRole.OBJECTIVE, ComparisonRole.GUARD, ComparisonRole.REQUIREMENT)
    decision_metrics = {row.metric for row in decisions}
    history_scores = [
        row
        for row in report.rows(ComparisonRole.SLICE)
        if row.metric not in decision_metrics
        and (
            row.metric.partition("/")[2] in {"mean", "family_mean"}
            or ("/family/" in row.metric and row.metric.endswith("/mean"))
        )
    ]
    return GateResult(
        verdict=report.verdict,
        effect=report.effect,
        reason=report.reason,
        invariants=list(report.invariants),
        comparisons=[*decisions, *history_scores],
        attempt_ids=[attempt for attempt in report.run.attempt_ids if attempt is not None],
        replicates=report.run.replicates,
    )


def _evaluation_data_identity(launch: RecordedLaunch, evidence: list[str]) -> str | None:
    sources = [*launch.validation_data, *(source for group in launch.evaluation_data.values() for source in group)]
    if not sources:
        return None
    try:
        for name in launch.evaluation_data:
            evaluation_protocol(launch, name)
    except InvalidComparison:
        evidence.append("The stored evaluation protocol is unavailable.")
    return "; ".join(sorted({f"{source.identity}/{source.relative_path}" for source in sources}))


def build_record(
    run_output: str,
    preset: presets.Preset,
    *,
    table: presets.ModelPresets,
    attempt: AttemptRecord,
    report: gate.GateReport | None = None,
    gate_name: str | None = None,
    gate_failure: bool = False,
    eval_cache: dict[str, EvalRunRecord] | None = None,
) -> AttemptSummary:
    """Build a progress row from stored native outputs without live lookups."""
    launch, result = recorded_launch(attempt), attempt.native.result
    index = attempt.index
    evidence = []
    try:
        inputs = read_run_inputs(run_output)
    except FileNotFoundError:
        inputs = RunInputs(preset_name=index.preset if index is not None else preset.name)
        evidence.append("Stored RL inputs are unavailable; using the recorded preset.")
    if index is not None and (index.model != table.model or index.preset != inputs.preset_name):
        raise ValueError("Stored preset inputs disagree with the native run index identity")
    preset = table.by_name[inputs.preset_name]
    if launch.max_steps is None:
        raise ValueError("Stored native max_steps is unavailable")
    preset = preset.with_updates(launch.max_steps)
    attempt_id = launch.attempt_id
    provenance = result.provenance or {}
    tracking = attempt_tracking(attempt, launch)
    started, finished = result.started_at, result.finished_at
    terminal = result.state.is_terminal
    interrupted = attempt.interruption is not None and not terminal
    has_metrics = terminal or attempt.metrics_started_at is not None
    metrics = read_attempt_metrics(launch.export_root, attempt_id) if has_metrics else {}
    measured = (
        _terminal_measurements(run_output, preset, attempt, launch, evidence, inputs, metrics)
        if terminal
        else _TerminalMeasurements(compute=_attempt_compute(attempt, metrics))
    )
    try:
        measured.diagnostics.rollout_archive = _has_saved_rollouts(launch.export_root, attempt)
    except OSError:
        evidence.append("Saved rollout archive could not be read.")
    evals = list(measured.evaluations)
    if not terminal and attempt.metrics_started_at and (launch.validation_data or launch.evaluation_data):
        try:
            live = read_measurements(run_output, preset, inputs, attempt=attempt, running=True, observed_metrics=metrics)
            evals.extend(live.evaluations)
        except (InvalidComparison, FileNotFoundError):
            pass
    try:
        evals.extend(checkpoint_points(run_output, attempt_id, attempt.run_id, eval_cache))
    except OSError:
        if not terminal:
            raise
        evidence.append("Checkpoint evaluation records are unavailable.")
    failed = list(measured.failed_facts)
    if interrupted:
        failed.append("coordinator_interrupted")
    if gate_failure:
        failed.append("required_gate_report")
    try:
        comparison_config = config_values(redact_value(gate.comparison_document(attempt.native.config, launch)))
    except (InvalidComparison, AttributeError, KeyError, TypeError):
        if index is None:
            raise
        comparison_config = None
    if not provenance and index is None and terminal:
        evidence.append("Recorded source provenance is unavailable.")
    if index is not None and index.base_preset_version is None:
        evidence.append("The base preset version is unavailable from the branch's main merge base.")
    grader_report = _read_grader_report(launch, attempt_id, evidence) if terminal else None
    evaluation_data = _evaluation_data_identity(launch, evidence)
    optimizer_steps = measured.optimizer_steps
    if not terminal and measured.compute is not None:
        optimizer_steps = max(measured.compute.step_gpu_hours, default=None)
    return AttemptSummary(
        run_id=attempt.index_run_id,
        native_run_id=attempt.run_id,
        attempt_id=attempt_id,
        label=run_label(inputs),
        series=preset.name,
        model=index.model if index is not None else launch.model_name or table.model,
        preset_version=index.preset_version if index is not None else gate.config_version(attempt.native.config, launch),
        is_control=index.is_control if index is not None else None,
        base_commit=index.base_commit if index is not None else None,
        base_preset_version=index.base_preset_version if index is not None else None,
        evaluation_data_identity=evaluation_data,
        user=index.user if index is not None else None,
        branch=index.branch if index is not None else provenance.get("branch"),
        commit=index.source_revision if index is not None else provenance.get("base_commit"),
        settings=list(map(visible_setting, inputs.settings)),
        launch_config=cast(dict, redact_value(attempt.native.config)),
        comparison_config=comparison_config,
        dirty=index.dirty if index is not None else provenance.get("dirty"),
        pr_number=index.pr_number if index is not None else None,
        cluster=launch.cluster,
        issue=lineage_issue(launch.export_root, run_id=attempt.run_id),
        run_date=started or tracking.get("started_at") or (index.submitted_at if index is not None else None),
        started_at=started,
        completed_at=finished if terminal else None,
        planned_updates=preset.recipe.layout.workload.update_count(preset.updates),
        measured_updates=list(preset.measured),
        iris_job_id=result.iris_job_id or launch.coordinator_iris_job_id,
        hublot_url=attempt.hublot_url,
        wandb_url=tracking.get("wandb_url"),
        grafana_url=attempt_grafana_url(attempt, launch),
        timing_scope="checkpoint_lineage_native_jobs",
        source_revision=(
            f"base={index.source_revision} tree={index.tree_hash or 'Unknown'}"
            if index is not None
            else f"base={provenance.get('base_commit')} tree={provenance.get('tree_hash')}" if provenance else "Unknown"
        ),
        data_identity="; ".join(source.identity for source in launch.train_data) or None,
        initializer_identity=launch.model_identity,
        artifact_uri=run_output,
        evidence=evidence,
        status="failed" if failed else "succeeded" if terminal else "running",
        failed_facts=failed,
        gate=gate_name,
        gate_result=_gate_result(report),
        elapsed_seconds=measured.elapsed_seconds,
        elapsed_excluding_eval_seconds=measured.elapsed_excluding_eval_seconds,
        compute=measured.compute,
        diagnostics=measured.diagnostics,
        optimizer_steps=optimizer_steps,
        evals=evals,
        training_steps=_training_steps(attempt, metrics) if has_metrics else None,
        result_step=preset.recipe.layout.workload.metric_step(preset.updates) if terminal else None,
        resumed_from=(
            ResumePoint(attempt_id=attempt.parent.attempt_id, step=attempt.parent.step) if attempt.parent else None
        ),
        grader_report=grader_report,
        engine=tracking.get("engine"),
    )


class IssueConflict(ValueError):
    """The native output already has a different assigned issue."""


def lineage_issue(
    export_root: str, requested: int | None = None, *, run_id: str | None = None, view: ReadView | None = None
) -> int | None:
    """Read the run's issue and verify a proposed value against stored assignments."""
    issues = {
        attempt.issue
        for attempt in read_attempts(export_root, view=view).values()
        if attempt.issue is not None and (run_id is None or attempt.run_id == run_id)
    }
    if requested is not None:
        issues.add(requested)
    if len(issues) > 1:
        raise IssueConflict(f"Run has conflicting lineage issues {sorted(issues)} at {export_root}")
    return next(iter(issues), None)


def assign_issue(export_root: str, run_id: str, attempt_id: str, requested: int | None) -> int | None:
    with DataStore.open(run_records_root(export_root)) as store:
        while True:
            view = store.read_view()
            issue = lineage_issue(export_root, requested, run_id=run_id, view=view)
            if issue is None:
                return None
            try:
                update_attempt(store, AttemptRecord(run_id=run_id, attempt_id=attempt_id, issue=issue), base=view)
            except CommitConflict:
                continue
            return issue


def _coordinator_attempts(attempts: Mapping[str, AttemptRecord], coordinator: str) -> dict[str, AttemptRecord]:
    return {
        key: attempt
        for key, attempt in attempts.items()
        if attempt.config is not None and attempt.config["run"].get("coordinator_iris_job_id") == coordinator
    }


def publish_running(
    path: str,
    preset: presets.Preset,
    table: presets.ModelPresets,
    coordinator: str,
    service_url: str | None,
    published: dict[tuple[str, str], AttemptSummary],
    eval_cache: dict[str, EvalRunRecord] | None = None,
    store: tuple[str, str] | None = None,
) -> None:
    """Upsert the prepared attempt for this coordinator while native work runs."""
    try:
        export_root, run_id = store or (None, None)
        _, stored = read_stored_skyrl_attempts(path, export_root=export_root, run_id=run_id)
        for attempt in _coordinator_attempts(stored, coordinator).values():
            key = (attempt.index_run_id, attempt.attempt_id)
            if attempt.native.result.state.is_terminal or attempt.interruption is not None:
                continue
            record = build_record(path, preset, table=table, attempt=attempt, eval_cache=eval_cache)
            previous = published.get(key)
            if previous == record:
                continue
            url = publish_result(record, service_url)
            published[key] = record
            click.echo(f"RL progress {url}")
    except Exception as error:
        logger.warning("Running row publication will retry for %s (%s)", path, type(error).__name__)


@dataclass(frozen=True)
class _OutputAttempts:
    current: str | None
    records: dict[str, AttemptRecord]


def _prepare_publication_attempts(
    path: str,
    coordinator: str | None,
    interrupted: bool,
    cached_attempt: str | None,
    store: tuple[str, str] | None = None,
) -> _OutputAttempts:
    export_root, run_id = store or (None, None)
    current, stored = read_stored_skyrl_attempts(path, export_root=export_root, run_id=run_id)
    if coordinator is None:
        return _OutputAttempts(current, stored)
    attempts = _coordinator_attempts(stored, coordinator)
    if current not in attempts:
        if attempts:
            succeeded = [key for key, row in attempts.items() if row.native.result.state == "succeeded"]
            candidates = succeeded or list(attempts)
            current = candidates[0] if len(candidates) == 1 else None
        elif (
            cached_attempt is not None
            and cached_attempt in stored
            and stored[cached_attempt].native.result.state == "succeeded"
        ):
            current = cached_attempt
            attempts[current] = stored[current]
        else:
            current = None
    if interrupted:
        for key, record in attempts.items():
            if record.native.result.state.is_terminal or record.interruption is not None:
                continue
            export_root = recorded_launch(record).export_root
            write_attempt(
                export_root,
                AttemptRecord(run_id=record.run_id, attempt_id=key, interruption="coordinator_terminated"),
            )
            attempts[key] = read_attempt(export_root, key) or record.model_copy(
                update={"interruption": "coordinator_terminated"}
            )
    return _OutputAttempts(current, attempts)


def publish_runs(
    outputs: Sequence[str],
    preset: presets.Preset,
    *,
    table: presets.ModelPresets,
    gate_path: str | None = None,
    service_url: str | None = None,
    attempt_id: str | None = None,
    issue: int | None = None,
    coordinator: str | None = None,
    cached_attempts: Mapping[str, str] | None = None,
    interrupted: bool = False,
    submitted_gate: gate.GateAddress | None = None,
    allow_unprepared: bool = False,
    stores: Mapping[str, tuple[str, str]] | None = None,
    iris_client: IrisClient | None = None,
) -> PublicationOutcome:
    """Rebuild and upsert terminal or interrupted attempts, isolating publication failures."""
    if coordinator is None and issue is not None and (len(outputs) != 1 or attempt_id is None):
        raise ValueError("An issue requires exactly one output and its explicit attempt ID")
    result = PublicationOutcome()
    cache = cached_attempts or {}
    snapshots = {}
    for path in outputs:
        try:
            snapshots[path] = _prepare_publication_attempts(
                path, coordinator, interrupted, cache.get(path), (stores or {}).get(path)
            )
        except Exception as error:
            result.unserved_records.append(path)
            result.errors.append(str(error))
    report = None
    report_error = None
    try:
        candidates = tuple(
            snapshot.records.get(snapshot.current) if (snapshot := snapshots.get(path)) is not None else None
            for path in outputs
        )
        if submitted_gate is not None and (
            not interrupted
            or any(
                row is not None and row.attempt_id != cache.get(path)
                for path, row in zip(outputs, candidates, strict=True)
            )
        ):
            gate_path = submitted_gate.completed_path(candidates)
        report = gate.read_gate_report(gate_path)
        if report is not None:
            current_ids = tuple(row.attempt_id for row in candidates if row is not None)
            if len(current_ids) == len(outputs) and report.run.attempt_ids != current_ids:
                raise ValueError("Gate report attempts differ from the current output group; repeat with --wait")
            result.gate_path = gate_path
    except Exception as error:
        report = None
        report_error = str(error)
    for path, snapshot in snapshots.items():
        current_id, attempts = snapshot.current, snapshot.records
        if current_id in attempts:
            result.attempts[path] = attempts[current_id]
        if attempt_id is None and current_id not in attempts:
            if allow_unprepared and not attempts:
                continue
            result.unserved_records.append(path)
            result.errors.append(f"No stored native receipt at {path} for current attempt {current_id}")
        selected = (
            attempts if attempt_id is None else {key: value for key, value in attempts.items() if key == attempt_id}
        )
        if attempt_id is not None and not selected:
            result.unserved_records.append((path, attempt_id))
            result.errors.append(f"No stored native receipt at {path} for {attempt_id}")
        for selected_id, receipt in selected.items():
            if (
                interrupted
                and selected_id == cache.get(path)
                and receipt.native.config["run"].get("coordinator_iris_job_id") != coordinator
            ):
                continue
            if attempt_id is None and not receipt.native.result.state.is_terminal and receipt.interruption is None:
                continue
            destination = (receipt.index_run_id, selected_id)
            try:
                if not receipt.native.result.state.is_terminal and receipt.interruption is None:
                    raise ValueError("Publication requires a terminal native attempt")
                current_report = report if selected_id == current_id else None
                missing_gate = (
                    (submitted_gate is not None or gate_path is not None)
                    and selected_id == current_id
                    and receipt.native.result.state == "succeeded"
                    and current_report is None
                )
                if missing_gate and not interrupted:
                    raise ValueError(
                        report_error or "Gate report missing for this attempt; repeat the original command with --wait"
                    )
                record = build_record(
                    path,
                    preset,
                    table=table,
                    attempt=receipt,
                    report=current_report,
                    gate_name=read_record(gate_path).name if current_report is not None else None,
                    gate_failure=missing_gate,
                )
                if selected_id == current_id and receipt.native.result.state.is_terminal:
                    record.diagnostics.storage_bytes = _storage_bytes(path, selected_id)
                    if iris_client is not None:
                        record.diagnostics.inference_activity = rl_inference_activity.read_activity(iris_client, receipt)
                if issue is not None:
                    assigned = assign_issue(recorded_launch(receipt).export_root, receipt.run_id, selected_id, issue)
                    record = record.model_copy(update={"issue": assigned})
                url = publish_result(record, service_url)
                result.served_records.append(destination)
                if (
                    (selected_id == current_id or attempt_id is not None)
                    and record.is_control
                    and record.status != "succeeded"
                ):
                    result.ineligible_controls.append(receipt)
                    result.errors.append(
                        f"Control {record.run_id}/{record.attempt_id} is ineligible: {', '.join(record.failed_facts)}"
                    )
                if selected_id == current_id:
                    result.urls[path] = url
            except Exception as error:
                result.unserved_records.append(destination)
                result.errors.append(str(error))
    if result.unserved_records:
        result.retry = "Repeat the original command with --wait."
    return result


def command(table: presets.ModelPresets) -> click.Command:
    """Build the stored-attempt publication command for a model table."""

    @click.command()
    @click.option("--preset", "preset_name", type=click.Choice(tuple(table.by_name)), required=True)
    @click.option("--marina-url", "url", help="Marina origin (defaults to the Marina service).")
    @click.option("--run-output", required=True, help="Stored native run output.")
    @click.option("--attempt", required=True, help="Attempt ID within the stored native run.")
    @click.option(
        "--tracking-gh-issue",
        "issue",
        callback=issue_number,
        help=f"Associate an existing native attempt with a GitHub issue by number, {ISSUE_REPOSITORY}#<n> or URL.",
    )
    def command(
        preset_name: str,
        url: str | None,
        run_output: str,
        attempt: str,
        issue: int | None,
    ) -> None:
        """Publish one stored native attempt."""
        configure_coreweave_s3()
        result = publish_runs(
            [run_output],
            table.by_name[preset_name],
            table=table,
            service_url=url,
            attempt_id=attempt,
            issue=issue,
        )
        if result.unserved_records:
            result.retry = "Repeat this publication command with --run-output and --attempt."
        click.echo(json.dumps(result.to_dict()))
        if result.unserved_records:
            raise click.exceptions.Exit(1)

    return command
