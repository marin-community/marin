# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write Harbor trial outputs directly into a FineStore evaluation archive.

Harbor's job and trial directories remain operational state for resume, inspection, and retry.
FineStore is the configured evaluation-output sink: this module writes the typed result received from
each attempt's lifecycle and normalizes only the final selected trial results.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from typing import Any
from uuid import UUID

from harbor_config.models.job.config import ArchiveConfig
from rltypes.grading import GraderSource, GradeVerdict, Outcome
from rltypes.rollouts import ChatMessage, ToolCall
from rltypes.task_errors import ErrorCategory
from upath import UPath

from harbor.models.job.paths import (
    JOB_CONFIG_FILENAME,
    JOB_LOCK_FILENAME,
    JOB_RESULT_FILENAME,
)
from harbor.models.trajectories import ContentPart, Trajectory
from harbor.models.trial.result import TrialResult
from harbor.trial.hooks import TrialEvent, TrialHookEvent

try:
    from finestore.admin import drop_table
    from finestore.reader import ReadView
    from finestore.rl.rollouts import (
        ROLLOUT_ATTEMPTS_TABLE,
        ROLLOUT_CONVERSATIONS_TABLE,
        ModelGeneration,
        RolloutArtifact,
        RolloutAttempt,
        RolloutConversation,
        RolloutFailure,
        RolloutGrade,
        RolloutMessage,
        RolloutMetric,
        RolloutOutcome,
        RolloutTokenUsage,
        register_rollout_tables,
        rollout_json,
        rollout_message,
    )
    from finestore.store import DataStore

    _FINESTORE_IMPORT_ERROR: ImportError | None = None
except ImportError as error:
    _FINESTORE_IMPORT_ERROR = error

logger = logging.getLogger(__name__)

SOLVED_REWARD = 0.99
_EVAL_ONLY_STEP = -1
_JSON_CONTENT_TYPE = "application/json"
_TEXT_CONTENT_TYPE = "text/plain"
_JOB_SOURCE_NAMES = (JOB_CONFIG_FILENAME, JOB_LOCK_FILENAME, JOB_RESULT_FILENAME)
SOTOPIA_SUMMARY_ARTIFACT_PATH = "agent/sotopia-summary.json"
_TRIAL_ARTIFACTS = (
    ("verifier/test-stdout.txt", _TEXT_CONTENT_TYPE),
    ("verifier/test-stderr.txt", _TEXT_CONTENT_TYPE),
    (SOTOPIA_SUMMARY_ARTIFACT_PATH, _JSON_CONTENT_TYPE),
)
_LEGACY_DERIVED_TABLES = ("samples", "steps", "rollouts_v1")


def _attempt_is_complete(reader: ReadView, prefix: str) -> bool:
    metadata = reader.blob_metadata(f"{prefix}/result.json")
    if metadata is None or not isinstance(metadata.get("trajectory_present"), bool):
        return False
    raw = reader.read_blob(f"{prefix}/result.json")
    if raw is None:
        return False
    result = TrialResult.model_validate_json(raw)
    if (
        result.completion is None
        or result.finished_at is None
        or result.completion.trajectory_present != metadata["trajectory_present"]
    ):
        return False
    if (
        metadata["trajectory_present"]
        and reader.blob_metadata(f"{prefix}/trajectory.json") is None
    ):
        return False
    return True


def _validate_native_result(native: TrialResult, selected: TrialResult) -> None:
    if (
        native.id != selected.id
        or native.trial_name != selected.trial_name
        or native.task_name != selected.task_name
        or not native.config.matches_identity(selected.config)
    ):
        raise ValueError(
            f"Native attempt identity differs for trial {selected.trial_name}, attempt {selected.id}"
        )
    if native.completion is None or native.finished_at is None:
        raise ValueError(
            f"Attempt {selected.id} has no finalized native result after teardown; retry the attempt"
        )


def _blob_metadata(
    raw: bytes, *, content_type: str, extra: dict[str, object] | None = None
) -> dict[str, object]:
    return {
        **(extra or {}),
        "content_type": content_type,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _numeric_rewards(result: TrialResult) -> dict[str, float]:
    rewards = result.verifier_result.rewards if result.verifier_result else None
    return {
        name: float(value)
        for name, value in (rewards or {}).items()
        if isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    }


def _is_scored(result: TrialResult) -> bool:
    exception = result.exception_info
    if exception is None:
        return result.verifier_result is not None
    category = exception.category
    if category is ErrorCategory.AGENT:
        return True
    if category is ErrorCategory.PASSTHROUGH:
        return result.verifier_result is not None
    return False


def _content_value(value: str | list[ContentPart] | None) -> str | list[dict[str, Any]] | None:
    if isinstance(value, list):
        return [part.model_dump(mode="json") for part in value]
    return value


def _trajectory_conversation(
    trajectory: Trajectory, *, attempt_id: str, rollout_id: str
) -> RolloutConversation:
    """Convert a Harbor ATIF trajectory into a canonical FineStore RolloutConversation."""
    messages: list[RolloutMessage] = []
    for step in trajectory.steps:
        role = "assistant" if step.source == "agent" else step.source
        tool_calls = (
            tuple(
                ToolCall(
                    id=call.tool_call_id,
                    name=call.function_name,
                    arguments=call.arguments,
                    extra=dict(call.extra) if call.extra else {},
                )
                for call in step.tool_calls
            )
            if step.tool_calls is not None
            else None
        )
        generation: ModelGeneration | None = None
        if step.source == "agent":
            metrics = step.metrics
            usage = (
                RolloutTokenUsage(
                    prompt_tokens=metrics.prompt_tokens or 0,
                    completion_tokens=metrics.completion_tokens or 0,
                )
                if metrics is not None
                and (
                    metrics.prompt_tokens is not None
                    or metrics.completion_tokens is not None
                )
                else None
            )
            generation = ModelGeneration(
                prompt_token_ids=(
                    list(metrics.prompt_token_ids)
                    if metrics is not None and metrics.prompt_token_ids is not None
                    else None
                ),
                response_token_ids=(
                    list(metrics.completion_token_ids)
                    if metrics is not None and metrics.completion_token_ids is not None
                    else None
                ),
                logprobs=(
                    list(metrics.logprobs)
                    if metrics is not None and metrics.logprobs is not None
                    else None
                ),
                model=step.model_name,
                cost_usd=metrics.cost_usd if metrics is not None else None,
                usage=usage,
            )
        messages.append(
            rollout_message(
                ChatMessage(
                    role=role,
                    content=_content_value(step.message),
                    reasoning_content=step.reasoning_content,
                    tool_calls=tool_calls,
                ),
                generation,
            )
        )
        if step.observation is not None:
            for obs in step.observation.results:
                messages.append(
                    rollout_message(
                        ChatMessage(
                            role="tool",
                            content=_content_value(obs.content),
                            tool_call_id=obs.source_call_id,
                        )
                    )
                )
    return RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=0,
        messages=messages,
    )


def _trial_usage(
    result: TrialResult, trajectory: Trajectory | None
) -> RolloutTokenUsage | None:
    n_input, _n_cache, n_output, _cost = result.compute_token_cost_totals()
    if n_input is not None or n_output is not None:
        return RolloutTokenUsage(
            prompt_tokens=n_input or 0,
            completion_tokens=n_output or 0,
        )
    if trajectory is None:
        return None
    final = trajectory.final_metrics
    if final is not None and (
        final.total_prompt_tokens is not None
        or final.total_completion_tokens is not None
    ):
        return RolloutTokenUsage(
            prompt_tokens=final.total_prompt_tokens or 0,
            completion_tokens=final.total_completion_tokens or 0,
        )
    step_metrics = [
        step.metrics
        for step in trajectory.steps
        if step.metrics is not None
        and (
            step.metrics.prompt_tokens is not None
            or step.metrics.completion_tokens is not None
        )
    ]
    if not step_metrics:
        return None
    return RolloutTokenUsage(
        prompt_tokens=sum(m.prompt_tokens or 0 for m in step_metrics),
        completion_tokens=sum(m.completion_tokens or 0 for m in step_metrics),
    )


def _trial_duration_seconds(result: TrialResult) -> float | None:
    if result.started_at is None or result.finished_at is None:
        return None
    if (result.started_at.tzinfo is None) != (result.finished_at.tzinfo is None):
        return None
    return (result.finished_at - result.started_at).total_seconds()


def _trial_rollout_attempt(
    result: TrialResult,
    dataset: str,
    *,
    trajectory: Trajectory | None,
    artifacts: list[RolloutArtifact],
    repetition_index: int = 0,
) -> RolloutAttempt:
    """Normalize one finished Harbor trial into a canonical FineStore RolloutAttempt."""
    rewards = _numeric_rewards(result)
    reward = rewards.get("reward", 0.0)
    scored = _is_scored(result)
    solved = reward >= SOLVED_REWARD if scored else None
    exception = result.exception_info
    if not scored:
        status = Outcome.INFRA_ERROR
    elif (
        exception is not None
        and exception.category is ErrorCategory.AGENT
        and result.verifier_result is None
    ):
        status = Outcome.SUBMISSION_FAILURE
    else:
        status = Outcome.GRADED
    score = reward if scored else None
    verdict = (
        GradeVerdict.NOT_REPORTED
        if solved is None
        else (GradeVerdict.PASS if solved else GradeVerdict.FAIL)
    )
    error = (
        {
            "type": exception.exception_type,
            "message": exception.exception_message,
            "category": exception.category.value,
        }
        if exception is not None
        else None
    )
    reason = exception.exception_message if exception is not None else None
    failure = (
        RolloutFailure(
            exception_type=exception.exception_type,
            category=exception.category,
            cause_type=exception.cause_type,
            operation=exception.operation,
            provider_status_code=exception.provider_status_code,
            retry_disposition=exception.retry_disposition,
            diagnostics_json=(
                rollout_json(
                    {
                        **exception.diagnostics,
                        "message": exception.exception_message,
                    }
                )
                if exception.diagnostics or exception.exception_message
                else None
            ),
        )
        if exception is not None
        else None
    )
    return RolloutAttempt(
        attempt_id=dataset,
        rollout_id=result.trial_name,
        phase="eval",
        evaluation=dataset,
        evaluation_step=_EVAL_ONLY_STEP,
        group_id=f"{dataset}:{result.task_name}",
        repetition_index=repetition_index,
        retry_index=0,
        finished_at_ms=(
            int(result.finished_at.timestamp() * 1000)
            if result.finished_at is not None
            else None
        ),
        duration_seconds=_trial_duration_seconds(result),
        task_id=result.task_name,
        native_uid=result.trial_name,
        harness=result.agent_info.name if result.agent_info else "harbor",
        usage=_trial_usage(result, trajectory),
        grades=[
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=status,
                score=score,
                verdict=verdict,
                reason=reason,
                method="harbor:verifier",
                metric="reward",
                detail_json=rollout_json(
                    {"rewards": rewards, "error": error, "scored": scored}
                ),
            )
        ],
        outcome=RolloutOutcome(status=status, reward=score, reason=reason),
        passed=solved,
        failure=failure,
        artifacts=artifacts,
        metrics=[
            RolloutMetric(name=name, value=value)
            for name, value in (rewards if scored else {}).items()
        ],
    )


class TrialArchive:
    """Preserve native attempts, then normalize the selected final trial set."""

    def __init__(
        self,
        store: DataStore,
        dataset: str,
        trials_dir: Path | UPath | None,
        *,
        root: str,
    ) -> None:
        register_rollout_tables(store)
        self._store = store
        self._dataset = dataset
        self._trials_dir = trials_dir
        self._root = root
        self._attempt_digests: dict[UUID, str] = {}
        self._written_trial_ids: set[str] = set()
        self._errors: list[Exception] = []
        self._lock = threading.Lock()

    async def on_trial_end(self, event: TrialHookEvent) -> None:
        """Capture the full native attempt before the queue retries or slims it."""
        if event.event != TrialEvent.END or event.result is None:
            return
        await asyncio.to_thread(self._write_attempt_safely, event.result)

    async def finalize(self, trial_results: list[TrialResult]) -> None:
        """Complete the archive from the final trial set and job metadata."""
        await asyncio.to_thread(self._write_final_results, trial_results)
        await asyncio.to_thread(self._write_job_sources_safely)
        with self._lock:
            errors = list(self._errors)
        if errors:
            raise ExceptionGroup("FineStore evaluation archive writes failed", errors)

    def seal(self) -> None:
        self._store.seal()

    def close(self) -> None:
        self._store.close()

    def _write_final_results(self, trial_results: list[TrialResult]) -> None:
        previous = ReadView(self._root)
        for result in trial_results:
            with self._lock:
                archived = result.id in self._attempt_digests
            if not archived:
                prefix = f"sources/harbor/{result.trial_name}/attempts/{result.id}"
                if _attempt_is_complete(previous, prefix):
                    continue
                # Resumed results did not emit END in this writer. Their persisted
                # attempt result retains the payload that the job may have slimmed.
                path = result.resolve_trial_path(self._trials_dir) / "result.json"
                if not path.exists():
                    raise ValueError(
                        f"Missing persisted attempt {result.id} for trial {result.trial_name}: {path}"
                    )
                native = TrialResult.model_validate_json(path.read_bytes())
                _validate_native_result(native, result)
                self._write_attempt_safely(native)
        self._store.flush()
        reader = ReadView(self._root)
        task_counts: dict[str, int] = {}
        for result in sorted(trial_results, key=lambda item: item.trial_name):
            rep_index = task_counts.get(result.task_name, 0)
            task_counts[result.task_name] = rep_index + 1
            with self._lock:
                written = result.trial_name in self._written_trial_ids
            if not written:
                self._write_result_safely(result, reader, repetition_index=rep_index)

    def _write_attempt_safely(self, result: TrialResult) -> None:
        try:
            self._write_attempt(result)
        except Exception as error:
            self._record_error(error)
            logger.warning(
                "FineStore attempt archive write failed for trial %s; the job will fail before sealing",
                result.trial_name,
                exc_info=True,
            )

    def _write_result_safely(
        self, result: TrialResult, reader: ReadView, *, repetition_index: int = 0
    ) -> None:
        try:
            self._write_result(result, reader, repetition_index=repetition_index)
        except Exception as error:
            self._record_error(error)
            logger.warning(
                "FineStore archive write failed for trial %s; the job will fail before sealing",
                result.trial_name,
                exc_info=True,
            )

    def _write_job_sources_safely(self) -> None:
        try:
            self._write_job_sources()
        except Exception as error:
            self._record_error(error)
            logger.warning(
                "FineStore archive write failed for Harbor job metadata; the job will fail before sealing",
                exc_info=True,
            )

    def _record_error(self, error: Exception) -> None:
        with self._lock:
            self._errors.append(error)

    def _write_job_sources(self) -> None:
        if self._trials_dir is None:
            return
        sources = []
        for name in _JOB_SOURCE_NAMES:
            path = self._trials_dir / name
            if path.exists():
                sources.append((f"sources/harbor/job/{name}", path.read_bytes()))
        if not sources:
            return
        with self._store.unbounded_transaction() as transaction:
            for blob_name, raw in sources:
                transaction.write_object(
                    blob_name,
                    raw,
                    metadata=_blob_metadata(raw, content_type=_JSON_CONTENT_TYPE),
                )

    def _write_attempt(self, result: TrialResult) -> None:
        prefix = f"sources/harbor/{result.trial_name}/attempts/{result.id}"
        native = result.model_dump_json(indent=4).encode()
        trial_dir = result.resolve_trial_path(self._trials_dir)
        trajectory_path = trial_dir / "agent" / "trajectory.json"
        trajectory_present = (
            result.completion.trajectory_present
            if result.completion is not None
            else None
        )
        # Unconfirmed teardown still leaves useful native evidence. Its trajectory
        # state stays unknown until a finalized result selects a complete pair.
        if trajectory_present is True:
            raw = trajectory_path.read_bytes()
        elif trajectory_present is False:
            raw = None
        else:
            try:
                raw = trajectory_path.read_bytes()
            except FileNotFoundError:
                raw = None
        digest = hashlib.sha256(native)
        digest.update(b"\0no-trajectory" if raw is None else b"\0trajectory\0")
        if raw is not None:
            digest.update(raw)
        fingerprint = digest.hexdigest()
        with self._lock:
            previous = self._attempt_digests.get(result.id)
            if previous is not None:
                if previous != fingerprint:
                    raise ValueError(
                        f"Native result or trajectory changed for immutable attempt {result.id}"
                    )
                return
            with self._store.unbounded_transaction() as transaction:
                transaction.write_object(
                    f"{prefix}/result.json",
                    native,
                    metadata=_blob_metadata(
                        native,
                        content_type=_JSON_CONTENT_TYPE,
                        extra={"trajectory_present": trajectory_present},
                    ),
                )
                if raw is not None:
                    transaction.write_object(
                        f"{prefix}/trajectory.json",
                        raw,
                        metadata=_blob_metadata(raw, content_type=_JSON_CONTENT_TYPE),
                    )
            self._attempt_digests[result.id] = fingerprint

    def _write_result(
        self, selected: TrialResult, reader: ReadView, *, repetition_index: int = 0
    ) -> None:
        prefix = f"sources/harbor/{selected.trial_name}/attempts/{selected.id}"
        if not _attempt_is_complete(reader, prefix):
            raise ValueError(
                f"Incomplete archived attempt {selected.id} for trial {selected.trial_name}"
            )
        native = reader.read_blob(f"{prefix}/result.json")
        if native is None:
            raise ValueError(
                f"Missing archived attempt {selected.id} for trial {selected.trial_name}"
            )
        result = TrialResult.model_validate_json(native)
        _validate_native_result(result, selected)
        assert result.completion is not None
        raw = (
            reader.read_blob(f"{prefix}/trajectory.json")
            if result.completion.trajectory_present
            else None
        )
        trajectory: Trajectory | None = None
        conversation: RolloutConversation | None = None
        if raw is not None:
            # Preserve the original JSON artifact, including surrogate escapes;
            # normalized Arrow text needs a UTF-8-safe representation.
            trajectory = Trajectory.model_validate(json.loads(raw))
            conversation = _trajectory_conversation(
                trajectory,
                attempt_id=self._dataset,
                rollout_id=result.trial_name,
            )

        trial_dir = result.resolve_trial_path(self._trials_dir)
        captured_artifacts: list[tuple[str, str, bytes]] = []
        for relpath, content_type in _TRIAL_ARTIFACTS:
            artifact_path = trial_dir / relpath
            try:
                data = artifact_path.read_bytes()
            except FileNotFoundError:
                continue
            captured_artifacts.append((relpath, content_type, data))

        with self._store.unbounded_transaction() as transaction:
            if raw is not None:
                transaction.write_object(
                    f"{result.trial_name}/trajectory.json",
                    raw,
                    metadata={
                        "task": self._dataset,
                        "doc_id": result.task_name,
                        "trial_id": result.trial_name,
                    },
                )
            transaction.write_object(
                f"sources/harbor/{result.trial_name}/result.json",
                native,
                metadata=_blob_metadata(native, content_type=_JSON_CONTENT_TYPE),
            )
            artifacts: list[RolloutArtifact] = []
            for relpath, content_type, data in captured_artifacts:
                uri = transaction.write_object(
                    f"{result.trial_name}/{relpath}",
                    data,
                    metadata=_blob_metadata(data, content_type=content_type),
                )
                artifacts.append(
                    RolloutArtifact(
                        path=relpath,
                        uri=uri,
                        size_bytes=len(data),
                    )
                )
            attempt = _trial_rollout_attempt(
                result,
                self._dataset,
                trajectory=trajectory,
                artifacts=artifacts,
                repetition_index=repetition_index,
            )
            transaction.table(ROLLOUT_ATTEMPTS_TABLE).add(attempt.model_dump())
            if conversation is not None:
                transaction.table(ROLLOUT_CONVERSATIONS_TABLE).add(
                    conversation.model_dump()
                )
        with self._lock:
            self._written_trial_ids.add(result.trial_name)


_PROCESS_ARCHIVE: TrialArchive | None = None


def _initialize_archive_process(
    config: ArchiveConfig, trials_dir: Path | UPath | None
) -> None:
    global _PROCESS_ARCHIVE
    # One Harbor job exclusively owns this root. Reopening first clears the old
    # seal; reset derived rows before registering their handles. Native blobs
    # remain available, and finalize rebuilds rows from the selected trial set.
    with ExitStack() as cleanup:
        store = cleanup.enter_context(
            DataStore.open(config.root, writer_id=config.writer_id)
        )
        existing = ReadView(config.root).table_names()
        for table in (
            ROLLOUT_ATTEMPTS_TABLE,
            ROLLOUT_CONVERSATIONS_TABLE,
            *_LEGACY_DERIVED_TABLES,
        ):
            if table in existing:
                drop_table(config.root, table)
        _PROCESS_ARCHIVE = TrialArchive(
            store, config.dataset, trials_dir, root=config.root
        )
        cleanup.pop_all()


def _archive_process_ready() -> None:
    if _PROCESS_ARCHIVE is None:
        raise RuntimeError("Archive process was not initialized")


def _write_process_attempt(result: TrialResult) -> None:
    if _PROCESS_ARCHIVE is None:
        raise RuntimeError("Archive process was not initialized")
    _PROCESS_ARCHIVE._write_attempt_safely(result)


def _finalize_process_archive(results: list[TrialResult]) -> None:
    if _PROCESS_ARCHIVE is None:
        raise RuntimeError("Archive process was not initialized")
    asyncio.run(_PROCESS_ARCHIVE.finalize(results))


def _seal_process_archive() -> None:
    if _PROCESS_ARCHIVE is None:
        raise RuntimeError("Archive process was not initialized")
    _PROCESS_ARCHIVE.seal()


def _close_process_archive() -> None:
    if _PROCESS_ARCHIVE is None:
        raise RuntimeError("Archive process was not initialized")
    _PROCESS_ARCHIVE.close()


class ProcessTrialArchive:
    """Archive one exclusively owned job root in an isolated writer process.

    Reopening retains native artifacts and rebuilds normalized tables at finalization.
    Concurrent jobs must use distinct roots.
    """

    def __init__(self, config: ArchiveConfig, trials_dir: Path | UPath | None) -> None:
        # Daytona's image uploader temporarily clears os.environ. Spawn before
        # any trials start so storage clients always inherit the original env.
        self._executor = ProcessPoolExecutor(
            max_workers=1,
            mp_context=get_context("spawn"),
            initializer=_initialize_archive_process,
            initargs=(config, trials_dir),
        )
        try:
            self._executor.submit(_archive_process_ready).result()
        except BaseException:
            self._executor.shutdown()
            raise

    async def on_trial_end(self, event: TrialHookEvent) -> None:
        if event.event != TrialEvent.END or event.result is None:
            return
        await asyncio.wrap_future(
            self._executor.submit(_write_process_attempt, event.result)
        )

    async def finalize(self, trial_results: list[TrialResult]) -> None:
        await asyncio.wrap_future(
            self._executor.submit(_finalize_process_archive, trial_results)
        )

    def seal(self) -> None:
        self._executor.submit(_seal_process_archive).result()

    def close(self) -> None:
        try:
            self._executor.submit(_close_process_archive).result()
        finally:
            self._executor.shutdown()


def open_archive(
    config: ArchiveConfig | None,
    *,
    trials_dir: Path | UPath | None = None,
) -> ProcessTrialArchive | None:
    """Open the configured job archive, or return ``None`` when archiving is disabled."""
    if config is None:
        return None
    if _FINESTORE_IMPORT_ERROR is not None:
        raise RuntimeError(
            "JobConfig.archive requires the harbor[archive] extra"
        ) from _FINESTORE_IMPORT_ERROR
    return ProcessTrialArchive(config, trials_dir)
