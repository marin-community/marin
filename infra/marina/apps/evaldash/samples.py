# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read evaluation samples and trajectories for the dashboard.

EvalDash pages samples from canonical FineStore ``rollout_attempts``, renders
transcripts from ``rollout_conversations``, and reads run artifacts from ``blobs``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from enum import StrEnum
from typing import Generic, TypeVar

from evalrecords.metric_selection import PUBLICATION_METRICS, declared_sample_metric, primary_filter
from evalrecords.records import BenchmarkMetricRef, EvalRunRecord, MetricKind
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATIONS_TABLE,
    RolloutAttempt,
    RolloutGrade,
    latest_rollout_attempts,
    read_rollout_conversations,
    require_rollout_storage,
    rollout_message_to_chat,
)
from pydantic import BaseModel, ConfigDict, Field
from rltypes.grading import GradeVerdict

from .attempt_transcript import conversations_trajectory

logger = logging.getLogger(__name__)

CACHE_TTL = 120.0

# A lazily-loaded trajectory is capped so one request cannot pull an unbounded object into memory.
# Trajectories run tens of KB to a few MB; 16 MiB leaves headroom while refusing a pathological file.
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024

_ARCHIVE_URI_PREFIX = "finestore://"
_ROLLOUT_URI_PREFIX = "rollout-conversation://"
_UNWRITTEN_URI_PREFIX = "unwritten://"
_SOTOPIA_SUMMARY_RELPATH = "agent/sotopia-summary.json"
_VERIFIER_STDOUT_RELPATH = "verifier/test-stdout.txt"
_VERIFIER_STDERR_RELPATH = "verifier/test-stderr.txt"
_STREAM_NOT_WRITTEN = "not written by this trial"


class SampleKind(StrEnum):
    """How the model was queried for this sample."""

    MULTIPLE_CHOICE = "multiple_choice"
    GENERATION = "generation"
    AGENTIC = "agentic"


class Message(BaseModel):
    """One chat turn of a messages-based prompt."""

    role: str
    content: str


class Choice(BaseModel):
    """One scored option of a multiple-choice sample."""

    label: str
    text: str
    loglikelihood: float | None = None
    is_greedy: bool | None = None


class Grading(BaseModel):
    """How one prediction was scored for the sample browser."""

    method: str
    metric: str | None = None
    filter: str | None = None
    score: float | None = None
    passed: bool | None = None
    detail: str = "{}"


class SampleTask(BaseModel):
    """A discovered task with the rollout table's shard count."""

    model_config = ConfigDict(frozen=True)

    task: str
    files: int


class SampleTasksResponse(BaseModel):
    """Discovery result for the tasks available under one run."""

    model_config = ConfigDict(frozen=True)

    available: bool
    error: str | None
    tasks: tuple[SampleTask, ...]


class SampleCounts(BaseModel):
    """Unpaginated outcomes; continuous scores have no correct/incorrect counts."""

    model_config = ConfigDict(frozen=True)

    all: int
    correct: int | None
    incorrect: int | None
    ungraded: int


class VerifierOutputUris(BaseModel):
    """References to the output streams a trial's verifier wrote."""

    model_config = ConfigDict(frozen=True)

    stdout: str
    stderr: str


class SampleRow(BaseModel):
    """One evaluated sample row served to the browser."""

    task: str
    doc_id: str
    kind: SampleKind
    prompt_text: str | None = None
    prompt_messages: list[Message] | None = None
    choices: list[Choice] | None = None
    model_choice: int | None = None
    target_choice: int | None = None
    output: str | None = None
    extracted: str | None = None
    target_text: str | None = None
    trajectory_uri: str | None = None
    summary_uri: str | None = None
    trial_id: str | None = None
    verifier_uris: VerifierOutputUris | None = None
    grading: Grading | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    correct: bool | None = None
    doc: str = "{}"


class SamplesResponse(BaseModel):
    """One page of validated samples plus task-level paging metadata."""

    model_config = ConfigDict(frozen=True)

    available: bool
    error: str | None
    task: str
    primary_metric: str | None
    metric_columns: tuple[str, ...]
    # Every extraction filter this task stored samples under, and the one this page was drawn from.
    # A task scored under one named filter reports that one name and selects it; only a task whose
    # rows carry no filter at all reports an empty tuple and a null selection.
    extraction_filters: tuple[str, ...]
    extraction_filter: str | None
    total: int
    offset: int
    limit: int
    counts: SampleCounts
    rows: tuple[SampleRow, ...]


class ArtifactResponse(BaseModel):
    """One sample-referenced artifact resolved to text for the browser.

    ``available`` is False -- with a human-readable ``reason`` -- for every non-happy path (the run
    has no results directory, the reference is missing/unreadable, or it exceeds the size cap),
    mirroring the logs endpoint's reachability degradation rather than raising. ``text`` is the
    decoded object body when available, and ``media_type`` describes the resolved object.
    """

    model_config = ConfigDict(frozen=True)

    available: bool
    reason: str | None
    uri: str
    media_type: str
    size: int | None
    truncated: bool
    text: str | None


T = TypeVar("T")


class _TtlCache(Generic[T]):
    """A string-keyed cache whose entries expire ``ttl`` seconds after they are inserted."""

    def __init__(self, ttl: float) -> None:
        self._ttl = ttl
        self._entries: dict[str, tuple[T, float]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> T | None:
        now = time.monotonic()
        with self._lock:
            for expired in [k for k, (_, expires_at) in self._entries.items() if expires_at <= now]:
                self._entries.pop(expired)
            entry = self._entries.get(key)
            return entry[0] if entry is not None else None

    def put(self, key: str, value: T) -> None:
        with self._lock:
            self._entries[key] = (value, time.monotonic() + self._ttl)


_rollout_task_cache: _TtlCache[tuple[RolloutAttempt, ...]] = _TtlCache(CACHE_TTL)
_artifact_cache: _TtlCache[ArtifactResponse] = _TtlCache(CACHE_TTL)
_discovery_cache: _TtlCache[tuple[int, tuple[str, ...]]] = _TtlCache(CACHE_TTL)


# --------------------------------------------------------------------------------------------------
# FineStore rollout access
# --------------------------------------------------------------------------------------------------


def _archive_discovery(results_path: str) -> tuple[int, tuple[str, ...]]:
    """The run's shard count and distinct task names; ``(0, ())`` means no rollout table."""
    cached = _discovery_cache.get(results_path)
    if cached is not None:
        return cached
    reader = ReadView(results_path)
    require_rollout_storage(reader)
    if ROLLOUT_ATTEMPTS_TABLE not in reader.table_names():
        result: tuple[int, tuple[str, ...]] = (0, ())
        _discovery_cache.put(results_path, result)
        return result
    shard_count = len(reader.list_shards(ROLLOUT_ATTEMPTS_TABLE))
    tasks: tuple[str, ...] = ()
    if shard_count:
        table = reader.scan(ROLLOUT_ATTEMPTS_TABLE, columns=["evaluation"])
        if table is not None and table.num_rows:
            tasks = tuple(sorted({value for value in table.column("evaluation").to_pylist() if value is not None}))
    result = (shard_count, tasks)
    _discovery_cache.put(results_path, result)
    return result


def _rollout_task_attempts(results_path: str, task: str) -> tuple[RolloutAttempt, ...]:
    """Latest retry per logical trial from canonical ``rollout_attempts`` for one task."""
    key = f"rollouts|{results_path}|{task}"
    cached = _rollout_task_cache.get(key)
    if cached is not None:
        return cached
    reader = ReadView(results_path)
    require_rollout_storage(reader)
    if ROLLOUT_ATTEMPTS_TABLE not in reader.table_names():
        return ()
    result = tuple(latest_rollout_attempts(reader, evaluation=task))
    _rollout_task_cache.put(key, result)
    return result


def _rollout_sample_grade(attempt: RolloutAttempt, selected_filter: str | None) -> RolloutGrade | None:
    if not attempt.grades:
        return None
    if selected_filter is not None:
        for grade in attempt.grades:
            if grade.filter == selected_filter:
                return grade
    return attempt.grades[0]


def _rollout_grade_detail(grade: RolloutGrade) -> str:
    payload: dict[str, object] = {
        "status": grade.status.value,
        "reward": grade.score,
        "error": grade.reason,
        "passed": None if grade.verdict.value == "not_reported" else grade.verdict.value == "pass",
        "detail": json.loads(grade.detail_json) if grade.detail_json else None,
        "failure": grade.failure.value if grade.failure is not None else None,
        "duration_seconds": grade.duration_seconds,
        "process": grade.process.model_dump(mode="json") if grade.process is not None else None,
    }
    return json.dumps(payload, allow_nan=False)


def _sample_row_from_rollout(
    reader: ReadView,
    attempt: RolloutAttempt,
    *,
    selected_filter: str | None,
    primary_metric: str | None,
    primary_metric_name: str | None,
    resolved_correct: bool | None,
) -> SampleRow:
    conversations = (
        list(read_rollout_conversations(reader, attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id))
        if ROLLOUT_CONVERSATIONS_TABLE in reader.table_names()
        else []
    )
    prompt_text: str | None = None
    prompt_messages: list[Message] | None = None
    output: str | None = None
    if conversations:
        first_entries = conversations[0].messages
        generated_indices = [idx for idx, entry in enumerate(first_entries) if entry.generation is not None]
        prefix_end = generated_indices[0] if generated_indices else len(first_entries)
        prefix = [rollout_message_to_chat(entry) for entry in first_entries[:prefix_end]]
        if attempt.choices is not None or (
            len(prefix) == 1 and prefix[0].role == "user" and attempt.harness == "likelihood"
        ):
            prompt_text = prefix[0].content if prefix and isinstance(prefix[0].content, str) else ""
        elif prefix:
            prompt_messages = [
                Message(
                    role=msg.role or "user",
                    content=msg.content if isinstance(msg.content, str) else json.dumps(msg.content),
                )
                for msg in prefix
            ]
        last_generated = [entry for conv in conversations for entry in conv.generated_messages()]
        if last_generated:
            last_msg = rollout_message_to_chat(last_generated[-1])
            gen = last_generated[-1].generation
            raw_content = last_msg.content if isinstance(last_msg.content, str) else json.dumps(last_msg.content)
            output = gen.response_text if gen is not None and gen.response_text is not None else raw_content

    if attempt.choices is not None:
        kind = SampleKind.MULTIPLE_CHOICE
        choices = [
            Choice(label=c.label, text=c.text, loglikelihood=c.loglikelihood, is_greedy=c.is_greedy)
            for c in attempt.choices
        ]
        model_choice = next((i for i, c in enumerate(attempt.choices) if c.is_selected), None)
        target_choice = next((i for i, c in enumerate(attempt.choices) if c.is_target), None)
    elif attempt.harness not in ("exact_chat", "likelihood", "lm-eval"):
        kind = SampleKind.AGENTIC
        choices = None
        model_choice = None
        target_choice = None
    else:
        kind = SampleKind.GENERATION
        choices = None
        model_choice = None
        target_choice = None

    metrics = {metric.name: metric.value for metric in attempt.metrics}
    grade = _rollout_sample_grade(attempt, selected_filter)
    if selected_filter is not None and grade is not None and grade.metric and grade.score is not None:
        metrics[grade.metric] = grade.score
    grading: Grading | None = None
    if grade is not None:
        grading = Grading(
            method=grade.method or f"rollout:{grade.source.value}",
            metric=primary_metric if primary_metric_name is not None else (grade.metric or primary_metric),
            filter=grade.filter or selected_filter,
            score=metrics.get(primary_metric) if primary_metric_name is not None and primary_metric else grade.score,
            passed=(
                resolved_correct
                if primary_metric_name is not None
                else (None if grade.verdict is GradeVerdict.NOT_REPORTED else grade.verdict is GradeVerdict.PASS)
            ),
            detail=_rollout_grade_detail(grade),
        )
    elif primary_metric is not None and primary_metric_name is not None:
        grading = Grading(
            method=f"rollout:{attempt.harness}",
            metric=primary_metric,
            filter=selected_filter,
            score=metrics.get(primary_metric),
            passed=resolved_correct,
        )

    verifier_uris: VerifierOutputUris | None = None
    artifact_by_path = {artifact.path: artifact.uri for artifact in attempt.artifacts}
    if _VERIFIER_STDOUT_RELPATH in artifact_by_path or _VERIFIER_STDERR_RELPATH in artifact_by_path:
        verifier_uris = VerifierOutputUris(
            stdout=artifact_by_path.get(_VERIFIER_STDOUT_RELPATH) or f"{_UNWRITTEN_URI_PREFIX}stdout",
            stderr=artifact_by_path.get(_VERIFIER_STDERR_RELPATH) or f"{_UNWRITTEN_URI_PREFIX}stderr",
        )
    summary_uri = artifact_by_path.get(_SOTOPIA_SUMMARY_RELPATH)
    trajectory_uri = f"{_ROLLOUT_URI_PREFIX}{attempt.attempt_id}/{attempt.rollout_id}" if conversations else None
    doc: dict[str, object] = {"task_id": attempt.task_id, "source": attempt.native_uid}
    if attempt.groups:
        doc["groups"] = attempt.groups
    return SampleRow(
        task=attempt.evaluation or "",
        doc_id=attempt.task_id,
        trial_id=attempt.rollout_id,
        kind=kind,
        prompt_text=prompt_text,
        prompt_messages=prompt_messages,
        choices=choices,
        model_choice=model_choice,
        target_choice=target_choice,
        output=output,
        extracted=grade.extracted if grade is not None else None,
        target_text=attempt.target_text,
        trajectory_uri=trajectory_uri,
        summary_uri=summary_uri,
        verifier_uris=verifier_uris,
        grading=grading,
        metrics=metrics,
        correct=resolved_correct,
        doc=json.dumps(doc),
    )


def _fetch_rollout_samples(
    results_path: str,
    task: str,
    *,
    offset: int,
    limit: int,
    correct: str,
    extraction_filter: str | None,
    primary_metric_name: str | None,
    primary_metric_kind: MetricKind | None,
) -> SamplesResponse:
    attempts = _rollout_task_attempts(results_path, task)
    if not attempts:
        return _empty_samples(
            available=True, error=f"no samples for task {task!r}", task=task, offset=offset, limit=limit
        )
    available_filters = tuple(sorted({g.filter for a in attempts for g in a.grades if g.filter}))
    if len(available_filters) <= 1:
        selected_filter = available_filters[0] if available_filters else None
    else:
        selected_filter = (
            extraction_filter if extraction_filter in available_filters else primary_filter(available_filters)
        )
    multi_filter = len(available_filters) > 1 and selected_filter is not None
    selected_grades = [_rollout_sample_grade(attempt, selected_filter) for attempt in attempts]
    metric_maps: list[dict[str, float]] = []
    for attempt, grade in zip(attempts, selected_grades, strict=True):
        row_metrics = {metric.name: metric.value for metric in attempt.metrics}
        if multi_filter and grade is not None and grade.metric and grade.score is not None:
            row_metrics[grade.metric] = grade.score
        metric_maps.append(row_metrics)
    metric_columns = tuple(sorted({name for row in metric_maps for name in row}))
    primary = _sample_primary_metric(metric_columns, primary_metric_name)
    selected_scores = [row.get(primary) if primary is not None else None for row in metric_maps]
    if primary_metric_name is not None:
        if primary is None:
            return _empty_samples(
                available=False,
                error=f"selected metric {primary_metric_name!r} is missing",
                task=task,
                offset=offset,
                limit=limit,
            )
        correct_values = [
            score >= 1.0 if score is not None and primary_metric_kind is not MetricKind.CONTINUOUS else None
            for score in selected_scores
        ]
        ungraded = [score is None for score in selected_scores]
    elif multi_filter:
        correct_values = []
        for grade, score in zip(selected_grades, selected_scores, strict=True):
            if grade is not None and grade.verdict is not GradeVerdict.NOT_REPORTED:
                correct_values.append(grade.verdict is GradeVerdict.PASS)
            elif grade is not None and grade.score is not None:
                correct_values.append(grade.score >= 1.0)
            elif score is not None:
                correct_values.append(score >= 1.0)
            else:
                correct_values.append(None)
        ungraded = [value is None for value in correct_values]
    else:
        correct_values = [
            attempt.passed if attempt.passed is not None or score is None else score >= 1.0
            for attempt, score in zip(attempts, selected_scores, strict=True)
        ]
        ungraded = [value is None for value in correct_values]
    continuous = primary_metric_kind is MetricKind.CONTINUOUS
    counts = SampleCounts(
        all=len(attempts),
        correct=None if continuous else sum(value is True for value in correct_values),
        incorrect=None if continuous else sum(value is False for value in correct_values),
        ungraded=sum(ungraded),
    )
    if correct == "correct":
        indices = [i for i, value in enumerate(correct_values) if value is True]
    elif correct == "incorrect":
        indices = [i for i, value in enumerate(correct_values) if value is False]
    elif correct == "ungraded":
        indices = [i for i, value in enumerate(ungraded) if value]
    else:
        indices = list(range(len(attempts)))
    page_indices = indices[offset : offset + limit]
    reader = ReadView(results_path)
    page = [
        _sample_row_from_rollout(
            reader,
            attempts[i],
            selected_filter=selected_filter,
            primary_metric=primary,
            primary_metric_name=primary_metric_name,
            resolved_correct=correct_values[i],
        )
        for i in page_indices
    ]
    return SamplesResponse(
        available=True,
        error=None,
        task=task,
        primary_metric=primary,
        metric_columns=metric_columns,
        extraction_filters=available_filters,
        extraction_filter=selected_filter,
        total=len(indices),
        offset=offset,
        limit=limit,
        counts=counts,
        rows=tuple(page),
    )


# --------------------------------------------------------------------------------------------------
# public API (the server's contract)
# --------------------------------------------------------------------------------------------------


def list_sample_tasks(results_path: str | None) -> SampleTasksResponse:
    """Discover the tasks with exported rollouts under a run's results directory."""
    if not results_path:
        return SampleTasksResponse(available=False, error="run has no results_path", tasks=())
    try:
        shard_count, archive_tasks = _archive_discovery(results_path)
        tasks = tuple(SampleTask(task=task, files=shard_count) for task in archive_tasks)
    except Exception as exc:
        logger.info("sample discovery failed for %s: %s", results_path, exc)
        return SampleTasksResponse(available=False, error=f"{type(exc).__name__}: {exc}"[:400], tasks=())
    return SampleTasksResponse(available=True, error=None, tasks=tasks)


def _empty_samples(*, available: bool, error: str, task: str, offset: int, limit: int) -> SamplesResponse:
    return SamplesResponse(
        available=available,
        error=error,
        task=task,
        primary_metric=None,
        metric_columns=(),
        extraction_filters=(),
        extraction_filter=None,
        total=0,
        offset=offset,
        limit=limit,
        counts=SampleCounts(all=0, correct=0, incorrect=0, ungraded=0),
        rows=(),
    )


def sample_metric(record: EvalRunRecord, sample_task: str) -> BenchmarkMetricRef | None:
    """Resolve the publication metric or the evaluator's recorded default."""
    selected = PUBLICATION_METRICS.get(record.evaluation.name) if record.evaluation.curated is None else None
    if selected is not None:
        return selected
    tasks = record.evaluation.tasks
    for task in tasks:
        benchmark = task.benchmark
        if benchmark is not None and (
            len(tasks) == 1 or sample_task == benchmark.task or sample_task.startswith(f"{benchmark.task}_")
        ):
            return next(metric for metric in benchmark.metrics if metric.name == benchmark.primary_metric)
    return None


def _sample_primary_metric(metric_columns: tuple[str, ...], declared: str | None) -> str | None:
    metrics = dict.fromkeys(metric_columns, 0.0)
    picked = declared_sample_metric(metrics, declared)
    return picked[0] if picked is not None else None


def fetch_samples(
    results_path: str | None,
    task: str,
    *,
    offset: int,
    limit: int,
    correct: str,
    extraction_filter: str | None = None,
    primary_metric_name: str | None = None,
    primary_metric_kind: MetricKind | None = None,
) -> SamplesResponse:
    """Return one typed, correctness-filtered page of samples for a task under one extraction filter."""
    if not results_path:
        return _empty_samples(available=False, error="run has no results_path", task=task, offset=offset, limit=limit)
    try:
        return _fetch_rollout_samples(
            results_path,
            task,
            offset=offset,
            limit=limit,
            correct=correct,
            extraction_filter=extraction_filter,
            primary_metric_name=primary_metric_name,
            primary_metric_kind=primary_metric_kind,
        )
    except Exception as exc:
        logger.info("sample fetch failed for %s/%s: %s", results_path, task, exc)
        return _empty_samples(
            available=False, error=f"{type(exc).__name__}: {exc}"[:400], task=task, offset=offset, limit=limit
        )


def _media_type(uri: str) -> str:
    """The artifact's media type inferred from its extension; only JSON is special-cased today."""
    return "application/json" if uri.endswith(".json") else "text/plain"


def _unavailable_artifact(
    uri: str, reason: str, *, size: int | None = None, truncated: bool = False
) -> ArtifactResponse:
    return ArtifactResponse(
        available=False,
        reason=reason,
        uri=uri,
        media_type=_media_type(uri),
        size=size,
        truncated=truncated,
        text=None,
    )


def _resolve_archive_artifact(results_path: str, uri: str, max_bytes: int) -> ArtifactResponse:
    """Resolve a ``finestore://`` reference to decoded text from the run's blobs table."""
    try:
        reader = ReadView(results_path)
        require_rollout_storage(reader)
        raw = reader.resolve(uri)
    except Exception as exc:
        logger.info("archive artifact resolve failed for %s: %s", uri, exc)
        return _unavailable_artifact(uri, f"{type(exc).__name__}: {exc}"[:400])
    if raw is None:
        return _unavailable_artifact(uri, "artifact is not present in the archive")
    if len(raw) > max_bytes:
        return _unavailable_artifact(
            uri, f"artifact is {len(raw)} bytes; exceeds the {max_bytes}-byte cap", size=len(raw), truncated=True
        )
    return ArtifactResponse(
        available=True,
        reason=None,
        uri=uri,
        media_type=_media_type(uri),
        size=len(raw),
        truncated=False,
        text=raw.decode("utf-8", errors="replace"),
    )


def _resolve_rollout_trajectory(results_path: str, uri: str, max_bytes: int) -> ArtifactResponse:
    """Resolve a ``rollout-conversation://{attempt_id}/{rollout_id}`` reference to an ATIF trajectory."""
    body = uri.removeprefix(_ROLLOUT_URI_PREFIX)
    attempt_id, sep, rollout_id = body.partition("/")
    if not sep or not attempt_id or not rollout_id:
        return _unavailable_artifact(uri, "invalid rollout conversation reference")
    try:
        reader = ReadView(results_path)
        require_rollout_storage(reader)
        if ROLLOUT_CONVERSATIONS_TABLE not in reader.table_names():
            return _unavailable_artifact(uri, "rollout conversation is not present in the archive")
        conversations = list(read_rollout_conversations(reader, attempt_id=attempt_id, rollout_id=rollout_id))
        if not conversations:
            return _unavailable_artifact(uri, "rollout conversation is not present in the archive")
        attempt_row = (
            reader.point(ROLLOUT_ATTEMPTS_TABLE, attempt_id=attempt_id, rollout_id=rollout_id)
            if ROLLOUT_ATTEMPTS_TABLE in reader.table_names()
            else None
        )
        harness = attempt_row.get("harness") if attempt_row is not None else None
        text = json.dumps(conversations_trajectory(conversations, harness=harness))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        logger.info("rollout conversation resolve failed for %s: %s", uri, exc)
        return _unavailable_artifact(uri, f"{type(exc).__name__}: {exc}"[:400])
    size = len(text.encode())
    if size > max_bytes:
        return _unavailable_artifact(
            uri, f"transcript is {size} bytes; exceeds the {max_bytes}-byte cap", size=size, truncated=True
        )
    return ArtifactResponse(
        available=True, reason=None, uri=uri, media_type="application/json", size=size, truncated=False, text=text
    )


def fetch_artifact(results_path: str | None, uri: str, *, max_bytes: int = MAX_ARTIFACT_BYTES) -> ArtifactResponse:
    """Resolve one sample-referenced artifact URI to decoded text, size-capped.

    ``rollout-conversation://`` renders an archived rollout as a trajectory.
    ``finestore://`` reads an archive blob directly. Unwritten verifier streams
    and unsupported URIs degrade to unavailable responses with a reason.
    """
    if not results_path:
        return _unavailable_artifact(uri, "run has no results_path")

    if not uri or uri.startswith(_UNWRITTEN_URI_PREFIX):
        return _unavailable_artifact(uri, _STREAM_NOT_WRITTEN)

    # Relative references can repeat across runs; key the cache by the run as well.
    cache_key = f"{results_path}|{uri}"
    cached = _artifact_cache.get(cache_key)
    if cached is not None:
        return cached

    if uri.startswith(_ARCHIVE_URI_PREFIX):
        response = _resolve_archive_artifact(results_path, uri, max_bytes)
        if response.available:
            _artifact_cache.put(cache_key, response)
        return response

    if uri.startswith(_ROLLOUT_URI_PREFIX):
        response = _resolve_rollout_trajectory(results_path, uri, max_bytes)
        if response.available or response.truncated:
            _artifact_cache.put(cache_key, response)
        return response

    logger.warning("artifact fetch rejected: unsupported URI %s for %s", uri, results_path)
    return _unavailable_artifact(uri, "unsupported artifact URI")
