# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read a run's per-sample eval output for the dashboard sample browser.

A run's durable output is a finestore archive rooted at its ``results_path``: a ``samples`` table
(one row per evaluated question, the shared :class:`EvalSample` contract) plus a ``blobs`` table that
holds raw agent trajectories a sample references by a ``finestore://`` URI. This module discovers the
tasks, pages the samples for one task, and resolves a trajectory reference, returning typed responses.
EvalDash explicitly reads both transactional format v2 and listing-based format v1 while old eval
runtime images remain deployed.

Runs written before the archive existed still carry one ``samples_<task>_<ts>.parquet`` per (sub)task
and a ``gs://`` trajectory URI; the reader falls back to that layout when a run has no archive, so a
run browses correctly whether or not it has been migrated.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Generic, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq
from evalrecords.metric_selection import PUBLICATION_METRICS, base_metric, declared_sample_metric, primary_filter
from evalrecords.records import BenchmarkMetricRef, EvalRunRecord, MetricKind
from evalrecords.rollout_attempts import RUN_OBJECT
from evalrecords.rollout_results import logical_samples, terminal_attempts
from finestore.eval import (
    ARCHIVE_SAMPLES_TABLE,
    FILTER_COLUMN,
    SAMPLES_PREFIX,
    SAMPLES_SUFFIX,
    Choice,
    EvalSample,
    Grading,
    Message,
    SampleKind,
    sample_from_archive_row,
    samples_schema,
)
from finestore.layout import BlobTables, FormatVersionError
from finestore.migrations import LEGACY_READ_FORMAT_VERSION, LegacyReadView
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    RolloutAttempt,
    RolloutGrade,
    latest_rollout_attempts,
    read_rollout_conversations,
    rollout_message_to_chat,
)
from fsspec.core import url_to_fs
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath
from rltypes.grading import GradeVerdict

from .attempt_transcript import attempt_trajectory, conversations_trajectory

logger = logging.getLogger(__name__)

CACHE_TTL = 120.0

# A lazily-loaded trajectory is capped so one request cannot pull an unbounded object into memory.
# Trajectories run tens of KB to a few MB; 16 MiB leaves headroom while refusing a pathological file.
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
# Older archived attempt evidence repeated the conversation on every step, so blobs can be far
# larger than the transcript served from them; evidence past this size is refused before reading.
MAX_EVIDENCE_BYTES = 256 * 1024 * 1024

# The finestore reference scheme a migrated sample uses for its trajectory.
_ARCHIVE_URI_PREFIX = "finestore://"
_SOTOPIA_SUMMARY_URI_PREFIX = "sotopia-summary://"
_SOTOPIA_SUMMARY_RELPATH = "agent/sotopia-summary.json"
_SOTOPIA_TASK = "sotopia-hard-harbor"
_VERIFIER_URI_PREFIX = "harbor-verifier://"
# The streams a Harbor verifier writes under a trial attempt, by the name the browser shows.
_VERIFIER_RELPATHS = {"stdout": "verifier/test-stdout.txt", "stderr": "verifier/test-stderr.txt"}
_STREAM_NOT_WRITTEN = "not written by this trial"
# A curated attempt's conversation, addressed by the evidence blob the attempt recorded.
_ATTEMPT_URI_PREFIX = "evaluation-attempt://"
# A canonical FineStore rollout conversation reference: rollout-conversation://{attempt_id}/{rollout_id}.
_ROLLOUT_URI_PREFIX = "rollout-conversation://"
_HARBOR_TRIAL_ID = re.compile(r"(?!\.\.?$)[A-Za-z0-9._-]+")


class SampleTask(BaseModel):
    """One discovered task. ``files`` is the number of parquet objects backing its samples: on the
    archive path this is the run's whole ``samples``-table shard count (the same for every task); on
    the legacy path it is the count of that task's per-(sub)task parquet files."""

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
    """References to the output streams a Harbor trial's verifier wrote."""

    model_config = ConfigDict(frozen=True)

    stdout: str
    stderr: str


class SampleRow(EvalSample):
    """A sample page row with its Harbor trial and references to that trial's retained artifacts."""

    summary_uri: str | None = None
    trial_id: str | None = None
    verifier_uris: VerifierOutputUris | None = None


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


_table_cache: _TtlCache[pa.Table] = _TtlCache(CACHE_TTL)
_rollout_task_cache: _TtlCache[tuple[RolloutAttempt, ...]] = _TtlCache(CACHE_TTL)
_artifact_cache: _TtlCache[ArtifactResponse] = _TtlCache(CACHE_TTL)
_discovery_cache: _TtlCache[tuple[int, tuple[str, ...]]] = _TtlCache(CACHE_TTL)
_attempt_blob_cache: _TtlCache[dict[tuple[str, str], str]] = _TtlCache(CACHE_TTL)
# Wrapped in a tuple so a trial with no selected attempt is remembered as well as one with.
_attempt_dir_cache: _TtlCache[tuple[StoragePath | None]] = _TtlCache(CACHE_TTL)


# --------------------------------------------------------------------------------------------------
# finestore archive access
# --------------------------------------------------------------------------------------------------


def _archive_view(results_path: str) -> ReadView | LegacyReadView:
    """Open a v2 snapshot, or the bounded v1 compatibility view used by EvalDash."""
    try:
        return ReadView(results_path)
    except FormatVersionError as exc:
        if exc.found != LEGACY_READ_FORMAT_VERSION:
            raise
        return LegacyReadView(results_path)


def _has_rollout_table(reader: ReadView | LegacyReadView) -> bool:
    return isinstance(reader, ReadView) and ROLLOUT_ATTEMPTS_TABLE in reader.table_names()


def _archive_discovery(results_path: str) -> tuple[int, tuple[str, ...]]:
    """The run's shard count and distinct task names; ``(0, ())`` means no archive.

    Prefers the canonical ``rollout_attempts`` table and falls back to legacy ``samples``.
    """
    cached = _discovery_cache.get(results_path)
    if cached is not None:
        return cached
    reader = _archive_view(results_path)
    if _has_rollout_table(reader):
        assert isinstance(reader, ReadView)
        shard_count = len(reader.list_shards(ROLLOUT_ATTEMPTS_TABLE))
        tasks: tuple[str, ...] = ()
        if shard_count:
            table = reader.scan(ROLLOUT_ATTEMPTS_TABLE, columns=["evaluation"])
            if table is not None and table.num_rows:
                tasks = tuple(sorted({value for value in table.column("evaluation").to_pylist() if value is not None}))
        result = (shard_count, tasks)
        _discovery_cache.put(results_path, result)
        return result
    shard_count = len(reader.list_shards(ARCHIVE_SAMPLES_TABLE))
    tasks = ()
    if shard_count:
        table = reader.scan(ARCHIVE_SAMPLES_TABLE, columns=["task"])
        if table is not None and table.num_rows:
            tasks = tuple(sorted({value for value in table.column("task").to_pylist() if value is not None}))
    result = (shard_count, tasks)
    _discovery_cache.put(results_path, result)
    return result


def _rollout_task_attempts(results_path: str, task: str) -> tuple[RolloutAttempt, ...]:
    """Latest retry per logical trial from canonical ``rollout_attempts`` for one task."""
    key = f"rollouts|{results_path}|{task}"
    cached = _rollout_task_cache.get(key)
    if cached is not None:
        return cached
    reader = _archive_view(results_path)
    assert isinstance(reader, ReadView)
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
    conversations = list(
        read_rollout_conversations(reader, attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id)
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
    verifier_uris: VerifierOutputUris | None = None
    artifact_by_path = {artifact.path: artifact.uri for artifact in attempt.artifacts}
    if "verifier/test-stdout.txt" in artifact_by_path or "verifier/test-stderr.txt" in artifact_by_path:
        verifier_uris = VerifierOutputUris(
            stdout=artifact_by_path.get("verifier/test-stdout.txt", ""),
            stderr=artifact_by_path.get("verifier/test-stderr.txt", ""),
        )
    summary_uri = artifact_by_path.get(_SOTOPIA_SUMMARY_RELPATH)
    trajectory_uri = f"{_ROLLOUT_URI_PREFIX}{attempt.attempt_id}/{attempt.rollout_id}" if conversations else None
    doc: dict[str, object] = {"source": attempt.native_uid}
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
    reader = _archive_view(results_path)
    assert isinstance(reader, ReadView)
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


def _archive_task_table(results_path: str, task: str) -> pa.Table:
    """The deduplicated ``samples`` rows for one task, cached for the paging window."""
    key = f"archive|{results_path}|{task}"
    cached = _table_cache.get(key)
    if cached is not None:
        return cached
    reader = _archive_view(results_path)
    if reader.read_blob(RUN_OBJECT) is not None:
        table = pa.Table.from_pylist(list(logical_samples(reader, task=task)), schema=samples_schema())
    else:
        table = reader.scan(ARCHIVE_SAMPLES_TABLE, where=[("task", "==", task)])
    if table is None:
        table = pa.table({})
    _table_cache.put(key, table)
    return table


def _attempt_evidence_blobs(results_path: str) -> dict[tuple[str, str], str]:
    """The evidence blob of each logical trial in a curated run, by sample ``(trial_id, doc_id)``."""
    cached = _attempt_blob_cache.get(results_path)
    if cached is not None:
        return cached
    reader = _archive_view(results_path)
    blobs = {}
    if reader.read_blob(RUN_OBJECT) is not None:
        blobs = {
            (f"{row['dataset']}/{row['trial']}/{row['retry']}", row["task_id"]): row["result_blob"]
            for row in terminal_attempts(reader).values()
            if row["result_blob"]
        }
    _attempt_blob_cache.put(results_path, blobs)
    return blobs


# --------------------------------------------------------------------------------------------------
# legacy per-(sub)task parquet fallback (runs written before the archive)
# --------------------------------------------------------------------------------------------------


def _legacy_task(filename: str) -> str:
    """samples_<task>_<timestamp>.parquet -> <task> (the timestamp has no underscore)."""
    stem = filename[len(SAMPLES_PREFIX) : -len(SAMPLES_SUFFIX)]
    return stem.rsplit("_", 1)[0]


def _legacy_discover(results_path: str):
    """Return (fs, {task: [parquet_path, ...]}) for legacy sample files under results_path."""
    fs, root = url_to_fs(results_path)
    by_task: dict[str, list[str]] = {}
    for path in fs.find(root):
        name = path.rsplit("/", 1)[-1]
        if name.startswith(SAMPLES_PREFIX) and name.endswith(SAMPLES_SUFFIX):
            by_task.setdefault(_legacy_task(name), []).append(path)
    return fs, by_task


def _legacy_load_table(fs, paths: list[str]) -> pa.Table:
    """Read and cache the concatenated parquet table for one legacy task's sample files."""
    key = f"legacy|{'|'.join(sorted(paths))}"
    cached = _table_cache.get(key)
    if cached is not None:
        return cached
    tables = []
    for path in sorted(paths):
        with fs.open(path, "rb") as handle:
            tables.append(pq.read_table(handle))
    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables, promote_options="default")
    _table_cache.put(key, table)
    return table


# --------------------------------------------------------------------------------------------------
# public API (the server's contract)
# --------------------------------------------------------------------------------------------------


def list_sample_tasks(results_path: str | None) -> SampleTasksResponse:
    """Discover the tasks with exported samples under a run's results directory."""
    if not results_path:
        return SampleTasksResponse(available=False, error="run has no results_path", tasks=())
    try:
        shard_count, archive_tasks = _archive_discovery(results_path)
        if shard_count:
            tasks = tuple(SampleTask(task=task, files=shard_count) for task in archive_tasks)
        else:
            _fs, by_task = _legacy_discover(results_path)
            tasks = tuple(SampleTask(task=task, files=len(paths)) for task, paths in sorted(by_task.items()))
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


class FilteredTask(BaseModel):
    """One task's rows narrowed to a single extraction filter, with the choices that were available."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    rows: pa.Table
    available: tuple[str, ...]
    selected: str | None


def _select_extraction_filter(table: pa.Table, requested: str | None) -> FilteredTask:
    """Narrow a task's rows to one extraction filter, and report the choices.

    A task scored under several filters holds one sample per (document, filter). Showing them all
    would list every question once per filter and make the correctness counts disagree with the
    headline score, so one filter is selected: the caller's if it exists, otherwise the ranked
    default. A table with a single filter (or none, as for Harbor trials and pre-v4 archives) is
    returned untouched.
    """
    if FILTER_COLUMN not in table.column_names:
        return FilteredTask(rows=table, available=(), selected=None)
    values = table.column(FILTER_COLUMN).to_pylist()
    available = tuple(sorted({value for value in values if value}))
    if len(available) <= 1:
        return FilteredTask(rows=table, available=available, selected=available[0] if available else None)
    selected = requested if requested in available else primary_filter(available)
    indices = [i for i, value in enumerate(values) if value == selected]
    return FilteredTask(rows=table.take(pa.array(indices, type=pa.int64())), available=available, selected=selected)


def _task_table(results_path: str, task: str) -> pa.Table | None:
    """The samples table for one task from the archive, or the legacy layout, or ``None`` if absent."""
    shard_count, _tasks = _archive_discovery(results_path)
    if shard_count:
        table = _archive_task_table(results_path, task)
        return table if table.num_rows else None
    _fs, by_task = _legacy_discover(results_path)
    paths = by_task.get(task)
    return _legacy_load_table(_fs, paths) if paths else None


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
        reader = _archive_view(results_path)
        if _has_rollout_table(reader):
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
        table = _task_table(results_path, task)
        if table is None:
            return _empty_samples(
                available=True, error=f"no samples for task {task!r}", task=task, offset=offset, limit=limit
            )
    except Exception as exc:
        logger.info("sample fetch failed for %s/%s: %s", results_path, task, exc)
        return _empty_samples(
            available=False, error=f"{type(exc).__name__}: {exc}"[:400], task=task, offset=offset, limit=limit
        )

    # Counts and the correctness filter need only the light ``correct`` and ``metrics`` columns, so
    # compute them straight from the arrow columns and validate just the page's rows. Validating every
    # row (and materializing every fat column) on each page request is what made this scale with the
    # run instead of the page.
    # ``metrics`` is a finestore ``map<string,double>`` in the archive (a struct in the legacy layout);
    # materialize map columns as dicts so a row is ``{name: value}`` either way. Non-map columns ignore
    # the flag.
    filtered = _select_extraction_filter(table, extraction_filter)
    table = filtered.rows
    columns = set(table.column_names)
    stored_correct = table.column("correct").to_pylist() if "correct" in columns else [None] * table.num_rows
    metric_maps = (
        table.column("metrics").to_pylist(maps_as_pydicts="strict") if "metrics" in columns else [None] * table.num_rows
    )
    metric_columns = tuple(sorted({name for row in metric_maps if row for name in row}))
    primary = _sample_primary_metric(metric_columns, primary_metric_name)
    selected_scores = [row.get(primary) if row and primary is not None else None for row in metric_maps]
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
    else:
        correct_values = [
            value if value is not None or score is None else score >= 1.0
            for value, score in zip(stored_correct, selected_scores, strict=True)
        ]
        ungraded = [value is None for value in correct_values]
    continuous = primary_metric_kind is MetricKind.CONTINUOUS
    counts = SampleCounts(
        all=table.num_rows,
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
        indices = list(range(table.num_rows))
    page_indices = indices[offset : offset + limit]
    page_rows = table.take(pa.array(page_indices, type=pa.int64())).to_pylist(maps_as_pydicts="strict")
    page = []
    attempt_blobs = _attempt_evidence_blobs(results_path) if page_rows and "trial_id" in page_rows[0] else {}
    for row, index in zip(page_rows, page_indices, strict=True):
        sample = SampleRow.model_validate(sample_from_archive_row(row).model_dump())
        trial_id = row.get("trial_id") or ""
        attempt_blob = attempt_blobs.get((trial_id, sample.doc_id))
        if sample.trajectory_uri is None and attempt_blob is not None:
            sample = sample.model_copy(update={"trajectory_uri": f"{_ATTEMPT_URI_PREFIX}{attempt_blob}"})
        if sample.kind is SampleKind.AGENTIC and _HARBOR_TRIAL_ID.fullmatch(trial_id):
            artifacts: dict[str, object] = {
                "trial_id": trial_id,
                "verifier_uris": VerifierOutputUris(
                    stdout=f"{_VERIFIER_URI_PREFIX}{trial_id}/stdout", stderr=f"{_VERIFIER_URI_PREFIX}{trial_id}/stderr"
                ),
            }
            if task.rsplit("/", 1)[-1] == _SOTOPIA_TASK and sample.trajectory_uri is None:
                artifacts["summary_uri"] = f"{_SOTOPIA_SUMMARY_URI_PREFIX}{trial_id}"
            sample = sample.model_copy(update=artifacts)
        if primary is not None and (primary_metric_name is not None or sample.correct is None):
            score = sample.metrics.get(primary)
            passed = correct_values[index]
            grading = sample.grading
            if score is not None or grading is None or grading.score is not None:
                grading = Grading(
                    method=(
                        sample.grading.method
                        if sample.grading is not None and not sample.grading.method.startswith("lm-eval:")
                        else f"lm-eval:{base_metric(primary)}"
                    ),
                    metric=primary,
                    filter=filtered.selected,
                    score=score,
                    passed=passed,
                    detail=sample.grading.detail if sample.grading is not None else "{}",
                )
            sample = sample.model_copy(update={"correct": passed, "grading": grading})
        page.append(sample)
    return SamplesResponse(
        available=True,
        error=None,
        task=task,
        primary_metric=primary,
        metric_columns=metric_columns,
        extraction_filters=filtered.available,
        extraction_filter=filtered.selected,
        total=len(indices),
        offset=offset,
        limit=limit,
        counts=counts,
        rows=tuple(page),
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


def _artifact_within_results(results_path: str, uri: str) -> bool:
    """True when a legacy ``uri`` sits under ``results_path`` with no upward traversal."""
    try:
        relative = StoragePath(uri).relative_to(StoragePath(results_path))
    except ValueError:
        return False
    return ".." not in relative.split("/")


def _resolve_archive_artifact(results_path: str, uri: str, max_bytes: int) -> ArtifactResponse:
    """Resolve a ``finestore://`` trajectory reference to decoded text from the run's blobs table."""
    try:
        raw = _archive_view(results_path).resolve(uri)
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
        reader = _archive_view(results_path)
        if not isinstance(reader, ReadView):
            return _unavailable_artifact(uri, "rollout conversations require a v2 FineStore archive")
        conversations = list(read_rollout_conversations(reader, attempt_id=attempt_id, rollout_id=rollout_id))
        if not conversations:
            return _unavailable_artifact(uri, "rollout conversation is not present in the archive")
        text = json.dumps(conversations_trajectory(conversations))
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


def _resolve_attempt_trajectory(results_path: str, uri: str, max_bytes: int) -> ArtifactResponse:
    """Resolve an ``evaluation-attempt://`` reference to the attempt's conversation as a trajectory."""
    name = uri.removeprefix(_ATTEMPT_URI_PREFIX)
    try:
        reader = _archive_view(results_path)
        descriptor = reader.point(BlobTables.DESCRIPTORS, name=name)
        if descriptor is None:
            return _unavailable_artifact(uri, "attempt evidence is not present in the archive")
        if descriptor["size"] > MAX_EVIDENCE_BYTES:
            return _unavailable_artifact(
                uri,
                f"attempt evidence is {descriptor['size']} bytes; exceeds the {MAX_EVIDENCE_BYTES}-byte cap",
                size=descriptor["size"],
                truncated=True,
            )
        text = json.dumps(attempt_trajectory(json.loads(reader.read_blob(name))))
    except Exception as exc:
        logger.info("attempt evidence resolve failed for %s: %s", uri, exc)
        return _unavailable_artifact(uri, f"{type(exc).__name__}: {exc}"[:400])
    size = len(text.encode())
    if size > max_bytes:
        return _unavailable_artifact(
            uri, f"transcript is {size} bytes; exceeds the {max_bytes}-byte cap", size=size, truncated=True
        )
    return ArtifactResponse(
        available=True, reason=None, uri=uri, media_type="application/json", size=size, truncated=False, text=text
    )


def _selected_attempt_dir(results_path: str, trial_id: str) -> StoragePath | None:
    """The attempt directory Harbor selected for a trial, or None without one unambiguous trial result.

    Jobs are listed one level deep and each is probed for the trial, so the cost follows the number of
    jobs rather than the size of the run's Harbor tree.
    """
    cache_key = f"{results_path}|{trial_id}"
    cached = _attempt_dir_cache.get(cache_key)
    if cached is not None:
        return cached[0]
    attempt_dir = _find_selected_attempt_dir(results_path, trial_id)
    _attempt_dir_cache.put(cache_key, (attempt_dir,))
    return attempt_dir


def _find_selected_attempt_dir(results_path: str, trial_id: str) -> StoragePath | None:
    jobs_dir = StoragePath(results_path) / "harbor_jobs"
    if not jobs_dir.isdir():
        return None
    results = [
        job / trial_id / "result.json"
        for job in jobs_dir.ls()
        if job.name.startswith("harbor_") and (job / trial_id / "result.json").exists()
    ]
    if len(results) != 1:
        return None
    selected = json.loads(results[0].read_text()).get("trial_relpath")
    if not isinstance(selected, str):
        return None
    parts = selected.split("/")
    if len(parts) != 3 or parts[:2] != [trial_id, "attempts"] or not re.fullmatch(r"[0-9]{3,}", parts[2]):
        return None
    return results[0].parent.parent / selected


def _trial_artifact_reference(uri: str) -> tuple[str, str | None] | None:
    """The trial ID and attempt-relative path a trial-scoped reference names; None for other URIs."""
    if uri.startswith(_SOTOPIA_SUMMARY_URI_PREFIX):
        return uri.removeprefix(_SOTOPIA_SUMMARY_URI_PREFIX), _SOTOPIA_SUMMARY_RELPATH
    if uri.startswith(_VERIFIER_URI_PREFIX):
        trial_id, _, stream = uri.removeprefix(_VERIFIER_URI_PREFIX).partition("/")
        return trial_id, _VERIFIER_RELPATHS.get(stream)
    return None


def _fetch_trial_artifact(
    results_path: str, uri: str, trial_id: str, relpath: str | None, max_bytes: int
) -> ArtifactResponse:
    """Resolve a file under a Harbor trial's selected attempt, reported under the reference ``uri``."""
    if relpath is None or not _HARBOR_TRIAL_ID.fullmatch(trial_id):
        return _unavailable_artifact(uri, "invalid Harbor trial artifact reference")
    try:
        attempt_dir = _selected_attempt_dir(results_path, trial_id)
    except Exception as exc:
        logger.info("Harbor trial lookup failed for %s: %s", uri, exc)
        return _unavailable_artifact(uri, f"{type(exc).__name__}: {exc}"[:400])
    if attempt_dir is None:
        return _unavailable_artifact(uri, "Harbor trial has no selected attempt")
    path = attempt_dir / relpath
    if not path.exists():
        return _unavailable_artifact(uri, _STREAM_NOT_WRITTEN)
    return fetch_artifact(results_path, str(path), max_bytes=max_bytes).model_copy(update={"uri": uri})


def fetch_artifact(results_path: str | None, uri: str, *, max_bytes: int = MAX_ARTIFACT_BYTES) -> ArtifactResponse:
    """Resolve one sample-referenced artifact URI to decoded text, size-capped.

    A ``finestore://`` reference resolves from the run's archive, and ``evaluation-attempt://`` from a
    curated attempt's evidence blob, converted to a trajectory. ``sotopia-summary://`` and
    ``harbor-verifier://`` references resolve by trial ID under the run's Harbor job tree. Legacy
    ``gs://``/``s3://`` URIs are resolved in place, path-restricted to under ``results_path``.
    Anything missing, out of tree, or oversized returns ``available=False`` with a reason instead of
    raising.
    """
    if not results_path:
        return _unavailable_artifact(uri, "run has no results_path")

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

    if uri.startswith(_ATTEMPT_URI_PREFIX):
        # An over-cap answer is cached too: reaching it means reading and parsing the whole evidence.
        response = _resolve_attempt_trajectory(results_path, uri, max_bytes)
        if response.available or response.truncated:
            _artifact_cache.put(cache_key, response)
        return response

    trial_artifact = _trial_artifact_reference(uri)
    if trial_artifact is not None:
        trial_id, relpath = trial_artifact
        # An unwritten stream is cached too: a verifier that prints nothing to stderr is common, and
        # every view of the sample asks for it.
        response = _fetch_trial_artifact(results_path, uri, trial_id, relpath, max_bytes)
        if response.available or response.reason == _STREAM_NOT_WRITTEN:
            _artifact_cache.put(cache_key, response)
        return response

    if not _artifact_within_results(results_path, uri):
        logger.warning("artifact fetch rejected: %s is not under %s", uri, results_path)
        return _unavailable_artifact(uri, "artifact URI is outside the run results directory")

    path = StoragePath(uri)
    try:
        size = path.size()
        if size > max_bytes:
            return _unavailable_artifact(
                uri, f"artifact is {size} bytes; exceeds the {max_bytes}-byte cap", size=size, truncated=True
            )
        with path.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
    except Exception as exc:
        logger.info("artifact fetch failed for %s: %s", uri, exc)
        return _unavailable_artifact(uri, f"{type(exc).__name__}: {exc}"[:400])

    if len(raw) > max_bytes:
        return _unavailable_artifact(uri, f"artifact exceeds the {max_bytes}-byte cap", size=size, truncated=True)

    response = ArtifactResponse(
        available=True,
        reason=None,
        uri=uri,
        media_type=_media_type(uri),
        size=size,
        truncated=False,
        text=raw.decode("utf-8", errors="replace"),
    )
    _artifact_cache.put(cache_key, response)
    return response
