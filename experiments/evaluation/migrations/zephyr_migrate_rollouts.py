# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Region-local Zephyr bulk migration to unified ``finestore.rl.rollouts`` storage.

Migrates curated evaluation archives, legacy lm-eval / Evalchemy / Harbor archives, and RL
``run-records`` archives into canonical v2 ``rollout_attempts`` + ``rollout_conversations`` +
``blobs``. Supports ``--target-prefix`` swap-over (mirroring paths and updating ``record.json``)
and ``--in-place`` migration with region-local 30-day backups of superseded tables.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import logging
import math
import re
import tempfile
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit

import click
import pyarrow as pa
import pyarrow.parquet as pq
from evalrecords.metric_selection import primary_filter
from evalrecords.records import DEFAULT_SCAN_PREFIXES, TaskCoverage, read_record, scan_records
from evalrecords.rollout_results import (
    RUN_OBJECT,
    SCORED_OUTCOMES,
    _benchmark_summary,
    _rollout_metric_weights,
    _TrialOutcome,
    benchmark_scores,
    upgraded_protocol,
)
from finestore.layout import (
    ARCHIVE_FILE,
    BlobTables,
    FineStoreLayout,
    FormatVersionError,
    OnConflict,
    SystemColumns,
    TableMetadata,
    TableNameConflict,
    build_uri,
)
from finestore.migrations import LEGACY_READ_FORMAT_VERSION, LegacyReadView, archive_format_version, migrate
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPT_KEY,
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATION_KEY,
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
    ScoredChoice,
    TaskInputRow,
    read_rollout_attempts,
    require_rollout_storage,
    rollout_failure,
    rollout_grade,
    rollout_json,
    rollout_message,
    rollout_message_from_dict,
    select_latest_attempts,
)
from finestore.rl.run_records import ATTEMPTS_TABLE as RL_ATTEMPTS_TABLE
from finestore.rl.run_records import EVAL_ONLY_STEP, METRICS_TABLE, RUN_RECORDS_SUBDIRECTORY, AttemptRow, MetricRow
from finestore.rl.strata import TaskEvaluationIdentity, TaskStrata
from finestore.schema import arrow_schema
from finestore.store import DataStore, Transaction
from fray.client import Client
from fray.local_backend import LocalClient
from fray.types import ResourceConfig
from marin.rollouts.evaluation import REUSED_FROM_RUN, primary_passed, run_identity
from rigging.filesystem.cluster_config import (
    StoreType,
    get_bucket_location,
    load_cluster_config,
    marin_temp_bucket,
    use_data_config,
)
from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rltypes.grading import GradeResult, GraderProcess, GraderSource, GradeVerdict, GradingFailure, Outcome
from rltypes.rollouts import ChatMessage as RolloutChatMessage
from rltypes.rollouts import ToolCall
from rltypes.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, Selection
from taskcompendium.evaluation.spec import EVALUATION_SCHEMA_VERSION, EvaluationProtocol
from taskcompendium.identity import canonical_sha256
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.evaluation.migrations.archive_backup import run_backup_prefix
from experiments.post_training.rl_scoring import answer_table_from_rollouts

logger = logging.getLogger(__name__)

MIGRATION_WRITER_ID = "zephyr-rollout-migration"
SUPERSEDED_BACKUP_KIND = "rollout-migration-superseded"
DEFAULT_MAX_WORKERS, DEFAULT_WORKER_CPU, DEFAULT_WORKER_RAM = 32, 2.0, "8g"

# Historical ("before") storage names retained locally so migration stays self-contained.
LEGACY_ATTEMPTS_TABLE = "evaluation_attempts"
LEGACY_SAMPLES_TABLE = "samples"
LEGACY_STEPS_TABLE = "steps"
LEGACY_ROLLOUTS_TABLE = "rollouts_v1"
LEGACY_EVALUATIONS_TABLE = "evaluations"
LEGACY_EVALUATION_TRACES_TABLE = "evaluation_traces"
LEGACY_FILTER_COLUMN = "filter"
LEGACY_TRIAL_ID_COLUMN = "trial_id"
LEGACY_SAMPLES_PREFIX, LEGACY_SAMPLES_SUFFIX = "samples_", ".parquet"

_KIND_MC, _KIND_AGENTIC = "multiple_choice", "agentic"
_ARCHIVE_URI_PREFIX = "finestore://"
_OBJECT_CHECKSUM_KEYS = ("md5Hash", "md5", "ETag", "etag", "checksum")
_SYSTEM_COLUMNS = frozenset(column.value for column in SystemColumns)
_HARBOR_EXTRA_RELPATHS = ("verifier/test-stdout.txt", "verifier/test-stderr.txt", "agent/sotopia-summary.json")
_HARBOR_ATTEMPT_RELPATH_RE = re.compile(r"^[^/]+/attempts/[0-9]{3,}$")
_LEGACY_EVAL_SUPERSEDED = (LEGACY_SAMPLES_TABLE, LEGACY_STEPS_TABLE, LEGACY_ROLLOUTS_TABLE)
_CURATED_SUPERSEDED = (LEGACY_ATTEMPTS_TABLE, *_LEGACY_EVAL_SUPERSEDED)
_RL_SUPERSEDED = (LEGACY_EVALUATIONS_TABLE, LEGACY_EVALUATION_TRACES_TABLE)
_LEGACY_STATUS_MAP = {"verified": Outcome.GRADED.value, "error": Outcome.INFRA_ERROR.value}
_EXTRA_LEGACY_OUTCOMES = {
    "ok": Outcome.GRADED,
    "pass": Outcome.GRADED,
    "passed": Outcome.GRADED,
    "fail": Outcome.GRADED,
    "failed": Outcome.GRADED,
    "scored": Outcome.GRADED,
    "timeout": Outcome.INFRA_ERROR,
    "exception": Outcome.INFRA_ERROR,
    "invalid": Outcome.INVALID_TASK,
    "ungraded": Outcome.UNAVAILABLE,
}
_RL_ANSWER_COLS = (
    "step",
    "task_id",
    "answer",
    "scored",
    "family",
    "aai_category",
    "source",
    "topic",
    "difficulty",
    "agentic",
    "response_token_count",
)


class MigrationValidationError(ValueError):
    """The migrated archive does not faithfully reproduce its legacy inputs."""


class MigrationKind(StrEnum):
    CURATED = "curated"
    LEGACY_EVAL = "legacy_eval"
    RL = "rl"
    ALL = "all"


class MigrationStatus(StrEnum):
    MIGRATED = "migrated"
    SKIPPED = "skipped"
    DRY_RUN = "dry_run"


@dataclass(frozen=True)
class LegacySampleFile:
    source: str
    relative_path: str
    size: int


@dataclass(frozen=True, order=True)
class StoragePartition:
    backend: str
    region_or_cluster: str

    @property
    def label(self) -> str:
        return f"{self.backend}:{self.region_or_cluster}"


@dataclass(frozen=True)
class ParityCheck:
    source_attempts: int
    target_attempts: int
    conversations: int
    non_empty_transcripts: int
    scores_matched: bool
    pass_fail_matched: bool


@dataclass(frozen=True)
class MigrationReport:
    kind: MigrationKind
    source_root: str
    target_root: str
    status: MigrationStatus
    attempts_written: int = 0
    conversations_written: int = 0
    artifacts_written: int = 0
    records_updated: int = 0
    backup_prefix: str | None = None
    parity: ParityCheck | None = None


@dataclass(frozen=True)
class MigrationTarget:
    kind: MigrationKind
    source_root: str
    target_root: str
    partition: StoragePartition
    record_updates: tuple[tuple[str, str], ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "source_root": self.source_root,
            "target_root": self.target_root,
            "record_updates": [list(pair) for pair in self.record_updates],
        }


# Local legacy helpers (table backups, loose parquets, legacy evidence decoding)


def copy_table(reader: ReadView, table: str, destination: str) -> int:
    """Copy a table's pinned metadata and shards to ``destination``; return objects copied."""
    if reader.table_metadata_path(table) is None:
        return 0
    dest = StoragePath(destination)
    dest.mkdirs()
    copied = 0
    meta_target = dest / "_schema.json"
    meta_bytes = reader.table_metadata(table).model_dump_json(indent=2).encode()
    if meta_target.exists():
        if meta_target.read_bytes() != meta_bytes:
            raise ValueError(f"existing table metadata backup does not match {table!r} at {reader.root}")
    else:
        meta_target.write_bytes(meta_bytes)
        copied += 1
    for shard in reader.list_shards(table):
        src = StoragePath(shard.path)
        dst, expected = dest / src.name, src.size()
        if not dst.exists():
            with src.open("rb") as rh, dst.open("wb") as wh:
                wh.write(rh.read())
            copied += 1
        if (written := dst.size()) != expected:
            raise OSError(f"copy of {src} is {written} bytes, expected {expected}")
    return copied


def legacy_sample_files(legacy_source: str) -> tuple[LegacySampleFile, ...]:
    """List legacy ``samples_*.parquet`` files beneath ``legacy_source``."""
    root = StoragePath(legacy_source)
    if not root.exists():
        raise FileNotFoundError(legacy_source)
    files: list[LegacySampleFile] = []
    for directory, _, names in root.walk():
        for name in names:
            if name.startswith(LEGACY_SAMPLES_PREFIX) and name.endswith(LEGACY_SAMPLES_SUFFIX):
                src = directory / name
                rel_root = (
                    dataclasses.replace(root, scheme=src.scheme, netloc=src.netloc, rooted=src.rooted)
                    if root.is_local and src.is_local
                    else root
                )
                files.append(LegacySampleFile(str(src), src.relative_to(rel_root), src.size()))
    return tuple(sorted(files, key=lambda item: item.source))


def archive_legacy_sample_files(
    results_path: str, archive_prefix: str, *, files: tuple[LegacySampleFile, ...] | None = None
) -> int:
    """Copy ``samples_*.parquet`` files to ``archive_prefix``, verify them, and delete the originals."""
    files = legacy_sample_files(results_path) if files is None else files
    if not files:
        return 0
    results, dest_root = StoragePath(results_path), StoragePath(archive_prefix)
    try:
        dest_root.relative_to(results)
    except ValueError:
        pass
    else:
        raise ValueError(f"legacy archive prefix {archive_prefix!r} must not be inside {results_path!r}")

    def _sig(info: Mapping[str, Any]) -> tuple[int, str | None, str | None]:
        size = int(info.get("size", 0))
        return next(
            ((size, k.lower(), str(v).strip('"')) for k in _OBJECT_CHECKSUM_KEYS if (v := info.get(k)) is not None),
            (size, None, None),
        )

    copied: list[tuple[StoragePath, StoragePath]] = []
    for item in files:
        src, dst = StoragePath(item.source), dest_root / item.relative_path
        if not ((src.is_local and dst.is_local) or src.scheme == dst.scheme):
            raise ValueError(f"cannot move legacy sample across storage backends: {src} -> {dst}")
        src_fs, src_path = url_to_fs(str(src))
        dst_fs, dst_path = url_to_fs(str(dst))
        dst.parent.mkdirs()
        src_fs.cp_file(src_path, dst_path)
        s_size, s_kind, s_sum = _sig(src_fs.info(src_path))
        d_size, d_kind, d_sum = _sig(dst_fs.info(dst_path))
        if s_size != d_size or (s_kind is not None and s_kind == d_kind and s_sum != d_sum):
            raise OSError(f"legacy sample copy verification failed: {src} -> {dst}")
        copied.append((src, dst))
    for src, dst in copied:
        src.rm()
        logger.info("archived legacy sample %s", dst)
    return len(copied)


def _conversation_from_legacy_evidence(raw: Mapping[str, Any]) -> RolloutConversation:
    """Decode either a canonical ``RolloutConversation`` dict or a legacy ``steps`` evidence dict."""
    if "steps" not in raw:
        return RolloutConversation.model_validate(raw)
    turns: dict[int, ModelGeneration] = {}
    for step in raw.get("steps") or ():
        idx = step["message_index"] if "message_index" in step else len(step["messages"]) - 1
        turn = _as_mapping(step.get("turn"))
        raw_usage, meta, raw_msg = (
            _as_mapping(turn.get("usage")),
            _as_mapping(turn.get("metadata")),
            _as_mapping(turn.get("message")),
        )
        raw_text, raw_lp = turn.get("text"), turn.get("logprobs")
        turns[idx] = ModelGeneration(
            prompt_token_ids=list(turn.get("prompt_token_ids") or ()),
            response_token_ids=list(turn.get("response_token_ids") or ()),
            request_options_json=rollout_json(step.get("request_options") or {}),
            logprobs=None if raw_lp is None else list(raw_lp),
            stop_reason=turn.get("stop_reason") or "",
            response_text=None if raw_text is None or raw_text == raw_msg.get("content") else raw_text,
            reasoning=turn.get("reasoning") if turn.get("reasoning") is not None else meta.get("reasoning"),
            refusal=turn.get("refusal") if turn.get("refusal") is not None else meta.get("refusal"),
            usage=(
                _token_usage(raw_usage.get("prompt_tokens"), raw_usage.get("completion_tokens")) if raw_usage else None
            ),
        )
    msgs = [rollout_message_from_dict(m, turns.get(i)) for i, m in enumerate(raw.get("messages") or ())]
    return RolloutConversation(attempt_id="", rollout_id="", conversation_index=0, messages=msgs)


# Storage locality and shared rollout helpers


@functools.cache
def _gcs_bucket_region(bucket: str) -> str:
    return get_bucket_location(bucket).lower()


@functools.cache
def _coreweave_bucket_regions() -> dict[str, str]:
    config = load_cluster_config("coreweave")
    mapping = {spec.name: region for region, spec in config.region_buckets.items()}
    cw = config.stores.get(StoreType.COREWEAVE)
    if cw is not None and cw.temp_bucket is not None:
        temp = cw.temp_bucket
        region = temp.signing_region.lower() if temp.signing_region else next(iter(config.region_buckets), "coreweave")
        mapping.setdefault(temp.name, region)
    return mapping


def resolve_partition(path: str) -> StoragePartition:
    """Resolve the storage ``(backend, region_or_cluster)`` partition for ``path``."""
    parsed = StoragePath(path)
    if parsed.is_local:
        return StoragePartition("local", "local")
    if parsed.scheme == "gs":
        if not parsed.bucket:
            raise ValueError(f"GCS path is missing a bucket: {path!r}")
        return StoragePartition("gcs", _gcs_bucket_region(parsed.bucket))
    if parsed.scheme == "s3":
        if not parsed.bucket:
            raise ValueError(f"S3 path is missing a bucket: {path!r}")
        if (region := _coreweave_bucket_regions().get(parsed.bucket)) is None:
            raise ValueError(f"S3 bucket {parsed.bucket!r} is not mapped in config/coreweave.yaml")
        return StoragePartition("coreweave", region)
    raise ValueError(f"Unsupported storage scheme for migration path: {path!r}")


def _require_same_partition(source: str, target: str) -> StoragePartition:
    src_part, dst_part = resolve_partition(source), resolve_partition(target)
    if src_part != dst_part:
        raise ValueError(
            f"Refusing cross-region migration: {source!r} ({src_part.label}) -> {target!r} ({dst_part.label})"
        )
    return src_part


def _open_read_view(root: str) -> ReadView | LegacyReadView | None:
    if not StoragePath(FineStoreLayout(root).archive_path).exists():
        return None
    try:
        return ReadView(root)
    except FormatVersionError as exc:
        if exc.found != LEGACY_READ_FORMAT_VERSION:
            raise
        return LegacyReadView(root)


def _has_canonical_rollouts(view: ReadView | LegacyReadView | None) -> bool:
    return isinstance(view, ReadView) and {ROLLOUT_ATTEMPTS_TABLE, ROLLOUT_CONVERSATIONS_TABLE} <= set(
        view.table_names()
    )


def _init_migration(source_root: str, target_root: str) -> tuple[str, str, bool, ReadView | LegacyReadView | None]:
    src, dst = str(StoragePath(source_root)), str(StoragePath(target_root))
    _require_same_partition(src, dst)
    return src, dst, src == dst, _open_read_view(src)


def _read_table_rows(view: ReadView | LegacyReadView, tables: set[str], name: str) -> list[dict[str, Any]]:
    return [_strip_sys(r) for r in view.iter_rows(name)] if name in tables else []


def _strip_sys(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in _SYSTEM_COLUMNS}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _loads_json(text: str | None) -> Any:
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _scores_close(left: float | None, right: float | None) -> bool:
    return (
        (left is None and right is None)
        if (left is None or right is None)
        else math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)
    )


def _coerce_outcome(raw: str | Outcome | None) -> Outcome:
    if isinstance(raw, Outcome):
        return raw
    if raw is None:
        return Outcome.UNAVAILABLE
    norm = _LEGACY_STATUS_MAP.get(raw.strip().lower(), raw.strip().lower())
    try:
        return Outcome(norm)
    except ValueError:
        if norm in _EXTRA_LEGACY_OUTCOMES:
            return _EXTRA_LEGACY_OUTCOMES[norm]
        raise ValueError(f"Unrecognized legacy outcome: {raw!r}") from None


def _finite_metrics(values: Mapping[str, Any] | Iterable[tuple[Any, Any]] | None) -> dict[str, float]:
    if not values:
        return {}
    items = values.items() if isinstance(values, Mapping) else values
    return {
        str(k): float(v) for k, v in items if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    }


def _token_usage(prompt_tokens: int | None, completion_tokens: int | None) -> RolloutTokenUsage | None:
    return (
        None
        if (prompt_tokens is None and completion_tokens is None)
        else RolloutTokenUsage(prompt_tokens=int(prompt_tokens or 0), completion_tokens=int(completion_tokens or 0))
    )


def _task_grade(status: Outcome, score: float | None, passed: bool | None, **kwargs: Any) -> RolloutGrade:
    verdict = GradeVerdict.NOT_REPORTED if passed is None else (GradeVerdict.PASS if passed else GradeVerdict.FAIL)
    return RolloutGrade(source=GraderSource.TASK_GRADING, status=status, score=score, verdict=verdict, **kwargs)


def _build_failure(
    raw_failure: Any, *, diagnostics: Any = None, fallback_exception: str | None = None
) -> RolloutFailure | None:
    extra = (
        diagnostics
        if isinstance(diagnostics, Mapping)
        else ({"failure_evidence": diagnostics} if diagnostics is not None else None)
    )
    if isinstance(raw_failure, Mapping):
        return rollout_failure(ErrorIdentity.model_validate(raw_failure), extra_diagnostics=extra)
    if not fallback_exception:
        return None
    return rollout_failure(
        ErrorIdentity(
            exception_type=fallback_exception,
            category=ErrorCategory.INFRASTRUCTURE,
            retry_disposition=RetryDisposition.TRANSIENT,
        ),
        extra_diagnostics=extra,
    )


def _grade_result_from_dict(raw_grade: Mapping[str, Any], *, fallback_status: Outcome) -> GradeResult:
    """Parse a legacy serialized ``GradeResult`` mapping into a typed ``GradeResult``."""
    reward = raw_grade.get("reward") if "reward" in raw_grade else raw_grade.get("score")
    raw_detail: Any = raw_grade.get("detail")
    raw_failure = raw_grade.get("failure")
    raw_process = raw_grade.get("process")
    raw_diag = raw_grade.get("diagnostics")
    score_min = raw_grade.get("score_min")
    score_max = raw_grade.get("score_max")
    setup_seconds = raw_grade.get("verifier_setup_seconds")
    return GradeResult(
        status=_coerce_outcome(raw_grade.get("status") or fallback_status),
        reward=None if reward is None else float(reward),
        error=raw_grade.get("error") if "error" in raw_grade else raw_grade.get("reason"),
        detail=dict(raw_detail) if isinstance(raw_detail, Mapping) else raw_detail,
        passed=raw_grade.get("passed"),
        diagnostics=dict(raw_diag) if isinstance(raw_diag, Mapping) else {},
        failure=GradingFailure(raw_failure) if raw_failure else None,
        score_min=0.0 if score_min is None else float(score_min),
        score_max=1.0 if score_max is None else float(score_max),
        verifier_setup_seconds=0.0 if setup_seconds is None else float(setup_seconds),
        duration_seconds=raw_grade.get("duration_seconds"),
        process=GraderProcess.model_validate(raw_process) if raw_process else None,
    )


def _single_conversation(attempt_id: str, rollout_id: str, messages: list[RolloutMessage]) -> RolloutConversation | None:
    return (
        RolloutConversation(attempt_id=attempt_id, rollout_id=rollout_id, conversation_index=0, messages=messages)
        if messages
        else None
    )


def _usage_from_conversations(conversations: Sequence[RolloutConversation]) -> RolloutTokenUsage | None:
    prompt_total = completion_total = 0
    found = False
    for conv in conversations:
        for entry in conv.generated_messages():
            if (gen := entry.generation) is None:
                continue
            if gen.usage is not None:
                prompt_total, completion_total, found = (
                    prompt_total + gen.usage.prompt_tokens,
                    completion_total + gen.usage.completion_tokens,
                    True,
                )
            elif gen.prompt_token_ids is not None or gen.response_token_ids is not None:
                prompt_total, completion_total, found = (
                    prompt_total + len(gen.prompt_token_ids or ()),
                    completion_total + len(gen.response_token_ids or ()),
                    True,
                )
    return RolloutTokenUsage(prompt_tokens=prompt_total, completion_tokens=completion_total) if found else None


def _extract_weights(detail: Any) -> dict[str, float] | None:
    raw = detail.get("metric_weights") if isinstance(detail, Mapping) else None
    return {str(k): float(v) for k, v in raw.items()} if isinstance(raw, Mapping) else None


def _scored_choices(sample: Mapping[str, Any], gold: set[int]) -> list[ScoredChoice]:
    raw_choices = sample["choices"]
    assert isinstance(raw_choices, list)
    sel = sample.get("model_choice")
    return [
        ScoredChoice(
            label=str(c["label"]),
            text=str(c["text"]),
            loglikelihood=c.get("loglikelihood"),
            is_greedy=c.get("is_greedy"),
            is_target=i in gold,
            is_selected=sel == i,
        )
        for i, c in enumerate(raw_choices)
    ]


def _messages_from_sample(
    sample: Mapping[str, Any], *, stop_reason: str | None = None, usage: RolloutTokenUsage | None = None
) -> list[RolloutMessage]:
    msgs: list[RolloutMessage] = []
    if (prompt_msgs := sample.get("prompt_messages")) is not None:
        msgs.extend(
            rollout_message(RolloutChatMessage(role=str(m.get("role") or "user"), content=m.get("content")))
            for m in prompt_msgs
            if isinstance(m, Mapping)
        )
    elif sample.get("prompt_text") is not None:
        msgs.append(rollout_message(RolloutChatMessage(role="user", content=str(sample["prompt_text"]))))
    if sample.get("output") is not None:
        msgs.append(
            rollout_message(
                RolloutChatMessage(role="assistant", content=str(sample["output"])),
                ModelGeneration(stop_reason=stop_reason, usage=usage),
            )
        )
    return msgs


def _extract_groups(item: Mapping[str, Any], sample: Mapping[str, Any]) -> dict[str, str] | None:
    raw = item.get("groups") or (_as_mapping(_loads_json(sample["doc"])).get("groups") if sample.get("doc") else None)
    return {str(k): str(v) for k, v in raw.items() if v is not None} or None if isinstance(raw, Mapping) else None


def _stage_and_replace(
    tx: Transaction, name: str, rows: Iterable[dict[str, Any]], *, metadata: TableMetadata, schema: pa.Schema
) -> None:
    staging = f"_staged_{name}_{uuid.uuid4().hex[:8]}"
    tx.create_table(staging, metadata=metadata, schema=schema).extend(rows)
    tx.rename_table(staging, name, on_conflict=TableNameConflict.REPLACE)


def _publish_migrated_root(
    kind: MigrationKind,
    source_root: str,
    target_root: str,
    *,
    attempts: Sequence[RolloutAttempt],
    conversations: Sequence[RolloutConversation],
    superseded_tables: Sequence[str],
    backup_prefix: str | None,
    source_sealed: bool,
    extra_verify: Callable[[ReadView, dict[tuple[str, str], RolloutAttempt]], None] | None = None,
    extra_tables: Sequence[tuple[str, Sequence[dict[str, Any]], TableMetadata, pa.Schema]] = (),
    extra_blobs: Mapping[str, bytes] | None = None,
    copy_blobs_from: tuple[ReadView | LegacyReadView, frozenset[str]] | None = None,
    ensure_source_v2: bool = True,
    artifacts_written: int = 0,
    parquet_files: tuple[LegacySampleFile, ...] = (),
) -> MigrationReport:
    """Write canonical rollout tables, verify parity, back up superseded tables, and preserve sealing."""
    in_place = source_root == target_root
    if (
        in_place
        and ensure_source_v2
        and StoragePath(FineStoreLayout(source_root).archive_path).exists()
        and archive_format_version(source_root) == LEGACY_READ_FORMAT_VERSION
    ):
        migrate(source_root)
    with DataStore.open(target_root, writer_id=MIGRATION_WRITER_ID) as store:
        with store.unbounded_transaction() as tx:
            _stage_and_replace(
                tx,
                ROLLOUT_ATTEMPTS_TABLE,
                (a.model_dump() for a in attempts),
                metadata=TableMetadata(primary_key=ROLLOUT_ATTEMPT_KEY, on_conflict=OnConflict.SUPERSEDE),
                schema=arrow_schema(RolloutAttempt),
            )
            _stage_and_replace(
                tx,
                ROLLOUT_CONVERSATIONS_TABLE,
                (c.model_dump() for c in conversations),
                metadata=TableMetadata(primary_key=ROLLOUT_CONVERSATION_KEY, on_conflict=OnConflict.SUPERSEDE),
                schema=arrow_schema(RolloutConversation),
            )
            for name, rows, meta, schema in extra_tables:
                if rows:
                    _stage_and_replace(tx, name, rows, metadata=meta, schema=schema)
            if copy_blobs_from is not None:
                reader, skip_names = copy_blobs_from
                if BlobTables.DESCRIPTORS in set(reader.table_names()):
                    for row in reader.iter_rows(BlobTables.DESCRIPTORS, columns=["name", "metadata_json"]):
                        bname = row["name"]
                        if bname not in skip_names and (payload := reader.read_blob(bname)) is not None:
                            tx.write_object(bname, payload, _loads_json(row.get("metadata_json")))
            for bname, content in (extra_blobs or {}).items():
                tx.write_object(bname, content)

    target_view = ReadView(target_root)
    if not _has_canonical_rollouts(target_view):
        raise MigrationValidationError(f"target archive {target_root!r} is missing canonical rollout tables")
    actual_attempts = list(read_rollout_attempts(target_view))
    if len(actual_attempts) != len(attempts):
        raise MigrationValidationError(
            f"attempt count mismatch in {target_root!r}: {len(attempts)} != {len(actual_attempts)}"
        )
    actual_by_key = {(a.attempt_id, a.rollout_id): a for a in actual_attempts}
    for exp in attempts:
        if (act := actual_by_key.get((exp.attempt_id, exp.rollout_id))) is None:
            raise MigrationValidationError(f"missing migrated rollout {exp.rollout_id!r} in {target_root!r}")
        if act.outcome.status != exp.outcome.status or act.passed != exp.passed:
            raise MigrationValidationError(f"outcome/passed mismatch for {exp.rollout_id!r} in {target_root!r}")
    conv_count = 0
    non_empty: set[tuple[str, str]] = set()
    for row in target_view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE):
        conv = RolloutConversation.model_validate(row)
        conv_count += 1
        if conv.messages:
            non_empty.add((conv.attempt_id, conv.rollout_id))
    if conv_count != len(conversations):
        raise MigrationValidationError(
            f"conversation count mismatch in {target_root!r}: {len(conversations)} != {conv_count}"
        )
    if missing := {(c.attempt_id, c.rollout_id) for c in conversations if c.messages} - non_empty:
        raise MigrationValidationError(f"lost non-empty transcript for {sorted(missing)[0][1]!r} in {target_root!r}")
    if extra_verify is not None:
        extra_verify(target_view, actual_by_key)
    parity = ParityCheck(
        len(attempts), len(actual_attempts), conv_count, len(non_empty & set(actual_by_key)), True, True
    )

    resolved_backup: str | None = None
    if in_place:
        reader = ReadView(source_root)
        present = [name for name in superseded_tables if name in set(reader.table_names())]
        if present or parquet_files:
            parsed = StoragePath(source_root)
            url = f"file://{parsed}" if parsed.is_local and not parsed.scheme else source_root
            destination = backup_prefix or run_backup_prefix(url, SUPERSEDED_BACKUP_KIND)
            for name in present:
                copy_table(reader, name, prefix_join(destination, name))
            if present:
                with DataStore.open(source_root, writer_id=MIGRATION_WRITER_ID) as store:
                    with store.unbounded_transaction() as tx:
                        for name in present:
                            tx.drop_table(name)
            if parquet_files:
                archive_legacy_sample_files(
                    source_root, prefix_join(destination, "legacy_parquets"), files=parquet_files
                )
            resolved_backup = destination
    require_rollout_storage(ReadView(target_root))
    if source_sealed:
        with DataStore.open(target_root, writer_id=MIGRATION_WRITER_ID) as store:
            store.seal()
    return MigrationReport(
        kind,
        source_root,
        target_root,
        MigrationStatus.MIGRATED,
        len(attempts),
        len(conversations),
        artifacts_written,
        0,
        resolved_backup,
        parity,
    )


# 1. Curated evaluation root migration


def _curated_grades(
    attempt: Mapping[str, Any],
    *,
    protocol: EvaluationProtocol,
    sample: Mapping[str, Any],
    raw_blob: Mapping[str, Any],
    raw_convs: Sequence[Any],
    raw_grade: Mapping[str, Any] | None,
    metrics_dict: Mapping[str, float],
    outcome_status: Outcome,
    is_likelihood: bool,
) -> list[RolloutGrade]:
    s_grade = _as_mapping(sample.get("grading")) if sample.get("grading") is not None else None
    if is_likelihood:
        score = metrics_dict.get(protocol.primary_metric, s_grade.get("score") if s_grade else None)
        detail = (
            raw_blob.get("scores")
            if raw_blob.get("scores") is not None
            else (_loads_json(s_grade.get("detail")) if s_grade else None)
        )
        return [
            _task_grade(
                outcome_status,
                score,
                primary_passed(protocol, score),
                reason=attempt.get("error") or raw_blob.get("error"),
                method="taskcompendium:likelihood",
                metric=protocol.primary_metric,
                detail_json=rollout_json(detail) if detail is not None else None,
            )
        ]
    if raw_grade is not None:
        grade = _grade_result_from_dict(raw_grade, fallback_status=outcome_status)
        g_detail = grade.detail
        extracted: Any = g_detail.get("extracted") if isinstance(g_detail, Mapping) else None
        if extracted is None:
            extracted = sample.get("extracted")
        if extracted is not None and not isinstance(extracted, str):
            extracted = json.dumps(extracted, allow_nan=False)
        extra_diag: dict[str, Any] = {}
        steps = _as_mapping(raw_convs[0]).get("steps") or () if len(raw_convs) == 1 else ()
        meta = _as_mapping(_as_mapping(steps[0]).get("turn")).get("metadata") or {} if len(steps) == 1 else {}
        if (
            raw_msg := (
                raw_blob.get("evaluation_raw_message")
                if raw_blob.get("evaluation_raw_message") is not None
                else meta.get("evaluation_raw_message")
            )
        ) is not None:
            extra_diag["evaluation_raw_message"] = raw_msg
        if (req_sha := raw_blob.get("evaluation_request_sha256") or meta.get("evaluation_request_sha256")) is not None:
            extra_diag["evaluation_request_sha256"] = req_sha
        elif (rec_req := raw_blob.get("evaluation_request") or meta.get("evaluation_request")) is not None:
            extra_diag["evaluation_request_sha256"] = canonical_sha256(rec_req)
        if raw_blob.get("reused_response_from_retry") is not None:
            extra_diag["reused_response_from_retry"] = raw_blob["reused_response_from_retry"]
        method = (
            str(s_grade["method"])
            if s_grade and s_grade.get("method")
            else f"taskcompendium:{_as_mapping(_as_mapping(raw_blob.get('task')).get('grader')).get('kind', 'grader')}"
        )
        return [
            rollout_grade(
                grade,
                GraderSource.TASK_GRADING,
                method=method,
                metric=protocol.primary_metric,
                extracted=extracted,
                metric_weights=_extract_weights(g_detail),
                extra_diagnostics=extra_diag or None,
            )
        ]
    if s_grade is not None:
        detail = _loads_json(s_grade.get("detail"))
        if isinstance(detail, dict) and isinstance(detail.get("detail"), dict):
            detail = detail["detail"]
        return [
            _task_grade(
                outcome_status,
                s_grade.get("score"),
                s_grade["passed"] if s_grade.get("passed") is not None else sample.get("correct"),
                reason=attempt.get("error"),
                method=s_grade.get("method"),
                metric=s_grade.get("metric") or protocol.primary_metric,
                filter=s_grade.get("filter"),
                extracted=sample.get("extracted"),
                metric_weights=_extract_weights(detail),
                detail_json=None if detail is None else rollout_json(detail),
            )
        ]
    return []


def _convert_curated_attempt(
    attempt: Mapping[str, Any],
    *,
    attempt_id: str,
    protocol: EvaluationProtocol,
    sample: Mapping[str, Any],
    raw_blob: Mapping[str, Any],
    source_ordinal: int | None,
) -> tuple[RolloutAttempt, list[RolloutConversation]]:
    dataset, source_row, task_id = str(attempt["dataset"]), str(attempt["source_row"]), str(attempt["task_id"])
    trial, retry = int(attempt["trial"]), int(attempt["retry"])
    rid = f"{dataset}/{source_row}/{trial}/{retry}"
    item = _as_mapping(raw_blob.get("item"))
    operation = _as_mapping(item.get("operation"))
    raw_convs: list[Any] = raw_blob["conversations"] if isinstance(raw_blob.get("conversations"), list) else []
    raw_grade = raw_blob["grade"] if isinstance(raw_blob.get("grade"), Mapping) else None

    is_likelihood = (
        ("scores" in raw_blob and "conversations" not in raw_blob)
        or protocol.operation in ("choice_likelihood", "continuation_likelihood")
        or sample.get("kind") == _KIND_MC
    )
    if is_likelihood:
        harness = "likelihood"
    elif operation.get("kind") == "agent_episode" or protocol.operation == "agent_episode":
        harness = str(_as_mapping(operation.get("harness")).get("kind") or "agent_episode")
    else:
        harness = "exact_chat"

    outcome_status = _coerce_outcome(attempt.get("outcome") or raw_blob.get("outcome"))
    raw_stop = attempt.get("stop_reason") if attempt.get("stop_reason") is not None else raw_blob.get("stop_reason")
    stop_reason = str(raw_stop) if raw_stop is not None else None
    explicit_usage = _token_usage(attempt.get("prompt_tokens"), attempt.get("completion_tokens"))

    if raw_convs:
        conversations = [
            _conversation_from_legacy_evidence(raw).model_copy(
                update={"attempt_id": attempt_id, "rollout_id": rid, "conversation_index": i}
            )
            for i, raw in enumerate(raw_convs)
        ]
    else:
        if is_likelihood:
            reqs = operation.get("requests")
            req = _as_mapping(reqs[0]) if isinstance(reqs, list) and reqs else _as_mapping(operation.get("request"))
            ctx = req.get("context") if req.get("context") is not None else sample.get("prompt_text")
            msgs = [rollout_message(RolloutChatMessage(role="user", content=str(ctx)))] if ctx is not None else []
        else:
            msgs = _messages_from_sample(sample, stop_reason=stop_reason, usage=explicit_usage) if sample else []
        conversations = [c] if (c := _single_conversation(attempt_id, rid, msgs)) is not None else []

    metrics_dict = _finite_metrics(sample.get("metrics"))
    if not metrics_dict and raw_grade is not None:
        g_detail = _as_mapping(raw_grade.get("detail"))
        if isinstance(g_detail.get("metrics"), Mapping):
            metrics_dict = _finite_metrics(g_detail["metrics"])
        elif raw_grade.get("reward") is not None and len(protocol.metrics) == 1:
            metrics_dict = _finite_metrics({protocol.primary_metric: raw_grade["reward"]})

    choices: list[ScoredChoice] | None = None
    target_text = sample.get("target_text")
    if is_likelihood:
        gold = set(operation.get("gold") or ()) or (
            {int(sample["target_choice"])} if sample.get("target_choice") is not None else set()
        )
        if sample.get("choices") is not None:
            choices = _scored_choices(sample, gold)
        elif isinstance(operation.get("choices"), list):
            s_list: list[Any] = raw_blob["scores"] if isinstance(raw_blob.get("scores"), list) else []
            sel_idx = (
                max(range(len(s_list)), key=lambda i: s_list[i]["loglikelihood"])
                if outcome_status is Outcome.GRADED and s_list
                else None
            )
            choices = [
                ScoredChoice(
                    label=str(i),
                    text=str(txt),
                    loglikelihood=s_list[i].get("loglikelihood") if i < len(s_list) else None,
                    is_greedy=s_list[i].get("is_greedy") if i < len(s_list) else None,
                    is_target=i in gold,
                    is_selected=sel_idx == i,
                )
                for i, txt in enumerate(operation["choices"])
            ]
        if target_text is None and (cont := _as_mapping(operation.get("request")).get("continuation")) is not None:
            target_text = str(cont)

    grades = _curated_grades(
        attempt,
        protocol=protocol,
        sample=sample,
        raw_blob=raw_blob,
        raw_convs=raw_convs,
        raw_grade=raw_grade,
        metrics_dict=metrics_dict,
        outcome_status=outcome_status,
        is_likelihood=is_likelihood,
    )
    primary_score = metrics_dict.get(protocol.primary_metric, grades[0].score if grades else None)
    grade_passed = (
        None if not grades or grades[0].verdict is GradeVerdict.NOT_REPORTED else grades[0].verdict is GradeVerdict.PASS
    )
    raw_reused = raw_blob.get(REUSED_FROM_RUN) or next(
        (
            meta[REUSED_FROM_RUN]
            for conv in raw_convs
            for step in _as_mapping(conv).get("steps") or ()
            if REUSED_FROM_RUN in (meta := _as_mapping(_as_mapping(step).get("turn")).get("metadata") or {})
        ),
        None,
    )
    fallback_exc = (
        ("LikelihoodTransportError" if is_likelihood else "EvaluationError")
        if raw_blob.get("failure_evidence") is not None and outcome_status is Outcome.INFRA_ERROR
        else None
    )
    return (
        RolloutAttempt(
            schema_version=2,
            attempt_id=attempt_id,
            rollout_id=rid,
            phase="eval",
            evaluation=protocol.benchmark,
            evaluation_step=EVAL_ONLY_STEP,
            group_id=f"{dataset}:{source_row}",
            repetition_index=trial,
            retry_index=retry,
            seed=attempt.get("seed"),
            task_id=task_id,
            native_uid=source_row,
            groups=_extract_groups(item, sample),
            harness=harness,
            input_row=TaskInputRow(
                uri=dataset,
                index=item.get("source_ordinal") if item.get("source_ordinal") is not None else source_ordinal,
                identity=source_row,
            ),
            sampling_json=rollout_json(raw_blob["options"]) if raw_blob.get("options") is not None else None,
            stop_reason=stop_reason,
            usage=explicit_usage or _usage_from_conversations(conversations),
            grades=grades,
            outcome=RolloutOutcome(
                status=outcome_status,
                reward=primary_score,
                reason=attempt.get("error") or (grades[0].reason if grades else None),
            ),
            passed=primary_passed(protocol, primary_score, grade_passed),
            target_text=target_text,
            choices=choices,
            failure=_build_failure(
                raw_blob.get("failure"), diagnostics=raw_blob.get("failure_evidence"), fallback_exception=fallback_exc
            ),
            reused_from=rollout_json(raw_reused) if raw_reused is not None else None,
            metrics=[RolloutMetric(name=k, value=v) for k, v in metrics_dict.items()],
        ),
        conversations,
    )


def _curated_scores_from_trials(
    view: ReadView | LegacyReadView,
    run_doc: Mapping[str, Any],
    trials: dict[tuple[str, str, int], _TrialOutcome],
) -> dict[str, tuple[TaskCoverage, dict[str, float]]]:
    selected: defaultdict[str, set[str]] = defaultdict(set)
    for row in view.iter_rows(SELECTIONS_TABLE):
        if row.get("status") == "selected":
            selected[str(row["dataset"])].add(str(row["source_row"]))
    by_bench: defaultdict[str, list[tuple[Mapping[str, Any], EvaluationProtocol]]] = defaultdict(list)
    for entry in run_doc.get("datasets", ()):
        proto = EvaluationProtocol.model_validate(upgraded_protocol(entry["protocol"]))
        by_bench[proto.benchmark].append((entry, proto))

    results: dict[str, tuple[TaskCoverage, dict[str, float]]] = {}
    for name, entries in by_bench.items():
        proto, datasets = entries[0][1], [str(e["dataset"]) for e, _ in entries]
        primary = next(m for m in proto.metrics if m.name == proto.primary_metric)
        bench_trials = [t for t in trials.values() if t.dataset in datasets]
        errors: defaultdict[str, int] = defaultdict(int)
        scored = correct = 0
        for t in bench_trials:
            if t.outcome not in SCORED_OUTCOMES:
                errors[t.outcome or "unfinished"] += 1
            elif (val := t.metrics.get(primary.name, t.primary_score)) is None:
                errors["ungraded"] += 1
            else:
                scored, correct = scored + 1, correct + int(val == 1)
        attempted = sum(len(selected[str(e["dataset"])]) * p.trials.count for e, p in entries)
        errors["unfinished"] += max(0, attempted - len(bench_trials))
        cov = TaskCoverage(
            n_benchmark=sum(int(e["manifest"]["rows"]) * p.trials.count for e, p in entries),
            n_attempted=attempted,
            n_scored=scored,
            n_correct=correct if primary.kind == "binary" else None,
            errors={k: v for k, v in errors.items() if v},
        )
        results[name] = (cov, _benchmark_summary(proto, datasets, trials, view.root))
    return results


def _legacy_curated_scores(
    source_view: ReadView | LegacyReadView, run_doc: Mapping[str, Any]
) -> dict[str, tuple[TaskCoverage, dict[str, float]]] | None:
    """Compute pre-migration benchmark coverage & metrics directly from legacy tables for parity."""
    tables = set(source_view.table_names())
    if SELECTIONS_TABLE not in tables:
        return None
    if (
        ROLLOUT_ATTEMPTS_TABLE in tables
        and not (tables & set(_CURATED_SUPERSEDED))
        and isinstance(source_view, ReadView)
    ):
        return {name: (s.coverage, s.metrics) for name, s in benchmark_scores(source_view).items()}
    if LEGACY_ATTEMPTS_TABLE not in tables:
        return None

    latest: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in source_view.iter_rows(LEGACY_ATTEMPTS_TABLE):
        if row.get("phase") == "finished":
            key = (str(row["dataset"]), str(row["source_row"]), int(row["trial"]))
            if key not in latest or int(row["retry"]) > int(latest[key]["retry"]):
                latest[key] = dict(row)

    terminal_keys = {(f"{r['dataset']}/{r['trial']}/{r['retry']}", r["task_id"]) for r in latest.values()}
    samples = (
        {
            sk: {**_strip_sys(r), "metrics": _finite_metrics(r.get("metrics"))}
            for r in source_view.iter_rows(LEGACY_SAMPLES_TABLE)
            if (sk := (str(r.get(LEGACY_TRIAL_ID_COLUMN) or ""), str(r["doc_id"]))) in terminal_keys
        }
        if LEGACY_SAMPLES_TABLE in tables
        else {}
    )
    trials: dict[tuple[str, str, int], _TrialOutcome] = {}
    for key, att in latest.items():
        s = samples.get((f"{att['dataset']}/{att['trial']}/{att['retry']}", att["task_id"]), {})
        grading = _as_mapping(s.get("grading"))
        detail = _loads_json(grading.get("detail"))
        if isinstance(detail, Mapping) and isinstance(detail.get("detail"), Mapping):
            detail = detail["detail"]
        trials[key] = _TrialOutcome(
            dataset=key[0],
            source_row=key[1],
            trial=key[2],
            outcome=att.get("outcome"),
            stop_reason=att.get("stop_reason"),
            metrics=dict(s.get("metrics") or {}),
            primary_score=grading.get("score"),
            metric_weights=_extract_weights(detail) or {},
            groups=dict(_as_mapping(_loads_json(s.get("doc"))).get("groups") or {}),
        )

    return _curated_scores_from_trials(source_view, run_doc, trials)


def migrate_curated_eval_root(
    source_root: str, target_root: str, *, backup_prefix: str | None = None
) -> MigrationReport:
    """Migrate a curated evaluation FineStore root into canonical rollout tables."""
    src, dst, in_place, source_view = _init_migration(source_root, target_root)
    if source_view is None:
        raise FileNotFoundError(f"No FineStore archive found at {src!r}")
    if (raw_run := source_view.read_blob(RUN_OBJECT)) is None:
        raise ValueError(f"Curated evaluation root {src!r} is missing {RUN_OBJECT}")

    source_tables = set(source_view.table_names())
    run_doc = json.loads(raw_run)
    upgraded_datasets = [
        {**e, "protocol": upgraded_protocol(e["protocol"])} if "protocol" in e else dict(e)
        for e in run_doc.get("datasets", ())
    ]
    run_upgraded = upgraded_datasets != list(run_doc.get("datasets", ()))
    upgraded_run = {**run_doc, "datasets": upgraded_datasets}

    if in_place:
        if _has_canonical_rollouts(source_view) and LEGACY_ATTEMPTS_TABLE not in source_tables and not run_upgraded:
            return MigrationReport(MigrationKind.CURATED, src, dst, MigrationStatus.SKIPPED)
    else:
        tv = _open_read_view(dst)
        if _has_canonical_rollouts(tv) and tv is not None and tv.read_blob(RUN_OBJECT) is not None:
            return MigrationReport(MigrationKind.CURATED, src, dst, MigrationStatus.SKIPPED)

    source_sealed = source_view.is_sealed()
    expected_scores = _legacy_curated_scores(source_view, upgraded_run)
    selection_rows = _read_table_rows(source_view, source_tables, SELECTIONS_TABLE)
    selection_ordinal = {(r["dataset"], r["source_row"]): r["source_ordinal"] for r in selection_rows}

    attempts: list[RolloutAttempt] = []
    conversations: list[RolloutConversation] = []
    if (
        ROLLOUT_ATTEMPTS_TABLE in source_tables
        and LEGACY_ATTEMPTS_TABLE not in source_tables
        and isinstance(source_view, ReadView)
    ):
        attempts = list(read_rollout_attempts(source_view))
        if ROLLOUT_CONVERSATIONS_TABLE in source_tables:
            conversations = [
                RolloutConversation.model_validate(r) for r in source_view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE)
            ]
    else:
        protocols = {
            e["dataset"]: EvaluationProtocol.model_validate(e["protocol"]) for e in upgraded_run.get("datasets", ())
        }
        samples_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        if LEGACY_SAMPLES_TABLE in source_tables and (tbl := source_view.scan(LEGACY_SAMPLES_TABLE)) is not None:
            for row in tbl.to_pylist(maps_as_pydicts="strict"):
                s = {**_strip_sys(row), "metrics": _finite_metrics(row.get("metrics"))}
                samples_by_key[(str(s.get(LEGACY_TRIAL_ID_COLUMN) or ""), str(s["doc_id"]))] = s
        attempt_id = run_identity(upgraded_run) if "config" in upgraded_run else canonical_sha256(upgraded_run)
        if LEGACY_ATTEMPTS_TABLE in source_tables:
            for row in source_view.iter_rows(LEGACY_ATTEMPTS_TABLE):
                if row.get("phase") != "finished":
                    continue
                blob = source_view.read_blob(row["result_blob"]) if row.get("result_blob") else None
                att, convs = _convert_curated_attempt(
                    row,
                    attempt_id=attempt_id,
                    protocol=protocols[row["dataset"]],
                    sample=samples_by_key.get(
                        (f"{row['dataset']}/{row['trial']}/{row['retry']}", str(row["task_id"])), {}
                    ),
                    raw_blob=json.loads(blob) if blob is not None else {},
                    source_ordinal=selection_ordinal.get((row["dataset"], row["source_row"])),
                )
                attempts.append(att)
                conversations.extend(convs)

    def _verify_curated(target_view: ReadView, actual_by_key: dict[tuple[str, str], RolloutAttempt]) -> None:
        if (post_run := target_view.read_blob(RUN_OBJECT)) is None:
            raise MigrationValidationError(f"target curated archive {dst!r} is missing {RUN_OBJECT}")
        post_run_doc = json.loads(post_run)
        for entry in post_run_doc.get("datasets", ()):
            proto = entry.get("protocol") or {}
            if (
                proto.get("schema_version", EVALUATION_SCHEMA_VERSION) < EVALUATION_SCHEMA_VERSION
                or "expected_population" in proto
            ):
                raise MigrationValidationError(f"target curated archive {dst!r} has un-upgraded protocol")
        if expected_scores is not None:
            if set(target_view.table_names()) & set(_CURATED_SUPERSEDED):
                # In-place verification runs before superseded tables are dropped.
                latest_trials = {
                    (a.input_row.uri, a.input_row.identity, a.repetition_index): _TrialOutcome(
                        dataset=a.input_row.uri,
                        source_row=a.input_row.identity,
                        trial=a.repetition_index,
                        outcome=a.outcome.status.value,
                        stop_reason=a.stop_reason,
                        metrics={metric.name: metric.value for metric in a.metrics},
                        primary_score=a.outcome.reward,
                        metric_weights=_rollout_metric_weights(a),
                        groups=dict(a.groups or {}),
                    )
                    for a in select_latest_attempts(actual_by_key.values())
                    if a.input_row is not None and a.input_row.identity is not None
                }
                target_scores = _curated_scores_from_trials(target_view, post_run_doc, latest_trials)
            else:
                target_scores = {name: (s.coverage, s.metrics) for name, s in benchmark_scores(target_view).items()}
            if set(expected_scores) != set(target_scores):
                raise MigrationValidationError(f"benchmark set mismatch in {dst!r}")
            for name, (exp_cov, exp_metrics) in expected_scores.items():
                act_cov, act_metrics = target_scores[name]
                if act_cov != exp_cov or set(act_metrics) != set(exp_metrics):
                    raise MigrationValidationError(f"score metadata mismatch for {name!r} in {dst!r}")
                for m_name, exp_val in exp_metrics.items():
                    if not _scores_close(exp_val, act_metrics[m_name]):
                        raise MigrationValidationError(
                            f"metric {name}.{m_name} mismatch: {exp_val} != {act_metrics[m_name]}"
                        )

    sel_meta = TableMetadata(primary_key=("dataset", "source_row"), schema_version=1)
    return _publish_migrated_root(
        MigrationKind.CURATED,
        src,
        dst,
        attempts=attempts,
        conversations=conversations,
        superseded_tables=_CURATED_SUPERSEDED,
        backup_prefix=backup_prefix,
        source_sealed=source_sealed,
        extra_tables=() if in_place else ((SELECTIONS_TABLE, selection_rows, sel_meta, arrow_schema(Selection)),),
        copy_blobs_from=None if in_place else (source_view, frozenset({RUN_OBJECT})),
        extra_blobs={RUN_OBJECT: json.dumps(upgraded_run, allow_nan=False).encode()},
        extra_verify=_verify_curated,
    )


# 2. Legacy eval root migration (lm-eval / Evalchemy / Harbor)


def _conversation_from_atif(
    trajectory: Mapping[str, Any], *, attempt_id: str, rollout_id: str
) -> tuple[RolloutConversation, RolloutTokenUsage | None]:
    msgs: list[RolloutMessage] = []
    for step in trajectory.get("steps") or ():
        if not isinstance(step, Mapping):
            continue
        source, content = str(step.get("source") or "user"), step.get("message")
        if source not in ("agent", "assistant"):
            msgs.append(rollout_message(RolloutChatMessage(role=source, content=content)))
            continue
        tool_calls = tuple(
            ToolCall(
                id=str(c.get("tool_call_id") or c.get("id") or f"call-{i}"),
                name=str(c.get("function_name") or c.get("name") or ""),
                arguments=c.get("arguments") if c.get("arguments") is not None else {},
            )
            for i, c in enumerate(step.get("tool_calls") or ())
            if isinstance(c, Mapping)
        )
        m, ann = _as_mapping(step.get("metrics")), _as_mapping(step.get("annotations"))
        reasoning = str(step["reasoning_content"]) if step.get("reasoning_content") is not None else None
        gen = ModelGeneration(
            prompt_token_ids=list(m["prompt_token_ids"]) if m.get("prompt_token_ids") is not None else None,
            response_token_ids=list(m["completion_token_ids"]) if m.get("completion_token_ids") is not None else None,
            logprobs=list(m["logprobs"]) if m.get("logprobs") is not None else None,
            stop_reason=str(ann["stop_reason"]) if ann.get("stop_reason") else None,
            reasoning=reasoning,
            model=str(step["model_name"]) if step.get("model_name") is not None else None,
            cost_usd=float(m["cost_usd"]) if m.get("cost_usd") is not None else None,
            usage=_token_usage(m.get("prompt_tokens"), m.get("completion_tokens")),
        )
        msgs.append(
            rollout_message(
                RolloutChatMessage(
                    role="assistant", content=content, reasoning_content=reasoning, tool_calls=tool_calls or None
                ),
                gen,
            )
        )
        for obs in _as_mapping(step.get("observation")).get("results") or ():
            if isinstance(obs, Mapping):
                msgs.append(
                    rollout_message(
                        RolloutChatMessage(
                            role="tool",
                            content=obs.get("content"),
                            tool_call_id=str(obs["source_call_id"]) if obs.get("source_call_id") is not None else None,
                        )
                    )
                )
    conv = RolloutConversation(attempt_id=attempt_id, rollout_id=rollout_id, conversation_index=0, messages=msgs)
    usage = _usage_from_conversations([conv])
    if usage is None:
        final = _as_mapping(trajectory.get("final_metrics"))
        usage = _token_usage(final.get("total_prompt_tokens"), final.get("total_completion_tokens"))
    return conv, usage


def _collect_harbor_artifacts(
    source_root: str,
    trial_id: str,
    trajectory_uri: str | None,
    *,
    attempt_id: str,
    rollout_id: str,
    raw_trajectory: bytes | None,
) -> tuple[list[RolloutArtifact], dict[str, bytes]]:
    attempt_dir: StoragePath | None = None
    if trial_id and (jobs_dir := StoragePath(source_root) / "harbor_jobs").isdir():
        candidates = []
        for job in jobs_dir.ls():
            t_dir = job / trial_id
            if (res_file := t_dir / "result.json").exists():
                sel = json.loads(res_file.read_text()).get("trial_relpath")
                if isinstance(sel, str) and _HARBOR_ATTEMPT_RELPATH_RE.fullmatch(sel):
                    candidates.append(job / sel)
            elif t_dir.isdir():
                candidates.append(t_dir)
        if len(candidates) == 1:
            attempt_dir = candidates[0]
    if attempt_dir is None and trajectory_uri and not trajectory_uri.startswith(_ARCHIVE_URI_PREFIX):
        tp = StoragePath(trajectory_uri)
        if tp.name == "trajectory.json" and tp.parent.name == "agent":
            attempt_dir = tp.parent.parent

    files: list[tuple[str, bytes]] = [("agent/trajectory.json", raw_trajectory)] if raw_trajectory is not None else []
    if attempt_dir is not None:
        files.extend((rel, fp.read_bytes()) for rel in _HARBOR_EXTRA_RELPATHS if (fp := attempt_dir / rel).exists())
    artifacts, blobs = [], {}
    for rel, data in files:
        blob_name = f"rollout-artifacts/{attempt_id}/{rollout_id}/{rel}"
        blobs[blob_name] = data
        artifacts.append(
            RolloutArtifact(path=rel, uri=build_uri(BlobTables.DESCRIPTORS, blob_name), size_bytes=len(data))
        )
    return artifacts, blobs


def _read_legacy_eval_samples(
    source_root: str, source_view: ReadView | LegacyReadView | None
) -> tuple[list[tuple[dict[str, Any], str, str]], tuple[LegacySampleFile, ...]]:
    def _trial_from_uri(s: Mapping[str, Any]) -> str:
        uri = s.get("trajectory_uri")
        if s.get("kind") != _KIND_AGENTIC or not uri or str(uri).startswith(_ARCHIVE_URI_PREFIX):
            return ""
        segs = urlsplit(str(uri)).path.split("/")
        if len(segs) >= 3 and segs[-2:] == ["agent", "trajectory.json"]:
            return segs[-3]
        return (
            segs[-1].removesuffix(".json")
            if len(segs) >= 2 and segs[-2] == "trajectories" and segs[-1].endswith(".json")
            else ""
        )

    def _unpack(raw_rows: Iterable[Mapping[str, Any]]) -> list[tuple[dict[str, Any], str, str]]:
        return [
            (
                s := {**_strip_sys(r), "metrics": _finite_metrics(r.get("metrics"))},
                str(s.get(LEGACY_TRIAL_ID_COLUMN) or "") or _trial_from_uri(s),
                str(s.get(LEGACY_FILTER_COLUMN) or _as_mapping(s.get("grading")).get("filter") or ""),
            )
            for r in raw_rows
        ]

    if source_view is not None and LEGACY_SAMPLES_TABLE in set(source_view.table_names()):
        tbl = source_view.scan(LEGACY_SAMPLES_TABLE)
        return (_unpack(tbl.to_pylist(maps_as_pydicts="strict")) if tbl is not None else []), ()
    parquets = legacy_sample_files(source_root)
    rows: list[tuple[dict[str, Any], str, str]] = []
    for item in parquets:
        with StoragePath(item.source).open("rb") as h:
            rows.extend(_unpack(pq.read_table(h).to_pylist()))
    return rows, parquets


def _grade_from_legacy_sample(sample: Mapping[str, Any], filter_name: str) -> RolloutGrade:
    g = _as_mapping(sample.get("grading")) if sample.get("grading") is not None else None
    g_metric, g_score = (g.get("metric"), g.get("score")) if g else (None, None)
    metrics = sample.get("metrics") or {}
    if g_score is None and metrics:
        g_score = metrics[g_metric] if g_metric and g_metric in metrics else next(iter(metrics.values()))
    passed = g["passed"] if (g and g.get("passed") is not None) else sample.get("correct")
    detail = g.get("detail") if g else None
    method = (
        str(g["method"])
        if g and g.get("method")
        else ("harbor:verifier" if sample.get("kind") == _KIND_AGENTIC else "lm-eval:default")
    )
    return _task_grade(
        Outcome.GRADED if (g_score is not None or passed is not None) else Outcome.UNAVAILABLE,
        g_score,
        passed,
        method=method,
        metric=g_metric,
        filter=(g.get("filter") if g and g.get("filter") else None) or (filter_name or None),
        extracted=sample.get("extracted"),
        detail_json=detail if (detail and detail != "{}") else None,
    )


def migrate_legacy_eval_root(source_root: str, target_root: str, *, backup_prefix: str | None = None) -> MigrationReport:
    """Migrate a historical lm-eval / Evalchemy / Harbor root into canonical rollout tables."""
    src, dst, in_place, source_view = _init_migration(source_root, target_root)
    source_tables = set(source_view.table_names()) if source_view is not None else set()

    if in_place:
        has_parquets = bool(legacy_sample_files(src)) if StoragePath(src).exists() else False
        if _has_canonical_rollouts(source_view) and LEGACY_SAMPLES_TABLE not in source_tables and not has_parquets:
            return MigrationReport(MigrationKind.LEGACY_EVAL, src, dst, MigrationStatus.SKIPPED)
    elif _has_canonical_rollouts(_open_read_view(dst)):
        return MigrationReport(MigrationKind.LEGACY_EVAL, src, dst, MigrationStatus.SKIPPED)

    source_rows, parquet_files = _read_legacy_eval_samples(src, source_view)
    if not source_rows:
        return MigrationReport(MigrationKind.LEGACY_EVAL, src, dst, MigrationStatus.SKIPPED)

    source_sealed = source_view.is_sealed() if source_view is not None else True
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    trials_by_doc: dict[tuple[str, str], set[str]] = defaultdict(set)
    for sample, tid, flt in source_rows:
        task, doc_id = str(sample["task"]), str(sample["doc_id"])
        grouped[(task, doc_id, tid)][flt] = sample
        trials_by_doc[(task, doc_id)].add(tid)

    attempt_id = f"legacy-{hashlib.sha256(src.encode()).hexdigest()[:16]}"
    attempts: list[RolloutAttempt] = []
    conversations: list[RolloutConversation] = []
    all_blobs: dict[str, bytes] = {}

    for (task, doc_id, tid), by_filter in sorted(grouped.items()):
        non_empty = sorted(f for f in by_filter if f)
        chosen = (
            (primary_filter(non_empty) or non_empty[0]) if len(non_empty) > 1 else (non_empty[0] if non_empty else "")
        )
        ordered = [chosen, *(f for f in sorted(by_filter) if f != chosen)]
        rep = by_filter[chosen]

        ordinals = {t: i for i, t in enumerate(sorted(trials_by_doc[(task, doc_id)]))}
        rep_index = int(tid) if tid.isdigit() else ordinals[tid]
        rid = f"{task}/{doc_id}/{tid}" if tid else f"{task}/{doc_id}/{rep_index}"

        grades = [_grade_from_legacy_sample(by_filter[f], f) for f in ordered]
        merged_metrics: dict[str, float] = {}
        for f in reversed(ordered):
            merged_metrics.update(_finite_metrics(by_filter[f].get("metrics")))

        choices = (
            _scored_choices(rep, {int(rep["target_choice"])} if rep.get("target_choice") is not None else set())
            if rep.get("kind") == _KIND_MC and rep.get("choices") is not None
            else None
        )
        raw_traj: bytes | None = None
        usage: RolloutTokenUsage | None = None
        conv: RolloutConversation | None = None
        artifacts: list[RolloutArtifact] = []
        if rep.get("kind") == _KIND_AGENTIC:
            if traj_uri := rep.get("trajectory_uri"):
                if traj_uri.startswith(_ARCHIVE_URI_PREFIX) and source_view is not None:
                    raw_traj = source_view.resolve(traj_uri)
                elif not traj_uri.startswith(_ARCHIVE_URI_PREFIX):
                    try:
                        raw_traj = StoragePath(traj_uri).read_bytes()
                    except FileNotFoundError:
                        logger.warning("legacy trajectory missing during migration: %s", traj_uri)
                if raw_traj is not None and isinstance(doc := _loads_json(raw_traj.decode(errors="replace")), Mapping):
                    conv, usage = _conversation_from_atif(doc, attempt_id=attempt_id, rollout_id=rid)
            artifacts, item_blobs = _collect_harbor_artifacts(
                src, tid, rep.get("trajectory_uri"), attempt_id=attempt_id, rollout_id=rid, raw_trajectory=raw_traj
            )
            all_blobs.update(item_blobs)
        else:
            conv = _single_conversation(attempt_id, rid, _messages_from_sample(rep))

        primary = grades[0]
        passed = rep.get("correct")
        if passed is None and primary.verdict is not GradeVerdict.NOT_REPORTED:
            passed = primary.verdict is GradeVerdict.PASS

        attempts.append(
            RolloutAttempt(
                schema_version=2,
                attempt_id=attempt_id,
                rollout_id=rid,
                phase="eval",
                evaluation=task,
                evaluation_step=EVAL_ONLY_STEP,
                group_id=f"{task}:{doc_id}",
                repetition_index=rep_index,
                retry_index=0,
                task_id=doc_id,
                native_uid=doc_id,
                groups=_extract_groups({}, rep),
                harness="harbor" if rep.get("kind") == _KIND_AGENTIC else "lm-eval",
                input_row=TaskInputRow(uri=src, identity=doc_id),
                usage=usage,
                grades=grades,
                outcome=RolloutOutcome(status=primary.status, reward=primary.score),
                passed=passed,
                target_text=rep.get("target_text"),
                choices=choices,
                artifacts=artifacts,
                metrics=[RolloutMetric(name=k, value=v) for k, v in merged_metrics.items()],
            )
        )
        if conv is not None:
            conversations.append(conv)

    def _verify_legacy(target_view: ReadView, actual_by_key: dict[tuple[str, str], RolloutAttempt]) -> None:
        for exp in attempts:
            act = actual_by_key[(exp.attempt_id, exp.rollout_id)]
            if len(act.grades) != len(exp.grades) or any(
                e.filter != a.filter or e.verdict != a.verdict or not _scores_close(e.score, a.score)
                for e, a in zip(exp.grades, act.grades, strict=True)
            ):
                raise MigrationValidationError(f"grade mismatch for {exp.rollout_id!r}")
            exp_m, act_m = {m.name: m.value for m in exp.metrics}, {m.name: m.value for m in act.metrics}
            if set(exp_m) != set(act_m) or any(not _scores_close(v, act_m[k]) for k, v in exp_m.items()):
                raise MigrationValidationError(f"metrics mismatch for {exp.rollout_id!r}")
            for art in exp.artifacts:
                if (resolved := target_view.resolve(art.uri)) is None or len(resolved) != art.size_bytes:
                    raise MigrationValidationError(f"artifact {art.path!r} failed resolution for {exp.rollout_id!r}")

    return _publish_migrated_root(
        MigrationKind.LEGACY_EVAL,
        src,
        dst,
        attempts=attempts,
        conversations=conversations,
        superseded_tables=_LEGACY_EVAL_SUPERSEDED,
        backup_prefix=backup_prefix,
        source_sealed=source_sealed,
        ensure_source_v2=source_view is not None,
        artifacts_written=len(all_blobs),
        parquet_files=parquet_files,
        extra_blobs=all_blobs,
        extra_verify=_verify_legacy,
    )


# 3. RL run-records root migration


def _normalize_eval_task_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    data = _strip_sys(raw)
    legacy_agentic = data.pop("legacy_agentic", None)
    if legacy_agentic is None and isinstance(data.get("agentic"), bool):
        legacy_agentic = data.pop("agentic")
    strata_raw = dict(data.get("strata") or {})
    if isinstance(legacy_agentic, bool) and not strata_raw.get("agentic"):
        strata_raw["agentic"] = legacy_agentic
    data["strata"] = TaskStrata.model_validate(strata_raw)
    if isinstance(data.get("outcome"), str):
        data["outcome"] = _LEGACY_STATUS_MAP.get(data["outcome"], data["outcome"])
    data["answers"] = [
        {
            **ans,
            **{
                k: _LEGACY_STATUS_MAP.get(ans[k], ans[k])
                for k in ("verification_status", "outcome")
                if isinstance(ans.get(k), str)
            },
        }
        for ans in data.get("answers") or ()
        if isinstance(ans, Mapping)
    ]
    return data


def _conversation_from_rl_traces(
    traces: Sequence[Mapping[str, Any]], *, attempt_id: str, rollout_id: str, usage: RolloutTokenUsage | None
) -> RolloutConversation | None:
    if not traces:
        return None
    if (tw := next((t for t in reversed(traces) if t.get("messages_json")), None)) is not None:
        raw_msgs = _loads_json(tw["messages_json"])
        if isinstance(raw_msgs, list) and raw_msgs:
            last_asst = max(
                (i for i, m in enumerate(raw_msgs) if isinstance(m, Mapping) and m.get("role") == "assistant"),
                default=-1,
            )
            gen = ModelGeneration(
                prompt_token_ids=tw.get("prompt_token_ids"),
                response_token_ids=tw.get("response_token_ids"),
                stop_reason=tw.get("stop_reason"),
                usage=usage,
            )
            msgs = [
                rollout_message_from_dict(m, gen if i == last_asst else None)
                for i, m in enumerate(raw_msgs)
                if isinstance(m, Mapping)
            ]
            if (conv := _single_conversation(attempt_id, rollout_id, msgs)) is not None:
                return conv
    msgs = []
    for t in traces:
        if t.get("input_prompt") is not None:
            msgs.append(rollout_message(RolloutChatMessage(role="user", content=t["input_prompt"])))
        if t.get("output_response") is not None:
            p_ids, r_ids = t.get("prompt_token_ids"), t.get("response_token_ids")
            t_usage = (
                _token_usage(len(p_ids or ()), len(r_ids or ())) if (p_ids is not None or r_ids is not None) else usage
            )
            msgs.append(
                rollout_message(
                    RolloutChatMessage(role="assistant", content=t["output_response"]),
                    ModelGeneration(
                        prompt_token_ids=p_ids, response_token_ids=r_ids, stop_reason=t.get("stop_reason"), usage=t_usage
                    ),
                )
            )
    return _single_conversation(attempt_id, rollout_id, msgs)


def _convert_rl_eval_answer(
    task_row: Mapping[str, Any], answer: Mapping[str, Any], traces: Sequence[Mapping[str, Any]]
) -> tuple[RolloutAttempt, RolloutConversation | None]:
    last: Mapping[str, Any] = traces[-1] if traces else {}
    aid, ev, step, tid = (
        str(task_row["attempt_id"]),
        str(task_row["evaluation"]),
        int(task_row["step"]),
        str(task_row["task_id"]),
    )
    ordinal = int(answer["ordinal"])
    rid = answer.get("rollout_id") or f"eval/{ev}/{step}/{tid}/{ordinal}"

    verif = _as_mapping(last.get("verification"))
    status = (
        _coerce_outcome(answer["verification_status"])
        if answer.get("verification_status") is not None
        else (_coerce_outcome(verif.get("status")) if last.get("verification") is not None else Outcome.UNAVAILABLE)
    )
    p_tok = len(last["prompt_token_ids"]) if last.get("prompt_token_ids") is not None else 0
    c_tok = answer.get("response_token_count")
    if c_tok is None and last.get("response_token_ids") is not None:
        c_tok = len(last["response_token_ids"])
    usage = RolloutTokenUsage(prompt_tokens=p_tok, completion_tokens=int(c_tok)) if c_tok is not None else None

    raw_s, s_min, s_max, v_score = (
        answer.get("raw_verifier_score"),
        answer.get("score_min"),
        answer.get("score_max"),
        answer.get("verifier_score"),
    )
    use_raw = (
        raw_s is not None
        and s_min is not None
        and s_max is not None
        and s_max > s_min
        and (v_score is None or _scores_close((raw_s - s_min) / (s_max - s_min), v_score))
    )
    grade = _task_grade(
        status,
        raw_s if use_raw else v_score,
        answer.get("passed"),
        score_min=s_min if use_raw else None,
        score_max=s_max if use_raw else None,
        reason=verif.get("reason"),
    )
    attempt = RolloutAttempt(
        schema_version=2,
        attempt_id=aid,
        rollout_id=rid,
        phase="eval",
        evaluation=ev,
        evaluation_step=step,
        group_id=f"{ev}:{tid}",
        repetition_index=ordinal,
        retry_index=0,
        task_id=tid,
        native_uid=str(answer["native_uid"]),
        data_source=task_row.get("data_source"),
        task_identity=TaskEvaluationIdentity(
            panel_name=task_row.get("panel_name"),
            panel_version=task_row.get("panel_version"),
            strata=task_row["strata"],
            task_digest=task_row.get("task_digest"),
        ),
        harness=(
            str(last["env_class"]) if last.get("env_class") else ("agentic" if task_row["strata"].agentic else "rl_eval")
        ),
        stop_reason=last.get("stop_reason"),
        usage=usage,
        grades=[grade],
        outcome=RolloutOutcome(
            status=status,
            reward=v_score if v_score is not None else answer.get("optimization_reward"),
            reason=grade.reason or answer.get("error_type"),
        ),
        passed=answer.get("passed"),
        failure=_build_failure(
            last.get("failure"), fallback_exception=answer.get("error_type") or last.get("exception_type")
        ),
        error_treatment=answer.get("error_treatment") or last.get("error_treatment"),
    )
    return attempt, _conversation_from_rl_traces(traces, attempt_id=aid, rollout_id=rid, usage=usage)


def _upgrade_existing_rl_attempt(
    attempt: RolloutAttempt,
    conversations: Sequence[RolloutConversation],
    *,
    matched_eval: tuple[Mapping[str, Any], Mapping[str, Any]] | None,
    fallback_task: Mapping[str, Any] | None,
) -> RolloutAttempt:
    task_row = matched_eval[0] if matched_eval is not None else fallback_task
    ans = matched_eval[1] if matched_eval is not None else None
    updates: dict[str, Any] = {"schema_version": 2}
    if attempt.task_identity is None and task_row is not None:
        updates["task_identity"] = TaskEvaluationIdentity(
            panel_name=task_row.get("panel_name"),
            panel_version=task_row.get("panel_version"),
            strata=task_row["strata"],
            task_digest=task_row.get("task_digest"),
        )
    if attempt.data_source is None and task_row is not None and task_row.get("data_source") is not None:
        updates["data_source"] = task_row["data_source"]
    if attempt.usage is None:
        conv_usage = _usage_from_conversations(conversations)
        if ans is not None and ans.get("response_token_count") is not None:
            updates["usage"] = RolloutTokenUsage(
                prompt_tokens=conv_usage.prompt_tokens if conv_usage else 0,
                completion_tokens=int(ans["response_token_count"]),
            )
        elif conv_usage is not None:
            updates["usage"] = conv_usage
    if attempt.passed is None:
        if ans is not None:
            updates["passed"] = ans.get("passed")
        elif attempt.grades and attempt.grades[-1].verdict is not GradeVerdict.NOT_REPORTED:
            updates["passed"] = attempt.grades[-1].verdict is GradeVerdict.PASS
    if attempt.error_treatment is None and ans is not None and ans.get("error_treatment") is not None:
        updates["error_treatment"] = ans["error_treatment"]
    if attempt.failure is None and ans is not None and ans.get("error_type"):
        updates["failure"] = _build_failure(None, fallback_exception=str(ans["error_type"]))
    return attempt.model_copy(update=updates)


def _legacy_rl_answer_rows(evaluation_name: str, tasks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ordinals: Counter[tuple[int, str]] = Counter()
    for task, ans in sorted(
        ((t, a) for t in tasks for a in t["answers"]), key=lambda p: (int(p[0]["step"]), int(p[1]["ordinal"]))
    ):
        step, task_id = int(task["step"]), str(task["task_id"])
        verified = ans.get("verification_status") in SCORED_OUTCOMES and ans.get("verifier_score") is not None
        rows.append(
            {
                "evaluation": evaluation_name,
                "step": step,
                "task_id": task_id,
                "answer": ordinals[step, task_id],
                **task["strata"].model_dump(),
                "score": float(ans["verifier_score"]) if verified else 0.0,
                "scored": verified and not ans.get("error_type") and not ans.get("error_treatment"),
                "response_token_count": ans.get("response_token_count"),
            }
        )
        ordinals[step, task_id] += 1
    return rows


def migrate_rl_run_records_root(
    source_root: str, target_root: str, *, backup_prefix: str | None = None
) -> MigrationReport:
    """Migrate an RL ``run-records`` FineStore root into unified v2 rollouts."""
    src, dst, in_place, source_view = _init_migration(source_root, target_root)
    if source_view is None:
        raise FileNotFoundError(f"No FineStore archive found at {src!r}")
    source_tables = set(source_view.table_names())

    if in_place:
        if (
            isinstance(source_view, ReadView)
            and ROLLOUT_ATTEMPTS_TABLE in source_tables
            and not (source_tables & set(_RL_SUPERSEDED))
            and all(a.schema_version == 2 for a in read_rollout_attempts(source_view))
        ):
            return MigrationReport(MigrationKind.RL, src, dst, MigrationStatus.SKIPPED)
    else:
        tv = _open_read_view(dst)
        if (
            isinstance(tv, ReadView)
            and _has_canonical_rollouts(tv)
            and all(a.schema_version == 2 for a in read_rollout_attempts(tv))
        ):
            return MigrationReport(MigrationKind.RL, src, dst, MigrationStatus.SKIPPED)

    source_sealed = source_view.is_sealed()
    meta_rows = _read_table_rows(source_view, source_tables, RL_ATTEMPTS_TABLE)
    metric_rows = _read_table_rows(source_view, source_tables, METRICS_TABLE)
    eval_rows = [
        _normalize_eval_task_row(r) for r in _read_table_rows(source_view, source_tables, LEGACY_EVALUATIONS_TABLE)
    ]

    traces_by_task: dict[tuple[str, str, int, str, int], list[dict[str, Any]]] = defaultdict(list)
    traces_by_uid: dict[tuple[str, str, int, str, int], list[dict[str, Any]]] = defaultdict(list)
    if LEGACY_EVALUATION_TRACES_TABLE in source_tables:
        for raw_t in source_view.iter_rows(LEGACY_EVALUATION_TRACES_TABLE):
            t = _strip_sys(raw_t)
            if isinstance(v := t.get("verification"), Mapping):
                st = v.get("status")
                t["verification"] = {
                    **v,
                    "status": _LEGACY_STATUS_MAP.get(st, st) if isinstance(st, str) else st,
                    "reason": v.get("reason") if "reason" in v else v.get("error"),
                    "score": v.get("score") if "score" in v else v.get("reward"),
                }
            base = (t["attempt_id"], t["evaluation"], int(t["step"]))
            if t.get("task_id") is not None:
                traces_by_task[(*base, t["task_id"], int(t["ordinal"]))].append(t)
            traces_by_uid[(*base, t["native_uid"], int(t["ordinal"]))].append(t)
        for tl in (*traces_by_task.values(), *traces_by_uid.values()):
            tl.sort(key=lambda item: int(item["trace_index"]))

    eval_by_rid: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    eval_by_coords: dict[tuple[str, str, int, str, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    task_by_id: dict[tuple[str, str], dict[str, Any]] = {}
    for tr in eval_rows:
        task_by_id[(tr["attempt_id"], tr["task_id"])] = tr
        for ans in tr["answers"]:
            if ans.get("rollout_id") is not None:
                eval_by_rid[(tr["attempt_id"], ans["rollout_id"])] = (tr, ans)
            eval_by_coords[(tr["attempt_id"], tr["evaluation"], int(tr["step"]), tr["task_id"], int(ans["ordinal"]))] = (
                tr,
                ans,
            )

    existing_convs: dict[tuple[str, str], list[RolloutConversation]] = defaultdict(list)
    if ROLLOUT_CONVERSATIONS_TABLE in source_tables:
        for raw_c in source_view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE):
            c = RolloutConversation.model_validate(_strip_sys(raw_c))
            existing_convs[(c.attempt_id, c.rollout_id)].append(c)
        for cs in existing_convs.values():
            cs.sort(key=lambda item: item.conversation_index)

    migrated_attempts: list[RolloutAttempt] = []
    migrated_convs: list[RolloutConversation] = []
    covered_rids: set[tuple[str, str]] = set()
    covered_coords: set[tuple[str, str, int, str, int]] = set()

    if ROLLOUT_ATTEMPTS_TABLE in source_tables:
        for raw_a in source_view.iter_rows(ROLLOUT_ATTEMPTS_TABLE):
            att = RolloutAttempt.model_validate(_strip_sys(raw_a))
            convs = existing_convs.get((att.attempt_id, att.rollout_id), [])
            coords = (
                (att.attempt_id, att.evaluation, att.evaluation_step, att.task_id, att.repetition_index)
                if att.evaluation is not None and att.evaluation_step is not None
                else None
            )
            matched = eval_by_rid.get((att.attempt_id, att.rollout_id)) or (
                eval_by_coords.get(coords) if coords else None
            )
            upgraded = _upgrade_existing_rl_attempt(
                att, convs, matched_eval=matched, fallback_task=task_by_id.get((att.attempt_id, att.task_id))
            )
            migrated_attempts.append(upgraded)
            migrated_convs.extend(convs)
            covered_rids.add((upgraded.attempt_id, upgraded.rollout_id))
            if upgraded.phase == "eval" and coords is not None:
                covered_coords.add(coords)

    for tr in eval_rows:
        aid, ev, st, tid = tr["attempt_id"], tr["evaluation"], int(tr["step"]), tr["task_id"]
        for ans in tr["answers"]:
            ord_i = int(ans["ordinal"])
            coords = (aid, ev, st, tid, ord_i)
            if (
                ans.get("rollout_id") is not None and (aid, ans["rollout_id"]) in covered_rids
            ) or coords in covered_coords:
                continue
            traces = traces_by_task.get(coords) or traces_by_uid.get((aid, ev, st, ans["native_uid"], ord_i)) or ()
            att, conv = _convert_rl_eval_answer(tr, ans, traces)
            migrated_attempts.append(att)
            if conv is not None:
                migrated_convs.append(conv)
            covered_rids.add((att.attempt_id, att.rollout_id))
            covered_coords.add(coords)

    def _verify_rl(target_view: ReadView, actual_by_key: dict[tuple[str, str], RolloutAttempt]) -> None:
        tables = set(target_view.table_names())
        for tbl, exp_n in ((RL_ATTEMPTS_TABLE, len(meta_rows)), (METRICS_TABLE, len(metric_rows))):
            if exp_n and (act_n := sum(1 for _ in target_view.iter_rows(tbl)) if tbl in tables else 0) != exp_n:
                raise MigrationValidationError(f"RL {tbl} count mismatch in {dst!r}: {exp_n} != {act_n}")
        for att in actual_by_key.values():
            if att.schema_version != 2:
                raise MigrationValidationError(
                    f"RL rollout {att.rollout_id!r} still at schema_version={att.schema_version}"
                )
        eval_groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for row in eval_rows:
            eval_groups[(str(row["attempt_id"]), str(row["evaluation"]))].append(row)
        sort_key = lambda r: (r["step"], r["task_id"], r["answer"])  # noqa: E731
        for (aid, evaluation), task_rows in eval_groups.items():
            exp_rows = _legacy_rl_answer_rows(evaluation, task_rows)
            act_rows = answer_table_from_rollouts(
                evaluation,
                [
                    a
                    for a in actual_by_key.values()
                    if a.attempt_id == aid and a.phase == "eval" and a.evaluation == evaluation
                ],
            ).to_pylist()
            if len(act_rows) != len(exp_rows):
                raise MigrationValidationError(f"RL answer_table row count mismatch for ({aid!r}, {evaluation!r})")
            for exp_r, act_r in zip(sorted(exp_rows, key=sort_key), sorted(act_rows, key=sort_key), strict=True):
                for col in _RL_ANSWER_COLS:
                    if exp_r[col] != act_r[col]:
                        raise MigrationValidationError(f"RL answer_table mismatch on {col!r} for {exp_r['task_id']!r}")
                if not _scores_close(exp_r["score"], act_r["score"]):
                    raise MigrationValidationError(f"RL answer_table score mismatch for {exp_r['task_id']!r}")

    extra_tables = (
        ()
        if in_place
        else (
            (
                RL_ATTEMPTS_TABLE,
                meta_rows,
                TableMetadata(primary_key=("attempt_id", "field"), on_conflict=OnConflict.SUPERSEDE),
                arrow_schema(AttemptRow),
            ),
            (
                METRICS_TABLE,
                metric_rows,
                TableMetadata(primary_key=("attempt_id", "step", "name"), on_conflict=OnConflict.SUPERSEDE),
                arrow_schema(MetricRow),
            ),
        )
    )
    return _publish_migrated_root(
        MigrationKind.RL,
        src,
        dst,
        attempts=migrated_attempts,
        conversations=migrated_convs,
        superseded_tables=_RL_SUPERSEDED,
        backup_prefix=backup_prefix,
        source_sealed=source_sealed,
        extra_tables=extra_tables,
        copy_blobs_from=None if in_place else (source_view, frozenset()),
        extra_verify=_verify_rl,
    )


# 4. Discovery, path mirroring, record swap-over, and region-local Zephyr orchestration


def classify_root(root: str) -> MigrationKind | None:
    """Classify a FineStore or legacy eval directory by migration kind."""
    if (view := _open_read_view(root)) is not None:
        if view.read_blob(RUN_OBJECT) is not None:
            return MigrationKind.CURATED
        tables = set(view.table_names())
        if tables & {RL_ATTEMPTS_TABLE, METRICS_TABLE, LEGACY_EVALUATIONS_TABLE, LEGACY_EVALUATION_TRACES_TABLE}:
            return MigrationKind.RL
        return (
            MigrationKind.LEGACY_EVAL if (LEGACY_SAMPLES_TABLE in tables or ROLLOUT_ATTEMPTS_TABLE in tables) else None
        )
    return MigrationKind.LEGACY_EVAL if StoragePath(root).exists() and legacy_sample_files(root) else None


def mirror_target_path(source_path: str, target_prefix: str, *, source_prefix: str | None = None) -> str:
    """Compute a destination under ``target_prefix`` mirroring ``source_path``."""
    src, dst = StoragePath(source_path), StoragePath(target_prefix)
    if source_prefix is not None:
        try:
            rel = src.relative_to(StoragePath(source_prefix))
            return str(dst / rel) if rel else str(dst)
        except ValueError:
            pass
    if not src.is_local:
        rel_segs = [seg for seg in src.segments if seg]
        return str(dst / "/".join(rel_segs)) if rel_segs else str(dst)
    return str(dst / ("/".join(src.segments[-2:]) if len(src.segments) >= 2 else src.name))


def discover_rl_roots(rl_prefixes: Sequence[str]) -> list[str]:
    """Find ``run-records`` FineStore roots beneath ``rl_prefixes``."""
    roots: set[str] = set()
    for prefix in rl_prefixes:
        base = StoragePath(prefix)
        if not base.exists():
            continue
        if (base / ARCHIVE_FILE).exists() and base.name == RUN_RECORDS_SUBDIRECTORY:
            roots.add(str(base))
            continue
        for directory, _, names in base.walk():
            if directory.name == RUN_RECORDS_SUBDIRECTORY and ARCHIVE_FILE in names:
                roots.add(str(directory))
    return sorted(roots)


def discover_targets(
    *,
    roots: Sequence[str] = (),
    records_prefixes: Sequence[str] = (),
    rl_prefixes: Sequence[str] = (),
    kind: MigrationKind = MigrationKind.ALL,
    target_prefix: str | None = None,
    in_place: bool = False,
    partitions: Sequence[str] = (),
) -> list[MigrationTarget]:
    """Discover, classify, pair with target paths, and partition migration targets."""
    if bool(target_prefix) == bool(in_place):
        raise ValueError("Specify exactly one of target_prefix or in_place=True")

    records_by_results: dict[str, list[tuple[str, str]]] = defaultdict(list)
    discovered_from_records: set[str] = set()
    source_prefix_by_results: dict[str, str] = {}
    for prefix in records_prefixes:
        for record_url, record in scan_records(prefix).records_by_path.items():
            if not record.results_path:
                continue
            r_root = str(StoragePath(record.results_path))
            discovered_from_records.add(r_root)
            source_prefix_by_results.setdefault(r_root, prefix)
            if target_prefix is not None:
                records_by_results[r_root].append(
                    (record_url, mirror_target_path(record_url, target_prefix, source_prefix=prefix))
                )

    candidate_roots = {str(StoragePath(r)) for r in roots} | discovered_from_records
    for rl_root in discover_rl_roots(rl_prefixes):
        norm = str(StoragePath(rl_root))
        candidate_roots.add(norm)
        for prefix in rl_prefixes:
            try:
                StoragePath(rl_root).relative_to(StoragePath(prefix))
                source_prefix_by_results.setdefault(norm, prefix)
                break
            except ValueError:
                continue

    allowed, discovered = set(partitions), []
    for src_root in sorted(candidate_roots):
        detected = classify_root(src_root)
        if detected is None or (kind is not MigrationKind.ALL and detected is not kind):
            continue
        part = resolve_partition(src_root)
        if allowed and part.label not in allowed:
            continue
        if in_place:
            dst_root = src_root
        else:
            assert target_prefix is not None
            dst_root = mirror_target_path(src_root, target_prefix, source_prefix=source_prefix_by_results.get(src_root))
            _require_same_partition(src_root, dst_root)
        discovered.append(
            MigrationTarget(detected, src_root, dst_root, part, tuple(sorted(records_by_results.get(src_root, ()))))
        )
    return discovered


def group_targets_by_partition(targets: Sequence[MigrationTarget]) -> dict[StoragePartition, list[MigrationTarget]]:
    """Group targets by ``(backend, region_or_cluster)``."""
    grouped: dict[StoragePartition, list[MigrationTarget]] = defaultdict(list)
    for t in targets:
        grouped[t.partition].append(t)
    return dict(sorted(grouped.items()))


_MIGRATORS = {
    MigrationKind.CURATED: migrate_curated_eval_root,
    MigrationKind.LEGACY_EVAL: migrate_legacy_eval_root,
    MigrationKind.RL: migrate_rl_run_records_root,
}


def _migrate_target_worker(target_dict: dict[str, Any]) -> dict[str, Any]:
    src, dst = target_dict["source_root"], target_dict["target_root"]
    kind = MigrationKind(target_dict["kind"])
    rec_updates: list[tuple[str, str]] = [(p[0], p[1]) for p in target_dict.get("record_updates") or ()]
    if any(p.startswith("s3://") for p in (src, dst, *(u for pair in rec_updates for u in pair))):
        configure_coreweave_s3()
    counters.pipeline.update_counter("rollout_migration/targets_seen", 1)
    if (migrator := _MIGRATORS.get(kind)) is None:
        raise ValueError(f"Unsupported migration kind: {kind!r}")
    report = migrator(src, dst, backup_prefix=target_dict.get("backup_prefix"))
    if rec_updates and report.status in (MigrationStatus.MIGRATED, MigrationStatus.SKIPPED):
        for src_url, dst_url in rec_updates:
            rewritten = read_record(src_url).model_copy(update={"results_path": dst})
            tpath = StoragePath(dst_url)
            tpath.parent.mkdirs()
            with open_url(str(tpath), "w") as h:
                h.write(rewritten.model_dump_json(indent=2, by_alias=True))
        report = dataclasses.replace(report, records_updated=len(rec_updates))
    for metric, val in (
        (f"status/{report.status.value}", 1),
        ("attempts_written", report.attempts_written),
        ("conversations_written", report.conversations_written),
        ("artifacts_written", report.artifacts_written),
        ("records_updated", report.records_updated),
    ):
        counters.pipeline.update_counter(f"rollout_migration/{metric}", val)
    return {**dataclasses.asdict(report), "kind": report.kind.value, "status": report.status.value}


def _partition_temp_prefix(partition: StoragePartition, sample_source: str, subpath: str) -> str:
    if partition.backend == "local":
        return tempfile.mkdtemp(prefix=f"zephyr-rollout-migration-{subpath.replace('/', '-')}-")
    if partition.backend == "gcs":
        config = load_cluster_config("marin")
        if (bucket := config.region_buckets.get(partition.region_or_cluster)) is None:
            raise ValueError(f"No region-local GCS temp bucket configured for region {partition.region_or_cluster!r}")
        with use_data_config(config):
            return marin_temp_bucket(1, prefix=subpath, source_prefix=f"gs://{bucket.name}")
    return marin_temp_bucket(1, prefix=subpath, source_prefix=sample_source)


def run_partition_migration(
    partition: StoragePartition,
    targets: Sequence[MigrationTarget],
    *,
    status_prefix: str | None = None,
    chunk_storage_prefix: str | None = None,
    client: Client | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    worker_cpu: float = DEFAULT_WORKER_CPU,
    worker_ram: str = DEFAULT_WORKER_RAM,
) -> tuple[list[dict[str, Any]], dict[str, int | float]]:
    """Run one region-local Zephyr migration job for a single partition."""
    if not targets:
        return [], {}
    for t in targets:
        if t.partition != partition:
            raise ValueError(f"Target {t.source_root!r} belongs to {t.partition.label}, expected {partition.label}")
        _require_same_partition(t.source_root, t.target_root)

    run_tag, sample_src = uuid.uuid4().hex[:8], targets[0].source_root
    chunk_prefix = chunk_storage_prefix or _partition_temp_prefix(
        partition, sample_src, f"zephyr-rollout-migration/chunks/{partition.region_or_cluster}/{run_tag}"
    )
    status_dir = (
        prefix_join(status_prefix, f"{partition.backend}-{partition.region_or_cluster}")
        if status_prefix
        else _partition_temp_prefix(
            partition, sample_src, f"zephyr-rollout-migration/status/{partition.region_or_cluster}/{run_tag}"
        )
    )
    if partition.backend != "local":
        _require_same_partition(sample_src, chunk_prefix)
        _require_same_partition(sample_src, status_dir)

    if partition.backend == "local":
        worker_res, coord_res = ResourceConfig(cpu=1, ram="1g"), ResourceConfig(cpu=0.1, ram="1g", preemptible=False)
    else:
        loc_kwargs: dict[str, Any] = (
            {"regions": [partition.region_or_cluster]} if partition.backend == "gcs" else {"target_cluster": "coreweave"}
        )
        worker_res = ResourceConfig(cpu=worker_cpu, ram=worker_ram, **loc_kwargs)
        coord_res = ResourceConfig(cpu=0.5, ram="2g", preemptible=False, **loc_kwargs)

    payloads = [t.to_payload() for t in targets]
    ds = (
        Dataset.from_list(payloads)
        .map(_migrate_target_worker)
        .write_jsonl(prefix_join(status_dir, "status-{shard:05d}.jsonl"), skip_existing=True)
    )
    job_name = f"rollout-migrate-{partition.region_or_cluster}"
    ctx = ZephyrContext(
        client=client if client is not None else (LocalClient() if partition.backend == "local" else None),
        max_workers=min(max_workers, len(payloads)),
        resources=worker_res,
        coordinator_resources=coord_res,
        chunk_storage_prefix=chunk_prefix,
        name=job_name,
    )
    execution = ctx.execute(ds, name=job_name)
    reports: list[dict[str, Any]] = []
    for path in execution.results:
        with open_url(path, "r") as h:
            reports.extend(json.loads(line) for line in h if line.strip())
    return reports, dict(execution.counters)


def run_migration(
    targets: Sequence[MigrationTarget],
    *,
    status_prefix: str | None = None,
    client: Client | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> dict[str, Any]:
    """Execute region-local Zephyr migration jobs across all discovered partitions."""
    all_reports: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for partition, part_targets in group_targets_by_partition(targets).items():
        reports, job_counters = run_partition_migration(
            partition, part_targets, status_prefix=status_prefix, client=client, max_workers=max_workers
        )
        all_reports.extend(reports)
        summaries[partition.label] = {
            "targets": len(part_targets),
            "statuses": dict(Counter(r["status"] for r in reports)),
            "counters": job_counters,
        }
    return {"partitions": summaries, "reports": all_reports}


@click.command()
@click.option("--plan", "do_plan", is_flag=True, help="Print the per-partition migration plan without writing.")
@click.option("--run", "do_run", is_flag=True, help="Execute the region-local Zephyr migration jobs.")
@click.option("--target-prefix", default=None, help="Swap-over destination prefix mirroring paths and updating records.")
@click.option("--in-place", is_flag=True, help="Publish rollouts in place, backing up superseded tables for 30 days.")
@click.option(
    "--kind", type=click.Choice([k.value for k in MigrationKind]), default=MigrationKind.ALL.value, show_default=True
)
@click.option("--partition", "partitions", multiple=True, help="Restrict to partition(s), e.g. gcs:us-central1.")
@click.option("--root", "roots", multiple=True, help="Explicit archive root(s) to migrate. Repeatable.")
@click.option("--records-prefix", "records_prefixes", multiple=True, help="Eval record prefix(es) to scan.")
@click.option("--rl-prefix", "rl_prefixes", multiple=True, help="RL export prefix(es) to scan for run-records.")
@click.option("--status-prefix", default=None, help="Prefix for resumable Zephyr status JSONL outputs.")
@click.option("--max-workers", default=DEFAULT_MAX_WORKERS, show_default=True, type=click.IntRange(min=1))
@click.option("--local", "use_local", is_flag=True, help="Run Zephyr locally using LocalClient.")
def main(
    do_plan: bool,
    do_run: bool,
    target_prefix: str | None,
    in_place: bool,
    kind: str,
    partitions: tuple[str, ...],
    roots: tuple[str, ...],
    records_prefixes: tuple[str, ...],
    rl_prefixes: tuple[str, ...],
    status_prefix: str | None,
    max_workers: int,
    use_local: bool,
) -> None:
    """Bulk-migrate historical eval and RL archives to unified FineStore rollouts."""
    logging.basicConfig(level=logging.INFO)
    if do_plan == do_run:
        raise click.UsageError("Pass exactly one of --plan or --run")
    if bool(target_prefix) == bool(in_place):
        raise click.UsageError("Pass exactly one of --target-prefix or --in-place")
    resolved_records = records_prefixes or (() if (roots or rl_prefixes) else tuple(DEFAULT_SCAN_PREFIXES))
    if any(
        p.startswith("s3://")
        for p in (*roots, *resolved_records, *rl_prefixes, target_prefix or "", status_prefix or "")
    ):
        configure_coreweave_s3()
    targets = discover_targets(
        roots=roots,
        records_prefixes=resolved_records,
        rl_prefixes=rl_prefixes,
        kind=MigrationKind(kind),
        target_prefix=target_prefix,
        in_place=in_place,
        partitions=partitions,
    )
    if do_plan:
        plan_doc = {
            "status": MigrationStatus.DRY_RUN.value,
            "mode": "in_place" if in_place else "target_prefix",
            "total_targets": len(targets),
            "partitions": {
                p.label: [t.to_payload() for t in pt] for p, pt in group_targets_by_partition(targets).items()
            },
        }
        click.echo(json.dumps(plan_doc, indent=2, sort_keys=True))
        return
    summary = run_migration(
        targets, status_prefix=status_prefix, client=LocalClient() if use_local else None, max_workers=max_workers
    )
    click.echo(json.dumps({"status": "complete", **summary}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
