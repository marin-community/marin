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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit

import click
import pyarrow as pa
import pyarrow.parquet as pq
from evalrecords.metric_selection import primary_filter
from evalrecords.records import DEFAULT_SCAN_PREFIXES, read_record, scan_records
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT, Attempt, AttemptPhase, attempt_from_row
from evalrecords.rollout_results import benchmark_scores, upgraded_protocol
from finestore.eval import (
    ARCHIVE_ROLLOUTS_TABLE,
    ARCHIVE_SAMPLES_TABLE,
    ARCHIVE_STEPS_TABLE,
    FILTER_COLUMN,
    TRIAL_ID_COLUMN,
    EvalSample,
    SampleKind,
    sample_from_archive_row,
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
    conversation_from_evidence,
    read_rollout_attempts,
    rollout_json,
    rollout_message,
    rollout_message_from_dict,
)
from finestore.rl.run_records import (
    ATTEMPTS_TABLE as RL_ATTEMPTS_TABLE,
)
from finestore.rl.run_records import (
    EVAL_ONLY_STEP,
    EVALUATION_TRACES_TABLE,
    EVALUATIONS_TABLE,
    METRICS_TABLE,
    RUN_RECORDS_SUBDIRECTORY,
    AttemptRow,
    EvaluationAnswerRow,
    EvaluationTaskRow,
    EvaluationTraceRow,
    MetricRow,
    normalize_verification_status,
)
from finestore.rl.strata import TaskEvaluationIdentity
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
from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rltypes.grading import GraderProcess, GraderSource, GradeVerdict, GradingFailure, Outcome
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
from experiments.evaluation.migrations.migrate_archive import (
    LegacySampleFile,
    MigrationValidationError,
    archive_legacy_sample_files,
    legacy_sample_files,
)
from experiments.evaluation.migrations.samples_v4 import copy_table
from experiments.post_training.rl_scoring import answer_table, answer_table_from_rollouts

logger = logging.getLogger(__name__)

MIGRATION_WRITER_ID = "zephyr-rollout-migration"
SUPERSEDED_BACKUP_KIND = "rollout-migration-superseded"
DEFAULT_MAX_WORKERS = 32
DEFAULT_WORKER_CPU = 2.0
DEFAULT_WORKER_RAM = "8g"

_ARCHIVE_URI_PREFIX = "finestore://"
_SYSTEM_COLUMN_NAMES = frozenset(column.value for column in SystemColumns)
_HARBOR_EXTRA_RELPATHS = ("verifier/test-stdout.txt", "verifier/test-stderr.txt", "agent/sotopia-summary.json")
_HARBOR_ATTEMPT_RELPATH_RE = re.compile(r"^[^/]+/attempts/[0-9]{3,}$")
_LEGACY_EVAL_SUPERSEDED_TABLES = (ARCHIVE_SAMPLES_TABLE, ARCHIVE_STEPS_TABLE, ARCHIVE_ROLLOUTS_TABLE)
_CURATED_SUPERSEDED_TABLES = (ATTEMPTS_TABLE, *_LEGACY_EVAL_SUPERSEDED_TABLES)
_RL_SUPERSEDED_TABLES = (EVALUATIONS_TABLE, EVALUATION_TRACES_TABLE)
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
_RL_ANSWER_CHECK_COLUMNS = (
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


class MigrationKind(StrEnum):
    CURATED = "curated"
    LEGACY_EVAL = "legacy_eval"
    RL = "rl"
    ALL = "all"


class MigrationStatus(StrEnum):
    MIGRATED = "migrated"
    SKIPPED = "skipped"
    DRY_RUN = "dry_run"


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


# Storage locality and shared helpers


@functools.cache
def _gcs_bucket_region(bucket: str) -> str:
    return get_bucket_location(bucket).lower()


@functools.cache
def _coreweave_bucket_regions() -> dict[str, str]:
    config = load_cluster_config("coreweave")
    mapping = {spec.name: region for region, spec in config.region_buckets.items()}
    cw_store = config.stores.get(StoreType.COREWEAVE)
    if cw_store is not None and cw_store.temp_bucket is not None:
        temp = cw_store.temp_bucket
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
        region = _coreweave_bucket_regions().get(parsed.bucket)
        if region is None:
            raise ValueError(f"S3 bucket {parsed.bucket!r} is not mapped in config/coreweave.yaml")
        return StoragePartition("coreweave", region)
    raise ValueError(f"Unsupported storage scheme for migration path: {path!r}")


def _require_same_partition(source: str, target: str) -> StoragePartition:
    src_part, dst_part = resolve_partition(source), resolve_partition(target)
    if src_part != dst_part:
        raise ValueError(
            f"Refusing cross-region/cross-backend migration: {source!r} ({src_part.label}) -> "
            f"{target!r} ({dst_part.label})"
        )
    return src_part


@dataclass(frozen=True)
class _MigrationRoots:
    source: str
    target: str
    in_place: bool


@dataclass(frozen=True)
class _LegacySampleRow:
    sample: EvalSample
    trial_id: str
    filter_name: str


def _prepare_roots(source_root: str, target_root: str) -> _MigrationRoots:
    src, dst = str(StoragePath(source_root)), str(StoragePath(target_root))
    _require_same_partition(src, dst)
    return _MigrationRoots(source=src, target=dst, in_place=src == dst)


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


def _ensure_v2_archive(root: str) -> None:
    if (
        StoragePath(FineStoreLayout(root).archive_path).exists()
        and archive_format_version(root) == LEGACY_READ_FORMAT_VERSION
    ):
        migrate(root)


def _strip_system_columns(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in _SYSTEM_COLUMN_NAMES}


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
    if left is None or right is None:
        return left is None and right is None
    return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)


def _coerce_outcome(raw: str | Outcome | None) -> Outcome:
    if isinstance(raw, Outcome):
        return raw
    if raw is None:
        return Outcome.UNAVAILABLE
    normalized = normalize_verification_status(raw.strip().lower())
    try:
        return Outcome(normalized)
    except ValueError:
        if normalized in _EXTRA_LEGACY_OUTCOMES:
            return _EXTRA_LEGACY_OUTCOMES[normalized]
        raise ValueError(f"Unrecognized legacy outcome: {raw!r}") from None


def _verdict_from_passed(passed: bool | None) -> GradeVerdict:
    return GradeVerdict.NOT_REPORTED if passed is None else (GradeVerdict.PASS if passed else GradeVerdict.FAIL)


def _finite_metric_dict(values: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(k): float(v)
        for k, v in values.items()
        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    }


def _infra_failure(exception_type: str, diagnostics: Mapping[str, Any] | None = None) -> RolloutFailure:
    return RolloutFailure(
        exception_type=exception_type,
        category=ErrorCategory.INFRASTRUCTURE,
        retry_disposition=RetryDisposition.TRANSIENT,
        diagnostics_json=rollout_json(diagnostics) if diagnostics else None,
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
            gen = entry.generation
            if gen is None:
                continue
            if gen.usage is not None:
                prompt_total += gen.usage.prompt_tokens
                completion_total += gen.usage.completion_tokens
                found = True
            elif gen.prompt_token_ids is not None or gen.response_token_ids is not None:
                prompt_total += len(gen.prompt_token_ids or ())
                completion_total += len(gen.response_token_ids or ())
                found = True
    return RolloutTokenUsage(prompt_tokens=prompt_total, completion_tokens=completion_total) if found else None


def _scored_choices_from_sample(sample: EvalSample, gold_indices: set[int]) -> list[ScoredChoice]:
    assert sample.choices is not None
    return [
        ScoredChoice(
            label=c.label,
            text=c.text,
            loglikelihood=c.loglikelihood,
            is_greedy=c.is_greedy,
            is_target=idx in gold_indices,
            is_selected=sample.model_choice == idx,
        )
        for idx, c in enumerate(sample.choices)
    ]


def _messages_from_eval_sample(
    sample: EvalSample, *, stop_reason: str | None = None, usage: RolloutTokenUsage | None = None
) -> list[RolloutMessage]:
    messages: list[RolloutMessage] = []
    if sample.prompt_messages is not None:
        messages.extend(
            rollout_message(RolloutChatMessage(role=m.role or "user", content=m.content)) for m in sample.prompt_messages
        )
    elif sample.prompt_text is not None:
        messages.append(rollout_message(RolloutChatMessage(role="user", content=sample.prompt_text)))
    if sample.output is not None:
        messages.append(
            rollout_message(
                RolloutChatMessage(role="assistant", content=sample.output),
                ModelGeneration(stop_reason=stop_reason, usage=usage),
            )
        )
    return messages


def _extract_groups(item: Mapping[str, Any], sample: EvalSample | None) -> dict[str, str] | None:
    raw_groups = item.get("groups")
    if not raw_groups and sample is not None and sample.doc:
        raw_groups = _as_mapping(_loads_json(sample.doc)).get("groups")
    if not isinstance(raw_groups, Mapping):
        return None
    return {str(k): str(v) for k, v in raw_groups.items() if v is not None} or None


def _copy_blobs(
    reader: ReadView | LegacyReadView, transaction: Transaction, *, skip_names: frozenset[str] = frozenset()
) -> None:
    if BlobTables.DESCRIPTORS not in set(reader.table_names()):
        return
    for row in reader.iter_rows(BlobTables.DESCRIPTORS, columns=["name", "metadata_json"]):
        name = row["name"]
        if name not in skip_names and (payload := reader.read_blob(name)) is not None:
            transaction.write_object(name, payload, _loads_json(row.get("metadata_json")))


def _stage_and_replace_table(
    transaction: Transaction, name: str, rows: Iterable[dict[str, Any]], *, metadata: TableMetadata, schema: pa.Schema
) -> None:
    staging_name = f"_staged_{name}_{uuid.uuid4().hex[:8]}"
    transaction.create_table(staging_name, metadata=metadata, schema=schema).extend(rows)
    transaction.rename_table(staging_name, name, on_conflict=TableNameConflict.REPLACE)


def _write_rollout_tables(
    transaction: Transaction, attempts: Sequence[RolloutAttempt], conversations: Sequence[RolloutConversation]
) -> None:
    _stage_and_replace_table(
        transaction,
        ROLLOUT_ATTEMPTS_TABLE,
        (a.model_dump() for a in attempts),
        metadata=TableMetadata(primary_key=ROLLOUT_ATTEMPT_KEY, on_conflict=OnConflict.SUPERSEDE),
        schema=arrow_schema(RolloutAttempt),
    )
    _stage_and_replace_table(
        transaction,
        ROLLOUT_CONVERSATIONS_TABLE,
        (c.model_dump() for c in conversations),
        metadata=TableMetadata(primary_key=ROLLOUT_CONVERSATION_KEY, on_conflict=OnConflict.SUPERSEDE),
        schema=arrow_schema(RolloutConversation),
    )


def _finalize_root(
    source_root: str,
    target_root: str,
    *,
    in_place: bool,
    superseded_tables: Sequence[str],
    backup_prefix: str | None,
    source_sealed: bool,
    parquet_files: tuple[LegacySampleFile, ...] = (),
) -> str | None:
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
                    with store.unbounded_transaction() as transaction:
                        for name in present:
                            transaction.drop_table(name)
            if parquet_files:
                archive_legacy_sample_files(
                    source_root, prefix_join(destination, "legacy_parquets"), files=parquet_files
                )
            resolved_backup = destination
    if source_sealed:
        with DataStore.open(target_root, writer_id=MIGRATION_WRITER_ID) as store:
            store.seal()
    return resolved_backup


def _skipped_report(kind: MigrationKind, source_root: str, target_root: str) -> MigrationReport:
    return MigrationReport(kind=kind, source_root=source_root, target_root=target_root, status=MigrationStatus.SKIPPED)


def _verify_rollout_tables(
    target_view: ReadView,
    target_root: str,
    expected_attempts: Sequence[RolloutAttempt],
    expected_conversations: Sequence[RolloutConversation],
) -> tuple[dict[tuple[str, str], RolloutAttempt], ParityCheck]:
    if not _has_canonical_rollouts(target_view):
        raise MigrationValidationError(f"target archive {target_root!r} is missing canonical rollout tables")
    actual_attempts = list(read_rollout_attempts(target_view))
    if len(actual_attempts) != len(expected_attempts):
        raise MigrationValidationError(
            f"attempt count mismatch in {target_root!r}: expected {len(expected_attempts)}, got {len(actual_attempts)}"
        )

    actual_by_key = {(a.attempt_id, a.rollout_id): a for a in actual_attempts}
    for expected in expected_attempts:
        actual = actual_by_key.get((expected.attempt_id, expected.rollout_id))
        if actual is None:
            raise MigrationValidationError(f"missing migrated rollout {expected.rollout_id!r} in {target_root!r}")
        if actual.outcome.status != expected.outcome.status or actual.passed != expected.passed:
            raise MigrationValidationError(
                f"outcome/passed mismatch for {expected.rollout_id!r} in {target_root!r}: "
                f"expected ({expected.outcome.status}, {expected.passed}), "
                f"got ({actual.outcome.status}, {actual.passed})"
            )

    conv_count = 0
    non_empty_keys: set[tuple[str, str]] = set()
    for row in target_view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE):
        conv = RolloutConversation.model_validate(row)
        conv_count += 1
        if conv.messages:
            non_empty_keys.add((conv.attempt_id, conv.rollout_id))

    if conv_count != len(expected_conversations):
        raise MigrationValidationError(
            f"conversation count mismatch in {target_root!r}: expected {len(expected_conversations)}, got {conv_count}"
        )
    missing = {(c.attempt_id, c.rollout_id) for c in expected_conversations if c.messages} - non_empty_keys
    if missing:
        raise MigrationValidationError(f"lost non-empty transcript for {sorted(missing)[0][1]!r} in {target_root!r}")

    return actual_by_key, ParityCheck(
        source_attempts=len(expected_attempts),
        target_attempts=len(actual_attempts),
        conversations=conv_count,
        non_empty_transcripts=len(non_empty_keys & set(actual_by_key)),
        scores_matched=True,
        pass_fail_matched=True,
    )


# 1. Curated evaluation root migration


def _upgrade_run_descriptor(run: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    changed = False
    upgraded_datasets = []
    for entry in run.get("datasets", ()):
        updated = dict(entry)
        if "protocol" in updated:
            upgraded = upgraded_protocol(updated["protocol"])
            changed = changed or upgraded != updated["protocol"]
            updated["protocol"] = upgraded
        upgraded_datasets.append(updated)
    return {**run, "datasets": upgraded_datasets}, changed


def _build_curated_failure(
    raw_failure: Any, failure_evidence: Any, *, outcome: Outcome, is_likelihood: bool
) -> RolloutFailure | None:
    if isinstance(raw_failure, Mapping):
        identity = ErrorIdentity.model_validate(raw_failure)
        diagnostics = dict(identity.diagnostics)
        if isinstance(failure_evidence, Mapping):
            diagnostics.update(failure_evidence)
        elif failure_evidence is not None:
            diagnostics["failure_evidence"] = failure_evidence
        return RolloutFailure(
            exception_type=identity.exception_type,
            category=identity.category,
            cause_type=identity.cause_type,
            operation=identity.operation,
            provider_status_code=identity.provider_status_code,
            retry_disposition=identity.retry_disposition,
            diagnostics_json=rollout_json(diagnostics) if diagnostics else None,
        )
    if failure_evidence is not None and outcome is Outcome.INFRA_ERROR:
        payload = failure_evidence if isinstance(failure_evidence, Mapping) else {"failure_evidence": failure_evidence}
        return _infra_failure("LikelihoodTransportError" if is_likelihood else "EvaluationError", payload)
    return None


def _build_curated_conversations(
    *,
    attempt_id: str,
    rollout_id: str,
    raw_blob: Mapping[str, Any],
    operation: Mapping[str, Any],
    sample: EvalSample | None,
    is_likelihood: bool,
    stop_reason: str | None,
    usage: RolloutTokenUsage | None,
) -> list[RolloutConversation]:
    raw_convs = raw_blob.get("conversations")
    if isinstance(raw_convs, list) and raw_convs:
        return [
            conversation_from_evidence(raw).model_copy(
                update={"attempt_id": attempt_id, "rollout_id": rollout_id, "conversation_index": idx}
            )
            for idx, raw in enumerate(raw_convs)
        ]

    if is_likelihood:
        requests = operation.get("requests")
        req = (
            _as_mapping(requests[0])
            if isinstance(requests, list) and requests
            else _as_mapping(operation.get("request"))
        )
        context = req.get("context") if req.get("context") is not None else (sample.prompt_text if sample else None)
        msgs = [rollout_message(RolloutChatMessage(role="user", content=str(context)))] if context is not None else []
    elif sample is not None:
        msgs = _messages_from_eval_sample(sample, stop_reason=stop_reason, usage=usage)
    else:
        msgs = []
    conv = _single_conversation(attempt_id, rollout_id, msgs)
    return [conv] if conv is not None else []


def _curated_grades(
    attempt: Attempt,
    *,
    protocol: EvaluationProtocol,
    sample: EvalSample | None,
    raw_blob: Mapping[str, Any],
    raw_conversations: Sequence[Any],
    raw_grade: Mapping[str, Any] | None,
    metrics_dict: Mapping[str, float],
    outcome_status: Outcome,
    is_likelihood: bool,
) -> list[RolloutGrade]:
    if is_likelihood:
        primary_score = metrics_dict.get(protocol.primary_metric)
        if primary_score is None and sample is not None and sample.grading is not None:
            primary_score = sample.grading.score
        scores_detail = raw_blob.get("scores")
        if scores_detail is None and sample is not None and sample.grading is not None:
            scores_detail = _loads_json(sample.grading.detail)
        return [
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=outcome_status,
                score=primary_score,
                verdict=_verdict_from_passed(primary_passed(protocol, primary_score)),
                reason=attempt.error or raw_blob.get("error"),
                method="taskcompendium:likelihood",
                metric=protocol.primary_metric,
                detail_json=rollout_json(scores_detail) if scores_detail is not None else None,
            )
        ]

    if raw_grade is not None:
        g_score = raw_grade.get("reward") if "reward" in raw_grade else raw_grade.get("score")
        g_detail = raw_grade.get("detail")
        extracted: Any = g_detail.get("extracted") if isinstance(g_detail, Mapping) else None
        if extracted is None and sample is not None:
            extracted = sample.extracted
        if extracted is not None and not isinstance(extracted, str):
            extracted = json.dumps(extracted, allow_nan=False)

        diagnostics = dict(raw_grade.get("diagnostics") or {})
        steps = _as_mapping(raw_conversations[0]).get("steps") or () if len(raw_conversations) == 1 else ()
        legacy_meta = _as_mapping(_as_mapping(steps[0]).get("turn")).get("metadata") or {} if len(steps) == 1 else {}
        raw_message = raw_blob.get("evaluation_raw_message")
        if raw_message is None:
            raw_message = legacy_meta.get("evaluation_raw_message")
        if raw_message is not None:
            diagnostics["evaluation_raw_message"] = raw_message
        req_sha = raw_blob.get("evaluation_request_sha256") or legacy_meta.get("evaluation_request_sha256")
        if req_sha is not None:
            diagnostics["evaluation_request_sha256"] = req_sha
        elif (recorded_req := raw_blob.get("evaluation_request") or legacy_meta.get("evaluation_request")) is not None:
            diagnostics["evaluation_request_sha256"] = canonical_sha256(recorded_req)
        if raw_blob.get("reused_response_from_retry") is not None:
            diagnostics["reused_response_from_retry"] = raw_blob["reused_response_from_retry"]

        method = (
            sample.grading.method
            if sample is not None and sample.grading is not None
            else f"taskcompendium:{_as_mapping(_as_mapping(raw_blob.get('task')).get('grader')).get('kind', 'grader')}"
        )
        raw_weights = g_detail.get("metric_weights") if isinstance(g_detail, Mapping) else None
        metric_weights = {str(k): float(v) for k, v in raw_weights.items()} if isinstance(raw_weights, Mapping) else None
        return [
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=_coerce_outcome(raw_grade.get("status") or outcome_status),
                score=g_score,
                verdict=_verdict_from_passed(raw_grade.get("passed")),
                score_min=None if g_score is None else raw_grade.get("score_min"),
                score_max=None if g_score is None else raw_grade.get("score_max"),
                failure=GradingFailure(raw_grade["failure"]) if raw_grade.get("failure") else None,
                reason=raw_grade.get("error") if "error" in raw_grade else raw_grade.get("reason"),
                method=method,
                metric=protocol.primary_metric,
                extracted=extracted,
                metric_weights=metric_weights,
                detail_json=None if g_detail is None else rollout_json(g_detail),
                diagnostics_json=rollout_json(diagnostics) if diagnostics else None,
                duration_seconds=raw_grade.get("duration_seconds"),
                process=GraderProcess.model_validate(raw_grade["process"]) if raw_grade.get("process") else None,
            )
        ]

    if sample is not None and sample.grading is not None:
        parsed_detail = _loads_json(sample.grading.detail)
        # Unwrap legacy GradeResult wrapper so metric_weights sits at top level.
        if isinstance(parsed_detail, dict) and isinstance(parsed_detail.get("detail"), dict):
            parsed_detail = parsed_detail["detail"]
        raw_weights = parsed_detail.get("metric_weights") if isinstance(parsed_detail, Mapping) else None
        metric_weights = {str(k): float(v) for k, v in raw_weights.items()} if isinstance(raw_weights, Mapping) else None
        return [
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=outcome_status,
                score=sample.grading.score,
                verdict=_verdict_from_passed(
                    sample.grading.passed if sample.grading.passed is not None else sample.correct
                ),
                reason=attempt.error,
                method=sample.grading.method,
                metric=sample.grading.metric or protocol.primary_metric,
                filter=sample.grading.filter,
                extracted=sample.extracted,
                metric_weights=metric_weights,
                detail_json=None if parsed_detail is None else rollout_json(parsed_detail),
            )
        ]
    return []


def _convert_curated_attempt(
    attempt: Attempt,
    *,
    attempt_id: str,
    protocol: EvaluationProtocol,
    sample: EvalSample | None,
    raw_blob: Mapping[str, Any],
    source_ordinal: int | None,
) -> tuple[RolloutAttempt, list[RolloutConversation]]:
    rid = f"{attempt.dataset}/{attempt.source_row}/{attempt.trial}/{attempt.retry}"
    item = _as_mapping(raw_blob.get("item"))
    operation = _as_mapping(item.get("operation"))
    raw_convs: list[Any] = raw_blob["conversations"] if isinstance(raw_blob.get("conversations"), list) else []
    raw_grade = raw_blob["grade"] if isinstance(raw_blob.get("grade"), Mapping) else None

    is_likelihood = (
        ("scores" in raw_blob and "conversations" not in raw_blob)
        or protocol.operation in ("choice_likelihood", "continuation_likelihood")
        or (sample is not None and sample.kind is SampleKind.MULTIPLE_CHOICE)
    )
    if is_likelihood:
        harness = "likelihood"
    elif operation.get("kind") == "agent_episode" or protocol.operation == "agent_episode":
        harness = str(_as_mapping(operation.get("harness")).get("kind") or "agent_episode")
    else:
        harness = "exact_chat"

    outcome_status = attempt.outcome or _coerce_outcome(raw_blob.get("outcome"))
    raw_stop = attempt.stop_reason if attempt.stop_reason is not None else raw_blob.get("stop_reason")
    stop_reason = str(raw_stop) if raw_stop is not None else None
    explicit_usage = (
        RolloutTokenUsage(prompt_tokens=attempt.prompt_tokens or 0, completion_tokens=attempt.completion_tokens or 0)
        if attempt.prompt_tokens is not None or attempt.completion_tokens is not None
        else None
    )
    conversations = _build_curated_conversations(
        attempt_id=attempt_id,
        rollout_id=rid,
        raw_blob=raw_blob,
        operation=operation,
        sample=sample,
        is_likelihood=is_likelihood,
        stop_reason=stop_reason,
        usage=explicit_usage,
    )

    metrics_dict = _finite_metric_dict(sample.metrics) if sample is not None and sample.metrics else {}
    if not metrics_dict and raw_grade is not None:
        grade_detail = _as_mapping(raw_grade.get("detail"))
        if isinstance(grade_detail.get("metrics"), Mapping):
            metrics_dict = _finite_metric_dict(grade_detail["metrics"])
        elif raw_grade.get("reward") is not None and len(protocol.metrics) == 1:
            metrics_dict = _finite_metric_dict({protocol.primary_metric: raw_grade["reward"]})

    choices: list[ScoredChoice] | None = None
    target_text = sample.target_text if sample is not None else None
    if is_likelihood:
        gold = set(operation.get("gold") or ())
        if not gold and sample is not None and sample.target_choice is not None:
            gold = {sample.target_choice}
        if sample is not None and sample.choices is not None:
            choices = _scored_choices_from_sample(sample, gold)
        elif isinstance(operation.get("choices"), list):
            scores_list: list[Any] = raw_blob["scores"] if isinstance(raw_blob.get("scores"), list) else []
            selected_idx = (
                max(range(len(scores_list)), key=lambda i: scores_list[i]["loglikelihood"])
                if outcome_status is Outcome.GRADED and scores_list
                else None
            )
            choices = [
                ScoredChoice(
                    label=str(i),
                    text=str(text),
                    loglikelihood=scores_list[i].get("loglikelihood") if i < len(scores_list) else None,
                    is_greedy=scores_list[i].get("is_greedy") if i < len(scores_list) else None,
                    is_target=i in gold,
                    is_selected=selected_idx == i,
                )
                for i, text in enumerate(operation["choices"])
            ]
        if target_text is None and (cont := _as_mapping(operation.get("request")).get("continuation")) is not None:
            target_text = str(cont)

    grades = _curated_grades(
        attempt,
        protocol=protocol,
        sample=sample,
        raw_blob=raw_blob,
        raw_conversations=raw_convs,
        raw_grade=raw_grade,
        metrics_dict=metrics_dict,
        outcome_status=outcome_status,
        is_likelihood=is_likelihood,
    )
    primary_score = metrics_dict.get(protocol.primary_metric, grades[0].score if grades else None)
    grade_passed = (
        None if not grades or grades[0].verdict is GradeVerdict.NOT_REPORTED else grades[0].verdict is GradeVerdict.PASS
    )
    raw_reused = raw_blob.get(REUSED_FROM_RUN)
    if raw_reused is None:
        raw_reused = next(
            (
                meta[REUSED_FROM_RUN]
                for conv in raw_convs
                for step in _as_mapping(conv).get("steps") or ()
                if REUSED_FROM_RUN in (meta := _as_mapping(_as_mapping(step).get("turn")).get("metadata") or {})
            ),
            None,
        )

    return (
        RolloutAttempt(
            schema_version=2,
            attempt_id=attempt_id,
            rollout_id=rid,
            phase="eval",
            evaluation=protocol.benchmark,
            evaluation_step=EVAL_ONLY_STEP,
            group_id=f"{attempt.dataset}:{attempt.source_row}",
            repetition_index=attempt.trial,
            retry_index=attempt.retry,
            seed=attempt.seed,
            task_id=attempt.task_id,
            native_uid=attempt.source_row,
            groups=_extract_groups(item, sample),
            harness=harness,
            input_row=TaskInputRow(
                uri=attempt.dataset,
                index=item.get("source_ordinal") if item.get("source_ordinal") is not None else source_ordinal,
                identity=attempt.source_row,
            ),
            sampling_json=rollout_json(raw_blob["options"]) if raw_blob.get("options") is not None else None,
            stop_reason=stop_reason,
            usage=explicit_usage or _usage_from_conversations(conversations),
            grades=grades,
            outcome=RolloutOutcome(
                status=outcome_status,
                reward=primary_score,
                reason=attempt.error or (grades[0].reason if grades else None),
            ),
            passed=primary_passed(protocol, primary_score, grade_passed),
            target_text=target_text,
            choices=choices,
            failure=_build_curated_failure(
                raw_blob.get("failure"),
                raw_blob.get("failure_evidence"),
                outcome=outcome_status,
                is_likelihood=is_likelihood,
            ),
            reused_from=rollout_json(raw_reused) if raw_reused is not None else None,
            metrics=[RolloutMetric(name=k, value=v) for k, v in metrics_dict.items()],
        ),
        conversations,
    )


def _verify_curated_parity(
    source_view: ReadView | LegacyReadView,
    target_root: str,
    expected_attempts: Sequence[RolloutAttempt],
    expected_conversations: Sequence[RolloutConversation],
) -> ParityCheck:
    target_view = ReadView(target_root)
    _, parity = _verify_rollout_tables(target_view, target_root, expected_attempts, expected_conversations)

    raw_run = target_view.read_blob(RUN_OBJECT)
    if raw_run is None:
        raise MigrationValidationError(f"target curated archive {target_root!r} is missing {RUN_OBJECT}")
    for entry in json.loads(raw_run).get("datasets", ()):
        proto = entry.get("protocol") or {}
        if (
            proto.get("schema_version", EVALUATION_SCHEMA_VERSION) < EVALUATION_SCHEMA_VERSION
            or "expected_population" in proto
        ):
            raise MigrationValidationError(f"target curated archive {target_root!r} has un-upgraded protocol")

    if isinstance(source_view, ReadView) and SELECTIONS_TABLE in set(source_view.table_names()):
        source_scores, target_scores = benchmark_scores(source_view), benchmark_scores(target_view)
        if set(source_scores) != set(target_scores):
            raise MigrationValidationError(
                f"benchmark set mismatch in {target_root!r}: {sorted(source_scores)} != {sorted(target_scores)}"
            )
        for name, expected in source_scores.items():
            actual = target_scores[name]
            if actual.coverage != expected.coverage or set(actual.metrics) != set(expected.metrics):
                raise MigrationValidationError(f"score metadata mismatch for {name!r} in {target_root!r}")
            for metric_name, expected_val in expected.metrics.items():
                if not _scores_close(expected_val, actual.metrics[metric_name]):
                    raise MigrationValidationError(
                        f"metric {name}.{metric_name} mismatch in {target_root!r}: "
                        f"expected {expected_val}, got {actual.metrics[metric_name]}"
                    )
    return parity


def migrate_curated_eval_root(
    source_root: str, target_root: str, *, backup_prefix: str | None = None
) -> MigrationReport:
    """Migrate a curated evaluation FineStore root into canonical rollout tables."""
    roots = _prepare_roots(source_root, target_root)
    source_root, target_root, in_place = roots.source, roots.target, roots.in_place
    source_view = _open_read_view(source_root)
    if source_view is None:
        raise FileNotFoundError(f"No FineStore archive found at {source_root!r}")
    raw_run = source_view.read_blob(RUN_OBJECT)
    if raw_run is None:
        raise ValueError(f"Curated evaluation root {source_root!r} is missing {RUN_OBJECT}")

    source_tables = set(source_view.table_names())
    upgraded_run, run_upgraded = _upgrade_run_descriptor(json.loads(raw_run))

    if in_place:
        if _has_canonical_rollouts(source_view) and ATTEMPTS_TABLE not in source_tables and not run_upgraded:
            return _skipped_report(MigrationKind.CURATED, source_root, target_root)
    else:
        target_view = _open_read_view(target_root)
        if (
            _has_canonical_rollouts(target_view)
            and target_view is not None
            and target_view.read_blob(RUN_OBJECT) is not None
        ):
            return _skipped_report(MigrationKind.CURATED, source_root, target_root)

    source_sealed = source_view.is_sealed()
    selection_rows = (
        [_strip_system_columns(row) for row in source_view.iter_rows(SELECTIONS_TABLE)]
        if SELECTIONS_TABLE in source_tables
        else []
    )
    selection_ordinal = {(r["dataset"], r["source_row"]): r["source_ordinal"] for r in selection_rows}

    rollout_attempts: list[RolloutAttempt] = []
    rollout_conversations: list[RolloutConversation] = []
    if (
        ROLLOUT_ATTEMPTS_TABLE in source_tables
        and ATTEMPTS_TABLE not in source_tables
        and isinstance(source_view, ReadView)
    ):
        rollout_attempts = list(read_rollout_attempts(source_view))
        if ROLLOUT_CONVERSATIONS_TABLE in source_tables:
            rollout_conversations = [
                RolloutConversation.model_validate(row) for row in source_view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE)
            ]
    else:
        protocols = {
            e["dataset"]: EvaluationProtocol.model_validate(e["protocol"]) for e in upgraded_run.get("datasets", ())
        }
        samples_by_key: dict[tuple[str, str], EvalSample] = {}
        if ARCHIVE_SAMPLES_TABLE in source_tables and (tbl := source_view.scan(ARCHIVE_SAMPLES_TABLE)) is not None:
            for row in tbl.to_pylist(maps_as_pydicts="strict"):
                sample = sample_from_archive_row(row)
                samples_by_key[(row.get(TRIAL_ID_COLUMN) or "", sample.doc_id)] = sample

        attempt_id = run_identity(upgraded_run) if "config" in upgraded_run else canonical_sha256(upgraded_run)
        if ATTEMPTS_TABLE in source_tables:
            for row in source_view.iter_rows(ATTEMPTS_TABLE):
                finished = attempt_from_row(row)
                if finished.phase is not AttemptPhase.FINISHED:
                    continue
                blob_bytes = source_view.read_blob(finished.result_blob) if finished.result_blob else None
                converted_attempt, converted_convs = _convert_curated_attempt(
                    finished,
                    attempt_id=attempt_id,
                    protocol=protocols[finished.dataset],
                    sample=samples_by_key.get(
                        (f"{finished.dataset}/{finished.trial}/{finished.retry}", finished.task_id)
                    ),
                    raw_blob=json.loads(blob_bytes) if blob_bytes is not None else {},
                    source_ordinal=selection_ordinal.get((finished.dataset, finished.source_row)),
                )
                rollout_attempts.append(converted_attempt)
                rollout_conversations.extend(converted_convs)

    if in_place:
        _ensure_v2_archive(source_root)
        # Re-open before mutating so parity compares against the pre-migration snapshot.
        pre_migration_view: ReadView | LegacyReadView = ReadView(source_root)
    else:
        pre_migration_view = source_view

    with DataStore.open(target_root, writer_id=MIGRATION_WRITER_ID) as store:
        with store.unbounded_transaction() as transaction:
            _write_rollout_tables(transaction, rollout_attempts, rollout_conversations)
            if not in_place:
                if selection_rows:
                    _stage_and_replace_table(
                        transaction,
                        SELECTIONS_TABLE,
                        selection_rows,
                        metadata=TableMetadata(primary_key=("dataset", "source_row"), schema_version=1),
                        schema=arrow_schema(Selection),
                    )
                _copy_blobs(source_view, transaction, skip_names=frozenset({RUN_OBJECT}))
            transaction.write_object(RUN_OBJECT, json.dumps(upgraded_run, allow_nan=False).encode())

    parity = _verify_curated_parity(pre_migration_view, target_root, rollout_attempts, rollout_conversations)
    resolved_backup = _finalize_root(
        source_root,
        target_root,
        in_place=in_place,
        superseded_tables=_CURATED_SUPERSEDED_TABLES,
        backup_prefix=backup_prefix,
        source_sealed=source_sealed,
    )
    return MigrationReport(
        kind=MigrationKind.CURATED,
        source_root=source_root,
        target_root=target_root,
        status=MigrationStatus.MIGRATED,
        attempts_written=len(rollout_attempts),
        conversations_written=len(rollout_conversations),
        backup_prefix=resolved_backup,
        parity=parity,
    )


# 2. Legacy eval root migration (lm-eval / Evalchemy / Harbor)


def _trial_id_from_sample(sample: EvalSample) -> str:
    uri = sample.trajectory_uri
    if sample.kind is not SampleKind.AGENTIC or not uri or uri.startswith(_ARCHIVE_URI_PREFIX):
        return ""
    segments = urlsplit(uri).path.split("/")
    if len(segments) >= 3 and segments[-2:] == ["agent", "trajectory.json"]:
        return segments[-3]
    if len(segments) >= 2 and segments[-2] == "trajectories" and segments[-1].endswith(".json"):
        return segments[-1].removesuffix(".json")
    return ""


def _conversation_from_atif(
    trajectory: Mapping[str, Any], *, attempt_id: str, rollout_id: str
) -> tuple[RolloutConversation, RolloutTokenUsage | None]:
    messages: list[RolloutMessage] = []
    for step in trajectory.get("steps") or ():
        if not isinstance(step, Mapping):
            continue
        source = str(step.get("source") or "user")
        content = step.get("message")
        if source not in ("agent", "assistant"):
            messages.append(rollout_message(RolloutChatMessage(role=source, content=content)))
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
        m = _as_mapping(step.get("metrics"))
        ann = _as_mapping(step.get("annotations"))
        step_usage = (
            RolloutTokenUsage(
                prompt_tokens=int(m.get("prompt_tokens") or 0), completion_tokens=int(m.get("completion_tokens") or 0)
            )
            if m.get("prompt_tokens") is not None or m.get("completion_tokens") is not None
            else None
        )
        reasoning = str(step["reasoning_content"]) if step.get("reasoning_content") is not None else None
        gen = ModelGeneration(
            prompt_token_ids=list(m["prompt_token_ids"]) if m.get("prompt_token_ids") is not None else None,
            response_token_ids=list(m["completion_token_ids"]) if m.get("completion_token_ids") is not None else None,
            logprobs=list(m["logprobs"]) if m.get("logprobs") is not None else None,
            stop_reason=str(ann["stop_reason"]) if ann.get("stop_reason") else None,
            reasoning=reasoning,
            model=str(step["model_name"]) if step.get("model_name") is not None else None,
            cost_usd=float(m["cost_usd"]) if m.get("cost_usd") is not None else None,
            usage=step_usage,
        )
        messages.append(
            rollout_message(
                RolloutChatMessage(
                    role="assistant", content=content, reasoning_content=reasoning, tool_calls=tool_calls or None
                ),
                gen,
            )
        )
        for obs in _as_mapping(step.get("observation")).get("results") or ():
            if isinstance(obs, Mapping):
                messages.append(
                    rollout_message(
                        RolloutChatMessage(
                            role="tool",
                            content=obs.get("content"),
                            tool_call_id=str(obs["source_call_id"]) if obs.get("source_call_id") is not None else None,
                        )
                    )
                )

    conv = RolloutConversation(attempt_id=attempt_id, rollout_id=rollout_id, conversation_index=0, messages=messages)
    usage = _usage_from_conversations([conv])
    if usage is None:
        final = _as_mapping(trajectory.get("final_metrics"))
        if final.get("total_prompt_tokens") is not None or final.get("total_completion_tokens") is not None:
            usage = RolloutTokenUsage(
                prompt_tokens=int(final.get("total_prompt_tokens") or 0),
                completion_tokens=int(final.get("total_completion_tokens") or 0),
            )
    return conv, usage


def _harbor_attempt_dir(source_root: str, trial_id: str, trajectory_uri: str | None) -> StoragePath | None:
    if trial_id and (jobs_dir := StoragePath(source_root) / "harbor_jobs").isdir():
        candidates = []
        for job in jobs_dir.ls():
            trial_dir = job / trial_id
            result_file = trial_dir / "result.json"
            if result_file.exists():
                selected = json.loads(result_file.read_text()).get("trial_relpath")
                if isinstance(selected, str) and _HARBOR_ATTEMPT_RELPATH_RE.fullmatch(selected):
                    candidates.append(job / selected)
            elif trial_dir.isdir():
                candidates.append(trial_dir)
        if len(candidates) == 1:
            return candidates[0]
    if trajectory_uri and not trajectory_uri.startswith(_ARCHIVE_URI_PREFIX):
        traj_path = StoragePath(trajectory_uri)
        if traj_path.name == "trajectory.json" and traj_path.parent.name == "agent":
            return traj_path.parent.parent
    return None


def _collect_harbor_artifacts(
    source_root: str,
    trial_id: str,
    trajectory_uri: str | None,
    *,
    attempt_id: str,
    rollout_id: str,
    raw_trajectory: bytes | None,
) -> tuple[list[RolloutArtifact], dict[str, bytes]]:
    files: list[tuple[str, bytes]] = [("agent/trajectory.json", raw_trajectory)] if raw_trajectory is not None else []
    if (attempt_dir := _harbor_attempt_dir(source_root, trial_id, trajectory_uri)) is not None:
        for relpath in _HARBOR_EXTRA_RELPATHS:
            if (file_path := attempt_dir / relpath).exists():
                files.append((relpath, file_path.read_bytes()))
    artifacts, blobs = [], {}
    for relpath, data in files:
        blob_name = f"rollout-artifacts/{attempt_id}/{rollout_id}/{relpath}"
        blobs[blob_name] = data
        artifacts.append(
            RolloutArtifact(path=relpath, uri=build_uri(BlobTables.DESCRIPTORS, blob_name), size_bytes=len(data))
        )
    return artifacts, blobs


def _read_legacy_eval_samples(
    source_root: str, source_view: ReadView | LegacyReadView | None
) -> tuple[list[_LegacySampleRow], tuple[LegacySampleFile, ...]]:
    def _unpack(raw_rows: Iterable[Mapping[str, Any]]) -> list[_LegacySampleRow]:
        out: list[_LegacySampleRow] = []
        for row in raw_rows:
            sample = sample_from_archive_row(row)
            trial_id = str(row.get(TRIAL_ID_COLUMN) or "") or _trial_id_from_sample(sample)
            filter_name = str(row.get(FILTER_COLUMN) or (sample.grading.filter if sample.grading else "") or "")
            out.append(_LegacySampleRow(sample=sample, trial_id=trial_id, filter_name=filter_name))
        return out

    if source_view is not None and ARCHIVE_SAMPLES_TABLE in set(source_view.table_names()):
        table = source_view.scan(ARCHIVE_SAMPLES_TABLE)
        return (_unpack(table.to_pylist(maps_as_pydicts="strict")) if table is not None else []), ()

    parquet_files = legacy_sample_files(source_root)
    rows: list[_LegacySampleRow] = []
    for legacy_file in parquet_files:
        with StoragePath(legacy_file.source).open("rb") as handle:
            rows.extend(_unpack(pq.read_table(handle).to_pylist()))
    return rows, parquet_files


def _grade_from_legacy_sample(sample: EvalSample, filter_name: str) -> RolloutGrade:
    grading = sample.grading
    grade_metric = grading.metric if grading else None
    grade_score = grading.score if grading else None
    if grade_score is None and sample.metrics:
        grade_score = (
            sample.metrics[grade_metric]
            if grade_metric and grade_metric in sample.metrics
            else next(iter(sample.metrics.values()))
        )
    grade_passed = grading.passed if (grading is not None and grading.passed is not None) else sample.correct
    return RolloutGrade(
        source=GraderSource.TASK_GRADING,
        status=Outcome.GRADED if (grade_score is not None or grade_passed is not None) else Outcome.UNAVAILABLE,
        score=grade_score,
        verdict=_verdict_from_passed(grade_passed),
        method=(
            grading.method
            if grading
            else ("harbor:verifier" if sample.kind is SampleKind.AGENTIC else "lm-eval:default")
        ),
        metric=grade_metric,
        filter=(grading.filter if grading and grading.filter else None) or (filter_name or None),
        extracted=sample.extracted,
        detail_json=grading.detail if (grading and grading.detail and grading.detail != "{}") else None,
    )


def _verify_legacy_eval_parity(
    target_root: str,
    expected_attempts: Sequence[RolloutAttempt],
    expected_conversations: Sequence[RolloutConversation],
) -> ParityCheck:
    target_view = ReadView(target_root)
    actual_by_key, parity = _verify_rollout_tables(target_view, target_root, expected_attempts, expected_conversations)
    for expected in expected_attempts:
        actual = actual_by_key[(expected.attempt_id, expected.rollout_id)]
        if len(actual.grades) != len(expected.grades) or any(
            e.filter != a.filter or e.verdict != a.verdict or not _scores_close(e.score, a.score)
            for e, a in zip(expected.grades, actual.grades, strict=True)
        ):
            raise MigrationValidationError(f"grade mismatch for {expected.rollout_id!r}")
        exp_m = {m.name: m.value for m in expected.metrics}
        act_m = {m.name: m.value for m in actual.metrics}
        if set(exp_m) != set(act_m) or any(not _scores_close(v, act_m[k]) for k, v in exp_m.items()):
            raise MigrationValidationError(f"metrics mismatch for {expected.rollout_id!r}")
        for artifact in expected.artifacts:
            resolved = target_view.resolve(artifact.uri)
            if resolved is None or len(resolved) != artifact.size_bytes:
                raise MigrationValidationError(
                    f"artifact {artifact.path!r} failed resolution for {expected.rollout_id!r}"
                )
    return parity


def migrate_legacy_eval_root(source_root: str, target_root: str, *, backup_prefix: str | None = None) -> MigrationReport:
    """Migrate a historical lm-eval / Evalchemy / Harbor root into canonical rollout tables."""
    roots = _prepare_roots(source_root, target_root)
    source_root, target_root, in_place = roots.source, roots.target, roots.in_place
    source_view = _open_read_view(source_root)
    source_tables = set(source_view.table_names()) if source_view is not None else set()

    if in_place:
        has_legacy_parquets = bool(legacy_sample_files(source_root)) if StoragePath(source_root).exists() else False
        if (
            _has_canonical_rollouts(source_view)
            and ARCHIVE_SAMPLES_TABLE not in source_tables
            and not has_legacy_parquets
        ):
            return _skipped_report(MigrationKind.LEGACY_EVAL, source_root, target_root)
    elif _has_canonical_rollouts(_open_read_view(target_root)):
        return _skipped_report(MigrationKind.LEGACY_EVAL, source_root, target_root)

    source_rows, parquet_files = _read_legacy_eval_samples(source_root, source_view)
    if not source_rows:
        return _skipped_report(MigrationKind.LEGACY_EVAL, source_root, target_root)

    source_sealed = source_view.is_sealed() if source_view is not None else True
    grouped: dict[tuple[str, str, str], dict[str, EvalSample]] = defaultdict(dict)
    trials_by_doc: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in source_rows:
        grouped[(row.sample.task, row.sample.doc_id, row.trial_id)][row.filter_name] = row.sample
        trials_by_doc[(row.sample.task, row.sample.doc_id)].add(row.trial_id)

    attempt_id = f"legacy-{hashlib.sha256(source_root.encode()).hexdigest()[:16]}"
    rollout_attempts: list[RolloutAttempt] = []
    rollout_conversations: list[RolloutConversation] = []
    all_blobs: dict[str, bytes] = {}

    for (task, doc_id, trial_id), by_filter in sorted(grouped.items()):
        non_empty = sorted(f for f in by_filter if f)
        chosen = (
            (primary_filter(non_empty) or non_empty[0]) if len(non_empty) > 1 else (non_empty[0] if non_empty else "")
        )
        ordered_filters = [chosen, *(f for f in sorted(by_filter) if f != chosen)]
        rep = by_filter[chosen]

        trial_ordinals = {tid: i for i, tid in enumerate(sorted(trials_by_doc[(task, doc_id)]))}
        rep_index = int(trial_id) if trial_id.isdigit() else trial_ordinals[trial_id]
        rid = f"{task}/{doc_id}/{trial_id}" if trial_id else f"{task}/{doc_id}/{rep_index}"

        grades = [_grade_from_legacy_sample(by_filter[filter_name], filter_name) for filter_name in ordered_filters]
        merged_metrics: dict[str, float] = {}
        # Secondary filters first so primary filter wins on any key collision.
        for filter_name in reversed(ordered_filters):
            merged_metrics.update(_finite_metric_dict(by_filter[filter_name].metrics))

        choices = (
            _scored_choices_from_sample(rep, {rep.target_choice} if rep.target_choice is not None else set())
            if rep.kind is SampleKind.MULTIPLE_CHOICE and rep.choices is not None
            else None
        )

        raw_trajectory: bytes | None = None
        usage: RolloutTokenUsage | None = None
        conversation: RolloutConversation | None = None
        artifacts: list[RolloutArtifact] = []

        if rep.kind is SampleKind.AGENTIC:
            if rep.trajectory_uri:
                if rep.trajectory_uri.startswith(_ARCHIVE_URI_PREFIX) and source_view is not None:
                    raw_trajectory = source_view.resolve(rep.trajectory_uri)
                elif not rep.trajectory_uri.startswith(_ARCHIVE_URI_PREFIX):
                    try:
                        raw_trajectory = StoragePath(rep.trajectory_uri).read_bytes()
                    except FileNotFoundError:
                        logger.warning("legacy trajectory missing during migration: %s", rep.trajectory_uri)
                if raw_trajectory is not None and isinstance(
                    doc := _loads_json(raw_trajectory.decode(errors="replace")), Mapping
                ):
                    conversation, usage = _conversation_from_atif(doc, attempt_id=attempt_id, rollout_id=rid)
            artifacts, item_blobs = _collect_harbor_artifacts(
                source_root,
                trial_id,
                rep.trajectory_uri,
                attempt_id=attempt_id,
                rollout_id=rid,
                raw_trajectory=raw_trajectory,
            )
            all_blobs.update(item_blobs)
        else:
            conversation = _single_conversation(attempt_id, rid, _messages_from_eval_sample(rep))

        primary_grade = grades[0]
        passed = rep.correct
        if passed is None and primary_grade.verdict is not GradeVerdict.NOT_REPORTED:
            passed = primary_grade.verdict is GradeVerdict.PASS

        rollout_attempts.append(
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
                harness="harbor" if rep.kind is SampleKind.AGENTIC else "lm-eval",
                input_row=TaskInputRow(uri=source_root, identity=doc_id),
                usage=usage,
                grades=grades,
                outcome=RolloutOutcome(status=primary_grade.status, reward=primary_grade.score),
                passed=passed,
                target_text=rep.target_text,
                choices=choices,
                artifacts=artifacts,
                metrics=[RolloutMetric(name=k, value=v) for k, v in merged_metrics.items()],
            )
        )
        if conversation is not None:
            rollout_conversations.append(conversation)

    if in_place and source_view is not None:
        _ensure_v2_archive(source_root)

    with DataStore.open(target_root, writer_id=MIGRATION_WRITER_ID) as store:
        with store.unbounded_transaction() as transaction:
            for blob_name, content in all_blobs.items():
                transaction.write_object(blob_name, content)
            _write_rollout_tables(transaction, rollout_attempts, rollout_conversations)

    parity = _verify_legacy_eval_parity(target_root, rollout_attempts, rollout_conversations)
    resolved_backup = _finalize_root(
        source_root,
        target_root,
        in_place=in_place,
        superseded_tables=_LEGACY_EVAL_SUPERSEDED_TABLES,
        backup_prefix=backup_prefix,
        source_sealed=source_sealed,
        parquet_files=parquet_files,
    )
    return MigrationReport(
        kind=MigrationKind.LEGACY_EVAL,
        source_root=source_root,
        target_root=target_root,
        status=MigrationStatus.MIGRATED,
        attempts_written=len(rollout_attempts),
        conversations_written=len(rollout_conversations),
        artifacts_written=len(all_blobs),
        backup_prefix=resolved_backup,
        parity=parity,
    )


# 3. RL run-records root migration


def _normalize_eval_task_row(raw: Mapping[str, Any]) -> EvaluationTaskRow:
    data = _strip_system_columns(raw)
    legacy_agentic = data.pop("legacy_agentic", None)
    if legacy_agentic is None and isinstance(data.get("agentic"), bool):
        legacy_agentic = data.pop("agentic")
    if isinstance(legacy_agentic, bool):
        strata = dict(data.get("strata") or {})
        if not strata.get("agentic"):
            strata["agentic"] = legacy_agentic
        data["strata"] = strata
    if isinstance(data.get("outcome"), str):
        data["outcome"] = normalize_verification_status(data["outcome"])
    if isinstance(data.get("answers"), list):
        data["answers"] = [
            (
                {
                    **ans,
                    **{
                        k: normalize_verification_status(ans[k])
                        for k in ("verification_status", "outcome")
                        if isinstance(ans.get(k), str)
                    },
                }
                if isinstance(ans, Mapping)
                else ans
            )
            for ans in data["answers"]
        ]
    return EvaluationTaskRow.model_validate(data)


def _task_identity(task_row: EvaluationTaskRow) -> TaskEvaluationIdentity:
    return TaskEvaluationIdentity(
        panel_name=task_row.panel_name,
        panel_version=task_row.panel_version,
        strata=task_row.strata,
        task_digest=task_row.task_digest,
    )


def _conversation_from_rl_traces(
    traces: Sequence[EvaluationTraceRow], *, attempt_id: str, rollout_id: str, usage: RolloutTokenUsage | None
) -> RolloutConversation | None:
    if not traces:
        return None
    if (trace_with_msgs := next((t for t in reversed(traces) if t.messages_json), None)) is not None:
        raw_messages = _loads_json(trace_with_msgs.messages_json)
        if isinstance(raw_messages, list) and raw_messages:
            last_asst = max(
                (i for i, m in enumerate(raw_messages) if isinstance(m, Mapping) and m.get("role") == "assistant"),
                default=-1,
            )
            gen = ModelGeneration(
                prompt_token_ids=trace_with_msgs.prompt_token_ids,
                response_token_ids=trace_with_msgs.response_token_ids,
                stop_reason=trace_with_msgs.stop_reason,
                usage=usage,
            )
            msgs = [
                rollout_message_from_dict(m, gen if i == last_asst else None)
                for i, m in enumerate(raw_messages)
                if isinstance(m, Mapping)
            ]
            if (conv := _single_conversation(attempt_id, rollout_id, msgs)) is not None:
                return conv

    msgs = []
    for trace in traces:
        if trace.input_prompt is not None:
            msgs.append(rollout_message(RolloutChatMessage(role="user", content=trace.input_prompt)))
        if trace.output_response is not None:
            t_usage = (
                RolloutTokenUsage(
                    prompt_tokens=len(trace.prompt_token_ids or ()),
                    completion_tokens=len(trace.response_token_ids or ()),
                )
                if trace.prompt_token_ids is not None or trace.response_token_ids is not None
                else usage
            )
            msgs.append(
                rollout_message(
                    RolloutChatMessage(role="assistant", content=trace.output_response),
                    ModelGeneration(
                        prompt_token_ids=trace.prompt_token_ids,
                        response_token_ids=trace.response_token_ids,
                        stop_reason=trace.stop_reason,
                        usage=t_usage,
                    ),
                )
            )
    return _single_conversation(attempt_id, rollout_id, msgs)


def _rl_grade_from_answer(
    answer: EvaluationAnswerRow, status: Outcome, last_trace: EvaluationTraceRow | None
) -> RolloutGrade:
    use_raw = (
        answer.raw_verifier_score is not None
        and answer.score_min is not None
        and answer.score_max is not None
        and answer.score_max > answer.score_min
        and (
            answer.verifier_score is None
            or _scores_close(
                (answer.raw_verifier_score - answer.score_min) / (answer.score_max - answer.score_min),
                answer.verifier_score,
            )
        )
    )
    score, s_min, s_max = (
        (answer.raw_verifier_score, answer.score_min, answer.score_max)
        if use_raw
        else (answer.verifier_score, None, None)
    )
    return RolloutGrade(
        source=GraderSource.TASK_GRADING,
        status=status,
        score=score,
        verdict=_verdict_from_passed(answer.passed),
        score_min=s_min,
        score_max=s_max,
        reason=(
            last_trace.verification.reason if last_trace is not None and last_trace.verification is not None else None
        ),
    )


def _convert_rl_eval_answer(
    task_row: EvaluationTaskRow, answer: EvaluationAnswerRow, traces: Sequence[EvaluationTraceRow]
) -> tuple[RolloutAttempt, RolloutConversation | None]:
    last_trace = traces[-1] if traces else None
    rid = answer.rollout_id or f"eval/{task_row.evaluation}/{task_row.step}/{task_row.task_id}/{answer.ordinal}"

    if answer.verification_status is not None:
        status = _coerce_outcome(answer.verification_status)
    elif last_trace is not None and last_trace.verification is not None:
        status = _coerce_outcome(last_trace.verification.status)
    else:
        status = Outcome.UNAVAILABLE

    prompt_tokens = len(last_trace.prompt_token_ids) if last_trace and last_trace.prompt_token_ids is not None else 0
    completion_tokens = answer.response_token_count
    if completion_tokens is None and last_trace and last_trace.response_token_ids is not None:
        completion_tokens = len(last_trace.response_token_ids)
    usage = (
        RolloutTokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        if completion_tokens is not None
        else None
    )

    failure: RolloutFailure | None = None
    if last_trace is not None and last_trace.failure is not None:
        tf = last_trace.failure
        failure = RolloutFailure(
            exception_type=tf.exception_type,
            category=tf.category,
            cause_type=tf.cause_type,
            operation=tf.operation,
            provider_status_code=tf.provider_status_code,
            retry_disposition=tf.retry_disposition,
        )
    elif exc_type := (answer.error_type or (last_trace.exception_type if last_trace is not None else None)):
        failure = _infra_failure(exc_type)

    grade = _rl_grade_from_answer(answer, status, last_trace)
    attempt = RolloutAttempt(
        schema_version=2,
        attempt_id=task_row.attempt_id,
        rollout_id=rid,
        phase="eval",
        evaluation=task_row.evaluation,
        evaluation_step=task_row.step,
        group_id=f"{task_row.evaluation}:{task_row.task_id}",
        repetition_index=answer.ordinal,
        retry_index=0,
        task_id=task_row.task_id,
        native_uid=answer.native_uid,
        data_source=task_row.data_source,
        task_identity=_task_identity(task_row),
        harness=(
            last_trace.env_class
            if last_trace is not None and last_trace.env_class
            else ("agentic" if task_row.strata.agentic else "rl_eval")
        ),
        stop_reason=last_trace.stop_reason if last_trace is not None else None,
        usage=usage,
        grades=[grade],
        outcome=RolloutOutcome(
            status=status,
            reward=answer.verifier_score if answer.verifier_score is not None else answer.optimization_reward,
            reason=grade.reason or answer.error_type,
        ),
        passed=answer.passed,
        failure=failure,
        error_treatment=answer.error_treatment or (last_trace.error_treatment if last_trace is not None else None),
    )
    return attempt, _conversation_from_rl_traces(traces, attempt_id=task_row.attempt_id, rollout_id=rid, usage=usage)


def _upgrade_existing_rl_attempt(
    attempt: RolloutAttempt,
    conversations: Sequence[RolloutConversation],
    *,
    matched_eval: tuple[EvaluationTaskRow, EvaluationAnswerRow] | None,
    fallback_task: EvaluationTaskRow | None,
) -> RolloutAttempt:
    task_row = matched_eval[0] if matched_eval is not None else fallback_task
    answer_row = matched_eval[1] if matched_eval is not None else None

    updates: dict[str, Any] = {"schema_version": 2}
    if attempt.task_identity is None and task_row is not None:
        updates["task_identity"] = _task_identity(task_row)
    if attempt.data_source is None and task_row is not None and task_row.data_source is not None:
        updates["data_source"] = task_row.data_source
    if attempt.usage is None:
        conv_usage = _usage_from_conversations(conversations)
        if answer_row is not None and answer_row.response_token_count is not None:
            updates["usage"] = RolloutTokenUsage(
                prompt_tokens=conv_usage.prompt_tokens if conv_usage is not None else 0,
                completion_tokens=answer_row.response_token_count,
            )
        elif conv_usage is not None:
            updates["usage"] = conv_usage
    if attempt.passed is None:
        if answer_row is not None:
            updates["passed"] = answer_row.passed
        elif attempt.grades and attempt.grades[-1].verdict is not GradeVerdict.NOT_REPORTED:
            updates["passed"] = attempt.grades[-1].verdict is GradeVerdict.PASS
    if attempt.error_treatment is None and answer_row is not None and answer_row.error_treatment is not None:
        updates["error_treatment"] = answer_row.error_treatment
    if attempt.failure is None and answer_row is not None and answer_row.error_type:
        updates["failure"] = _infra_failure(answer_row.error_type)
    return attempt.model_copy(update=updates)


def _verify_rl_parity(
    target_root: str,
    *,
    expected_attempts: Sequence[RolloutAttempt],
    expected_conversations: Sequence[RolloutConversation],
    source_eval_rows: Sequence[EvaluationTaskRow],
    expected_attempt_meta_rows: int,
    expected_metric_rows: int,
) -> ParityCheck:
    target_view = ReadView(target_root)
    actual_by_key, parity = _verify_rollout_tables(target_view, target_root, expected_attempts, expected_conversations)
    tables = set(target_view.table_names())

    for table_name, expected_count in (
        (RL_ATTEMPTS_TABLE, expected_attempt_meta_rows),
        (METRICS_TABLE, expected_metric_rows),
    ):
        if expected_count:
            actual_count = sum(1 for _ in target_view.iter_rows(table_name)) if table_name in tables else 0
            if actual_count != expected_count:
                raise MigrationValidationError(
                    f"RL {table_name} count mismatch in {target_root!r}: expected {expected_count}, got {actual_count}"
                )

    for attempt in actual_by_key.values():
        if attempt.schema_version != 2:
            raise MigrationValidationError(
                f"RL rollout {attempt.rollout_id!r} still at schema_version={attempt.schema_version}"
            )

    eval_groups: dict[tuple[str, str], list[EvaluationTaskRow]] = defaultdict(list)
    for row in source_eval_rows:
        eval_groups[(row.attempt_id, row.evaluation)].append(row)

    for (attempt_id, evaluation), task_rows in eval_groups.items():
        expected_table = answer_table(evaluation, task_rows)
        actual_table = answer_table_from_rollouts(
            evaluation,
            [
                a
                for a in actual_by_key.values()
                if a.attempt_id == attempt_id and a.phase == "eval" and a.evaluation == evaluation
            ],
        )
        if actual_table.num_rows != expected_table.num_rows:
            raise MigrationValidationError(
                f"RL answer_table row count mismatch for ({attempt_id!r}, {evaluation!r}): "
                f"expected {expected_table.num_rows}, got {actual_table.num_rows}"
            )
        sort_key = lambda r: (r["step"], r["task_id"], r["answer"])  # noqa: E731
        for exp_r, act_r in zip(
            sorted(expected_table.to_pylist(), key=sort_key), sorted(actual_table.to_pylist(), key=sort_key), strict=True
        ):
            for col in _RL_ANSWER_CHECK_COLUMNS:
                if exp_r[col] != act_r[col]:
                    raise MigrationValidationError(
                        f"RL answer_table mismatch on {col!r} for {exp_r['task_id']!r}: {exp_r[col]!r} != {act_r[col]!r}"
                    )
            if not _scores_close(exp_r["score"], act_r["score"]):
                raise MigrationValidationError(
                    f"RL answer_table score mismatch for {exp_r['task_id']!r}: {exp_r['score']} != {act_r['score']}"
                )
    return parity


def migrate_rl_run_records_root(
    source_root: str, target_root: str, *, backup_prefix: str | None = None
) -> MigrationReport:
    """Migrate an RL ``run-records`` FineStore root into unified v2 rollouts."""
    roots = _prepare_roots(source_root, target_root)
    source_root, target_root, in_place = roots.source, roots.target, roots.in_place
    source_view = _open_read_view(source_root)
    if source_view is None:
        raise FileNotFoundError(f"No FineStore archive found at {source_root!r}")
    source_tables = set(source_view.table_names())

    if in_place:
        if (
            isinstance(source_view, ReadView)
            and ROLLOUT_ATTEMPTS_TABLE in source_tables
            and not (source_tables & set(_RL_SUPERSEDED_TABLES))
            and all(a.schema_version == 2 for a in read_rollout_attempts(source_view))
        ):
            return _skipped_report(MigrationKind.RL, source_root, target_root)
    else:
        target_view = _open_read_view(target_root)
        if (
            isinstance(target_view, ReadView)
            and _has_canonical_rollouts(target_view)
            and all(a.schema_version == 2 for a in read_rollout_attempts(target_view))
        ):
            return _skipped_report(MigrationKind.RL, source_root, target_root)

    source_sealed = source_view.is_sealed()
    attempt_meta_rows = (
        [_strip_system_columns(r) for r in source_view.iter_rows(RL_ATTEMPTS_TABLE)]
        if RL_ATTEMPTS_TABLE in source_tables
        else []
    )
    metric_rows = (
        [_strip_system_columns(r) for r in source_view.iter_rows(METRICS_TABLE)]
        if METRICS_TABLE in source_tables
        else []
    )
    eval_task_rows = (
        [_normalize_eval_task_row(r) for r in source_view.iter_rows(EVALUATIONS_TABLE)]
        if EVALUATIONS_TABLE in source_tables
        else []
    )

    traces_by_task: dict[tuple[str, str, int, str, int], list[EvaluationTraceRow]] = defaultdict(list)
    traces_by_uid: dict[tuple[str, str, int, str, int], list[EvaluationTraceRow]] = defaultdict(list)
    if EVALUATION_TRACES_TABLE in source_tables:
        for raw_trace in source_view.iter_rows(EVALUATION_TRACES_TABLE):
            trace = EvaluationTraceRow.model_validate(_strip_system_columns(raw_trace))
            if trace.task_id is not None:
                traces_by_task[(trace.attempt_id, trace.evaluation, trace.step, trace.task_id, trace.ordinal)].append(
                    trace
                )
            traces_by_uid[(trace.attempt_id, trace.evaluation, trace.step, trace.native_uid, trace.ordinal)].append(
                trace
            )
        for trace_list in (*traces_by_task.values(), *traces_by_uid.values()):
            trace_list.sort(key=lambda item: item.trace_index)

    eval_by_rollout_id: dict[tuple[str, str], tuple[EvaluationTaskRow, EvaluationAnswerRow]] = {}
    eval_by_coords: dict[tuple[str, str, int, str, int], tuple[EvaluationTaskRow, EvaluationAnswerRow]] = {}
    task_by_id: dict[tuple[str, str], EvaluationTaskRow] = {}
    for task_row in eval_task_rows:
        task_by_id[(task_row.attempt_id, task_row.task_id)] = task_row
        for ans in task_row.answers:
            if ans.rollout_id is not None:
                eval_by_rollout_id[(task_row.attempt_id, ans.rollout_id)] = (task_row, ans)
            eval_by_coords[(task_row.attempt_id, task_row.evaluation, task_row.step, task_row.task_id, ans.ordinal)] = (
                task_row,
                ans,
            )

    existing_conversations: dict[tuple[str, str], list[RolloutConversation]] = defaultdict(list)
    if ROLLOUT_CONVERSATIONS_TABLE in source_tables:
        for raw_conv in source_view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE):
            conv = RolloutConversation.model_validate(_strip_system_columns(raw_conv))
            existing_conversations[(conv.attempt_id, conv.rollout_id)].append(conv)
        for convs in existing_conversations.values():
            convs.sort(key=lambda item: item.conversation_index)

    migrated_attempts: list[RolloutAttempt] = []
    migrated_conversations: list[RolloutConversation] = []
    covered_rollout_ids: set[tuple[str, str]] = set()
    covered_eval_coords: set[tuple[str, str, int, str, int]] = set()

    if ROLLOUT_ATTEMPTS_TABLE in source_tables:
        for raw_attempt in source_view.iter_rows(ROLLOUT_ATTEMPTS_TABLE):
            attempt = RolloutAttempt.model_validate(_strip_system_columns(raw_attempt))
            convs = existing_conversations.get((attempt.attempt_id, attempt.rollout_id), [])
            coords = (
                (
                    attempt.attempt_id,
                    attempt.evaluation,
                    attempt.evaluation_step,
                    attempt.task_id,
                    attempt.repetition_index,
                )
                if attempt.evaluation is not None and attempt.evaluation_step is not None
                else None
            )
            matched = eval_by_rollout_id.get((attempt.attempt_id, attempt.rollout_id)) or (
                eval_by_coords.get(coords) if coords is not None else None
            )
            upgraded = _upgrade_existing_rl_attempt(
                attempt, convs, matched_eval=matched, fallback_task=task_by_id.get((attempt.attempt_id, attempt.task_id))
            )
            migrated_attempts.append(upgraded)
            migrated_conversations.extend(convs)
            covered_rollout_ids.add((upgraded.attempt_id, upgraded.rollout_id))
            if upgraded.phase == "eval" and coords is not None:
                covered_eval_coords.add(coords)

    for task_row in eval_task_rows:
        for ans in task_row.answers:
            coords = (task_row.attempt_id, task_row.evaluation, task_row.step, task_row.task_id, ans.ordinal)
            if (
                ans.rollout_id is not None and (task_row.attempt_id, ans.rollout_id) in covered_rollout_ids
            ) or coords in covered_eval_coords:
                continue
            traces = (
                traces_by_task.get(coords)
                or traces_by_uid.get(
                    (task_row.attempt_id, task_row.evaluation, task_row.step, ans.native_uid, ans.ordinal)
                )
                or ()
            )
            converted_attempt, converted_conv = _convert_rl_eval_answer(task_row, ans, traces)
            migrated_attempts.append(converted_attempt)
            if converted_conv is not None:
                migrated_conversations.append(converted_conv)
            covered_rollout_ids.add((converted_attempt.attempt_id, converted_attempt.rollout_id))
            covered_eval_coords.add(coords)

    if in_place:
        _ensure_v2_archive(source_root)

    with DataStore.open(target_root, writer_id=MIGRATION_WRITER_ID) as store:
        with store.unbounded_transaction() as transaction:
            _write_rollout_tables(transaction, migrated_attempts, migrated_conversations)
            if not in_place:
                if attempt_meta_rows:
                    _stage_and_replace_table(
                        transaction,
                        RL_ATTEMPTS_TABLE,
                        attempt_meta_rows,
                        metadata=TableMetadata(primary_key=("attempt_id", "field"), on_conflict=OnConflict.SUPERSEDE),
                        schema=arrow_schema(AttemptRow),
                    )
                if metric_rows:
                    _stage_and_replace_table(
                        transaction,
                        METRICS_TABLE,
                        metric_rows,
                        metadata=TableMetadata(
                            primary_key=("attempt_id", "step", "name"), on_conflict=OnConflict.SUPERSEDE
                        ),
                        schema=arrow_schema(MetricRow),
                    )
                _copy_blobs(source_view, transaction)

    parity = _verify_rl_parity(
        target_root,
        expected_attempts=migrated_attempts,
        expected_conversations=migrated_conversations,
        source_eval_rows=eval_task_rows,
        expected_attempt_meta_rows=len(attempt_meta_rows),
        expected_metric_rows=len(metric_rows),
    )
    resolved_backup = _finalize_root(
        source_root,
        target_root,
        in_place=in_place,
        superseded_tables=_RL_SUPERSEDED_TABLES,
        backup_prefix=backup_prefix,
        source_sealed=source_sealed,
    )
    return MigrationReport(
        kind=MigrationKind.RL,
        source_root=source_root,
        target_root=target_root,
        status=MigrationStatus.MIGRATED,
        attempts_written=len(migrated_attempts),
        conversations_written=len(migrated_conversations),
        backup_prefix=resolved_backup,
        parity=parity,
    )


# Discovery, path mirroring, and record swap-over


def classify_root(root: str) -> MigrationKind | None:
    """Classify a FineStore or legacy eval directory by migration kind."""
    view = _open_read_view(root)
    if view is not None:
        if view.read_blob(RUN_OBJECT) is not None:
            return MigrationKind.CURATED
        tables = set(view.table_names())
        if tables & {RL_ATTEMPTS_TABLE, METRICS_TABLE, EVALUATIONS_TABLE, EVALUATION_TRACES_TABLE}:
            return MigrationKind.RL
        if ARCHIVE_SAMPLES_TABLE in tables or ROLLOUT_ATTEMPTS_TABLE in tables:
            return MigrationKind.LEGACY_EVAL
        return None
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
        rel_segments = [seg for seg in src.segments if seg]
        return str(dst / "/".join(rel_segments)) if rel_segments else str(dst)
    tail = "/".join(src.segments[-2:]) if len(src.segments) >= 2 else src.name
    return str(dst / tail)


def _update_eval_records(record_updates: Sequence[tuple[str, str]], new_results_path: str) -> int:
    for source_record_url, target_record_url in record_updates:
        rewritten = read_record(source_record_url).model_copy(update={"results_path": new_results_path})
        target = StoragePath(target_record_url)
        target.parent.mkdirs()
        with open_url(str(target), "w") as handle:
            handle.write(rewritten.model_dump_json(indent=2, by_alias=True))
    return len(record_updates)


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
            results_root = str(StoragePath(record.results_path))
            discovered_from_records.add(results_root)
            source_prefix_by_results.setdefault(results_root, prefix)
            if target_prefix is not None:
                records_by_results[results_root].append(
                    (record_url, mirror_target_path(record_url, target_prefix, source_prefix=prefix))
                )

    candidate_roots = {str(StoragePath(root)) for root in roots} | discovered_from_records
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

    allowed_partitions = set(partitions)
    discovered: list[MigrationTarget] = []
    for source_root in sorted(candidate_roots):
        detected_kind = classify_root(source_root)
        if detected_kind is None:
            logger.info("Skipping unclassifiable root %s", source_root)
            continue
        if kind is not MigrationKind.ALL and detected_kind is not kind:
            continue
        partition = resolve_partition(source_root)
        if allowed_partitions and partition.label not in allowed_partitions:
            continue
        if in_place:
            resolved_target = source_root
        else:
            assert target_prefix is not None
            resolved_target = mirror_target_path(
                source_root, target_prefix, source_prefix=source_prefix_by_results.get(source_root)
            )
            _require_same_partition(source_root, resolved_target)
        discovered.append(
            MigrationTarget(
                kind=detected_kind,
                source_root=source_root,
                target_root=resolved_target,
                partition=partition,
                record_updates=tuple(sorted(records_by_results.get(source_root, ()))),
            )
        )
    return discovered


def group_targets_by_partition(targets: Sequence[MigrationTarget]) -> dict[StoragePartition, list[MigrationTarget]]:
    """Group targets by ``(backend, region_or_cluster)``."""
    grouped: dict[StoragePartition, list[MigrationTarget]] = defaultdict(list)
    for target in targets:
        grouped[target.partition].append(target)
    return dict(sorted(grouped.items()))


# Region-local Zephyr orchestration


_MIGRATORS = {
    MigrationKind.CURATED: migrate_curated_eval_root,
    MigrationKind.LEGACY_EVAL: migrate_legacy_eval_root,
    MigrationKind.RL: migrate_rl_run_records_root,
}


def _migrate_target_worker(target_dict: dict[str, Any]) -> dict[str, Any]:
    source_root, target_root = target_dict["source_root"], target_dict["target_root"]
    kind = MigrationKind(target_dict["kind"])
    record_updates: list[tuple[str, str]] = [(pair[0], pair[1]) for pair in target_dict.get("record_updates") or ()]

    if any(p.startswith("s3://") for p in (source_root, target_root, *(u for pair in record_updates for u in pair))):
        configure_coreweave_s3()

    counters.pipeline.update_counter("rollout_migration/targets_seen", 1)
    if (migrator := _MIGRATORS.get(kind)) is None:
        raise ValueError(f"Unsupported migration kind: {kind!r}")
    report = migrator(source_root, target_root, backup_prefix=target_dict.get("backup_prefix"))

    if record_updates and report.status in (MigrationStatus.MIGRATED, MigrationStatus.SKIPPED):
        report = dataclasses.replace(report, records_updated=_update_eval_records(record_updates, target_root))

    for metric, value in (
        (f"status/{report.status.value}", 1),
        ("attempts_written", report.attempts_written),
        ("conversations_written", report.conversations_written),
        ("artifacts_written", report.artifacts_written),
        ("records_updated", report.records_updated),
    ):
        counters.pipeline.update_counter(f"rollout_migration/{metric}", value)
    return {**dataclasses.asdict(report), "kind": report.kind.value, "status": report.status.value}


def _partition_temp_prefix(partition: StoragePartition, sample_source: str, subpath: str) -> str:
    if partition.backend == "local":
        return tempfile.mkdtemp(prefix=f"zephyr-rollout-migration-{subpath.replace('/', '-')}-")
    if partition.backend == "gcs":
        config = load_cluster_config("marin")
        bucket = config.region_buckets.get(partition.region_or_cluster)
        if bucket is None:
            raise ValueError(f"No region-local GCS temp bucket configured for region {partition.region_or_cluster!r}")
        with use_data_config(config):
            return marin_temp_bucket(1, prefix=subpath, source_prefix=f"gs://{bucket.name}")
    return marin_temp_bucket(1, prefix=subpath, source_prefix=sample_source)


def _partition_resources(
    partition: StoragePartition, *, worker_cpu: float = DEFAULT_WORKER_CPU, worker_ram: str = DEFAULT_WORKER_RAM
) -> tuple[ResourceConfig, ResourceConfig]:
    if partition.backend == "gcs":
        return (
            ResourceConfig(cpu=worker_cpu, ram=worker_ram, regions=[partition.region_or_cluster]),
            ResourceConfig(cpu=0.5, ram="2g", preemptible=False, regions=[partition.region_or_cluster]),
        )
    if partition.backend == "coreweave":
        return (
            ResourceConfig(cpu=worker_cpu, ram=worker_ram, target_cluster="coreweave"),
            ResourceConfig(cpu=0.5, ram="2g", preemptible=False, target_cluster="coreweave"),
        )
    return ResourceConfig(cpu=1, ram="1g"), ResourceConfig(cpu=0.1, ram="1g", preemptible=False)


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
    for target in targets:
        if target.partition != partition:
            raise ValueError(
                f"Target {target.source_root!r} belongs to {target.partition.label}, expected {partition.label}"
            )
        _require_same_partition(target.source_root, target.target_root)

    run_tag = uuid.uuid4().hex[:8]
    sample_source = targets[0].source_root
    resolved_chunk_prefix = chunk_storage_prefix or _partition_temp_prefix(
        partition, sample_source, f"zephyr-rollout-migration/chunks/{partition.region_or_cluster}/{run_tag}"
    )
    resolved_status_dir = (
        prefix_join(status_prefix, f"{partition.backend}-{partition.region_or_cluster}")
        if status_prefix is not None
        else _partition_temp_prefix(
            partition, sample_source, f"zephyr-rollout-migration/status/{partition.region_or_cluster}/{run_tag}"
        )
    )
    if partition.backend != "local":
        _require_same_partition(sample_source, resolved_chunk_prefix)
        _require_same_partition(sample_source, resolved_status_dir)

    worker_resources, coordinator_resources = _partition_resources(
        partition, worker_cpu=worker_cpu, worker_ram=worker_ram
    )
    payloads = [t.to_payload() for t in targets]
    dataset = (
        Dataset.from_list(payloads)
        .map(_migrate_target_worker)
        .write_jsonl(prefix_join(resolved_status_dir, "status-{shard:05d}.jsonl"), skip_existing=True)
    )
    job_name = f"rollout-migrate-{partition.region_or_cluster}"
    ctx = ZephyrContext(
        client=client if client is not None else (LocalClient() if partition.backend == "local" else None),
        max_workers=min(max_workers, len(payloads)),
        resources=worker_resources,
        coordinator_resources=coordinator_resources,
        chunk_storage_prefix=resolved_chunk_prefix,
        name=job_name,
    )
    execution = ctx.execute(dataset, name=job_name)

    reports: list[dict[str, Any]] = []
    for path in execution.results:
        with open_url(path, "r") as handle:
            reports.extend(json.loads(line) for line in handle if line.strip())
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
    partition_summaries: dict[str, dict[str, Any]] = {}
    for partition, partition_targets in group_targets_by_partition(targets).items():
        reports, job_counters = run_partition_migration(
            partition, partition_targets, status_prefix=status_prefix, client=client, max_workers=max_workers
        )
        all_reports.extend(reports)
        partition_summaries[partition.label] = {
            "targets": len(partition_targets),
            "statuses": dict(Counter(r["status"] for r in reports)),
            "counters": job_counters,
        }
    return {"partitions": partition_summaries, "reports": all_reports}


@click.command()
@click.option("--plan", "do_plan", is_flag=True, help="Print the per-partition migration plan without writing.")
@click.option("--run", "do_run", is_flag=True, help="Execute the region-local Zephyr migration jobs.")
@click.option(
    "--target-prefix",
    default=None,
    help="Swap-over destination prefix mirroring relative paths and updating record.json results_path.",
)
@click.option(
    "--in-place",
    is_flag=True,
    help="Publish canonical rollout tables in place, backing up superseded tables for 30 days.",
)
@click.option(
    "--kind",
    type=click.Choice([k.value for k in MigrationKind]),
    default=MigrationKind.ALL.value,
    show_default=True,
    help="Archive kind to migrate.",
)
@click.option(
    "--partition",
    "partitions",
    multiple=True,
    help="Restrict execution to specific partition(s), e.g. gcs:us-central1 or coreweave:us-east-02a.",
)
@click.option("--root", "roots", multiple=True, help="Explicit archive root(s) to migrate. Repeatable.")
@click.option(
    "--records-prefix",
    "records_prefixes",
    multiple=True,
    help=f"Eval record prefix(es) to scan. Defaults to {DEFAULT_SCAN_PREFIXES} when no --root or --rl-prefix is passed.",
)
@click.option(
    "--rl-prefix",
    "rl_prefixes",
    multiple=True,
    help="RL export prefix(es) to scan for run-records FineStore roots. Repeatable.",
)
@click.option("--status-prefix", default=None, help="Prefix for resumable Zephyr status JSONL outputs.")
@click.option(
    "--max-workers",
    default=DEFAULT_MAX_WORKERS,
    show_default=True,
    type=click.IntRange(min=1),
    help="Maximum Zephyr workers per partition.",
)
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
                partition.label: [t.to_payload() for t in part_targets]
                for partition, part_targets in group_targets_by_partition(targets).items()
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
