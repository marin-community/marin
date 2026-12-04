# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Region-local Zephyr bulk migration to unified ``finestore.rl.rollouts`` storage.

Migrates historical curated evaluation archives, legacy lm-eval / Evalchemy / Harbor archives,
and RL ``run-records`` archives into the canonical v2 ``rollout_attempts`` +
``rollout_conversations`` + ``blobs`` layout.

Supports two execution modes:
- ``--target-prefix``: writes migrated archives cleanly under a new prefix mirroring relative
  paths and copies/updates ``record.json`` pointing ``results_path`` to the new archive so
  EvalDash can swap over atomically.
- ``--in-place``: stages and atomically publishes ``rollout_attempts`` +
  ``rollout_conversations`` inside the existing root, verifies parity, then copies superseded
  tables to region-local 30-day backup storage via ``archive_backup.run_backup_prefix`` before
  dropping them.

Discovered roots are partitioned strictly by ``(backend, region_or_cluster)`` so GCS data is
never read or written across regions.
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
from evalrecords.records import (
    DEFAULT_SCAN_PREFIXES,
    read_record,
    scan_records,
)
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
    RolloutMetric,
    RolloutOutcome,
    RolloutTokenUsage,
    ScoredChoice,
    TaskInputRow,
    conversation_from_evidence,
    read_rollout_attempts,
    read_rollout_conversations,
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
from marin.rollouts.evaluation import REUSED_FROM_RUN, run_identity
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
from taskcompendium.evaluation.spec import EVALUATION_SCHEMA_VERSION, EvaluationProtocol, MetricKind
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
_HARBOR_VERIFIER_RELPATHS = ("verifier/test-stdout.txt", "verifier/test-stderr.txt")
_SOTOPIA_SUMMARY_RELPATH = "agent/sotopia-summary.json"
_HARBOR_ATTEMPT_RELPATH_RE = re.compile(r"^[^/]+/attempts/[0-9]{3,}$")
_CURATED_SUPERSEDED_TABLES = (
    ATTEMPTS_TABLE,
    ARCHIVE_SAMPLES_TABLE,
    ARCHIVE_STEPS_TABLE,
    ARCHIVE_ROLLOUTS_TABLE,
)
_LEGACY_EVAL_SUPERSEDED_TABLES = (
    ARCHIVE_SAMPLES_TABLE,
    ARCHIVE_STEPS_TABLE,
    ARCHIVE_ROLLOUTS_TABLE,
)
_RL_SUPERSEDED_TABLES = (
    EVALUATIONS_TABLE,
    EVALUATION_TRACES_TABLE,
)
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


class MigrationKind(StrEnum):
    """Category of historical archive migrated into unified rollouts."""

    CURATED = "curated"
    LEGACY_EVAL = "legacy_eval"
    RL = "rl"
    ALL = "all"


class MigrationStatus(StrEnum):
    """Per-archive outcome emitted by workers and CLI summaries."""

    MIGRATED = "migrated"
    SKIPPED = "skipped"
    DRY_RUN = "dry_run"
    FAILED = "failed"


@dataclass(frozen=True, order=True)
class StoragePartition:
    """Strict locality domain: one storage backend and region or cluster."""

    backend: str
    region_or_cluster: str

    @property
    def label(self) -> str:
        return f"{self.backend}:{self.region_or_cluster}"


@dataclass(frozen=True)
class ParityCheck:
    """Post-migration verification metrics comparing source and migrated stores."""

    source_attempts: int
    target_attempts: int
    conversations: int
    non_empty_transcripts: int
    scores_matched: bool
    pass_fail_matched: bool


@dataclass(frozen=True)
class MigrationReport:
    """Structured outcome for migrating one FineStore root."""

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
    error: str | None = None


@dataclass(frozen=True)
class MigrationTarget:
    """One discovered archive root with its destination, locality, and record updates."""

    kind: MigrationKind
    source_root: str
    target_root: str
    partition: StoragePartition
    record_updates: tuple[tuple[str, str], ...] = ()


# --------------------------------------------------------------------------------------------------
# Storage locality & helpers
# --------------------------------------------------------------------------------------------------


@functools.cache
def _gcs_bucket_region(bucket: str) -> str:
    return get_bucket_location(bucket).lower()


@functools.cache
def _coreweave_bucket_regions() -> dict[str, str]:
    config = load_cluster_config("coreweave")
    mapping: dict[str, str] = {}
    for region, spec in config.region_buckets.items():
        mapping[spec.name] = region
    cw_store = config.stores.get(StoreType.COREWEAVE)
    if cw_store is not None and cw_store.temp_bucket is not None:
        temp_bucket = cw_store.temp_bucket
        region_for_temp = (
            temp_bucket.signing_region.lower()
            if temp_bucket.signing_region is not None
            else next(iter(config.region_buckets), "coreweave")
        )
        mapping.setdefault(temp_bucket.name, region_for_temp)
    return mapping


def resolve_partition(path: str) -> StoragePartition:
    """Resolve the storage ``(backend, region_or_cluster)`` partition for ``path``."""
    parsed = StoragePath(path)
    if parsed.is_local:
        return StoragePartition(backend="local", region_or_cluster="local")
    if parsed.scheme == "gs":
        if not parsed.bucket:
            raise ValueError(f"GCS path is missing a bucket: {path!r}")
        return StoragePartition(backend="gcs", region_or_cluster=_gcs_bucket_region(parsed.bucket))
    if parsed.scheme == "s3":
        if not parsed.bucket:
            raise ValueError(f"S3 path is missing a bucket: {path!r}")
        region = _coreweave_bucket_regions().get(parsed.bucket)
        if region is None:
            raise ValueError(f"S3 bucket {parsed.bucket!r} is not mapped in config/coreweave.yaml")
        return StoragePartition(backend="coreweave", region_or_cluster=region)
    raise ValueError(f"Unsupported storage scheme for migration path: {path!r}")


def _require_same_partition(source: str, target: str) -> StoragePartition:
    source_partition = resolve_partition(source)
    target_partition = resolve_partition(target)
    if source_partition != target_partition:
        raise ValueError(
            f"Refusing cross-region/cross-backend migration: {source!r} ({source_partition.label}) -> "
            f"{target!r} ({target_partition.label})"
        )
    return source_partition


def _backup_prefix_for_root(root: str, kind: str = SUPERSEDED_BACKUP_KIND) -> str:
    parsed = StoragePath(root)
    if parsed.is_local and not parsed.scheme:
        return run_backup_prefix(f"file://{parsed}", kind)
    return run_backup_prefix(root, kind)


def _normalize_root(path: str) -> str:
    return str(StoragePath(path))


def _open_read_view(root: str) -> ReadView | LegacyReadView | None:
    archive_path = StoragePath(FineStoreLayout(root).archive_path)
    if not archive_path.exists():
        return None
    try:
        return ReadView(root)
    except FormatVersionError as exc:
        if exc.found != LEGACY_READ_FORMAT_VERSION:
            raise
        return LegacyReadView(root)


def _ensure_v2_archive(root: str) -> None:
    archive_path = StoragePath(FineStoreLayout(root).archive_path)
    if not archive_path.exists():
        return
    if archive_format_version(root) == LEGACY_READ_FORMAT_VERSION:
        migrate(root)


def _strip_system_columns(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in _SYSTEM_COLUMN_NAMES}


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
        return Outcome.INFRA_ERROR


def _verdict_from_passed(passed: bool | None) -> GradeVerdict:
    if passed is None:
        return GradeVerdict.NOT_REPORTED
    return GradeVerdict.PASS if passed else GradeVerdict.FAIL


def _finite_metrics(values: Mapping[str, Any]) -> list[RolloutMetric]:
    metrics: list[RolloutMetric] = []
    for name, raw in values.items():
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            continue
        value = float(raw)
        if math.isfinite(value):
            metrics.append(RolloutMetric(name=str(name), value=value))
    return metrics


def _copy_blobs(
    reader: ReadView | LegacyReadView, transaction: Transaction, *, skip_names: frozenset[str] = frozenset()
) -> int:
    """Copy existing FineStore blobs into ``transaction``."""
    if BlobTables.DESCRIPTORS not in set(reader.table_names()):
        return 0
    copied = 0
    for row in reader.iter_rows(BlobTables.DESCRIPTORS, columns=["name", "metadata_json"]):
        name = row["name"]
        if name in skip_names:
            continue
        payload = reader.read_blob(name)
        if payload is None:
            continue
        metadata = json.loads(row["metadata_json"]) if row.get("metadata_json") else None
        transaction.write_object(name, payload, metadata)
        copied += 1
    return copied


def _stage_and_replace_table(
    transaction: Transaction,
    name: str,
    rows: Iterable[dict[str, Any]],
    *,
    metadata: TableMetadata,
    schema: pa.Schema,
) -> None:
    staging_name = f"_staged_{name}_{uuid.uuid4().hex[:8]}"
    staged = transaction.create_table(staging_name, metadata=metadata, schema=schema)
    staged.extend(rows)
    transaction.rename_table(staging_name, name, on_conflict=TableNameConflict.REPLACE)


def _backup_and_drop_superseded_tables(
    root: str,
    tables: Sequence[str],
    backup_prefix: str,
) -> str | None:
    """Snapshot each present superseded table under ``backup_prefix`` and drop them atomically."""
    reader = ReadView(root)
    existing = set(reader.table_names())
    present = [name for name in tables if name in existing]
    if not present:
        return None
    for name in present:
        copy_table(reader, name, prefix_join(backup_prefix, name))
    with DataStore.open(root, writer_id=MIGRATION_WRITER_ID) as store:
        with store.unbounded_transaction() as transaction:
            for name in present:
                transaction.drop_table(name)
    return backup_prefix


def _seal_if_needed(root: str, should_seal: bool) -> None:
    if not should_seal:
        return
    with DataStore.open(root, writer_id=MIGRATION_WRITER_ID) as store:
        store.seal()


def _scores_close(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)


def _table_exists(reader: ReadView | LegacyReadView | None, table: str) -> bool:
    return reader is not None and table in set(reader.table_names())


def _is_sealed(reader: ReadView | LegacyReadView) -> bool:
    return reader.is_sealed()


# --------------------------------------------------------------------------------------------------
# 1. Curated evaluation root migration
# --------------------------------------------------------------------------------------------------


def _upgrade_run_descriptor(run: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Upgrade any schema-v3 dataset protocols in ``evaluation/run.json`` to schema v4."""
    changed = False
    upgraded_datasets = []
    for entry in run.get("datasets", ()):
        updated_entry = dict(entry)
        if "protocol" in updated_entry:
            original = updated_entry["protocol"]
            upgraded = upgraded_protocol(original)
            if upgraded != original:
                changed = True
            updated_entry["protocol"] = upgraded
        upgraded_datasets.append(updated_entry)
    return {**run, "datasets": upgraded_datasets}, changed


def _curated_attempt_id(run: Mapping[str, Any]) -> str:
    if "config" in run:
        return run_identity(run)
    return canonical_sha256(run)


def _curated_primary_passed(
    protocol: EvaluationProtocol, score: float | None, grade_passed: bool | None = None
) -> bool | None:
    primary_kind = next(metric.kind for metric in protocol.metrics if metric.name == protocol.primary_metric)
    if primary_kind is MetricKind.BINARY and score is not None:
        return score == 1
    return grade_passed


def _legacy_step_metadata(conversation: Mapping[str, Any]) -> Mapping[str, Any]:
    steps = conversation.get("steps") or ()
    if len(steps) == 1:
        return (steps[0].get("turn") or {}).get("metadata") or {}
    return {}


def _legacy_reused_from_conversations(conversations: Sequence[Mapping[str, Any]]) -> Any:
    for conversation in conversations:
        for step in conversation.get("steps") or ():
            metadata = (step.get("turn") or {}).get("metadata") or {}
            if REUSED_FROM_RUN in metadata:
                return metadata[REUSED_FROM_RUN]
    return None


def _extract_groups(item: Mapping[str, Any], sample: EvalSample | None) -> dict[str, str] | None:
    raw_groups = item.get("groups")
    if not raw_groups and sample is not None and sample.doc:
        try:
            doc = json.loads(sample.doc)
        except json.JSONDecodeError:
            doc = {}
        if isinstance(doc, dict):
            raw_groups = doc.get("groups")
    if not isinstance(raw_groups, Mapping):
        return None
    cleaned = {str(k): str(v) for k, v in raw_groups.items() if v is not None}
    return cleaned or None


def _build_curated_failure(
    raw_failure: Any,
    failure_evidence: Any,
    *,
    outcome: Outcome,
    is_likelihood: bool,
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
        return RolloutFailure(
            exception_type="LikelihoodTransportError" if is_likelihood else "EvaluationError",
            category=ErrorCategory.INFRASTRUCTURE,
            retry_disposition=RetryDisposition.TRANSIENT,
            diagnostics_json=rollout_json(payload),
        )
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
    raw_conversations = raw_blob.get("conversations")
    if isinstance(raw_conversations, list) and raw_conversations:
        result: list[RolloutConversation] = []
        for index, raw_conv in enumerate(raw_conversations):
            decoded = conversation_from_evidence(raw_conv)
            result.append(
                decoded.model_copy(
                    update={
                        "attempt_id": attempt_id,
                        "rollout_id": rollout_id,
                        "conversation_index": index,
                    }
                )
            )
        return result

    if is_likelihood:
        context: str | None = None
        requests = operation.get("requests")
        if isinstance(requests, list) and requests and isinstance(requests[0], Mapping):
            context = requests[0].get("context")
        elif isinstance(operation.get("request"), Mapping):
            context = operation["request"].get("context")
        if context is None and sample is not None:
            context = sample.prompt_text
        if context is not None:
            return [
                RolloutConversation(
                    attempt_id=attempt_id,
                    rollout_id=rollout_id,
                    conversation_index=0,
                    messages=[rollout_message(RolloutChatMessage(role="user", content=str(context)))],
                )
            ]
        return []

    if sample is not None:
        messages = _messages_from_eval_sample(sample, stop_reason=stop_reason, usage=usage)
        if messages:
            return [
                RolloutConversation(
                    attempt_id=attempt_id,
                    rollout_id=rollout_id,
                    conversation_index=0,
                    messages=messages,
                )
            ]
    return []


def _usage_from_conversations(conversations: Sequence[RolloutConversation]) -> RolloutTokenUsage | None:
    generated = [entry for conv in conversations for entry in conv.generated_messages()]
    if not generated:
        return None
    prompt_total = 0
    completion_total = 0
    found = False
    for entry in generated:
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
    raw_item = raw_blob.get("item")
    item: Mapping[str, Any] = raw_item if isinstance(raw_item, Mapping) else {}
    raw_op = item.get("operation")
    operation: Mapping[str, Any] = raw_op if isinstance(raw_op, Mapping) else {}
    raw_convs = raw_blob.get("conversations")
    raw_conversations: list[Any] = raw_convs if isinstance(raw_convs, list) else []

    is_likelihood = (
        ("scores" in raw_blob and "conversations" not in raw_blob)
        or protocol.operation in ("choice_likelihood", "continuation_likelihood")
        or (sample is not None and sample.kind is SampleKind.MULTIPLE_CHOICE)
    )

    if is_likelihood:
        harness = "likelihood"
    elif operation.get("kind") == "agent_episode" or protocol.operation == "agent_episode":
        harness_info = operation.get("harness")
        harness = (
            str(harness_info["kind"])
            if isinstance(harness_info, Mapping) and harness_info.get("kind")
            else "agent_episode"
        )
    else:
        harness = "exact_chat"

    outcome_status = attempt.outcome or _coerce_outcome(raw_blob.get("outcome"))
    stop_reason = attempt.stop_reason if attempt.stop_reason is not None else raw_blob.get("stop_reason")
    if stop_reason is not None:
        stop_reason = str(stop_reason)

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
    usage = explicit_usage or _usage_from_conversations(conversations)

    metrics_dict: dict[str, float] = {}
    if sample is not None and sample.metrics:
        metrics_dict = {name: float(val) for name, val in sample.metrics.items() if math.isfinite(val)}
    raw_grade = raw_blob.get("grade") if isinstance(raw_blob.get("grade"), Mapping) else None
    if not metrics_dict and raw_grade is not None:
        grade_detail = raw_grade.get("detail")
        if isinstance(grade_detail, Mapping) and isinstance(grade_detail.get("metrics"), Mapping):
            metrics_dict = {
                str(name): float(val)
                for name, val in grade_detail["metrics"].items()
                if isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(val)
            }
        elif raw_grade.get("reward") is not None and len(protocol.metrics) == 1:
            reward_val = float(raw_grade["reward"])
            if math.isfinite(reward_val):
                metrics_dict = {protocol.primary_metric: reward_val}

    choices: list[ScoredChoice] | None = None
    target_text: str | None = sample.target_text if sample is not None else None
    if is_likelihood:
        gold_indices = set(operation.get("gold") or ())
        if not gold_indices and sample is not None and sample.target_choice is not None:
            gold_indices = {sample.target_choice}
        if sample is not None and sample.choices is not None:
            choices = [
                ScoredChoice(
                    label=choice.label,
                    text=choice.text,
                    loglikelihood=choice.loglikelihood,
                    is_greedy=choice.is_greedy,
                    is_target=index in gold_indices,
                    is_selected=sample.model_choice == index,
                )
                for index, choice in enumerate(sample.choices)
            ]
        elif isinstance(operation.get("choices"), list):
            raw_scores = raw_blob.get("scores")
            scores_list: list[Any] = raw_scores if isinstance(raw_scores, list) else []
            selected_idx = (
                max(range(len(scores_list)), key=lambda idx: scores_list[idx]["loglikelihood"])
                if outcome_status is Outcome.GRADED and scores_list
                else None
            )
            choices = [
                ScoredChoice(
                    label=str(index),
                    text=str(choice_text),
                    loglikelihood=scores_list[index].get("loglikelihood") if index < len(scores_list) else None,
                    is_greedy=scores_list[index].get("is_greedy") if index < len(scores_list) else None,
                    is_target=index in gold_indices,
                    is_selected=selected_idx == index,
                )
                for index, choice_text in enumerate(operation["choices"])
            ]
        if target_text is None and isinstance(operation.get("request"), Mapping):
            continuation = operation["request"].get("continuation")
            target_text = str(continuation) if continuation is not None else None

    grades: list[RolloutGrade] = []
    if is_likelihood:
        primary_score = metrics_dict.get(protocol.primary_metric)
        if primary_score is None and sample is not None and sample.grading is not None:
            primary_score = sample.grading.score
        passed_val = _curated_primary_passed(protocol, primary_score)
        scores_detail = raw_blob.get("scores")
        if scores_detail is None and sample is not None and sample.grading is not None and sample.grading.detail:
            try:
                scores_detail = json.loads(sample.grading.detail)
            except json.JSONDecodeError:
                scores_detail = []
        grades.append(
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=outcome_status,
                score=primary_score,
                verdict=_verdict_from_passed(passed_val),
                reason=attempt.error or raw_blob.get("error"),
                method="taskcompendium:likelihood",
                metric=protocol.primary_metric,
                detail_json=rollout_json(scores_detail) if scores_detail is not None else None,
            )
        )
    elif raw_grade is not None:
        g_status = _coerce_outcome(raw_grade.get("status") or outcome_status)
        g_score = raw_grade.get("reward") if "reward" in raw_grade else raw_grade.get("score")
        g_passed = raw_grade.get("passed")
        g_detail = raw_grade.get("detail")
        extracted: Any = g_detail.get("extracted") if isinstance(g_detail, Mapping) else None
        if extracted is None and sample is not None:
            extracted = sample.extracted
        if extracted is not None and not isinstance(extracted, str):
            extracted = json.dumps(extracted, allow_nan=False)

        diagnostics = dict(raw_grade.get("diagnostics") or {})
        raw_message = raw_blob.get("evaluation_raw_message")
        recorded_request = raw_blob.get("evaluation_request")
        recorded_request_sha = raw_blob.get("evaluation_request_sha256")
        if len(raw_conversations) == 1 and (
            raw_message is None or (recorded_request is None and recorded_request_sha is None)
        ):
            legacy_meta = _legacy_step_metadata(raw_conversations[0])
            if raw_message is None and "evaluation_raw_message" in legacy_meta:
                raw_message = legacy_meta["evaluation_raw_message"]
            if recorded_request_sha is None and "evaluation_request_sha256" in legacy_meta:
                recorded_request_sha = legacy_meta["evaluation_request_sha256"]
            if recorded_request is None and "evaluation_request" in legacy_meta:
                recorded_request = legacy_meta["evaluation_request"]
        if raw_message is not None:
            diagnostics["evaluation_raw_message"] = raw_message
        if recorded_request_sha is not None:
            diagnostics["evaluation_request_sha256"] = recorded_request_sha
        elif recorded_request is not None:
            diagnostics["evaluation_request_sha256"] = canonical_sha256(recorded_request)
        if raw_blob.get("reused_response_from_retry") is not None:
            diagnostics["reused_response_from_retry"] = raw_blob["reused_response_from_retry"]

        if sample is not None and sample.grading is not None:
            method = sample.grading.method
        elif isinstance(raw_blob.get("task"), Mapping) and isinstance(raw_blob["task"].get("grader"), Mapping):
            method = "taskcompendium:" + str(raw_blob["task"]["grader"].get("kind", "grader"))
        else:
            method = "taskcompendium:grader"

        g_failure = GradingFailure(raw_grade["failure"]) if raw_grade.get("failure") else None
        g_process = GraderProcess.model_validate(raw_grade["process"]) if raw_grade.get("process") else None
        grades.append(
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=g_status,
                score=g_score,
                verdict=_verdict_from_passed(g_passed),
                score_min=None if g_score is None else raw_grade.get("score_min"),
                score_max=None if g_score is None else raw_grade.get("score_max"),
                failure=g_failure,
                reason=raw_grade.get("error") if "error" in raw_grade else raw_grade.get("reason"),
                method=method,
                metric=protocol.primary_metric,
                extracted=extracted,
                detail_json=None if g_detail is None else rollout_json(g_detail),
                diagnostics_json=rollout_json(diagnostics) if diagnostics else None,
                duration_seconds=raw_grade.get("duration_seconds"),
                process=g_process,
            )
        )
    elif sample is not None and sample.grading is not None:
        detail_obj: Any = None
        if sample.grading.detail:
            try:
                parsed_detail = json.loads(sample.grading.detail)
                # Legacy samples wrapped GradeResult inside grading.detail; unwrap inner detail so
                # metric_weights sits at top level of RolloutGrade.detail_json.
                if isinstance(parsed_detail, dict) and isinstance(parsed_detail.get("detail"), dict):
                    detail_obj = parsed_detail["detail"]
                else:
                    detail_obj = parsed_detail
            except json.JSONDecodeError:
                detail_obj = None
        grades.append(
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
                detail_json=None if detail_obj is None else rollout_json(detail_obj),
            )
        )

    primary_score = metrics_dict.get(protocol.primary_metric)
    if primary_score is None and grades:
        primary_score = grades[0].score
    grade_passed = (
        None if not grades or grades[0].verdict is GradeVerdict.NOT_REPORTED else grades[0].verdict is GradeVerdict.PASS
    )
    passed = _curated_primary_passed(protocol, primary_score, grade_passed)

    raw_reused = raw_blob.get(REUSED_FROM_RUN)
    if raw_reused is None and raw_conversations:
        raw_reused = _legacy_reused_from_conversations(raw_conversations)

    ordinal = item.get("source_ordinal")
    if ordinal is None:
        ordinal = source_ordinal

    rollout_attempt = RolloutAttempt(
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
        input_row=TaskInputRow(uri=attempt.dataset, index=ordinal, identity=attempt.source_row),
        sampling_json=rollout_json(raw_blob["options"]) if raw_blob.get("options") is not None else None,
        stop_reason=stop_reason,
        usage=usage,
        grades=grades,
        outcome=RolloutOutcome(
            status=outcome_status,
            reward=primary_score,
            reason=attempt.error or (grades[0].reason if grades else None),
        ),
        passed=passed,
        target_text=target_text,
        choices=choices,
        failure=_build_curated_failure(
            raw_blob.get("failure"),
            raw_blob.get("failure_evidence"),
            outcome=outcome_status,
            is_likelihood=is_likelihood,
        ),
        reused_from=rollout_json(raw_reused) if raw_reused is not None else None,
        metrics=_finite_metrics(metrics_dict),
    )
    return rollout_attempt, conversations


def _verify_curated_parity(
    source_view: ReadView | LegacyReadView,
    target_root: str,
    expected_attempts: Sequence[RolloutAttempt],
    expected_conversations: Sequence[RolloutConversation],
) -> ParityCheck:
    target_view = ReadView(target_root)
    tables = set(target_view.table_names())
    if ROLLOUT_ATTEMPTS_TABLE not in tables or ROLLOUT_CONVERSATIONS_TABLE not in tables:
        raise MigrationValidationError(f"target curated archive {target_root!r} is missing canonical rollout tables")

    raw_run = target_view.read_blob(RUN_OBJECT)
    if raw_run is None:
        raise MigrationValidationError(f"target curated archive {target_root!r} is missing {RUN_OBJECT}")
    run_doc = json.loads(raw_run)
    for entry in run_doc.get("datasets", ()):
        proto = entry.get("protocol") or {}
        if proto.get("schema_version", EVALUATION_SCHEMA_VERSION) < EVALUATION_SCHEMA_VERSION:
            raise MigrationValidationError(f"target curated archive {target_root!r} still has schema_version < 4")
        if "expected_population" in proto:
            raise MigrationValidationError(f"target curated archive {target_root!r} still has expected_population")

    actual_attempts = list(read_rollout_attempts(target_view))
    if len(actual_attempts) != len(expected_attempts):
        raise MigrationValidationError(
            f"curated attempt count mismatch in {target_root!r}: "
            f"expected {len(expected_attempts)}, got {len(actual_attempts)}"
        )

    actual_by_key = {(a.attempt_id, a.rollout_id): a for a in actual_attempts}
    pass_fail_matched = True
    for expected in expected_attempts:
        actual = actual_by_key.get((expected.attempt_id, expected.rollout_id))
        if actual is None:
            raise MigrationValidationError(
                f"missing migrated rollout attempt {expected.rollout_id!r} in {target_root!r}"
            )
        if actual.outcome.status != expected.outcome.status or actual.passed != expected.passed:
            pass_fail_matched = False
            raise MigrationValidationError(
                f"pass/fail or outcome mismatch for {expected.rollout_id!r}: "
                f"expected ({expected.outcome.status}, {expected.passed}), "
                f"got ({actual.outcome.status}, {actual.passed})"
            )

    scores_matched = True
    if isinstance(source_view, ReadView) and SELECTIONS_TABLE in set(source_view.table_names()):
        source_scores = benchmark_scores(source_view)
        target_scores = benchmark_scores(target_view)
        if set(source_scores) != set(target_scores):
            raise MigrationValidationError(
                f"benchmark set mismatch in {target_root!r}: {sorted(source_scores)} != {sorted(target_scores)}"
            )
        for benchmark_name, expected_score in source_scores.items():
            actual_score = target_scores[benchmark_name]
            if actual_score.coverage != expected_score.coverage:
                raise MigrationValidationError(
                    f"coverage mismatch for {benchmark_name!r} in {target_root!r}: "
                    f"expected {expected_score.coverage}, got {actual_score.coverage}"
                )
            if set(actual_score.metrics) != set(expected_score.metrics):
                raise MigrationValidationError(
                    f"metric key mismatch for {benchmark_name!r} in {target_root!r}: "
                    f"{sorted(expected_score.metrics)} != {sorted(actual_score.metrics)}"
                )
            for metric_name, expected_val in expected_score.metrics.items():
                actual_val = actual_score.metrics[metric_name]
                if not _scores_close(expected_val, actual_val):
                    scores_matched = False
                    raise MigrationValidationError(
                        f"metric {benchmark_name}.{metric_name} mismatch in {target_root!r}: "
                        f"expected {expected_val}, got {actual_val}"
                    )

    actual_conv_count = 0
    non_empty_transcripts = 0
    expected_non_empty_ids = {(c.attempt_id, c.rollout_id) for c in expected_conversations if c.messages}
    for attempt in actual_attempts:
        convs = list(
            read_rollout_conversations(target_view, attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id)
        )
        actual_conv_count += len(convs)
        has_messages = any(conv.messages for conv in convs)
        if has_messages:
            non_empty_transcripts += 1
        elif (attempt.attempt_id, attempt.rollout_id) in expected_non_empty_ids:
            raise MigrationValidationError(
                f"migrated attempt {attempt.rollout_id!r} in {target_root!r} lost its transcript"
            )

    if actual_conv_count != len(expected_conversations):
        raise MigrationValidationError(
            f"conversation count mismatch in {target_root!r}: "
            f"expected {len(expected_conversations)}, got {actual_conv_count}"
        )

    return ParityCheck(
        source_attempts=len(expected_attempts),
        target_attempts=len(actual_attempts),
        conversations=actual_conv_count,
        non_empty_transcripts=non_empty_transcripts,
        scores_matched=scores_matched,
        pass_fail_matched=pass_fail_matched,
    )


def migrate_curated_eval_root(
    source_root: str,
    target_root: str,
    *,
    backup_prefix: str | None = None,
) -> MigrationReport:
    """Migrate a curated TaskSpec evaluation FineStore root into canonical rollout tables.

    Pure and idempotent per FineStore root. Drops ``STARTED`` rows from ``evaluation_attempts``,
    decodes both canonical and legacy ``steps`` evidence blobs via ``conversation_from_evidence``,
    upgrades schema-v3 protocols in ``evaluation/run.json`` to v4, and verifies score/coverage parity.
    """
    source_root = _normalize_root(source_root)
    target_root = _normalize_root(target_root)
    _require_same_partition(source_root, target_root)
    in_place = source_root == target_root

    source_view = _open_read_view(source_root)
    if source_view is None:
        raise FileNotFoundError(f"No FineStore archive found at {source_root!r}")
    raw_run = source_view.read_blob(RUN_OBJECT)
    if raw_run is None:
        raise ValueError(f"Curated evaluation root {source_root!r} is missing {RUN_OBJECT}")

    source_tables = set(source_view.table_names())
    run_doc = json.loads(raw_run)
    upgraded_run, run_upgraded = _upgrade_run_descriptor(run_doc)

    # Idempotency check for already-migrated roots.
    if in_place:
        if (
            isinstance(source_view, ReadView)
            and ROLLOUT_ATTEMPTS_TABLE in source_tables
            and ROLLOUT_CONVERSATIONS_TABLE in source_tables
            and ATTEMPTS_TABLE not in source_tables
            and not run_upgraded
        ):
            return MigrationReport(
                kind=MigrationKind.CURATED,
                source_root=source_root,
                target_root=target_root,
                status=MigrationStatus.SKIPPED,
            )
    else:
        target_view = _open_read_view(target_root)
        if (
            isinstance(target_view, ReadView)
            and ROLLOUT_ATTEMPTS_TABLE in set(target_view.table_names())
            and ROLLOUT_CONVERSATIONS_TABLE in set(target_view.table_names())
            and target_view.read_blob(RUN_OBJECT) is not None
        ):
            return MigrationReport(
                kind=MigrationKind.CURATED,
                source_root=source_root,
                target_root=target_root,
                status=MigrationStatus.SKIPPED,
            )

    source_sealed = _is_sealed(source_view)
    selection_rows: list[dict[str, Any]] = []
    selection_ordinal: dict[tuple[str, str], int] = {}
    if SELECTIONS_TABLE in source_tables:
        for row in source_view.iter_rows(SELECTIONS_TABLE):
            cleaned = _strip_system_columns(row)
            selection_rows.append(cleaned)
            selection_ordinal[(cleaned["dataset"], cleaned["source_row"])] = cleaned["source_ordinal"]

    rollout_attempts: list[RolloutAttempt] = []
    rollout_conversations: list[RolloutConversation] = []
    if (
        ROLLOUT_ATTEMPTS_TABLE in source_tables
        and ATTEMPTS_TABLE not in source_tables
        and isinstance(source_view, ReadView)
    ):
        rollout_attempts = list(read_rollout_attempts(source_view))
        for attempt in rollout_attempts:
            rollout_conversations.extend(
                read_rollout_conversations(source_view, attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id)
            )
    else:
        protocols_by_dataset: dict[str, EvaluationProtocol] = {
            entry["dataset"]: EvaluationProtocol.model_validate(entry["protocol"])
            for entry in upgraded_run.get("datasets", ())
        }
        samples_by_key: dict[tuple[str, str], EvalSample] = {}
        if ARCHIVE_SAMPLES_TABLE in source_tables:
            samples_table = source_view.scan(ARCHIVE_SAMPLES_TABLE)
            if samples_table is not None:
                for row in samples_table.to_pylist(maps_as_pydicts="strict"):
                    sample = sample_from_archive_row(row)
                    samples_by_key[(row.get(TRIAL_ID_COLUMN) or "", sample.doc_id)] = sample

        attempt_id = _curated_attempt_id(upgraded_run)
        finished_attempts: list[Attempt] = []
        if ATTEMPTS_TABLE in source_tables:
            for row in source_view.iter_rows(ATTEMPTS_TABLE):
                parsed = attempt_from_row(row)
                if parsed.phase is AttemptPhase.FINISHED:
                    finished_attempts.append(parsed)

        for finished in finished_attempts:
            protocol = protocols_by_dataset[finished.dataset]
            trial_id = f"{finished.dataset}/{finished.trial}/{finished.retry}"
            sample = samples_by_key.get((trial_id, finished.task_id))
            raw_blob: Mapping[str, Any] = {}
            if finished.result_blob:
                blob_bytes = source_view.read_blob(finished.result_blob)
                if blob_bytes is not None:
                    raw_blob = json.loads(blob_bytes)
            converted_attempt, converted_convs = _convert_curated_attempt(
                finished,
                attempt_id=attempt_id,
                protocol=protocol,
                sample=sample,
                raw_blob=raw_blob,
                source_ordinal=selection_ordinal.get((finished.dataset, finished.source_row)),
            )
            rollout_attempts.append(converted_attempt)
            rollout_conversations.extend(converted_convs)

    if in_place:
        _ensure_v2_archive(source_root)
        # Re-open source view before mutating so parity can compare against pre-migration state.
        pre_migration_view = ReadView(source_root)
    else:
        pre_migration_view = source_view

    upgraded_run_bytes = json.dumps(upgraded_run, allow_nan=False).encode()
    with DataStore.open(target_root, writer_id=MIGRATION_WRITER_ID) as store:
        with store.unbounded_transaction() as transaction:
            _stage_and_replace_table(
                transaction,
                ROLLOUT_ATTEMPTS_TABLE,
                (item.model_dump() for item in rollout_attempts),
                metadata=TableMetadata(primary_key=ROLLOUT_ATTEMPT_KEY, on_conflict=OnConflict.SUPERSEDE),
                schema=arrow_schema(RolloutAttempt),
            )
            _stage_and_replace_table(
                transaction,
                ROLLOUT_CONVERSATIONS_TABLE,
                (item.model_dump() for item in rollout_conversations),
                metadata=TableMetadata(primary_key=ROLLOUT_CONVERSATION_KEY, on_conflict=OnConflict.SUPERSEDE),
                schema=arrow_schema(RolloutConversation),
            )
            if not in_place and selection_rows:
                _stage_and_replace_table(
                    transaction,
                    SELECTIONS_TABLE,
                    selection_rows,
                    metadata=TableMetadata(primary_key=("dataset", "source_row"), schema_version=1),
                    schema=arrow_schema(Selection),
                )
            if not in_place:
                _copy_blobs(source_view, transaction, skip_names=frozenset({RUN_OBJECT}))
            transaction.write_object(RUN_OBJECT, upgraded_run_bytes)

    parity = _verify_curated_parity(pre_migration_view, target_root, rollout_attempts, rollout_conversations)

    resolved_backup: str | None = None
    if in_place:
        destination = backup_prefix or _backup_prefix_for_root(source_root)
        resolved_backup = _backup_and_drop_superseded_tables(source_root, _CURATED_SUPERSEDED_TABLES, destination)

    _seal_if_needed(target_root, source_sealed)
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


# --------------------------------------------------------------------------------------------------
# 2. Legacy eval root migration (lm-eval / Evalchemy / Harbor)
# --------------------------------------------------------------------------------------------------


def _trial_id_from_sample(sample: EvalSample) -> str:
    uri = sample.trajectory_uri
    if sample.kind is not SampleKind.AGENTIC or not uri or uri.startswith(_ARCHIVE_URI_PREFIX):
        return ""
    segments = urlsplit(uri).path.split("/")
    if len(segments) >= 3 and segments[-2:] == ["agent", "trajectory.json"]:
        return segments[-3]
    if len(segments) >= 2 and segments[-2] == "trajectories" and segments[-1].endswith(".json"):
        return segments[-1][: -len(".json")]
    return ""


def _messages_from_eval_sample(
    sample: EvalSample,
    *,
    stop_reason: str | None = None,
    usage: RolloutTokenUsage | None = None,
) -> list[Any]:
    messages = []
    if sample.prompt_messages is not None:
        for msg in sample.prompt_messages:
            messages.append(rollout_message(RolloutChatMessage(role=msg.role or "user", content=msg.content)))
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


def _conversation_from_atif(
    trajectory: Mapping[str, Any],
    *,
    attempt_id: str,
    rollout_id: str,
) -> tuple[RolloutConversation, RolloutTokenUsage | None]:
    messages = []
    prompt_total = 0
    completion_total = 0
    has_usage = False
    for step in trajectory.get("steps") or ():
        if not isinstance(step, Mapping):
            continue
        source = str(step.get("source") or "user")
        content = step.get("message")
        if source in ("agent", "assistant"):
            raw_tool_calls = step.get("tool_calls") or ()
            tool_calls: list[ToolCall] = []
            for idx, call in enumerate(raw_tool_calls):
                if not isinstance(call, Mapping):
                    continue
                call_id = str(call.get("tool_call_id") or call.get("id") or f"call-{idx}")
                fn_name = str(call.get("function_name") or call.get("name") or "")
                arguments = call.get("arguments")
                if arguments is None:
                    arguments = {}
                tool_calls.append(ToolCall(id=call_id, name=fn_name, arguments=arguments))
            raw_metrics = step.get("metrics")
            metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
            step_prompt = metrics.get("prompt_tokens")
            step_completion = metrics.get("completion_tokens")
            step_usage: RolloutTokenUsage | None = None
            if step_prompt is not None or step_completion is not None:
                p_tok = int(step_prompt or 0)
                c_tok = int(step_completion or 0)
                step_usage = RolloutTokenUsage(prompt_tokens=p_tok, completion_tokens=c_tok)
                prompt_total += p_tok
                completion_total += c_tok
                has_usage = True
            raw_annotations = step.get("annotations")
            annotations: Mapping[str, Any] = raw_annotations if isinstance(raw_annotations, Mapping) else {}
            reasoning = step.get("reasoning_content")
            reasoning_str = str(reasoning) if reasoning is not None else None
            generation = ModelGeneration(
                prompt_token_ids=(
                    list(metrics["prompt_token_ids"]) if metrics.get("prompt_token_ids") is not None else None
                ),
                response_token_ids=(
                    list(metrics["completion_token_ids"]) if metrics.get("completion_token_ids") is not None else None
                ),
                logprobs=list(metrics["logprobs"]) if metrics.get("logprobs") is not None else None,
                stop_reason=str(annotations["stop_reason"]) if annotations.get("stop_reason") else None,
                reasoning=reasoning_str,
                model=str(step["model_name"]) if step.get("model_name") is not None else None,
                cost_usd=float(metrics["cost_usd"]) if metrics.get("cost_usd") is not None else None,
                usage=step_usage,
            )
            chat = RolloutChatMessage(
                role="assistant",
                content=content,
                reasoning_content=reasoning_str,
                tool_calls=tuple(tool_calls) if tool_calls else None,
            )
            messages.append(rollout_message(chat, generation))
            observation = step.get("observation")
            if isinstance(observation, Mapping):
                for obs in observation.get("results") or ():
                    if not isinstance(obs, Mapping):
                        continue
                    messages.append(
                        rollout_message(
                            RolloutChatMessage(
                                role="tool",
                                content=obs.get("content"),
                                tool_call_id=(
                                    str(obs["source_call_id"]) if obs.get("source_call_id") is not None else None
                                ),
                            )
                        )
                    )
        else:
            messages.append(rollout_message(RolloutChatMessage(role=source, content=content)))

    if not has_usage and isinstance(trajectory.get("final_metrics"), Mapping):
        final_metrics = trajectory["final_metrics"]
        if (
            final_metrics.get("total_prompt_tokens") is not None
            or final_metrics.get("total_completion_tokens") is not None
        ):
            prompt_total = int(final_metrics.get("total_prompt_tokens") or 0)
            completion_total = int(final_metrics.get("total_completion_tokens") or 0)
            has_usage = True

    usage = RolloutTokenUsage(prompt_tokens=prompt_total, completion_tokens=completion_total) if has_usage else None
    return (
        RolloutConversation(
            attempt_id=attempt_id,
            rollout_id=rollout_id,
            conversation_index=0,
            messages=messages,
        ),
        usage,
    )


def _harbor_attempt_dir(source_root: str, trial_id: str, trajectory_uri: str | None) -> StoragePath | None:
    """Locate a Harbor trial's attempt directory containing verifier streams or summaries."""
    if trial_id:
        jobs_dir = StoragePath(source_root) / "harbor_jobs"
        if jobs_dir.isdir():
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
    artifacts: list[RolloutArtifact] = []
    blobs: dict[str, bytes] = {}
    if raw_trajectory is not None:
        blob_name = f"rollout-artifacts/{attempt_id}/{rollout_id}/agent/trajectory.json"
        blobs[blob_name] = raw_trajectory
        artifacts.append(
            RolloutArtifact(
                path="agent/trajectory.json",
                uri=build_uri(BlobTables.DESCRIPTORS, blob_name),
                size_bytes=len(raw_trajectory),
            )
        )
    attempt_dir = _harbor_attempt_dir(source_root, trial_id, trajectory_uri)
    if attempt_dir is None:
        return artifacts, blobs
    for relpath in (*_HARBOR_VERIFIER_RELPATHS, _SOTOPIA_SUMMARY_RELPATH):
        file_path = attempt_dir / relpath
        if not file_path.exists():
            continue
        data = file_path.read_bytes()
        blob_name = f"rollout-artifacts/{attempt_id}/{rollout_id}/{relpath}"
        blobs[blob_name] = data
        artifacts.append(
            RolloutArtifact(
                path=relpath,
                uri=build_uri(BlobTables.DESCRIPTORS, blob_name),
                size_bytes=len(data),
            )
        )
    return artifacts, blobs


def _read_legacy_eval_samples(
    source_root: str,
    source_view: ReadView | LegacyReadView | None,
) -> tuple[list[tuple[EvalSample, str, str]], tuple[LegacySampleFile, ...]]:
    """Read ``(sample, trial_id, extraction_filter)`` rows from FineStore ``samples`` or ``samples_*.parquet``."""
    rows: list[tuple[EvalSample, str, str]] = []
    parquet_files: tuple[LegacySampleFile, ...] = ()
    if _table_exists(source_view, ARCHIVE_SAMPLES_TABLE):
        assert source_view is not None
        table = source_view.scan(ARCHIVE_SAMPLES_TABLE)
        if table is not None:
            for row in table.to_pylist(maps_as_pydicts="strict"):
                sample = sample_from_archive_row(row)
                trial_id = str(row.get(TRIAL_ID_COLUMN) or "") or _trial_id_from_sample(sample)
                flt = str(row.get(FILTER_COLUMN) or (sample.grading.filter if sample.grading else "") or "")
                rows.append((sample, trial_id, flt))
        return rows, parquet_files

    parquet_files = legacy_sample_files(source_root)
    for legacy_file in parquet_files:
        with StoragePath(legacy_file.source).open("rb") as handle:
            table = pq.read_table(handle)
        for row in table.to_pylist():
            sample = sample_from_archive_row(row)
            trial_id = str(row.get(TRIAL_ID_COLUMN) or "") or _trial_id_from_sample(sample)
            flt = str(row.get(FILTER_COLUMN) or (sample.grading.filter if sample.grading else "") or "")
            rows.append((sample, trial_id, flt))
    return rows, parquet_files


def _grade_from_legacy_sample(sample: EvalSample, flt: str) -> RolloutGrade:
    grading = sample.grading
    grade_filter = (grading.filter if grading and grading.filter else None) or (flt or None)
    grade_metric = grading.metric if grading else None
    grade_score = grading.score if grading else None
    if grade_score is None and sample.metrics:
        if grade_metric and grade_metric in sample.metrics:
            grade_score = sample.metrics[grade_metric]
        else:
            grade_score = next(iter(sample.metrics.values()))
    grade_passed = grading.passed if (grading is not None and grading.passed is not None) else sample.correct
    status = Outcome.GRADED if (grade_score is not None or grade_passed is not None) else Outcome.UNAVAILABLE
    method = (
        grading.method if grading else ("harbor:verifier" if sample.kind is SampleKind.AGENTIC else "lm-eval:default")
    )
    detail_json = grading.detail if (grading and grading.detail and grading.detail != "{}") else None
    return RolloutGrade(
        source=GraderSource.TASK_GRADING,
        status=status,
        score=grade_score,
        verdict=_verdict_from_passed(grade_passed),
        method=method,
        metric=grade_metric,
        filter=grade_filter,
        extracted=sample.extracted,
        detail_json=detail_json,
    )


def _legacy_repetition_index(trial_id: str, trial_ordinals: Mapping[str, int]) -> int:
    if trial_id.isdigit():
        return int(trial_id)
    return trial_ordinals[trial_id]


def _verify_legacy_eval_parity(
    target_root: str,
    expected_attempts: Sequence[RolloutAttempt],
    expected_conversations: Sequence[RolloutConversation],
) -> ParityCheck:
    target_view = ReadView(target_root)
    tables = set(target_view.table_names())
    if ROLLOUT_ATTEMPTS_TABLE not in tables or ROLLOUT_CONVERSATIONS_TABLE not in tables:
        raise MigrationValidationError(f"target legacy eval archive {target_root!r} is missing canonical rollout tables")

    actual_attempts = list(read_rollout_attempts(target_view))
    if len(actual_attempts) != len(expected_attempts):
        raise MigrationValidationError(
            f"legacy eval attempt count mismatch in {target_root!r}: "
            f"expected {len(expected_attempts)}, got {len(actual_attempts)}"
        )

    actual_by_key = {(a.attempt_id, a.rollout_id): a for a in actual_attempts}
    expected_non_empty = {(c.attempt_id, c.rollout_id) for c in expected_conversations if c.messages}
    conv_count = 0
    non_empty = 0

    for expected in expected_attempts:
        actual = actual_by_key.get((expected.attempt_id, expected.rollout_id))
        if actual is None:
            raise MigrationValidationError(f"missing migrated rollout {expected.rollout_id!r} in {target_root!r}")
        if actual.passed != expected.passed or actual.outcome.status != expected.outcome.status:
            raise MigrationValidationError(f"pass/fail mismatch for {expected.rollout_id!r} in {target_root!r}")
        if len(actual.grades) != len(expected.grades):
            raise MigrationValidationError(
                f"grade count mismatch for {expected.rollout_id!r}: "
                f"expected {len(expected.grades)}, got {len(actual.grades)}"
            )
        for exp_g, act_g in zip(expected.grades, actual.grades, strict=True):
            if (
                exp_g.filter != act_g.filter
                or exp_g.verdict != act_g.verdict
                or not _scores_close(exp_g.score, act_g.score)
            ):
                raise MigrationValidationError(f"grade mismatch for {expected.rollout_id!r} filter={exp_g.filter!r}")
        exp_metrics = {m.name: m.value for m in expected.metrics}
        act_metrics = {m.name: m.value for m in actual.metrics}
        if set(exp_metrics) != set(act_metrics):
            raise MigrationValidationError(f"metric keys mismatch for {expected.rollout_id!r}")
        for name, val in exp_metrics.items():
            if not _scores_close(val, act_metrics[name]):
                raise MigrationValidationError(f"metric {name!r} mismatch for {expected.rollout_id!r}")
        for artifact in expected.artifacts:
            resolved = target_view.resolve(artifact.uri)
            if resolved is None or len(resolved) != artifact.size_bytes:
                raise MigrationValidationError(
                    f"artifact {artifact.path!r} failed resolution for {expected.rollout_id!r}"
                )

        convs = list(read_rollout_conversations(target_view, attempt_id=actual.attempt_id, rollout_id=actual.rollout_id))
        conv_count += len(convs)
        if any(c.messages for c in convs):
            non_empty += 1
        elif (expected.attempt_id, expected.rollout_id) in expected_non_empty:
            raise MigrationValidationError(f"lost non-empty transcript for {expected.rollout_id!r}")

    if conv_count != len(expected_conversations):
        raise MigrationValidationError(
            f"conversation count mismatch in {target_root!r}: expected {len(expected_conversations)}, got {conv_count}"
        )

    return ParityCheck(
        source_attempts=len(expected_attempts),
        target_attempts=len(actual_attempts),
        conversations=conv_count,
        non_empty_transcripts=non_empty,
        scores_matched=True,
        pass_fail_matched=True,
    )


def migrate_legacy_eval_root(
    source_root: str,
    target_root: str,
    *,
    backup_prefix: str | None = None,
) -> MigrationReport:
    """Migrate a historical lm-eval / Evalchemy / Harbor root into canonical rollout tables.

    Reads either a FineStore v1/v2 ``samples`` table or legacy ``samples_*.parquet`` files,
    groups multi-filter rows for the same ``(task, doc_id, trial_id)`` into one ``RolloutAttempt``
    with one ``RolloutGrade`` per filter, converts prompts+outputs or ATIF trajectories into
    ``RolloutConversation`` rows, and archives Harbor verifier streams + sotopia summaries into
    ``blobs``.
    """
    source_root = _normalize_root(source_root)
    target_root = _normalize_root(target_root)
    _require_same_partition(source_root, target_root)
    in_place = source_root == target_root

    source_view = _open_read_view(source_root)
    source_tables = set(source_view.table_names()) if source_view is not None else set()

    # Idempotency check.
    if in_place:
        has_legacy_parquets = bool(legacy_sample_files(source_root)) if StoragePath(source_root).exists() else False
        if (
            isinstance(source_view, ReadView)
            and ROLLOUT_ATTEMPTS_TABLE in source_tables
            and ROLLOUT_CONVERSATIONS_TABLE in source_tables
            and ARCHIVE_SAMPLES_TABLE not in source_tables
            and not has_legacy_parquets
        ):
            return MigrationReport(
                kind=MigrationKind.LEGACY_EVAL,
                source_root=source_root,
                target_root=target_root,
                status=MigrationStatus.SKIPPED,
            )
    else:
        target_view = _open_read_view(target_root)
        if (
            isinstance(target_view, ReadView)
            and ROLLOUT_ATTEMPTS_TABLE in set(target_view.table_names())
            and ROLLOUT_CONVERSATIONS_TABLE in set(target_view.table_names())
        ):
            return MigrationReport(
                kind=MigrationKind.LEGACY_EVAL,
                source_root=source_root,
                target_root=target_root,
                status=MigrationStatus.SKIPPED,
            )

    source_rows, parquet_files = _read_legacy_eval_samples(source_root, source_view)
    if not source_rows:
        return MigrationReport(
            kind=MigrationKind.LEGACY_EVAL,
            source_root=source_root,
            target_root=target_root,
            status=MigrationStatus.SKIPPED,
        )

    source_sealed = _is_sealed(source_view) if source_view is not None else True
    grouped: dict[tuple[str, str, str], dict[str, EvalSample]] = defaultdict(dict)
    trials_by_doc: dict[tuple[str, str], set[str]] = defaultdict(set)
    for sample, trial_id, flt in source_rows:
        grouped[(sample.task, sample.doc_id, trial_id)][flt] = sample
        trials_by_doc[(sample.task, sample.doc_id)].add(trial_id)

    attempt_id = f"legacy-{hashlib.sha256(source_root.encode()).hexdigest()[:16]}"
    rollout_attempts: list[RolloutAttempt] = []
    rollout_conversations: list[RolloutConversation] = []
    all_blobs: dict[str, bytes] = {}

    for (task, doc_id, trial_id), by_filter in sorted(grouped.items()):
        non_empty_filters = sorted(f for f in by_filter if f)
        chosen_filter: str = (
            (primary_filter(non_empty_filters) or non_empty_filters[0])
            if len(non_empty_filters) > 1
            else (non_empty_filters[0] if non_empty_filters else "")
        )
        ordered_filters = [chosen_filter] + [f for f in sorted(by_filter) if f != chosen_filter]
        rep = by_filter[chosen_filter]

        trial_ordinals = {tid: idx for idx, tid in enumerate(sorted(trials_by_doc[(task, doc_id)]))}
        rep_index = _legacy_repetition_index(trial_id, trial_ordinals)
        rid = f"{task}/{doc_id}/{trial_id}" if trial_id else f"{task}/{doc_id}/{rep_index}"

        grades = [_grade_from_legacy_sample(by_filter[flt], flt) for flt in ordered_filters]
        merged_metrics: dict[str, float] = {}
        # Populate secondary filters first so primary filter wins on any key collision.
        for flt in reversed(ordered_filters):
            for m_name, m_val in by_filter[flt].metrics.items():
                if math.isfinite(m_val):
                    merged_metrics[m_name] = float(m_val)

        choices: list[ScoredChoice] | None = None
        if rep.kind is SampleKind.MULTIPLE_CHOICE and rep.choices is not None:
            choices = [
                ScoredChoice(
                    label=choice.label,
                    text=choice.text,
                    loglikelihood=choice.loglikelihood,
                    is_greedy=choice.is_greedy,
                    is_target=rep.target_choice == index,
                    is_selected=rep.model_choice == index,
                )
                for index, choice in enumerate(rep.choices)
            ]

        harness = "harbor" if rep.kind is SampleKind.AGENTIC else "lm-eval"
        raw_trajectory: bytes | None = None
        usage: RolloutTokenUsage | None = None
        conversation: RolloutConversation | None = None

        if rep.kind is SampleKind.AGENTIC and rep.trajectory_uri:
            if rep.trajectory_uri.startswith(_ARCHIVE_URI_PREFIX) and source_view is not None:
                raw_trajectory = source_view.resolve(rep.trajectory_uri)
            elif not rep.trajectory_uri.startswith(_ARCHIVE_URI_PREFIX):
                try:
                    raw_trajectory = StoragePath(rep.trajectory_uri).read_bytes()
                except FileNotFoundError:
                    logger.warning("legacy trajectory missing during migration: %s", rep.trajectory_uri)
            if raw_trajectory is not None:
                try:
                    trajectory_doc = json.loads(raw_trajectory)
                except (json.JSONDecodeError, ValueError):
                    logger.warning("unparseable trajectory JSON for %s", rid)
                else:
                    if isinstance(trajectory_doc, Mapping):
                        conversation, usage = _conversation_from_atif(
                            trajectory_doc, attempt_id=attempt_id, rollout_id=rid
                        )
        else:
            messages = _messages_from_eval_sample(rep)
            if messages:
                conversation = RolloutConversation(
                    attempt_id=attempt_id,
                    rollout_id=rid,
                    conversation_index=0,
                    messages=messages,
                )

        artifacts: list[RolloutArtifact] = []
        if rep.kind is SampleKind.AGENTIC:
            artifacts, item_blobs = _collect_harbor_artifacts(
                source_root,
                trial_id,
                rep.trajectory_uri,
                attempt_id=attempt_id,
                rollout_id=rid,
                raw_trajectory=raw_trajectory,
            )
            all_blobs.update(item_blobs)

        primary_grade = grades[0]
        passed = rep.correct
        if passed is None and primary_grade.verdict is not GradeVerdict.NOT_REPORTED:
            passed = primary_grade.verdict is GradeVerdict.PASS

        groups = _extract_groups({}, rep)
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
                groups=groups,
                harness=harness,
                input_row=TaskInputRow(uri=source_root, identity=doc_id),
                usage=usage,
                grades=grades,
                outcome=RolloutOutcome(status=primary_grade.status, reward=primary_grade.score),
                passed=passed,
                target_text=rep.target_text,
                choices=choices,
                artifacts=artifacts,
                metrics=_finite_metrics(merged_metrics),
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
            _stage_and_replace_table(
                transaction,
                ROLLOUT_ATTEMPTS_TABLE,
                (item.model_dump() for item in rollout_attempts),
                metadata=TableMetadata(primary_key=ROLLOUT_ATTEMPT_KEY, on_conflict=OnConflict.SUPERSEDE),
                schema=arrow_schema(RolloutAttempt),
            )
            _stage_and_replace_table(
                transaction,
                ROLLOUT_CONVERSATIONS_TABLE,
                (item.model_dump() for item in rollout_conversations),
                metadata=TableMetadata(primary_key=ROLLOUT_CONVERSATION_KEY, on_conflict=OnConflict.SUPERSEDE),
                schema=arrow_schema(RolloutConversation),
            )

    parity = _verify_legacy_eval_parity(target_root, rollout_attempts, rollout_conversations)

    resolved_backup: str | None = None
    if in_place:
        destination = backup_prefix or _backup_prefix_for_root(source_root)
        resolved_backup = _backup_and_drop_superseded_tables(source_root, _LEGACY_EVAL_SUPERSEDED_TABLES, destination)
        if parquet_files:
            parquet_backup = prefix_join(destination, "legacy_parquets")
            archive_legacy_sample_files(source_root, parquet_backup, files=parquet_files)
            resolved_backup = destination

    _seal_if_needed(target_root, source_sealed)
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


# --------------------------------------------------------------------------------------------------
# 3. RL run-records root migration
# --------------------------------------------------------------------------------------------------


def _normalize_eval_task_row(raw: Mapping[str, Any]) -> EvaluationTaskRow:
    """Normalize legacy ``legacy_agentic`` / ``agentic`` and legacy verification statuses."""
    data = _strip_system_columns(raw)
    legacy_agentic = data.pop("legacy_agentic", None)
    if legacy_agentic is None and isinstance(data.get("agentic"), bool):
        legacy_agentic = data.pop("agentic")
    if isinstance(legacy_agentic, bool):
        strata = dict(data.get("strata") or {})
        if "agentic" not in strata or strata["agentic"] is None or legacy_agentic:
            strata["agentic"] = legacy_agentic
        data["strata"] = strata
    if isinstance(data.get("outcome"), str):
        data["outcome"] = normalize_verification_status(data["outcome"])
    if isinstance(data.get("answers"), list):
        normalized_answers = []
        for ans in data["answers"]:
            if isinstance(ans, Mapping):
                ans_copy = dict(ans)
                if isinstance(ans_copy.get("verification_status"), str):
                    ans_copy["verification_status"] = normalize_verification_status(ans_copy["verification_status"])
                if isinstance(ans_copy.get("outcome"), str):
                    ans_copy["outcome"] = normalize_verification_status(ans_copy["outcome"])
                normalized_answers.append(ans_copy)
            else:
                normalized_answers.append(ans)
        data["answers"] = normalized_answers
    return EvaluationTaskRow.model_validate(data)


def _task_identity_from_eval_row(task_row: EvaluationTaskRow) -> TaskEvaluationIdentity:
    return TaskEvaluationIdentity(
        panel_name=task_row.panel_name,
        panel_version=task_row.panel_version,
        strata=task_row.strata,
        task_digest=task_row.task_digest,
    )


def _conversation_from_rl_traces(
    traces: Sequence[EvaluationTraceRow],
    *,
    attempt_id: str,
    rollout_id: str,
    usage: RolloutTokenUsage | None,
) -> RolloutConversation | None:
    if not traces:
        return None
    messages = []
    # Prefer structured messages_json from the final trace when available.
    trace_with_messages = next((t for t in reversed(traces) if t.messages_json), None)
    if trace_with_messages is not None and trace_with_messages.messages_json:
        raw_messages = json.loads(trace_with_messages.messages_json)
        if isinstance(raw_messages, list) and raw_messages:
            last_assistant_idx = max(
                (i for i, m in enumerate(raw_messages) if isinstance(m, Mapping) and m.get("role") == "assistant"),
                default=-1,
            )
            generation = ModelGeneration(
                prompt_token_ids=trace_with_messages.prompt_token_ids,
                response_token_ids=trace_with_messages.response_token_ids,
                stop_reason=trace_with_messages.stop_reason,
                usage=usage,
            )
            for idx, msg in enumerate(raw_messages):
                if isinstance(msg, Mapping):
                    messages.append(rollout_message_from_dict(msg, generation if idx == last_assistant_idx else None))
            if messages:
                return RolloutConversation(
                    attempt_id=attempt_id,
                    rollout_id=rollout_id,
                    conversation_index=0,
                    messages=messages,
                )

    for trace in traces:
        if trace.input_prompt is not None:
            messages.append(rollout_message(RolloutChatMessage(role="user", content=trace.input_prompt)))
        if trace.output_response is not None:
            trace_usage = (
                RolloutTokenUsage(
                    prompt_tokens=len(trace.prompt_token_ids or ()),
                    completion_tokens=len(trace.response_token_ids or ()),
                )
                if trace.prompt_token_ids is not None or trace.response_token_ids is not None
                else usage
            )
            messages.append(
                rollout_message(
                    RolloutChatMessage(role="assistant", content=trace.output_response),
                    ModelGeneration(
                        prompt_token_ids=trace.prompt_token_ids,
                        response_token_ids=trace.response_token_ids,
                        stop_reason=trace.stop_reason,
                        usage=trace_usage,
                    ),
                )
            )
    if not messages:
        return None
    return RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=0,
        messages=messages,
    )


def _rl_grade_from_answer(
    answer: EvaluationAnswerRow,
    status: Outcome,
    last_trace: EvaluationTraceRow | None,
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
    if use_raw:
        score, score_min, score_max = answer.raw_verifier_score, answer.score_min, answer.score_max
    else:
        score, score_min, score_max = answer.verifier_score, None, None

    reason = last_trace.verification.reason if (last_trace is not None and last_trace.verification is not None) else None
    return RolloutGrade(
        source=GraderSource.TASK_GRADING,
        status=status,
        score=score,
        verdict=_verdict_from_passed(answer.passed),
        score_min=score_min,
        score_max=score_max,
        reason=reason,
    )


def _convert_rl_eval_answer(
    task_row: EvaluationTaskRow,
    answer: EvaluationAnswerRow,
    traces: Sequence[EvaluationTraceRow],
) -> tuple[RolloutAttempt, RolloutConversation | None]:
    last_trace = traces[-1] if traces else None
    rollout_id = answer.rollout_id or f"eval/{task_row.evaluation}/{task_row.step}/{task_row.task_id}/{answer.ordinal}"

    if answer.verification_status is not None:
        status = _coerce_outcome(answer.verification_status)
    elif last_trace is not None and last_trace.verification is not None:
        status = _coerce_outcome(last_trace.verification.status)
    else:
        # Unverified answer without verification_status stays unverified (Outcome.UNAVAILABLE)
        # so answer_table_from_rollouts matches answer_table's verified/scored semantics.
        status = Outcome.UNAVAILABLE

    prompt_tokens = (
        len(last_trace.prompt_token_ids) if (last_trace is not None and last_trace.prompt_token_ids is not None) else 0
    )
    completion_tokens = answer.response_token_count
    if completion_tokens is None and last_trace is not None and last_trace.response_token_ids is not None:
        completion_tokens = len(last_trace.response_token_ids)
    usage = (
        RolloutTokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        if completion_tokens is not None
        else None
    )

    failure: RolloutFailure | None = None
    if last_trace is not None and last_trace.failure is not None:
        trace_failure = last_trace.failure
        failure = RolloutFailure(
            exception_type=trace_failure.exception_type,
            category=trace_failure.category,
            cause_type=trace_failure.cause_type,
            operation=trace_failure.operation,
            provider_status_code=trace_failure.provider_status_code,
            retry_disposition=trace_failure.retry_disposition,
        )
    elif answer.error_type or (last_trace is not None and last_trace.exception_type):
        failure = RolloutFailure(
            exception_type=answer.error_type or (last_trace.exception_type if last_trace else "Error") or "Error",
            category=ErrorCategory.INFRASTRUCTURE,
            retry_disposition=RetryDisposition.TRANSIENT,
        )

    error_treatment = answer.error_treatment or (last_trace.error_treatment if last_trace is not None else None)
    grade = _rl_grade_from_answer(answer, status, last_trace)
    harness = (
        last_trace.env_class
        if (last_trace is not None and last_trace.env_class)
        else ("agentic" if task_row.strata.agentic else "rl_eval")
    )

    attempt = RolloutAttempt(
        schema_version=2,
        attempt_id=task_row.attempt_id,
        rollout_id=rollout_id,
        phase="eval",
        evaluation=task_row.evaluation,
        evaluation_step=task_row.step,
        group_id=f"{task_row.evaluation}:{task_row.task_id}",
        repetition_index=answer.ordinal,
        retry_index=0,
        task_id=task_row.task_id,
        native_uid=answer.native_uid,
        data_source=task_row.data_source,
        task_identity=_task_identity_from_eval_row(task_row),
        harness=harness,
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
        error_treatment=error_treatment,
    )
    conversation = _conversation_from_rl_traces(
        traces, attempt_id=task_row.attempt_id, rollout_id=rollout_id, usage=usage
    )
    return attempt, conversation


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
        updates["task_identity"] = _task_identity_from_eval_row(task_row)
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
        updates["failure"] = RolloutFailure(
            exception_type=answer_row.error_type,
            category=ErrorCategory.INFRASTRUCTURE,
            retry_disposition=RetryDisposition.TRANSIENT,
        )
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
    tables = set(target_view.table_names())
    if ROLLOUT_ATTEMPTS_TABLE not in tables or ROLLOUT_CONVERSATIONS_TABLE not in tables:
        raise MigrationValidationError(f"target RL root {target_root!r} is missing canonical rollout tables")

    if expected_attempt_meta_rows:
        actual_meta = sum(1 for _ in target_view.iter_rows(RL_ATTEMPTS_TABLE)) if RL_ATTEMPTS_TABLE in tables else 0
        if actual_meta != expected_attempt_meta_rows:
            raise MigrationValidationError(
                f"RL attempts metadata count mismatch in {target_root!r}: "
                f"expected {expected_attempt_meta_rows}, got {actual_meta}"
            )
    if expected_metric_rows:
        actual_metrics = sum(1 for _ in target_view.iter_rows(METRICS_TABLE)) if METRICS_TABLE in tables else 0
        if actual_metrics != expected_metric_rows:
            raise MigrationValidationError(
                f"RL metrics count mismatch in {target_root!r}: expected {expected_metric_rows}, got {actual_metrics}"
            )

    actual_attempts = list(read_rollout_attempts(target_view))
    if len(actual_attempts) != len(expected_attempts):
        raise MigrationValidationError(
            f"RL rollout attempt count mismatch in {target_root!r}: "
            f"expected {len(expected_attempts)}, got {len(actual_attempts)}"
        )
    for attempt in actual_attempts:
        if attempt.schema_version != 2:
            raise MigrationValidationError(
                f"RL rollout {attempt.rollout_id!r} still at schema_version={attempt.schema_version}"
            )

    # Compare answer_table(source_eval_rows) vs answer_table_from_rollouts(migrated_rollouts).
    eval_groups: dict[tuple[str, str], list[EvaluationTaskRow]] = defaultdict(list)
    for row in source_eval_rows:
        eval_groups[(row.attempt_id, row.evaluation)].append(row)

    for (attempt_id, evaluation), task_rows in eval_groups.items():
        expected_table = answer_table(evaluation, task_rows)
        migrated_eval_rollouts = list(
            read_rollout_attempts(target_view, attempt_id=attempt_id, phase="eval", evaluation=evaluation)
        )
        actual_table = answer_table_from_rollouts(evaluation, migrated_eval_rollouts)
        if actual_table.num_rows != expected_table.num_rows:
            raise MigrationValidationError(
                f"RL answer_table row count mismatch for ({attempt_id!r}, {evaluation!r}): "
                f"expected {expected_table.num_rows}, got {actual_table.num_rows}"
            )
        exp_rows = sorted(expected_table.to_pylist(), key=lambda r: (r["step"], r["task_id"], r["answer"]))
        act_rows = sorted(actual_table.to_pylist(), key=lambda r: (r["step"], r["task_id"], r["answer"]))
        for exp_r, act_r in zip(exp_rows, act_rows, strict=True):
            for col in (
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
            ):
                if exp_r[col] != act_r[col]:
                    raise MigrationValidationError(
                        f"RL answer_table mismatch on column {col!r} for task {exp_r['task_id']!r}: "
                        f"expected {exp_r[col]!r}, got {act_r[col]!r}"
                    )
            if not _scores_close(exp_r["score"], act_r["score"]):
                raise MigrationValidationError(
                    f"RL answer_table score mismatch for task {exp_r['task_id']!r}: "
                    f"expected {exp_r['score']}, got {act_r['score']}"
                )

    expected_non_empty = {(c.attempt_id, c.rollout_id) for c in expected_conversations if c.messages}
    conv_count = 0
    non_empty = 0
    for attempt in actual_attempts:
        convs = list(
            read_rollout_conversations(target_view, attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id)
        )
        conv_count += len(convs)
        if any(c.messages for c in convs):
            non_empty += 1
        elif (attempt.attempt_id, attempt.rollout_id) in expected_non_empty:
            raise MigrationValidationError(f"lost non-empty RL transcript for {attempt.rollout_id!r}")

    if conv_count != len(expected_conversations):
        raise MigrationValidationError(
            f"RL conversation count mismatch in {target_root!r}: "
            f"expected {len(expected_conversations)}, got {conv_count}"
        )

    return ParityCheck(
        source_attempts=len(expected_attempts),
        target_attempts=len(actual_attempts),
        conversations=conv_count,
        non_empty_transcripts=non_empty,
        scores_matched=True,
        pass_fail_matched=True,
    )


def migrate_rl_run_records_root(
    source_root: str,
    target_root: str,
    *,
    backup_prefix: str | None = None,
) -> MigrationReport:
    """Migrate an RL ``run-records`` FineStore root into unified v2 rollouts.

    Upgrades v1 ``rollout_attempts`` to v2 enriched with ``task_identity``, ``data_source``,
    ``usage``, ``passed``, and ``error_treatment`` from ``evaluations``; converts unarchived
    ``evaluations`` + ``evaluation_traces`` (normalizing legacy statuses and ``legacy_agentic``);
    preserves ``attempts`` and ``metrics`` tables; and verifies exact ``answer_table_from_rollouts``
    parity.
    """
    source_root = _normalize_root(source_root)
    target_root = _normalize_root(target_root)
    _require_same_partition(source_root, target_root)
    in_place = source_root == target_root

    source_view = _open_read_view(source_root)
    if source_view is None:
        raise FileNotFoundError(f"No FineStore archive found at {source_root!r}")
    source_tables = set(source_view.table_names())

    # Idempotency check.
    if in_place:
        if (
            isinstance(source_view, ReadView)
            and ROLLOUT_ATTEMPTS_TABLE in source_tables
            and EVALUATIONS_TABLE not in source_tables
            and EVALUATION_TRACES_TABLE not in source_tables
            and all(a.schema_version == 2 for a in read_rollout_attempts(source_view))
        ):
            return MigrationReport(
                kind=MigrationKind.RL,
                source_root=source_root,
                target_root=target_root,
                status=MigrationStatus.SKIPPED,
            )
    else:
        target_view = _open_read_view(target_root)
        if (
            isinstance(target_view, ReadView)
            and ROLLOUT_ATTEMPTS_TABLE in set(target_view.table_names())
            and ROLLOUT_CONVERSATIONS_TABLE in set(target_view.table_names())
            and all(a.schema_version == 2 for a in read_rollout_attempts(target_view))
        ):
            return MigrationReport(
                kind=MigrationKind.RL,
                source_root=source_root,
                target_root=target_root,
                status=MigrationStatus.SKIPPED,
            )

    source_sealed = _is_sealed(source_view)
    attempt_meta_rows = (
        [_strip_system_columns(row) for row in source_view.iter_rows(RL_ATTEMPTS_TABLE)]
        if RL_ATTEMPTS_TABLE in source_tables
        else []
    )
    metric_rows = (
        [_strip_system_columns(row) for row in source_view.iter_rows(METRICS_TABLE)]
        if METRICS_TABLE in source_tables
        else []
    )

    eval_task_rows: list[EvaluationTaskRow] = []
    if EVALUATIONS_TABLE in source_tables:
        for raw_row in source_view.iter_rows(EVALUATIONS_TABLE):
            eval_task_rows.append(_normalize_eval_task_row(raw_row))

    traces_by_task: dict[tuple[str, int, str, str, int], list[EvaluationTraceRow]] = defaultdict(list)
    traces_by_uid: dict[tuple[str, int, str, str, int], list[EvaluationTraceRow]] = defaultdict(list)
    if EVALUATION_TRACES_TABLE in source_tables:
        for raw_trace in source_view.iter_rows(EVALUATION_TRACES_TABLE):
            trace = EvaluationTraceRow.model_validate(_strip_system_columns(raw_trace))
            if trace.task_id is not None:
                traces_by_task[(trace.attempt_id, trace.step, trace.evaluation, trace.task_id, trace.ordinal)].append(
                    trace
                )
            traces_by_uid[(trace.attempt_id, trace.step, trace.evaluation, trace.native_uid, trace.ordinal)].append(
                trace
            )
        for trace_list in (*traces_by_task.values(), *traces_by_uid.values()):
            trace_list.sort(key=lambda item: item.trace_index)

    eval_by_rollout_id: dict[tuple[str, str], tuple[EvaluationTaskRow, EvaluationAnswerRow]] = {}
    eval_by_coords: dict[tuple[str, str, int, str, int], tuple[EvaluationTaskRow, EvaluationAnswerRow]] = {}
    task_by_id: dict[tuple[str, str], EvaluationTaskRow] = {}
    for task_row in eval_task_rows:
        task_by_id[(task_row.attempt_id, task_row.task_id)] = task_row
        for answer in task_row.answers:
            if answer.rollout_id is not None:
                eval_by_rollout_id[(task_row.attempt_id, answer.rollout_id)] = (task_row, answer)
            eval_by_coords[
                (task_row.attempt_id, task_row.evaluation, task_row.step, task_row.task_id, answer.ordinal)
            ] = (
                task_row,
                answer,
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
            matched = eval_by_rollout_id.get((attempt.attempt_id, attempt.rollout_id))
            if matched is None and attempt.evaluation is not None and attempt.evaluation_step is not None:
                matched = eval_by_coords.get(
                    (
                        attempt.attempt_id,
                        attempt.evaluation,
                        attempt.evaluation_step,
                        attempt.task_id,
                        attempt.repetition_index,
                    )
                )
            upgraded = _upgrade_existing_rl_attempt(
                attempt,
                convs,
                matched_eval=matched,
                fallback_task=task_by_id.get((attempt.attempt_id, attempt.task_id)),
            )
            migrated_attempts.append(upgraded)
            migrated_conversations.extend(convs)
            covered_rollout_ids.add((upgraded.attempt_id, upgraded.rollout_id))
            if upgraded.phase == "eval" and upgraded.evaluation is not None and upgraded.evaluation_step is not None:
                covered_eval_coords.add(
                    (
                        upgraded.attempt_id,
                        upgraded.evaluation,
                        upgraded.evaluation_step,
                        upgraded.task_id,
                        upgraded.repetition_index,
                    )
                )

    for task_row in eval_task_rows:
        for answer in task_row.answers:
            if answer.rollout_id is not None and (task_row.attempt_id, answer.rollout_id) in covered_rollout_ids:
                continue
            coords = (task_row.attempt_id, task_row.evaluation, task_row.step, task_row.task_id, answer.ordinal)
            if coords in covered_eval_coords:
                continue
            traces = (
                traces_by_task.get(
                    (task_row.attempt_id, task_row.step, task_row.evaluation, task_row.task_id, answer.ordinal)
                )
                or traces_by_uid.get(
                    (task_row.attempt_id, task_row.step, task_row.evaluation, answer.native_uid, answer.ordinal)
                )
                or ()
            )
            converted_attempt, converted_conv = _convert_rl_eval_answer(task_row, answer, traces)
            migrated_attempts.append(converted_attempt)
            if converted_conv is not None:
                migrated_conversations.append(converted_conv)
            covered_rollout_ids.add((converted_attempt.attempt_id, converted_attempt.rollout_id))
            covered_eval_coords.add(coords)

    if in_place:
        _ensure_v2_archive(source_root)

    with DataStore.open(target_root, writer_id=MIGRATION_WRITER_ID) as store:
        with store.unbounded_transaction() as transaction:
            _stage_and_replace_table(
                transaction,
                ROLLOUT_ATTEMPTS_TABLE,
                (item.model_dump() for item in migrated_attempts),
                metadata=TableMetadata(primary_key=ROLLOUT_ATTEMPT_KEY, on_conflict=OnConflict.SUPERSEDE),
                schema=arrow_schema(RolloutAttempt),
            )
            _stage_and_replace_table(
                transaction,
                ROLLOUT_CONVERSATIONS_TABLE,
                (item.model_dump() for item in migrated_conversations),
                metadata=TableMetadata(primary_key=ROLLOUT_CONVERSATION_KEY, on_conflict=OnConflict.SUPERSEDE),
                schema=arrow_schema(RolloutConversation),
            )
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

    resolved_backup: str | None = None
    if in_place:
        destination = backup_prefix or _backup_prefix_for_root(source_root)
        resolved_backup = _backup_and_drop_superseded_tables(source_root, _RL_SUPERSEDED_TABLES, destination)

    _seal_if_needed(target_root, source_sealed)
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


# --------------------------------------------------------------------------------------------------
# Discovery, path mirroring, and record swap-over
# --------------------------------------------------------------------------------------------------


def classify_root(root: str) -> MigrationKind | None:
    """Inspect a candidate FineStore or legacy eval directory and classify its migration kind."""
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
    if StoragePath(root).exists() and legacy_sample_files(root):
        return MigrationKind.LEGACY_EVAL
    return None


def mirror_target_path(source_path: str, target_prefix: str, *, source_prefix: str | None = None) -> str:
    """Compute a destination path under ``target_prefix`` mirroring ``source_path``'s relative structure."""
    src = StoragePath(source_path)
    dst = StoragePath(target_prefix)
    if source_prefix is not None:
        try:
            rel = src.relative_to(StoragePath(source_prefix))
            return str(dst / rel) if rel else str(dst)
        except ValueError:
            pass
    if not src.is_local:
        rel_segments = [seg for seg in src.segments if seg]
        return str(dst / "/".join(rel_segments)) if rel_segments else str(dst)
    # Local fallback: mirror the last two segments (e.g. <run_id>/results or <run_id>/run-records).
    tail = "/".join(src.segments[-2:]) if len(src.segments) >= 2 else src.name
    return str(dst / tail)


def _update_eval_records(record_updates: Sequence[tuple[str, str]], new_results_path: str) -> int:
    """Copy each source ``record.json`` to its swap-over destination with updated ``results_path``."""
    updated = 0
    for source_record_url, target_record_url in record_updates:
        record = read_record(source_record_url)
        rewritten = record.model_copy(update={"results_path": new_results_path})
        target = StoragePath(target_record_url)
        target.parent.mkdirs()
        with open_url(str(target), "w") as handle:
            handle.write(rewritten.model_dump_json(indent=2, by_alias=True))
        updated += 1
    return updated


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
    source_prefix_by_results: dict[str, str] = {}

    for prefix in records_prefixes:
        scan = scan_records(prefix)
        for record_url, record in scan.records_by_path.items():
            if not record.results_path:
                continue
            results_root = _normalize_root(record.results_path)
            source_prefix_by_results.setdefault(results_root, prefix)
            if target_prefix is not None:
                target_record_url = mirror_target_path(record_url, target_prefix, source_prefix=prefix)
                records_by_results[results_root].append((record_url, target_record_url))

    candidate_roots: set[str] = {_normalize_root(root) for root in roots}
    candidate_roots.update(records_by_results.keys())
    for rl_root in discover_rl_roots(rl_prefixes):
        candidate_roots.add(_normalize_root(rl_root))
        for prefix in rl_prefixes:
            try:
                StoragePath(rl_root).relative_to(StoragePath(prefix))
                source_prefix_by_results.setdefault(_normalize_root(rl_root), prefix)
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
                source_root,
                target_prefix,
                source_prefix=source_prefix_by_results.get(source_root),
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
    """Group targets strictly by ``(backend, region_or_cluster)``."""
    grouped: dict[StoragePartition, list[MigrationTarget]] = defaultdict(list)
    for target in targets:
        grouped[target.partition].append(target)
    return dict(sorted(grouped.items()))


# --------------------------------------------------------------------------------------------------
# Region-local Zephyr orchestration
# --------------------------------------------------------------------------------------------------


def _report_to_dict(report: MigrationReport) -> dict[str, Any]:
    payload = dataclasses.asdict(report)
    payload["kind"] = report.kind.value
    payload["status"] = report.status.value
    return payload


def _migrate_target_worker(target_dict: dict[str, Any]) -> dict[str, Any]:
    source_root = target_dict["source_root"]
    target_root = target_dict["target_root"]
    kind = MigrationKind(target_dict["kind"])
    record_updates: list[tuple[str, str]] = [tuple(pair) for pair in target_dict.get("record_updates") or ()]
    backup_prefix = target_dict.get("backup_prefix")

    all_paths = (source_root, target_root, *(u for pair in record_updates for u in pair))
    if any(path.startswith("s3://") for path in all_paths):
        configure_coreweave_s3()

    counters.pipeline.update_counter("rollout_migration/targets_seen", 1)
    if kind is MigrationKind.CURATED:
        report = migrate_curated_eval_root(source_root, target_root, backup_prefix=backup_prefix)
    elif kind is MigrationKind.LEGACY_EVAL:
        report = migrate_legacy_eval_root(source_root, target_root, backup_prefix=backup_prefix)
    elif kind is MigrationKind.RL:
        report = migrate_rl_run_records_root(source_root, target_root, backup_prefix=backup_prefix)
    else:
        raise ValueError(f"Unsupported migration kind: {kind!r}")

    if record_updates and report.status in (MigrationStatus.MIGRATED, MigrationStatus.SKIPPED):
        records_updated = _update_eval_records(record_updates, target_root)
        report = dataclasses.replace(report, records_updated=records_updated)

    counters.pipeline.update_counter(f"rollout_migration/status/{report.status.value}", 1)
    counters.pipeline.update_counter("rollout_migration/attempts_written", report.attempts_written)
    counters.pipeline.update_counter("rollout_migration/conversations_written", report.conversations_written)
    counters.pipeline.update_counter("rollout_migration/artifacts_written", report.artifacts_written)
    counters.pipeline.update_counter("rollout_migration/records_updated", report.records_updated)
    return _report_to_dict(report)


def _partition_temp_prefix(partition: StoragePartition, sample_source: str, subpath: str) -> str:
    if partition.backend == "local":
        base = tempfile.mkdtemp(prefix=f"zephyr-rollout-migration-{subpath.replace('/', '-')}-")
        return base
    if partition.backend == "gcs":
        config = load_cluster_config("marin")
        bucket = config.region_buckets.get(partition.region_or_cluster)
        if bucket is None:
            raise ValueError(f"No region-local GCS temp bucket configured for region {partition.region_or_cluster!r}")
        with use_data_config(config):
            return marin_temp_bucket(1, prefix=subpath, source_prefix=f"gs://{bucket.name}")
    return marin_temp_bucket(1, prefix=subpath, source_prefix=sample_source)


def _partition_resources(
    partition: StoragePartition,
    *,
    worker_cpu: float = DEFAULT_WORKER_CPU,
    worker_ram: str = DEFAULT_WORKER_RAM,
) -> tuple[ResourceConfig, ResourceConfig]:
    if partition.backend == "gcs":
        worker = ResourceConfig(cpu=worker_cpu, ram=worker_ram, regions=[partition.region_or_cluster])
        coordinator = ResourceConfig(cpu=0.5, ram="2g", preemptible=False, regions=[partition.region_or_cluster])
        return worker, coordinator
    if partition.backend == "coreweave":
        worker = ResourceConfig(cpu=worker_cpu, ram=worker_ram, target_cluster="coreweave")
        coordinator = ResourceConfig(cpu=0.5, ram="2g", preemptible=False, target_cluster="coreweave")
        return worker, coordinator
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
    """Run one region-local ``ZephyrContext`` migration job for a single partition."""
    if not targets:
        return [], {}
    for target in targets:
        if target.partition != partition:
            raise ValueError(
                f"Target {target.source_root!r} belongs to partition {target.partition.label}, "
                f"expected {partition.label}"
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
    resolved_client = client if client is not None else (LocalClient() if partition.backend == "local" else None)

    target_payloads = [
        {
            "kind": target.kind.value,
            "source_root": target.source_root,
            "target_root": target.target_root,
            "record_updates": [list(pair) for pair in target.record_updates],
        }
        for target in targets
    ]
    status_pattern = prefix_join(resolved_status_dir, "status-{shard:05d}.jsonl")
    dataset = (
        Dataset.from_list(target_payloads).map(_migrate_target_worker).write_jsonl(status_pattern, skip_existing=True)
    )

    ctx = ZephyrContext(
        client=resolved_client,
        max_workers=min(max_workers, len(target_payloads)),
        resources=worker_resources,
        coordinator_resources=coordinator_resources,
        chunk_storage_prefix=resolved_chunk_prefix,
        name=f"rollout-migrate-{partition.region_or_cluster}",
    )
    execution = ctx.execute(dataset, name=f"rollout-migrate-{partition.region_or_cluster}")

    reports: list[dict[str, Any]] = []
    for path in execution.results:
        with open_url(path, "r") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    reports.append(json.loads(line))
    return reports, dict(execution.counters)


def run_migration(
    targets: Sequence[MigrationTarget],
    *,
    status_prefix: str | None = None,
    client: Client | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> dict[str, Any]:
    """Execute region-local Zephyr migration jobs across all discovered partitions."""
    by_partition = group_targets_by_partition(targets)
    all_reports: list[dict[str, Any]] = []
    partition_summaries: dict[str, dict[str, Any]] = {}
    for partition, partition_targets in by_partition.items():
        reports, job_counters = run_partition_migration(
            partition,
            partition_targets,
            status_prefix=status_prefix,
            client=client,
            max_workers=max_workers,
        )
        all_reports.extend(reports)
        status_counts = Counter(r["status"] for r in reports)
        partition_summaries[partition.label] = {
            "targets": len(partition_targets),
            "statuses": dict(status_counts),
            "counters": job_counters,
        }
    return {
        "partitions": partition_summaries,
        "reports": all_reports,
    }


# --------------------------------------------------------------------------------------------------
# Click CLI
# --------------------------------------------------------------------------------------------------


@click.command()
@click.option(
    "--plan", "do_plan", is_flag=True, help="Discover and print the per-partition migration plan without writing."
)
@click.option("--run", "do_run", is_flag=True, help="Execute the region-local Zephyr migration jobs.")
@click.option(
    "--target-prefix",
    default=None,
    help="Swap-over destination prefix mirroring relative paths and updating record.json results_path.",
)
@click.option(
    "--in-place",
    is_flag=True,
    help="Stage and publish canonical rollout tables in place, backing up superseded tables for 30 days.",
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
@click.option(
    "--root",
    "roots",
    multiple=True,
    help="Explicit archive root(s) to migrate. Repeatable.",
)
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
@click.option(
    "--status-prefix",
    default=None,
    help="Prefix for resumable Zephyr status JSONL outputs (defaults to region-local temp storage).",
)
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
    all_inputs = (*roots, *resolved_records, *rl_prefixes, target_prefix or "", status_prefix or "")
    if any(path.startswith("s3://") for path in all_inputs):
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
    by_partition = group_targets_by_partition(targets)

    if do_plan:
        plan_doc = {
            "status": MigrationStatus.DRY_RUN.value,
            "mode": "in_place" if in_place else "target_prefix",
            "total_targets": len(targets),
            "partitions": {
                partition.label: [
                    {
                        "kind": t.kind.value,
                        "source_root": t.source_root,
                        "target_root": t.target_root,
                        "record_updates": [list(pair) for pair in t.record_updates],
                    }
                    for t in part_targets
                ]
                for partition, part_targets in by_partition.items()
            },
        }
        click.echo(json.dumps(plan_doc, indent=2, sort_keys=True))
        return

    client: Client | None = LocalClient() if use_local else None
    summary = run_migration(
        targets,
        status_prefix=status_prefix,
        client=client,
        max_workers=max_workers,
    )
    click.echo(json.dumps({"status": "complete", **summary}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
