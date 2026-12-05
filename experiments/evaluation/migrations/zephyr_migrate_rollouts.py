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

import click
import pyarrow as pa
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
    TableMetadata,
    TableNameConflict,
    build_uri,
)
from finestore.migrations import LEGACY_READ_FORMAT_VERSION, LegacyReadView, archive_format_version, migrate
from finestore.reader import ReadView
from finestore.rl.legacy_read import (
    LEGACY_ATTEMPTS_TABLE,
    LEGACY_EVALUATION_TRACES_TABLE,
    LEGACY_EVALUATIONS_TABLE,
    LEGACY_FILTER_COLUMN,
    LEGACY_ROLLOUTS_TABLE,
    LEGACY_SAMPLES_PREFIX,
    LEGACY_SAMPLES_SUFFIX,
    LEGACY_SAMPLES_TABLE,
    LEGACY_STEPS_TABLE,
    LEGACY_TRIAL_ID_COLUMN,
    LegacySampleFile,
    convert_curated_archive,
    convert_legacy_eval_archive,
    convert_rl_archive,
    extract_metric_weights,
    finite_metrics,
    legacy_sample_files,
    strip_system_columns,
    upgrade_run_doc,
)
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPT_KEY,
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATION_KEY,
    ROLLOUT_CONVERSATIONS_TABLE,
    RolloutArtifact,
    RolloutAttempt,
    RolloutConversation,
    read_rollout_attempts,
    require_rollout_storage,
    select_latest_attempts,
)
from finestore.rl.run_records import ATTEMPTS_TABLE as RL_ATTEMPTS_TABLE
from finestore.rl.run_records import METRICS_TABLE, RUN_RECORDS_SUBDIRECTORY, AttemptRow, MetricRow
from finestore.schema import arrow_schema
from finestore.store import DataStore, Transaction
from fray.client import Client
from fray.local_backend import LocalClient
from fray.types import ResourceConfig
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
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, Selection
from taskcompendium.evaluation.spec import EVALUATION_SCHEMA_VERSION, EvaluationProtocol
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.evaluation.migrations.archive_backup import run_backup_prefix
from experiments.post_training.rl_scoring import answer_table_from_rollouts

logger = logging.getLogger(__name__)

MIGRATION_WRITER_ID = "zephyr-rollout-migration"
SUPERSEDED_BACKUP_KIND = "rollout-migration-superseded"
DEFAULT_MAX_WORKERS, DEFAULT_WORKER_CPU, DEFAULT_WORKER_RAM = 32, 2.0, "8g"

# Keep imported legacy constants referenced for callers and tests.
_LEGACY_EXPORTED_CONSTANTS = (
    LEGACY_FILTER_COLUMN,
    LEGACY_SAMPLES_PREFIX,
    LEGACY_SAMPLES_SUFFIX,
)
_ARCHIVE_URI_PREFIX = "finestore://"
_OBJECT_CHECKSUM_KEYS = ("md5Hash", "md5", "ETag", "etag", "checksum")
_HARBOR_EXTRA_RELPATHS = ("verifier/test-stdout.txt", "verifier/test-stderr.txt", "agent/sotopia-summary.json")
_HARBOR_ATTEMPT_RELPATH_RE = re.compile(r"^[^/]+/attempts/[0-9]{3,}$")
_LEGACY_EVAL_SUPERSEDED = (LEGACY_SAMPLES_TABLE, LEGACY_STEPS_TABLE, LEGACY_ROLLOUTS_TABLE)
_CURATED_SUPERSEDED = (LEGACY_ATTEMPTS_TABLE, *_LEGACY_EVAL_SUPERSEDED)
_RL_SUPERSEDED = (LEGACY_EVALUATIONS_TABLE, LEGACY_EVALUATION_TRACES_TABLE)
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


# Table backups and loose parquet archiving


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


# Storage locality and shared publish helpers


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
    return [strip_system_columns(r) for r in view.iter_rows(name)] if name in tables else []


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
    # Read physical canonical table rows directly (superseded legacy tables may still be present before drop).
    actual_attempts = [RolloutAttempt.model_validate(r) for r in target_view.iter_rows(ROLLOUT_ATTEMPTS_TABLE)]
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
            sk: {**strip_system_columns(r), "metrics": finite_metrics(r.get("metrics"))}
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
            metric_weights=extract_metric_weights(detail) or {},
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
    upgraded_run, run_upgraded = upgrade_run_doc(json.loads(raw_run))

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

    if (
        ROLLOUT_ATTEMPTS_TABLE in source_tables
        and LEGACY_ATTEMPTS_TABLE not in source_tables
        and isinstance(source_view, ReadView)
    ):
        attempts = [RolloutAttempt.model_validate(r) for r in source_view.iter_rows(ROLLOUT_ATTEMPTS_TABLE)]
        conversations = (
            [RolloutConversation.model_validate(r) for r in source_view.iter_rows(ROLLOUT_CONVERSATIONS_TABLE)]
            if ROLLOUT_CONVERSATIONS_TABLE in source_tables
            else []
        )
    else:
        attempts, conversations = convert_curated_archive(
            source_view, upgraded_run=upgraded_run, selection_ordinal=selection_ordinal
        )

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

    def _harvest(
        trial_id: str, traj_uri: str | None, attempt_id: str, rollout_id: str, raw_traj: bytes | None
    ) -> tuple[list[RolloutArtifact], dict[str, bytes]]:
        return _collect_harbor_artifacts(
            src, trial_id, traj_uri, attempt_id=attempt_id, rollout_id=rollout_id, raw_trajectory=raw_traj
        )

    attempts, conversations, parquet_files, all_blobs = convert_legacy_eval_archive(
        src, source_view, harvest_artifacts=_harvest
    )
    if not attempts:
        return MigrationReport(MigrationKind.LEGACY_EVAL, src, dst, MigrationStatus.SKIPPED)

    source_sealed = source_view.is_sealed() if source_view is not None else True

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
    migrated_attempts, migrated_convs, eval_rows = convert_rl_archive(source_view)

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
