# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unified SQLAlchemy Core database layer for Atlas v2 (SQLite and PostgreSQL)."""

import json
import logging
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

from finestore.rl.status_taxonomy import USABLE_SOURCE_STATUSES, ExclusionReason
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    create_engine,
    delete,
    func,
    insert,
    inspect,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, Engine, RowMapping
from sqlalchemy.exc import IntegrityError as SqlAlchemyIntegrityError
from sqlalchemy.pool import StaticPool

from experiments.post_training.atlas_v2.models import (
    CANONICAL_QC_RESULTS,
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_LEASE_TTL,
    OVERLAP_GROUP_PREFIX,
    AtlasCurrent,
    DeprecationEvent,
    DuplicateGroupMember,
    DuplicateValidReceiptError,
    InfraActionItem,
    LoadMetadata,
    LoadSourceRecord,
    LockHeldError,
    PrerequisiteMissingError,
    PromotionBlockedError,
    ReceiptStatus,
    RegistryDigests,
    RegistryRow,
    ReleaseLock,
    ReleaseReceipt,
    ReleaseStageName,
    RevocationEvent,
    RLSource,
    SnapshotInputs,
    SnapshotSourceInput,
    SourceDrift,
    SourceLock,
    SourceStatus,
    StageName,
    StageReceipt,
    UpstreamHost,
    UpstreamPin,
    expand_cascade,
    normalize_qc_result,
    require_declaration,
    sha256_json,
)

RELEASE_LOCK_KEY = "release"


# ---------------------------------------------------------------------------
# Single Canonical SQLAlchemy Core Schema (works on both SQLite & PostgreSQL)
# ---------------------------------------------------------------------------


logger = logging.getLogger(__name__)


def _build_metadata() -> tuple[MetaData, dict[str, Table]]:
    md = MetaData()

    registry = Table(
        "atlas_v2_source_registry",
        md,
        Column("source_id", Text, primary_key=True),
        Column(
            "status",
            Text,
            CheckConstraint("status IN ('Pending', 'Available', 'Drifted', 'Excluded', 'Deprecated', 'Removed')"),
            nullable=False,
        ),
        Column("exclusion_reason", Text),
        Column("replacement_source_id", Text),
        Column("parent_source_id", Text),
        Column("spec_digest", Text),
        Column("upstream_digest", Text),
        Column("converter_digest", Text),
        Column("env_digest", Text),
        Column("grader_digest", Text),
        Column("modes_digest", Text),
        Column("modes_json", Text),
        Column("spec_commit_sha", Text),
        Column("on_main", Boolean, nullable=False, default=False),
        Column("upstream_json", Text),
        Column("final_tasks_uri", Text),
        Column("final_tasks_sha256", Text),
        Column("final_task_count", Integer),
        Column("commit_receipt_id", String(36)),
        Column("drift_json", Text),
        Column("intended_use", Text),
        Column("declared_tags_json", Text),
        Column("updated_at", Text, nullable=False),
    )

    repackager = Table(
        "atlas_v2_repackager_origins",
        md,
        Column("source_id", Text, primary_key=True),
        Column("upstream_repo", Text, primary_key=True),
        Column("origin_host", Text, nullable=False),
        Column("origin_repo", Text, nullable=False),
        Column("origin_revision", Text, nullable=False),
    )

    source_locks = Table(
        "atlas_v2_source_locks",
        md,
        Column("source_id", Text, primary_key=True),
        Column("stage", Text, nullable=False),
        Column("run_id", String(36), nullable=False),
        Column("iris_job_id", Text),
        Column("acquired_at", Text, nullable=False),
        Column("lease_expires_at", Text, nullable=False),
    )

    stage_receipts = Table(
        "atlas_v2_stage_receipts",
        md,
        Column("receipt_id", String(36), primary_key=True),
        Column("source_id", Text, nullable=False),
        Column("stage", Text, nullable=False),
        Column("status", Text, CheckConstraint("status IN ('valid', 'revoked')"), nullable=False),
        Column("stage_commit_sha", Text, nullable=False),
        Column("input_pin", Text, nullable=False),
        Column("output_ref", Text, nullable=False),
        Column("created_at", Text, nullable=False),
        Column("revoked_by_stage", Text),
        Column("revoked_at", Text),
        Column("revoked_reason", Text),
    )
    Index(
        "atlas_v2_stage_receipts_valid_uidx",
        stage_receipts.c.source_id,
        stage_receipts.c.stage,
        unique=True,
        sqlite_where=stage_receipts.c.status == "valid",
        postgresql_where=stage_receipts.c.status == "valid",
    )

    action_items = Table(
        "atlas_v2_ingest_action_items",
        md,
        Column("item_id", String(36), primary_key=True),
        Column("run_id", String(36), nullable=False),
        Column("source_id", Text, nullable=False),
        Column("stage", Text, nullable=False),
        Column("signature", Text, nullable=False),
        Column("diagnosis", Text, nullable=False),
        Column("affected_task_count", Integer, nullable=False),
        Column("evidence_uri", Text, nullable=False),
        Column("evidence_sha256", Text, nullable=False),
        Column("resolved_at", Text),
        Column("created_at", Text, nullable=False),
    )

    release_locks = Table(
        "atlas_v2_release_locks",
        md,
        Column("lock_key", Text, primary_key=True),
        Column("stage", Text, nullable=False),
        Column("run_id", String(36), nullable=False),
        Column("iris_job_id", Text),
        Column("acquired_at", Text, nullable=False),
        Column("lease_expires_at", Text, nullable=False),
    )

    loads = Table(
        "atlas_v2_loads",
        md,
        Column("load_id", Text, primary_key=True),
        Column("main_commit_sha", Text, nullable=False),
        Column("run_id", String(36), nullable=False),
        Column("available_sources", Integer, nullable=False),
        Column("pending_sources", Integer, nullable=False),
        Column("excluded_sources", Integer, nullable=False),
        Column("deprecated_sources", Integer, nullable=False, default=0),
        Column("drifted_sources", Integer, nullable=False, default=0),
        Column("total_tasks", Integer, nullable=False),
        Column("open_action_items_json", Text, nullable=False, default="[]"),
        Column("created_at", Text, nullable=False),
    )

    load_sources = Table(
        "atlas_v2_load_sources",
        md,
        Column("load_id", Text, ForeignKey("atlas_v2_loads.load_id"), primary_key=True),
        Column("source_id", Text, primary_key=True),
        Column("status", Text, nullable=False),
        Column("exclusion_reason", Text),
        Column("replacement_source_id", Text),
        Column("duplicate_group_id", Text),
        Column("parent_source_id", Text),
        Column("overlap_fraction", Float),
        Column("relation", Text),
        Column("final_tasks_uri", Text),
        Column("final_tasks_sha256", Text),
        Column("final_task_count", Integer),
        Column("commit_receipt_id", String(36)),
        Column("receipts_json", Text, nullable=False),
        Column("grader_type", Text),
        Column("shared_vs_separate_grader", Text),
        Column("grading_environment_json", Text),
        Column("qc_result", Text),
        Column("qc_issue_rate", Float),
        Column("qc_panel_uri", Text),
        Column("qc_panel_sha256", Text),
        Column("drift_json", Text),
        Column("intended_use", Text),
        Column("declared_tags_json", Text),
    )

    release_receipts = Table(
        "atlas_v2_release_receipts",
        md,
        Column("receipt_id", String(36), primary_key=True),
        Column("load_id", Text, nullable=False),
        Column("stage", Text, nullable=False),
        Column("status", Text, CheckConstraint("status IN ('valid', 'revoked')"), nullable=False),
        Column("stage_commit_sha", Text, nullable=False),
        Column("input_pin", Text, nullable=False),
        Column("output_ref", Text, nullable=False),
        Column("created_at", Text, nullable=False),
        Column("revoked_by_stage", Text),
        Column("revoked_at", Text),
        Column("revoked_reason", Text),
    )
    Index(
        "atlas_v2_release_receipts_valid_uidx",
        release_receipts.c.load_id,
        release_receipts.c.stage,
        unique=True,
        sqlite_where=release_receipts.c.status == "valid",
        postgresql_where=release_receipts.c.status == "valid",
    )

    current = Table(
        "atlas_v2_current",
        md,
        Column("singleton_id", Integer, CheckConstraint("singleton_id = 1"), primary_key=True),
        Column("load_id", Text, nullable=False),
        Column("previous_load_id", Text),
        Column("flipped_by_run_id", String(36), nullable=False),
        Column("updated_at", Text, nullable=False),
    )

    dup_groups = Table(
        "atlas_v2_duplicate_groups",
        md,
        Column("group_id", Text, primary_key=True),
        Column("source_id", Text, primary_key=True),
        Column("parent_source_id", Text),
        Column("overlap_fraction", Float, nullable=False),
        Column("relation", Text, nullable=False),
        Column("computed_at", Text, nullable=False),
    )

    source_audit_events = Table(
        "atlas_v2_source_audit_events",
        md,
        Column("event_id", String(36), primary_key=True),
        Column("event_type", Text, nullable=False),
        Column("source_id", Text, nullable=False),
        Column("previous_status", Text, nullable=False),
        Column("new_status", Text, nullable=False),
        Column("replacement_source_id", Text),
        Column("reason", Text, nullable=False),
        Column("created_at", Text, nullable=False),
    )

    return md, {
        "registry": registry,
        "repackager": repackager,
        "source_locks": source_locks,
        "stage_receipts": stage_receipts,
        "action_items": action_items,
        "release_locks": release_locks,
        "loads": loads,
        "load_sources": load_sources,
        "release_receipts": release_receipts,
        "current": current,
        "dup_groups": dup_groups,
        "source_audit_events": source_audit_events,
    }


METADATA, TABLES = _build_metadata()

DIFFICULTY_SEAL_METADATA = MetaData()
SEALS = Table(
    "atlas_difficulty_seals",
    DIFFICULTY_SEAL_METADATA,
    Column("snapshot_id", Text, primary_key=True),
    Column("manifest_uri", Text, nullable=False),
    Column("manifest_sha256", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)
SEAL_LOADS = Table(
    "atlas_difficulty_seal_loads",
    DIFFICULTY_SEAL_METADATA,
    Column("load_id", Text, primary_key=True),
    Column("snapshot_id", Text, ForeignKey(SEALS.c.snapshot_id), nullable=False),
)
SEAL_CELLS = Table(
    "atlas_difficulty_seal_cells",
    DIFFICULTY_SEAL_METADATA,
    Column("snapshot_id", Text, ForeignKey(SEALS.c.snapshot_id), primary_key=True),
    Column("source_id", Text, primary_key=True),
    Column("solver", Text, primary_key=True),
    Column("cell", JSON().with_variant(JSONB(), "postgresql"), nullable=False),
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _to_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _parse_timestamp(value: object) -> datetime:
    """Normalize a stored timestamp to UTC.

    SQLite returns the ISO text this module writes; PostgreSQL returns a datetime for the same
    column, so the driver representation is resolved here once.
    """
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if not isinstance(value, str):
        raise TypeError(f"expected a stored timestamp, got {type(value).__name__}")
    dt = datetime.fromisoformat(value)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class SourceAuditEvent:
    """One recorded catalog lifecycle event for a source."""

    event_id: str
    event_type: str
    source_id: str
    previous_status: str
    new_status: str
    replacement_source_id: str | None
    reason: str
    created_at: datetime


def _to_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, default=str)


def _from_json(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


DECLARATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("atlas_v2_source_registry", "intended_use"),
    ("atlas_v2_source_registry", "declared_tags_json"),
    ("atlas_v2_load_sources", "intended_use"),
    ("atlas_v2_load_sources", "declared_tags_json"),
)
"""Declaration columns added to databases created before an Atlas source published them."""


def _add_declaration_columns(engine: Engine) -> None:
    """Add the declaration columns to tables that predate them, leaving every other column alone."""
    inspector = inspect(engine)
    existing: dict[str, set[str]] = {}
    for table_name, _ in DECLARATION_COLUMNS:
        if table_name not in existing:
            existing[table_name] = {column["name"] for column in inspector.get_columns(table_name)}
    with engine.begin() as conn:
        for table_name, column_name in DECLARATION_COLUMNS:
            if column_name in existing[table_name]:
                continue
            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} TEXT"))
            existing[table_name].add(column_name)


def _decode_stage_receipt(row: RowMapping) -> StageReceipt:
    return StageReceipt(
        receipt_id=UUID(str(row["receipt_id"])),
        source_id=str(row["source_id"]),
        stage=StageName(row["stage"]),
        status=ReceiptStatus(row["status"]),
        stage_commit_sha=str(row["stage_commit_sha"]),
        input_pin=_from_json(row["input_pin"]),
        output_ref=_from_json(row["output_ref"]),
        created_at=_parse_timestamp(row["created_at"]),
        revoked_by_stage=row["revoked_by_stage"],
        revoked_at=_parse_timestamp(row["revoked_at"]) if row["revoked_at"] else None,
        revoked_reason=row["revoked_reason"],
    )


def _decode_release_receipt(row: RowMapping) -> ReleaseReceipt:
    return ReleaseReceipt(
        receipt_id=UUID(str(row["receipt_id"])),
        load_id=str(row["load_id"]),
        stage=ReleaseStageName(row["stage"]),
        status=ReceiptStatus(row["status"]),
        stage_commit_sha=str(row["stage_commit_sha"]),
        input_pin=_from_json(row["input_pin"]),
        output_ref=_from_json(row["output_ref"]),
        created_at=_parse_timestamp(row["created_at"]),
        revoked_by_stage=row["revoked_by_stage"],
        revoked_at=_parse_timestamp(row["revoked_at"]) if row["revoked_at"] else None,
        revoked_reason=row["revoked_reason"],
    )


def _decode_registry_row(row: RowMapping) -> RegistryRow:
    return RegistryRow(
        source_id=str(row["source_id"]),
        status=SourceStatus(row["status"]),
        exclusion_reason=row["exclusion_reason"],
        replacement_source_id=row["replacement_source_id"],
        parent_source_id=row["parent_source_id"],
        spec_digest=row["spec_digest"],
        upstream_digest=row["upstream_digest"],
        converter_digest=row["converter_digest"],
        env_digest=row["env_digest"],
        grader_digest=row["grader_digest"],
        modes_digest=row["modes_digest"],
        modes=_from_json(row["modes_json"]) if row["modes_json"] else {},
        spec_commit_sha=row["spec_commit_sha"],
        on_main=bool(row["on_main"]),
        upstream=_from_json(row["upstream_json"]) if row["upstream_json"] else None,
        final_tasks_uri=row["final_tasks_uri"],
        final_tasks_sha256=row["final_tasks_sha256"],
        final_task_count=row["final_task_count"],
        commit_receipt_id=UUID(str(row["commit_receipt_id"])) if row["commit_receipt_id"] else None,
        source_drift=SourceDrift.from_dict(_from_json(row["drift_json"])) if row["drift_json"] else None,
    )


def _decode_source_audit_event(row: RowMapping) -> SourceAuditEvent:
    return SourceAuditEvent(
        event_id=str(row["event_id"]),
        event_type=str(row["event_type"]),
        source_id=str(row["source_id"]),
        previous_status=str(row["previous_status"]),
        new_status=str(row["new_status"]),
        replacement_source_id=str(row["replacement_source_id"]) if row["replacement_source_id"] else None,
        reason=str(row["reason"]),
        created_at=_parse_timestamp(row["created_at"]),
    )


def _decode_action_item(row: RowMapping) -> InfraActionItem:
    return InfraActionItem(
        signature=str(row["signature"]),
        diagnosis=str(row["diagnosis"]),
        affected_task_count=int(row["affected_task_count"]),
        source_id=str(row["source_id"]),
        stage=str(row["stage"]),
        evidence_uri=str(row["evidence_uri"]),
        evidence_sha256=str(row["evidence_sha256"]),
    )


def _digest_columns(digests: RegistryDigests) -> dict[str, Any]:
    """The registry columns one declaration's digests occupy."""
    return {
        "spec_digest": digests.spec_digest,
        "upstream_digest": digests.upstream_digest,
        "converter_digest": digests.converter_digest,
        "env_digest": digests.env_digest,
        "grader_digest": digests.grader_digest,
        "modes_digest": digests.modes_digest,
        "modes_json": _to_json(digests.modes),
    }


def _drift_for_revocation(
    *,
    entry_stage: StageName,
    spec_commit_sha: str,
    detected_at: datetime,
) -> SourceDrift:
    """Drift record for a revocation that carries no declaration diff (an authorized revoke)."""
    return SourceDrift(
        entry_stage=entry_stage,
        changed_components=(),
        old_digests=None,
        new_digests=None,
        spec_commit_sha=spec_commit_sha,
        detected_at=detected_at,
    )


def _open_action_items(conn: Connection) -> list[InfraActionItem]:
    action_items = TABLES["action_items"]
    registry = TABLES["registry"]
    rows = conn.execute(
        select(action_items)
        .join(registry, registry.c.source_id == action_items.c.source_id)
        .where(registry.c.status == SourceStatus.PENDING.value, action_items.c.resolved_at.is_(None))
        .order_by(action_items.c.created_at, action_items.c.item_id)
    ).mappings()
    return [_decode_action_item(row) for row in rows]


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


class AtlasTx(Protocol):
    """Transactional operations on Atlas v2 state."""

    def insert_stage_receipt(
        self,
        *,
        source_id: str,
        stage: StageName,
        stage_commit_sha: str,
        input_pin: Mapping[str, Any],
        output_ref: Mapping[str, Any],
        status: ReceiptStatus = ReceiptStatus.VALID,
    ) -> StageReceipt: ...

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]: ...

    def register_pending_source(self, source: RLSource, digests: RegistryDigests, on_main: bool) -> None: ...

    def upsert_registry_status(
        self,
        *,
        source_id: str,
        status: SourceStatus,
        exclusion_reason: str | None = None,
        replacement_source_id: str | None = None,
        parent_source_id: str | None = None,
        upstream: UpstreamPin | None = None,
        digests: RegistryDigests | None = None,
        spec_commit_sha: str | None = None,
        on_main: bool | None = None,
        drift: SourceDrift | None = None,
    ) -> None: ...

    def admit_registry_pending(
        self,
        *,
        source_id: str,
        exclusion_reason: str | None = None,
        upstream: UpstreamPin | None = None,
        digests: RegistryDigests | None = None,
        spec_commit_sha: str | None = None,
        on_main: bool | None = None,
    ) -> None: ...

    def set_source_status(
        self,
        source_id: str,
        status: SourceStatus,
        exclusion_reason: str | None = None,
        replacement_source_id: str | None = None,
        drift: SourceDrift | None = None,
    ) -> None: ...

    def deprecate_source(
        self,
        *,
        source_id: str,
        replacement_source_id: str | None = None,
        reason: str,
    ) -> DeprecationEvent: ...

    def record_source_audit_event(
        self,
        *,
        event_type: str,
        source_id: str,
        previous_status: str,
        new_status: str,
        reason: str,
    ) -> None: ...

    def update_registry_digests(
        self,
        *,
        source_id: str,
        upstream: UpstreamPin,
        digests: RegistryDigests,
        spec_commit_sha: str,
        on_main: bool,
    ) -> None: ...

    def update_registry_declaration(
        self,
        *,
        source_id: str,
        intended_use: str,
        declared_tags: Sequence[str],
    ) -> None: ...

    def promote_registry_available(
        self,
        *,
        source_id: str,
        final_tasks_uri: str,
        final_tasks_sha256: str,
        final_task_count: int,
        commit_receipt_id: UUID,
        intended_use: str,
        declared_tags: Sequence[str],
    ) -> None: ...

    def revoke_stages(
        self,
        *,
        source_id: str,
        stages: Sequence[StageName],
        revoked_by_stage: str,
        revoked_reason: str,
        drift: SourceDrift | None = None,
    ) -> RevocationEvent: ...

    def revoke_downstream_if_output_changed(
        self,
        *,
        source_id: str,
        by_stage: StageName,
        stages: Sequence[StageName],
        output_key: str,
        new_value: str,
    ) -> RevocationEvent | None: ...

    def record_ingest_action_items(
        self,
        *,
        run_id: UUID,
        source_id: str,
        stage: StageName,
        items: Sequence[InfraActionItem],
        evidence_uri: str,
        evidence_sha256: str,
    ) -> None: ...

    def resolve_action_items(self, source_id: str, stage: StageName) -> None: ...

    def release_source_lock(self, lock: SourceLock) -> None: ...

    def query_snapshot_inputs(self) -> SnapshotInputs: ...

    def create_immutable_load_snapshot(
        self,
        *,
        load_id: str,
        snapshot_inputs: SnapshotInputs,
        main_commit_sha: str,
        run_id: UUID,
    ) -> dict[str, int]: ...

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
    ) -> ReleaseReceipt | None: ...

    def insert_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        stage_commit_sha: str,
        input_pin: Mapping[str, Any],
        output_ref: Mapping[str, Any],
    ) -> ReleaseReceipt: ...

    def update_atlas_current(
        self,
        *,
        load_id: str,
        previous_load_id: str | None,
        flipped_by_run_id: UUID,
    ) -> AtlasCurrent: ...

    def delete_atlas_current(self) -> None: ...

    def release_release_lock(self, lock: ReleaseLock) -> None: ...

    def upsert_duplicate_group_members(
        self,
        members: Sequence[DuplicateGroupMember],
    ) -> None: ...

    def replace_overlap_group_members(self, members: Sequence[DuplicateGroupMember]) -> None: ...


class AtlasDb(Protocol):
    """Database protocol for Atlas v2."""

    @property
    def connection_dsn(self) -> str: ...

    def transaction(self) -> AbstractContextManager[AtlasTx]: ...

    def acquire_source_lock(
        self,
        *,
        source_id: str,
        stage: StageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int = DEFAULT_LEASE_TTL,
    ) -> SourceLock: ...

    def renew_source_lock(self, lock: SourceLock, ttl: int = DEFAULT_LEASE_TTL) -> SourceLock: ...

    def release_source_lock(self, lock: SourceLock) -> None: ...

    def stage_lease(
        self,
        *,
        source_id: str,
        stage: StageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int = DEFAULT_LEASE_TTL,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    ) -> AbstractContextManager[SourceLock]: ...

    def acquire_release_lock(
        self,
        *,
        stage: ReleaseStageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int = DEFAULT_LEASE_TTL,
    ) -> ReleaseLock: ...

    def release_release_lock(self, lock: ReleaseLock) -> None: ...

    def get_valid_receipt(self, source_id: str, stage: StageName) -> StageReceipt | None: ...

    def list_stage_receipts(self, source_id: str, stage: StageName) -> list[StageReceipt]: ...

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]: ...

    def get_registry_row(self, source_id: str) -> RegistryRow | None: ...

    def list_registry_rows(self) -> list[RegistryRow]: ...

    def count_active_locks(self) -> tuple[int, int]: ...

    def get_registry_digests(self, source_ids: Sequence[str]) -> dict[str, RegistryDigests]: ...

    def get_registry_declarations(self, source_ids: Sequence[str]) -> dict[str, tuple[str | None, tuple[str, ...]]]: ...

    def lookup_repackager_origin(self, source_id: str, upstream_repo: str) -> UpstreamPin | None: ...

    def list_ingest_action_items(self, run_id: UUID) -> list[InfraActionItem]: ...

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
    ) -> ReleaseReceipt | None: ...

    def get_atlas_current(self) -> AtlasCurrent | None: ...

    def get_current_live_counts(self) -> dict[str, int]: ...

    def list_duplicate_groups(self) -> list[DuplicateGroupMember]: ...

    def get_load_metadata(self, load_id: str) -> LoadMetadata | None: ...

    def get_difficulty_seal(self, load_id: str) -> dict[str, Any] | None: ...

    def list_load_sources(self, load_id: str) -> list[LoadSourceRecord]: ...

    def list_all_open_action_items(self) -> list[InfraActionItem]: ...

    def list_source_audit_events(self, source_id: str | None = None) -> list[SourceAuditEvent]: ...

    def set_worker_branch(self, branch: str | None) -> None: ...


# ---------------------------------------------------------------------------
# Single Unified SQLAlchemy Core Implementation (SQLite & PostgreSQL)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GradingEvidence:
    """Frozen grader metadata a snapshot draws from a source's valid receipts."""

    grader_type: str | None
    shared_vs_separate: str | None
    grading_environment: dict[str, Any] | None


@dataclass(frozen=True)
class QcEvidence:
    """Frozen QC verdict and panel evidence a snapshot draws from a source's receipts."""

    result: str | None
    issue_rate: float | None
    panel_uri: str | None
    panel_sha256: str | None


class _SqlAtlasTx:
    def __init__(
        self,
        conn: Connection,
        now_fn: Callable[[], datetime],
        worker_branch: str | None = None,
    ) -> None:
        self._conn = conn
        self._now = now_fn
        self._worker_branch = worker_branch

    def insert_stage_receipt(
        self,
        *,
        source_id: str,
        stage: StageName,
        stage_commit_sha: str,
        input_pin: Mapping[str, Any],
        output_ref: Mapping[str, Any],
        status: ReceiptStatus = ReceiptStatus.VALID,
    ) -> StageReceipt:
        receipt_id = uuid4()
        now = self._now()
        t = TABLES["stage_receipts"]
        stored_output = dict(output_ref)
        stored_output.setdefault("worker_commit_sha", stage_commit_sha)
        if self._worker_branch is not None:
            stored_output.setdefault("worker_branch", self._worker_branch)
        try:
            self._conn.execute(
                insert(t).values(
                    receipt_id=str(receipt_id),
                    source_id=source_id,
                    stage=stage.value,
                    status=status.value,
                    stage_commit_sha=stage_commit_sha,
                    input_pin=_to_json(dict(input_pin)),
                    output_ref=_to_json(stored_output),
                    created_at=_to_iso(now),
                )
            )
        except SqlAlchemyIntegrityError as exc:
            raise DuplicateValidReceiptError(f"Valid receipt already exists for ({source_id}, {stage.value})") from exc
        return StageReceipt(
            receipt_id=receipt_id,
            source_id=source_id,
            stage=stage,
            status=status,
            stage_commit_sha=stage_commit_sha,
            input_pin=dict(input_pin),
            output_ref=stored_output,
            created_at=now,
        )

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]:
        t = TABLES["stage_receipts"]
        if stages is not None and not stages:
            return {}
        cond = and_(t.c.source_id == source_id, t.c.status == ReceiptStatus.VALID.value)
        if stages is not None:
            cond = and_(cond, t.c.stage.in_([s.value for s in stages]))
        rows = self._conn.execute(select(t).where(cond)).mappings().all()
        return {StageName(r["stage"]): _decode_stage_receipt(r) for r in rows}

    def register_pending_source(self, source: RLSource, digests: RegistryDigests, on_main: bool) -> None:
        table = TABLES["registry"]
        dialect_insert = postgres_insert if self._conn.dialect.name == "postgresql" else sqlite_insert
        statement = dialect_insert(table).values(
            source_id=source.source_id,
            status=SourceStatus.PENDING.value,
            spec_digest=digests.spec_digest,
            upstream_digest=digests.upstream_digest,
            converter_digest=digests.converter_digest,
            env_digest=digests.env_digest,
            grader_digest=digests.grader_digest,
            modes_digest=digests.modes_digest,
            modes_json=_to_json(digests.modes),
            spec_commit_sha=source.spec_commit_sha,
            on_main=on_main,
            upstream_json=_to_json(source.upstream.to_dict()),
            intended_use=source.intended_use,
            declared_tags_json=_to_json(list(source.declared_tags)),
            updated_at=_to_iso(self._now()),
        )
        self._conn.execute(statement.on_conflict_do_nothing(index_elements=[table.c.source_id]))

    def upsert_registry_status(
        self,
        *,
        source_id: str,
        status: SourceStatus,
        exclusion_reason: str | None = None,
        replacement_source_id: str | None = None,
        parent_source_id: str | None = None,
        upstream: UpstreamPin | None = None,
        digests: RegistryDigests | None = None,
        spec_commit_sha: str | None = None,
        on_main: bool | None = None,
        drift: SourceDrift | None = None,
    ) -> None:
        t = TABLES["registry"]
        now_iso = _to_iso(self._now())
        drift_json = _to_json(drift.to_dict()) if drift is not None else None
        existing = self._conn.execute(select(t.c.source_id).where(t.c.source_id == source_id)).first()
        if existing is None:
            self._conn.execute(
                insert(t).values(
                    source_id=source_id,
                    status=status.value,
                    exclusion_reason=exclusion_reason,
                    replacement_source_id=replacement_source_id,
                    parent_source_id=parent_source_id,
                    spec_digest=digests.spec_digest if digests else None,
                    upstream_digest=digests.upstream_digest if digests else None,
                    converter_digest=digests.converter_digest if digests else None,
                    env_digest=digests.env_digest if digests else None,
                    grader_digest=digests.grader_digest if digests else None,
                    modes_digest=digests.modes_digest if digests else None,
                    modes_json=_to_json(digests.modes) if digests else None,
                    spec_commit_sha=spec_commit_sha,
                    on_main=bool(on_main) if on_main is not None else False,
                    upstream_json=_to_json(upstream.to_dict()) if upstream else None,
                    drift_json=drift_json,
                    updated_at=now_iso,
                )
            )
            return

        values: dict[str, Any] = {
            "status": status.value,
            "exclusion_reason": exclusion_reason,
            "drift_json": drift_json,
            "updated_at": now_iso,
        }
        if replacement_source_id is not None:
            values["replacement_source_id"] = replacement_source_id
        if parent_source_id is not None:
            values["parent_source_id"] = parent_source_id
        if digests is not None:
            values.update(_digest_columns(digests))
        if spec_commit_sha is not None:
            values["spec_commit_sha"] = spec_commit_sha
        if on_main is not None:
            values["on_main"] = on_main
        if upstream is not None:
            values["upstream_json"] = _to_json(upstream.to_dict())
        self._conn.execute(update(t).where(t.c.source_id == source_id).values(**values))

    def admit_registry_pending(
        self,
        *,
        source_id: str,
        exclusion_reason: str | None = None,
        upstream: UpstreamPin | None = None,
        digests: RegistryDigests | None = None,
        spec_commit_sha: str | None = None,
        on_main: bool | None = None,
    ) -> None:
        """Record an unfinished stage run, keeping a Drifted source Drifted.

        A drifted source still serves the task release it committed, so a stage
        that is merely not done yet must not drop it back to Pending and lose
        that release.
        """
        row = self._conn.execute(
            select(TABLES["registry"].c.status).where(TABLES["registry"].c.source_id == source_id)
        ).first()
        if row is not None and SourceStatus(row[0]) == SourceStatus.DRIFTED:
            self._update_registry_digests(
                source_id=source_id,
                upstream=upstream,
                digests=digests,
                spec_commit_sha=spec_commit_sha,
                on_main=on_main,
            )
            return
        self.upsert_registry_status(
            source_id=source_id,
            status=SourceStatus.PENDING,
            exclusion_reason=exclusion_reason,
            upstream=upstream,
            digests=digests,
            spec_commit_sha=spec_commit_sha,
            on_main=on_main,
        )

    def set_source_status(
        self,
        source_id: str,
        status: SourceStatus,
        exclusion_reason: str | None = None,
        replacement_source_id: str | None = None,
        drift: SourceDrift | None = None,
    ) -> None:
        self.upsert_registry_status(
            source_id=source_id,
            status=status,
            exclusion_reason=exclusion_reason,
            replacement_source_id=replacement_source_id,
            drift=drift,
        )

    def deprecate_source(
        self,
        *,
        source_id: str,
        replacement_source_id: str | None = None,
        reason: str,
    ) -> DeprecationEvent:
        """Atomically transition source_id to Deprecated with optional replacement_source_id and audit event."""
        if not reason.strip():
            raise ValueError("deprecation reason must be non-empty")
        if replacement_source_id is not None and source_id == replacement_source_id:
            raise ValueError(f"Source {source_id!r} cannot deprecate itself as its own replacement")

        reg_t = TABLES["registry"]
        audit_t = TABLES["source_audit_events"]

        src_row = self._conn.execute(select(reg_t).where(reg_t.c.source_id == source_id)).mappings().first()
        if src_row is None:
            raise ValueError(f"Unknown source_id: {source_id!r}")

        if replacement_source_id is not None:
            rep_row = (
                self._conn.execute(select(reg_t).where(reg_t.c.source_id == replacement_source_id)).mappings().first()
            )
            if rep_row is None:
                raise ValueError(f"Unknown replacement_source_id: {replacement_source_id!r}")
            if str(rep_row["status"]) == SourceStatus.DEPRECATED.value:
                raise ValueError(f"Replacement source {replacement_source_id!r} is itself Deprecated")

        now = self._now()
        now_iso = _to_iso(now)
        previous_status = SourceStatus(str(src_row["status"]))
        event_id = uuid4()

        self._conn.execute(
            update(reg_t)
            .where(reg_t.c.source_id == source_id)
            .values(
                status=SourceStatus.DEPRECATED.value,
                replacement_source_id=replacement_source_id,
                exclusion_reason=None,
                updated_at=now_iso,
            )
        )
        self._conn.execute(
            insert(audit_t).values(
                event_id=str(event_id),
                event_type="deprecate",
                source_id=source_id,
                previous_status=previous_status.value,
                new_status=SourceStatus.DEPRECATED.value,
                replacement_source_id=replacement_source_id,
                reason=reason.strip(),
                created_at=now_iso,
            )
        )
        return DeprecationEvent(
            event_id=event_id,
            source_id=source_id,
            previous_status=previous_status,
            replacement_source_id=replacement_source_id,
            reason=reason.strip(),
            created_at=now,
        )

    def record_source_audit_event(
        self,
        *,
        event_type: str,
        source_id: str,
        previous_status: str,
        new_status: str,
        reason: str,
    ) -> None:
        audit_t = TABLES["source_audit_events"]
        self._conn.execute(
            insert(audit_t).values(
                event_id=str(uuid4()),
                event_type=event_type,
                source_id=source_id,
                previous_status=previous_status,
                new_status=new_status,
                replacement_source_id=None,
                reason=reason.strip(),
                created_at=_to_iso(self._now()),
            )
        )

    def _update_registry_digests(
        self,
        *,
        source_id: str,
        upstream: UpstreamPin | None,
        digests: RegistryDigests | None,
        spec_commit_sha: str | None,
        on_main: bool | None,
    ) -> None:
        t = TABLES["registry"]
        values: dict[str, Any] = {"updated_at": _to_iso(self._now())}
        if digests is not None:
            values.update(_digest_columns(digests))
        if upstream is not None:
            values["upstream_json"] = _to_json(upstream.to_dict())
        if spec_commit_sha is not None:
            values["spec_commit_sha"] = spec_commit_sha
        if on_main is not None:
            values["on_main"] = on_main
        self._conn.execute(update(t).where(t.c.source_id == source_id).values(**values))

    def update_registry_digests(
        self,
        *,
        source_id: str,
        upstream: UpstreamPin,
        digests: RegistryDigests,
        spec_commit_sha: str,
        on_main: bool,
    ) -> None:
        self._update_registry_digests(
            source_id=source_id,
            upstream=upstream,
            digests=digests,
            spec_commit_sha=spec_commit_sha,
            on_main=on_main,
        )

    def update_registry_declaration(
        self,
        *,
        source_id: str,
        intended_use: str,
        declared_tags: Sequence[str],
    ) -> None:
        """Refresh a registry row's declared use and tags without touching stage validity.

        A declaration change is catalog metadata, not an input to any stage: the
        artifacts a source published stay valid when its declared use or tags change.
        """
        t = TABLES["registry"]
        self._conn.execute(
            update(t)
            .where(t.c.source_id == source_id)
            .values(
                intended_use=intended_use,
                declared_tags_json=_to_json(list(declared_tags)),
                updated_at=_to_iso(self._now()),
            )
        )

    def promote_registry_available(
        self,
        *,
        source_id: str,
        final_tasks_uri: str,
        final_tasks_sha256: str,
        final_task_count: int,
        commit_receipt_id: UUID,
        intended_use: str,
        declared_tags: Sequence[str],
    ) -> None:
        t = TABLES["registry"]
        result = self._conn.execute(
            update(t)
            .where(t.c.source_id == source_id, t.c.status != SourceStatus.DEPRECATED.value)
            .values(
                status=SourceStatus.AVAILABLE.value,
                exclusion_reason=None,
                final_tasks_uri=final_tasks_uri,
                final_tasks_sha256=final_tasks_sha256,
                final_task_count=final_task_count,
                commit_receipt_id=str(commit_receipt_id),
                drift_json=None,
                intended_use=intended_use,
                declared_tags_json=_to_json(list(declared_tags)),
                updated_at=_to_iso(self._now()),
            )
        )
        if result.rowcount == 0:
            raise PromotionBlockedError(f"{source_id}: the registry row is missing or Deprecated")

    def _revoke_single_source(
        self,
        *,
        source_id: str,
        expanded: list[StageName],
        revoked_by_stage: str,
        revoked_reason: str,
        drift: SourceDrift | None = None,
    ) -> RevocationEvent:
        now = self._now()
        now_iso = _to_iso(now)
        tr = TABLES["stage_receipts"]
        reg_t = TABLES["registry"]
        stage_vals = [s.value for s in expanded]

        cond = and_(
            tr.c.source_id == source_id,
            tr.c.status == ReceiptStatus.VALID.value,
            tr.c.stage.in_(stage_vals),
        )
        rows = self._conn.execute(select(tr.c.stage).where(cond)).all()
        actually_revoked = [StageName(r[0]) for r in rows]

        if actually_revoked:
            self._conn.execute(
                update(tr)
                .where(cond)
                .values(
                    status=ReceiptStatus.REVOKED.value,
                    revoked_by_stage=revoked_by_stage,
                    revoked_at=now_iso,
                    revoked_reason=revoked_reason,
                )
            )

        demoted = False
        entry_stage: StageName | None = None
        reg = self._conn.execute(
            select(reg_t.c.status, reg_t.c.drift_json, reg_t.c.spec_commit_sha).where(reg_t.c.source_id == source_id)
        ).first()
        if reg is not None:
            current_status = SourceStatus(reg[0])
            touches_prereq = any(s != StageName.COMMIT_DB for s in expanded)
            enters_drift = current_status == SourceStatus.AVAILABLE and (
                touches_prereq or StageName.COMMIT_DB in expanded
            )
            if enters_drift or current_status == SourceStatus.DRIFTED:
                existing_drift = SourceDrift.from_dict(_from_json(reg[1])) if reg[1] else None
                detected = drift or _drift_for_revocation(
                    entry_stage=expanded[0],
                    spec_commit_sha=str(reg[2] or ""),
                    detected_at=now,
                )
                merged = existing_drift.merged_with(detected) if existing_drift is not None else detected
                demoted = enters_drift
                entry_stage = merged.entry_stage
                self._conn.execute(
                    update(reg_t)
                    .where(reg_t.c.source_id == source_id)
                    .values(
                        status=SourceStatus.DRIFTED.value,
                        exclusion_reason=None,
                        drift_json=_to_json(merged.to_dict()),
                        updated_at=now_iso,
                    )
                )
            elif current_status == SourceStatus.EXCLUDED and actually_revoked:
                self._conn.execute(
                    update(reg_t)
                    .where(reg_t.c.source_id == source_id)
                    .values(
                        status=SourceStatus.PENDING.value,
                        exclusion_reason=None,
                        drift_json=None,
                        updated_at=now_iso,
                    )
                )

        return RevocationEvent(
            source_id=source_id,
            revoked_stages=actually_revoked,
            reasons=[revoked_reason],
            demoted_from_available=demoted,
            entry_stage=entry_stage,
        )

    def revoke_stages(
        self,
        *,
        source_id: str,
        stages: Sequence[StageName],
        revoked_by_stage: str,
        revoked_reason: str,
        drift: SourceDrift | None = None,
    ) -> RevocationEvent:
        expanded = expand_cascade(list(stages))
        if not expanded:
            return RevocationEvent(source_id=source_id, revoked_stages=[], reasons=[revoked_reason])

        event = self._revoke_single_source(
            source_id=source_id,
            expanded=expanded,
            revoked_by_stage=revoked_by_stage,
            revoked_reason=revoked_reason,
            drift=drift,
        )

        # Cascade revocations of inherited stages to any derived env_condense children.
        inherited_touched = [
            s
            for s in expanded
            if s in (StageName.LICENSE_CHECK, StageName.ARCHIVE, StageName.QC_REVIEW, StageName.DECONTAMINATE)
        ]
        if inherited_touched:
            reg_t = TABLES["registry"]
            child_rows = self._conn.execute(select(reg_t.c.source_id).where(reg_t.c.parent_source_id == source_id)).all()
            child_expanded = expand_cascade(inherited_touched)
            for (child_id,) in child_rows:
                self._revoke_single_source(
                    source_id=str(child_id),
                    expanded=child_expanded,
                    revoked_by_stage=revoked_by_stage,
                    revoked_reason=f"parent {source_id} revoked: {revoked_reason}",
                )

        return event

    def revoke_downstream_if_output_changed(
        self,
        *,
        source_id: str,
        by_stage: StageName,
        stages: Sequence[StageName],
        output_key: str,
        new_value: str,
    ) -> RevocationEvent | None:
        tr = TABLES["stage_receipts"]
        prev = self._conn.execute(
            select(tr.c.output_ref)
            .where(
                and_(
                    tr.c.source_id == source_id,
                    tr.c.stage == by_stage.value,
                    tr.c.status == ReceiptStatus.REVOKED.value,
                )
            )
            .order_by(tr.c.created_at.desc())
            .limit(1)
        ).first()
        if prev is None:
            return None
        prev_out = _from_json(prev[0])
        if prev_out.get(output_key) == new_value:
            return None
        return self.revoke_stages(
            source_id=source_id,
            stages=stages,
            revoked_by_stage=by_stage.value,
            revoked_reason=f"{by_stage.value}.{output_key} changed",
        )

    def record_ingest_action_items(
        self,
        *,
        run_id: UUID,
        source_id: str,
        stage: StageName,
        items: Sequence[InfraActionItem],
        evidence_uri: str,
        evidence_sha256: str,
    ) -> None:
        t = TABLES["action_items"]
        now_iso = _to_iso(self._now())
        # Supersede prior unresolved action items for this (source_id, stage) so retries do not inflate counts.
        self._conn.execute(
            update(t)
            .where(and_(t.c.source_id == source_id, t.c.stage == stage.value, t.c.resolved_at.is_(None)))
            .values(resolved_at=now_iso)
        )
        for item in items:
            self._conn.execute(
                insert(t).values(
                    item_id=str(uuid4()),
                    run_id=str(run_id),
                    source_id=source_id,
                    stage=stage.value,
                    signature=item.signature,
                    diagnosis=item.diagnosis,
                    affected_task_count=item.affected_task_count,
                    evidence_uri=evidence_uri,
                    evidence_sha256=evidence_sha256,
                    resolved_at=None,
                    created_at=now_iso,
                )
            )

    def resolve_action_items(self, source_id: str, stage: StageName) -> None:
        t = TABLES["action_items"]
        self._conn.execute(
            update(t)
            .where(and_(t.c.source_id == source_id, t.c.stage == stage.value, t.c.resolved_at.is_(None)))
            .values(resolved_at=_to_iso(self._now()))
        )

    def release_source_lock(self, lock: SourceLock) -> None:
        t = TABLES["source_locks"]
        self._conn.execute(delete(t).where(and_(t.c.source_id == lock.source_id, t.c.run_id == str(lock.run_id))))

    def _extract_grading(
        self,
        receipts: Mapping[StageName, StageReceipt],
    ) -> GradingEvidence:
        dedup = receipts.get(StageName.DEDUP)
        if dedup is None:
            return GradingEvidence(grader_type=None, shared_vs_separate=None, grading_environment=None)
        raw_grader = dedup.output_ref.get("grader_type")
        raw_shared = dedup.output_ref.get("shared_vs_separate_grader")
        raw_env = dedup.output_ref.get("grading_environment")
        decontam = receipts.get(StageName.DECONTAMINATE)
        if decontam is not None:
            final_environment = decontam.output_ref.get("grading_environment")
            if final_environment is not None or decontam.output_ref.get("remediated_uri"):
                raw_env = final_environment
        grader_type = str(raw_grader) if isinstance(raw_grader, str) and raw_grader else None
        shared_vs_separate = str(raw_shared) if isinstance(raw_shared, str) and raw_shared else None
        grading_env = dict(raw_env) if isinstance(raw_env, dict) else None
        return GradingEvidence(
            grader_type=grader_type,
            shared_vs_separate=shared_vs_separate,
            grading_environment=grading_env,
        )

    @staticmethod
    def _extract_qc_review(
        receipts: Mapping[StageName, StageReceipt],
    ) -> QcEvidence:
        qc = receipts.get(StageName.QC_REVIEW)
        if qc is None:
            return QcEvidence(result=None, issue_rate=None, panel_uri=None, panel_sha256=None)
        raw_result = qc.output_ref.get("qc_result") or qc.output_ref.get("verdict")
        qc_result = normalize_qc_result(str(raw_result)) if raw_result is not None else None
        raw_rate = qc.output_ref.get("issue_rate")
        qc_issue_rate = float(raw_rate) if isinstance(raw_rate, int | float) and not isinstance(raw_rate, bool) else None
        raw_uri = qc.output_ref.get("panel_uri")
        qc_panel_uri = str(raw_uri) if isinstance(raw_uri, str) and raw_uri.strip() else None
        raw_sha = qc.output_ref.get("panel_sha256")
        qc_panel_sha256 = str(raw_sha) if isinstance(raw_sha, str) and raw_sha.strip() else None
        return QcEvidence(
            result=qc_result,
            issue_rate=qc_issue_rate,
            panel_uri=qc_panel_uri,
            panel_sha256=qc_panel_sha256,
        )

    def _last_committed_load_source(self, source_id: str, final_tasks_sha256: str | None) -> RowMapping | None:
        """The newest frozen load row pinning this exact committed release, if any."""
        if final_tasks_sha256 is None:
            return None
        ls = TABLES["load_sources"]
        loads = TABLES["loads"]
        return (
            self._conn.execute(
                select(ls)
                .join(loads, loads.c.load_id == ls.c.load_id)
                .where(and_(ls.c.source_id == source_id, ls.c.final_tasks_sha256 == final_tasks_sha256))
                .order_by(loads.c.created_at.desc(), loads.c.load_id.desc())
                .limit(1)
            )
            .mappings()
            .first()
        )

    def query_snapshot_inputs(self) -> SnapshotInputs:
        reg_t = TABLES["registry"]
        dup_t = TABLES["dup_groups"]
        rows = (
            self._conn.execute(
                select(reg_t).where(reg_t.c.status != SourceStatus.REMOVED.value).order_by(reg_t.c.source_id.asc())
            )
            .mappings()
            .all()
        )
        dup_rows = self._conn.execute(
            select(dup_t).order_by(
                dup_t.c.group_id.startswith(OVERLAP_GROUP_PREFIX).desc(), dup_t.c.computed_at, dup_t.c.group_id
            )
        ).mappings()
        dup_by_source = {row["source_id"]: row for row in dup_rows}
        inputs: list[SnapshotSourceInput] = []
        for row in rows:
            sid = str(row["source_id"])
            dup = dup_by_source.get(sid)
            receipts = self.get_valid_receipts(sid)
            grading = self._extract_grading(receipts)
            qc = self._extract_qc_review(receipts)
            pinned_receipts = {
                s.value: str(r.receipt_id) for s, r in sorted(receipts.items(), key=lambda kv: kv[0].value)
            }
            if SourceStatus(row["status"]) == SourceStatus.DRIFTED:
                # A drifted source still serves the release it committed, so its frozen load row
                # pins that release's receipts and assessment rather than the revoked live ones.
                pinned = self._last_committed_load_source(sid, row["final_tasks_sha256"])
                if pinned is not None:
                    pinned_receipts = _from_json(pinned["receipts_json"]) or pinned_receipts
                    grading = GradingEvidence(
                        grader_type=pinned["grader_type"] or grading.grader_type,
                        shared_vs_separate=pinned["shared_vs_separate_grader"] or grading.shared_vs_separate,
                        grading_environment=(
                            _from_json(pinned["grading_environment_json"]) or grading.grading_environment
                        ),
                    )
                    qc = QcEvidence(
                        result=pinned["qc_result"] or qc.result,
                        issue_rate=pinned["qc_issue_rate"] if pinned["qc_issue_rate"] is not None else qc.issue_rate,
                        panel_uri=pinned["qc_panel_uri"] or qc.panel_uri,
                        panel_sha256=pinned["qc_panel_sha256"] or qc.panel_sha256,
                    )
            inputs.append(
                SnapshotSourceInput(
                    source_id=sid,
                    status=str(row["status"]),
                    exclusion_reason=row["exclusion_reason"],
                    replacement_source_id=row["replacement_source_id"],
                    duplicate_group_id=dup["group_id"] if dup is not None else None,
                    parent_source_id=dup["parent_source_id"] if dup is not None else row["parent_source_id"],
                    overlap_fraction=float(dup["overlap_fraction"]) if dup is not None else None,
                    relation=dup["relation"] if dup is not None else None,
                    final_tasks_uri=row["final_tasks_uri"],
                    final_tasks_sha256=row["final_tasks_sha256"],
                    final_task_count=row["final_task_count"],
                    commit_receipt_id=str(row["commit_receipt_id"]) if row["commit_receipt_id"] else None,
                    pinned_receipts=pinned_receipts,
                    grader_type=grading.grader_type,
                    shared_vs_separate_grader=grading.shared_vs_separate,
                    grading_environment=grading.grading_environment,
                    qc_result=qc.result,
                    qc_issue_rate=qc.issue_rate,
                    qc_panel_uri=qc.panel_uri,
                    qc_panel_sha256=qc.panel_sha256,
                    source_drift=_from_json(row["drift_json"]) if row["drift_json"] else None,
                    intended_use=row["intended_use"],
                    declared_tags=tuple(_from_json(row["declared_tags_json"])) if row["declared_tags_json"] else (),
                )
            )
        return SnapshotInputs(tuple(inputs), tuple(_open_action_items(self._conn)))

    def create_immutable_load_snapshot(
        self,
        *,
        load_id: str,
        snapshot_inputs: SnapshotInputs,
        main_commit_sha: str,
        run_id: UUID,
    ) -> dict[str, int]:
        sources = snapshot_inputs.sources
        counts = {
            "available_sources": sum(source.status == SourceStatus.AVAILABLE for source in sources),
            "pending_sources": sum(source.status == SourceStatus.PENDING for source in sources),
            "excluded_sources": sum(source.status == SourceStatus.EXCLUDED for source in sources),
            "deprecated_sources": sum(source.status == SourceStatus.DEPRECATED for source in sources),
            "drifted_sources": sum(source.status == SourceStatus.DRIFTED for source in sources),
            "total_tasks": sum(
                source.final_task_count or 0 for source in sources if source.status in USABLE_SOURCE_STATUSES
            ),
        }
        self._conn.execute(
            insert(TABLES["loads"]).values(
                load_id=load_id,
                main_commit_sha=main_commit_sha,
                run_id=str(run_id),
                open_action_items_json=_to_json([asdict(item) for item in snapshot_inputs.open_action_items]),
                created_at=_to_iso(self._now()),
                **counts,
            )
        )

        load_sources = TABLES["load_sources"]
        for source in sources:
            if source.status == SourceStatus.AVAILABLE:
                require_declaration(
                    source_id=source.source_id,
                    status=SourceStatus(source.status),
                    intended_use=source.intended_use,
                    declared_tags=source.declared_tags,
                )
                if source.grader_type is None or source.shared_vs_separate_grader is None:
                    raise PrerequisiteMissingError(
                        f"Available source {source.source_id!r} cannot be snapshotted without Stage 4 dedup "
                        f"grader_type and shared_vs_separate_grader "
                        f"(got grader_type={source.grader_type!r}, "
                        f"shared_vs_separate_grader={source.shared_vs_separate_grader!r})"
                    )
                if (
                    source.qc_result not in CANONICAL_QC_RESULTS
                    or source.qc_issue_rate is None
                    or source.qc_panel_uri is None
                    or source.qc_panel_sha256 is None
                ):
                    raise PrerequisiteMissingError(
                        f"Available source {source.source_id!r} cannot be snapshotted without a valid Stage 7 qc_review "
                        f"verdict, issue_rate, and panel_uri/sha256 "
                        f"(got qc_result={source.qc_result!r}, qc_issue_rate={source.qc_issue_rate!r}, "
                        f"qc_panel_uri={source.qc_panel_uri!r})"
                    )
            elif source.status == SourceStatus.DRIFTED:
                if (
                    source.final_tasks_uri is None
                    or source.final_tasks_sha256 is None
                    or source.final_task_count is None
                ):
                    raise PrerequisiteMissingError(
                        f"Drifted source {source.source_id!r} has no committed task release to keep serving"
                    )
            row = source.to_dict()
            row["receipts_json"] = _to_json(row.pop("pinned_receipts"))
            grading_environment = row.pop("grading_environment")
            row["grading_environment_json"] = _to_json(grading_environment) if grading_environment is not None else None
            source_drift = row.pop("source_drift")
            row["drift_json"] = _to_json(source_drift) if source_drift is not None else None
            declared_tags = tuple(row.pop("declared_tags"))
            row["declared_tags_json"] = _to_json(list(declared_tags)) if declared_tags else None
            self._conn.execute(insert(load_sources).values(load_id=load_id, **row))
        return counts

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
    ) -> ReleaseReceipt | None:
        t = TABLES["release_receipts"]
        row = (
            self._conn.execute(
                select(t).where(
                    and_(
                        t.c.load_id == load_id,
                        t.c.stage == stage.value,
                        t.c.status == ReceiptStatus.VALID.value,
                    )
                )
            )
            .mappings()
            .first()
        )
        return _decode_release_receipt(row) if row is not None else None

    def insert_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        stage_commit_sha: str,
        input_pin: Mapping[str, Any],
        output_ref: Mapping[str, Any],
    ) -> ReleaseReceipt:
        receipt_id = uuid4()
        now = self._now()
        t = TABLES["release_receipts"]
        try:
            self._conn.execute(
                insert(t).values(
                    receipt_id=str(receipt_id),
                    load_id=load_id,
                    stage=stage.value,
                    status=ReceiptStatus.VALID.value,
                    stage_commit_sha=stage_commit_sha,
                    input_pin=_to_json(dict(input_pin)),
                    output_ref=_to_json(dict(output_ref)),
                    created_at=_to_iso(now),
                )
            )
        except SqlAlchemyIntegrityError as exc:
            raise DuplicateValidReceiptError(
                f"Valid release receipt already exists for ({load_id}, {stage.value})"
            ) from exc
        return ReleaseReceipt(
            receipt_id=receipt_id,
            load_id=load_id,
            stage=stage,
            status=ReceiptStatus.VALID,
            stage_commit_sha=stage_commit_sha,
            input_pin=dict(input_pin),
            output_ref=dict(output_ref),
            created_at=now,
        )

    def update_atlas_current(
        self,
        *,
        load_id: str,
        previous_load_id: str | None,
        flipped_by_run_id: UUID,
    ) -> AtlasCurrent:
        now = self._now()
        t = TABLES["current"]
        existing = self._conn.execute(select(t.c.singleton_id).where(t.c.singleton_id == 1)).first()
        if existing is None:
            self._conn.execute(
                insert(t).values(
                    singleton_id=1,
                    load_id=load_id,
                    previous_load_id=previous_load_id,
                    flipped_by_run_id=str(flipped_by_run_id),
                    updated_at=_to_iso(now),
                )
            )
        else:
            self._conn.execute(
                update(t)
                .where(t.c.singleton_id == 1)
                .values(
                    load_id=load_id,
                    previous_load_id=previous_load_id,
                    flipped_by_run_id=str(flipped_by_run_id),
                    updated_at=_to_iso(now),
                )
            )
        return AtlasCurrent(
            load_id=load_id,
            previous_load_id=previous_load_id,
            flipped_by_run_id=flipped_by_run_id,
            updated_at=now,
        )

    def delete_atlas_current(self) -> None:
        t = TABLES["current"]
        self._conn.execute(delete(t).where(t.c.singleton_id == 1))

    def release_release_lock(self, lock: ReleaseLock) -> None:
        t = TABLES["release_locks"]
        self._conn.execute(delete(t).where(and_(t.c.lock_key == lock.lock_key, t.c.run_id == str(lock.run_id))))

    def upsert_duplicate_group_members(
        self,
        members: Sequence[DuplicateGroupMember],
    ) -> None:
        t = TABLES["dup_groups"]
        now_iso = _to_iso(self._now())
        for m in members:
            self._conn.execute(
                delete(t).where(t.c.source_id == m.source_id, ~t.c.group_id.startswith(OVERLAP_GROUP_PREFIX))
            )
            self._conn.execute(insert(t).values(**asdict(m), computed_at=now_iso))

    def replace_overlap_group_members(self, members: Sequence[DuplicateGroupMember]) -> None:
        t = TABLES["dup_groups"]
        self._conn.execute(delete(t).where(t.c.group_id.startswith(OVERLAP_GROUP_PREFIX)))
        if members:
            now_iso = _to_iso(self._now())
            self._conn.execute(insert(t), [dict(asdict(member), computed_at=now_iso) for member in members])


class SqlAtlasDb:
    """Single SQLAlchemy Core implementation backing both SQLite and PostgreSQL."""

    def __init__(
        self,
        dsn: str,
        *,
        now_fn: Callable[[], datetime] = _utc_now,
        engine_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self._dsn = dsn
        self._now = now_fn
        self._worker_branch: str | None = None
        self._mutex = threading.RLock()
        kwargs = dict(engine_kwargs or {})
        self._engine: Engine = create_engine(dsn, future=True, **kwargs)
        METADATA.create_all(self._engine)

    @property
    def connection_dsn(self) -> str:
        return self._dsn

    def close(self) -> None:
        with self._mutex:
            self._engine.dispose()

    def ensure_schema(self) -> None:
        METADATA.create_all(self._engine)
        _add_declaration_columns(self._engine)

    def set_worker_branch(self, branch: str | None) -> None:
        with self._mutex:
            self._worker_branch = branch

    @contextmanager
    def transaction(self) -> Iterator[AtlasTx]:
        with self._mutex:
            with self._engine.begin() as conn:
                yield _SqlAtlasTx(conn, self._now, self._worker_branch)

    def acquire_source_lock(
        self,
        *,
        source_id: str,
        stage: StageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int = DEFAULT_LEASE_TTL,
    ) -> SourceLock:
        with self._mutex:
            now = self._now()
            expires = now + timedelta(seconds=ttl)
            t = TABLES["source_locks"]
            with self._engine.begin() as conn:
                row = conn.execute(select(t).where(t.c.source_id == source_id)).mappings().first()
                if row is not None:
                    existing_expires = _parse_timestamp(row["lease_expires_at"])
                    if existing_expires > now and str(row["run_id"]) != str(run_id):
                        raise LockHeldError(
                            f"Source {source_id} locked by run={row['run_id']} stage={row['stage']} "
                            f"until {row['lease_expires_at']}"
                        )
                    conn.execute(delete(t).where(t.c.source_id == source_id))
                conn.execute(
                    insert(t).values(
                        source_id=source_id,
                        stage=stage.value,
                        run_id=str(run_id),
                        iris_job_id=iris_job_id,
                        acquired_at=_to_iso(now),
                        lease_expires_at=_to_iso(expires),
                    )
                )
            return SourceLock(
                source_id=source_id,
                stage=stage,
                run_id=run_id,
                iris_job_id=iris_job_id,
                acquired_at=now,
                lease_expires_at=expires,
            )

    def renew_source_lock(self, lock: SourceLock, ttl: int = DEFAULT_LEASE_TTL) -> SourceLock:
        with self._mutex:
            now = self._now()
            expires = now + timedelta(seconds=ttl)
            t = TABLES["source_locks"]
            with self._engine.begin() as conn:
                res = conn.execute(
                    update(t)
                    .where(and_(t.c.source_id == lock.source_id, t.c.run_id == str(lock.run_id)))
                    .values(lease_expires_at=_to_iso(expires))
                )
                if res.rowcount == 0:
                    raise LockHeldError(f"Lost lease for {lock.source_id} (run={lock.run_id})")
            return SourceLock(
                source_id=lock.source_id,
                stage=lock.stage,
                run_id=lock.run_id,
                iris_job_id=lock.iris_job_id,
                acquired_at=lock.acquired_at,
                lease_expires_at=expires,
            )

    def release_source_lock(self, lock: SourceLock) -> None:
        with self._mutex:
            t = TABLES["source_locks"]
            with self._engine.begin() as conn:
                conn.execute(delete(t).where(and_(t.c.source_id == lock.source_id, t.c.run_id == str(lock.run_id))))

    @contextmanager
    def stage_lease(
        self,
        *,
        source_id: str,
        stage: StageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int = DEFAULT_LEASE_TTL,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    ) -> Iterator[SourceLock]:
        """Acquire a source lock, renew it with the same TTL on a background thread, and release on exit."""
        lock = self.acquire_source_lock(
            source_id=source_id,
            stage=stage,
            run_id=run_id,
            iris_job_id=iris_job_id,
            ttl=ttl,
        )
        stop = threading.Event()

        def _beat() -> None:
            while not stop.wait(heartbeat_interval):
                try:
                    self.renew_source_lock(lock, ttl=ttl)
                except LockHeldError:
                    logger.warning("Lost source lease for %s during stage %s heartbeat", source_id, stage.value)
                    return

        thread = threading.Thread(target=_beat, daemon=True)
        thread.start()
        try:
            yield lock
        finally:
            stop.set()
            thread.join(timeout=1.0)
            self.release_source_lock(lock)

    def acquire_release_lock(
        self,
        *,
        stage: ReleaseStageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int = DEFAULT_LEASE_TTL,
    ) -> ReleaseLock:
        with self._mutex:
            now = self._now()
            expires = now + timedelta(seconds=ttl)
            t = TABLES["release_locks"]
            with self._engine.begin() as conn:
                row = conn.execute(select(t).where(t.c.lock_key == RELEASE_LOCK_KEY)).mappings().first()
                if row is not None:
                    existing_expires = _parse_timestamp(row["lease_expires_at"])
                    if existing_expires > now and str(row["run_id"]) != str(run_id):
                        raise LockHeldError(f"Release lock held by run={row['run_id']} stage={row['stage']}")
                    conn.execute(delete(t).where(t.c.lock_key == RELEASE_LOCK_KEY))
                conn.execute(
                    insert(t).values(
                        lock_key=RELEASE_LOCK_KEY,
                        stage=stage.value,
                        run_id=str(run_id),
                        iris_job_id=iris_job_id,
                        acquired_at=_to_iso(now),
                        lease_expires_at=_to_iso(expires),
                    )
                )
            return ReleaseLock(
                lock_key=RELEASE_LOCK_KEY,
                stage=stage,
                run_id=run_id,
                iris_job_id=iris_job_id,
                acquired_at=now,
                lease_expires_at=expires,
            )

    def release_release_lock(self, lock: ReleaseLock) -> None:
        with self._mutex:
            t = TABLES["release_locks"]
            with self._engine.begin() as conn:
                conn.execute(delete(t).where(and_(t.c.lock_key == lock.lock_key, t.c.run_id == str(lock.run_id))))

    def get_valid_receipt(self, source_id: str, stage: StageName) -> StageReceipt | None:
        return self.get_valid_receipts(source_id, [stage]).get(stage)

    def list_stage_receipts(self, source_id: str, stage: StageName) -> list[StageReceipt]:
        table = TABLES["stage_receipts"]
        with self._mutex, self._engine.connect() as connection:
            rows = connection.execute(
                select(table)
                .where(table.c.source_id == source_id, table.c.stage == stage.value)
                .order_by(table.c.created_at, table.c.receipt_id)
            ).mappings()
            return [_decode_stage_receipt(row) for row in rows]

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]:
        with self._mutex:
            with self._engine.connect() as conn:
                return _SqlAtlasTx(conn, self._now).get_valid_receipts(source_id, stages)

    def get_registry_row(self, source_id: str) -> RegistryRow | None:
        t = TABLES["registry"]
        with self._mutex:
            with self._engine.connect() as conn:
                row = conn.execute(select(t).where(t.c.source_id == source_id)).mappings().first()
                return _decode_registry_row(row) if row is not None else None

    def list_registry_rows(self) -> list[RegistryRow]:
        t = TABLES["registry"]
        with self._mutex:
            with self._engine.connect() as conn:
                rows = conn.execute(select(t).order_by(t.c.source_id.asc())).mappings().all()
                return [_decode_registry_row(r) for r in rows]

    def count_active_locks(self) -> tuple[int, int]:
        src_t = TABLES["source_locks"]
        rel_t = TABLES["release_locks"]
        with self._mutex:
            with self._engine.connect() as conn:
                src = int(conn.execute(select(func.count()).select_from(src_t)).scalar_one())
                rel = int(conn.execute(select(func.count()).select_from(rel_t)).scalar_one())
                return src, rel

    def get_registry_digests(self, source_ids: Sequence[str]) -> dict[str, RegistryDigests]:
        if not source_ids:
            return {}
        t = TABLES["registry"]
        with self._mutex:
            with self._engine.connect() as conn:
                rows = (
                    conn.execute(
                        select(t).where(and_(t.c.source_id.in_(list(source_ids)), t.c.spec_digest.is_not(None)))
                    )
                    .mappings()
                    .all()
                )
                return {
                    str(r["source_id"]): RegistryDigests(
                        spec_digest=str(r["spec_digest"]),
                        upstream_digest=str(r["upstream_digest"]),
                        converter_digest=str(r["converter_digest"]),
                        env_digest=r["env_digest"],
                        grader_digest=str(r["grader_digest"]),
                        modes_digest=str(r["modes_digest"] or ""),
                        modes=_from_json(r["modes_json"]) if r["modes_json"] else {},
                    )
                    for r in rows
                }

    def get_registry_declarations(self, source_ids: Sequence[str]) -> dict[str, tuple[str | None, tuple[str, ...]]]:
        """Read the declared use and tags each registry row carries, keyed by source_id."""
        if not source_ids:
            return {}
        t = TABLES["registry"]
        with self._mutex:
            with self._engine.connect() as conn:
                rows = (
                    conn.execute(
                        select(t.c.source_id, t.c.intended_use, t.c.declared_tags_json).where(
                            t.c.source_id.in_(list(source_ids))
                        )
                    )
                    .mappings()
                    .all()
                )
                return {
                    str(r["source_id"]): (
                        r["intended_use"],
                        tuple(_from_json(r["declared_tags_json"])) if r["declared_tags_json"] else (),
                    )
                    for r in rows
                }

    def lookup_repackager_origin(self, source_id: str, upstream_repo: str) -> UpstreamPin | None:
        t = TABLES["repackager"]
        with self._mutex:
            with self._engine.connect() as conn:
                row = (
                    conn.execute(select(t).where(and_(t.c.source_id == source_id, t.c.upstream_repo == upstream_repo)))
                    .mappings()
                    .first()
                )
                if row is None:
                    return None
                return UpstreamPin(
                    host=UpstreamHost(row["origin_host"]),
                    repo=str(row["origin_repo"]),
                    revision=str(row["origin_revision"]),
                )

    def list_ingest_action_items(self, run_id: UUID) -> list[InfraActionItem]:
        t = TABLES["action_items"]
        with self._mutex:
            with self._engine.connect() as conn:
                rows = (
                    conn.execute(select(t).where(t.c.run_id == str(run_id)).order_by(t.c.created_at.asc()))
                    .mappings()
                    .all()
                )
                return [_decode_action_item(r) for r in rows]

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
    ) -> ReleaseReceipt | None:
        with self._mutex:
            with self._engine.connect() as conn:
                return _SqlAtlasTx(conn, self._now).get_valid_release_receipt(load_id=load_id, stage=stage)

    def get_atlas_current(self) -> AtlasCurrent | None:
        t = TABLES["current"]
        with self._mutex:
            with self._engine.connect() as conn:
                row = conn.execute(select(t).where(t.c.singleton_id == 1)).mappings().first()
                if row is None:
                    return None
                return AtlasCurrent(
                    load_id=str(row["load_id"]),
                    previous_load_id=row["previous_load_id"],
                    flipped_by_run_id=UUID(str(row["flipped_by_run_id"])),
                    updated_at=_parse_timestamp(row["updated_at"]),
                )

    def get_current_live_counts(self) -> dict[str, int]:
        current = self.get_atlas_current()
        if current is None:
            return {
                "available_sources": 0,
                "pending_sources": 0,
                "excluded_sources": 0,
                "drifted_sources": 0,
                "total_tasks": 0,
            }
        meta = self.get_load_metadata(current.load_id)
        if meta is None:
            return {
                "available_sources": 0,
                "pending_sources": 0,
                "excluded_sources": 0,
                "drifted_sources": 0,
                "total_tasks": 0,
            }
        return {
            "available_sources": meta.available_sources,
            "pending_sources": meta.pending_sources,
            "excluded_sources": meta.excluded_sources,
            "drifted_sources": meta.drifted_sources,
            "total_tasks": meta.total_tasks,
        }

    def list_duplicate_groups(self) -> list[DuplicateGroupMember]:
        t = TABLES["dup_groups"]
        with self._mutex:
            with self._engine.connect() as conn:
                rows = conn.execute(select(t).order_by(t.c.group_id.asc(), t.c.source_id.asc())).mappings().all()
                return [
                    DuplicateGroupMember(
                        group_id=str(r["group_id"]),
                        source_id=str(r["source_id"]),
                        parent_source_id=r["parent_source_id"],
                        overlap_fraction=float(r["overlap_fraction"]),
                        relation=str(r["relation"]),
                    )
                    for r in rows
                ]

    def get_load_metadata(self, load_id: str) -> LoadMetadata | None:
        t = TABLES["loads"]
        with self._mutex:
            with self._engine.connect() as conn:
                row = conn.execute(select(t).where(t.c.load_id == load_id)).mappings().first()
                if row is None:
                    return None
                return LoadMetadata(
                    load_id=str(row["load_id"]),
                    main_commit_sha=str(row["main_commit_sha"]),
                    run_id=UUID(str(row["run_id"])),
                    available_sources=int(row["available_sources"]),
                    pending_sources=int(row["pending_sources"]),
                    excluded_sources=int(row["excluded_sources"]),
                    deprecated_sources=int(row["deprecated_sources"]),
                    total_tasks=int(row["total_tasks"]),
                    open_action_items=[
                        InfraActionItem(**item) for item in _from_json(row["open_action_items_json"] or "[]")
                    ],
                    created_at=_parse_timestamp(row["created_at"]),
                    drifted_sources=int(row["drifted_sources"]),
                )

    def get_difficulty_seal(self, load_id: str) -> dict[str, Any] | None:
        """Read the binding and all its cells in one statement."""
        with self._mutex, self._engine.connect() as conn:
            if not inspect(conn).has_table(SEAL_LOADS.name):
                return None
            loads = TABLES["loads"]
            binding = SEAL_LOADS.join(loads, SEAL_LOADS.c.load_id == loads.c.load_id).join(SEALS)
            rows = (
                conn.execute(
                    select(SEALS.c.snapshot_id, SEALS.c.manifest_uri, SEALS.c.manifest_sha256, SEAL_CELLS.c.cell)
                    .select_from(binding.outerjoin(SEAL_CELLS, SEAL_CELLS.c.snapshot_id == SEALS.c.snapshot_id))
                    .where(SEAL_LOADS.c.load_id == load_id)
                    .order_by(SEAL_CELLS.c.source_id, SEAL_CELLS.c.solver)
                )
                .mappings()
                .all()
            )
        if not rows:
            return None
        first = rows[0]
        return {
            "snapshot_id": first["snapshot_id"],
            "manifest_uri": first["manifest_uri"],
            "manifest_sha256": first["manifest_sha256"],
            "cells": [row["cell"] for row in rows if row["cell"] is not None],
        }

    def list_load_sources(self, load_id: str) -> list[LoadSourceRecord]:
        t = TABLES["load_sources"]
        with self._mutex:
            with self._engine.connect() as conn:
                rows = (
                    conn.execute(select(t).where(t.c.load_id == load_id).order_by(t.c.source_id.asc())).mappings().all()
                )
                return [
                    LoadSourceRecord(
                        load_id=str(r["load_id"]),
                        source_id=str(r["source_id"]),
                        status=SourceStatus(r["status"]),
                        exclusion_reason=r["exclusion_reason"],
                        replacement_source_id=r["replacement_source_id"],
                        duplicate_group_id=r["duplicate_group_id"],
                        parent_source_id=r["parent_source_id"],
                        overlap_fraction=float(r["overlap_fraction"]) if r["overlap_fraction"] is not None else None,
                        relation=r["relation"],
                        final_tasks_uri=r["final_tasks_uri"],
                        final_tasks_sha256=r["final_tasks_sha256"],
                        final_task_count=r["final_task_count"],
                        commit_receipt_id=UUID(str(r["commit_receipt_id"])) if r["commit_receipt_id"] else None,
                        receipts=_from_json(r["receipts_json"]) if r["receipts_json"] else {},
                        grader_type=r["grader_type"],
                        shared_vs_separate_grader=r["shared_vs_separate_grader"],
                        grading_environment=(
                            _from_json(r["grading_environment_json"]) if r["grading_environment_json"] else None
                        ),
                        qc_result=r["qc_result"],
                        qc_issue_rate=float(r["qc_issue_rate"]) if r["qc_issue_rate"] is not None else None,
                        qc_panel_uri=r["qc_panel_uri"],
                        qc_panel_sha256=r["qc_panel_sha256"],
                        source_drift=SourceDrift.from_dict(_from_json(r["drift_json"])) if r["drift_json"] else None,
                        intended_use=r["intended_use"],
                        declared_tags=tuple(_from_json(r["declared_tags_json"])) if r["declared_tags_json"] else (),
                    )
                    for r in rows
                ]

    def list_all_open_action_items(self) -> list[InfraActionItem]:
        with self._mutex, self._engine.connect() as conn:
            return _open_action_items(conn)

    def list_source_audit_events(self, source_id: str | None = None) -> list[SourceAuditEvent]:
        t = TABLES["source_audit_events"]
        with self._mutex:
            with self._engine.connect() as conn:
                stmt = select(t).order_by(t.c.created_at.asc(), t.c.event_id.asc())
                if source_id is not None:
                    stmt = stmt.where(t.c.source_id == source_id)
                rows = conn.execute(stmt).mappings().all()
                return [_decode_source_audit_event(r) for r in rows]


class LocalAtlasDb(SqlAtlasDb):
    """AtlasDb over an in-memory or file SQLite database, for local runs and tests."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        now_fn: Callable[[], datetime] = _utc_now,
    ) -> None:
        path_str = str(db_path)
        dsn = "sqlite:///:memory:" if path_str == ":memory:" else f"sqlite:///{path_str}"
        engine_kwargs: dict[str, Any] = {"connect_args": {"check_same_thread": False}}
        if path_str == ":memory:":
            engine_kwargs["poolclass"] = StaticPool
        super().__init__(dsn, now_fn=now_fn, engine_kwargs=engine_kwargs)
        with self._engine.begin() as conn:
            conn.execute(text("PRAGMA foreign_keys = ON"))


class PostgresAtlasDb(SqlAtlasDb):
    """AtlasDb over the served PostgreSQL catalog."""

    def __init__(
        self,
        dsn: str,
        *,
        now_fn: Callable[[], datetime] = _utc_now,
    ) -> None:
        if dsn.startswith("postgresql://"):
            dsn = dsn.replace("postgresql://", "postgresql+pg8000://", 1)
        super().__init__(dsn, now_fn=now_fn)


POSTGRES_DSN_PREFIXES: tuple[str, ...] = ("postgresql://", "postgresql+pg8000://", "postgresql+psycopg://")


def open_atlas_db(dsn: str) -> AtlasDb:
    """Open either PostgresAtlasDb (with schema ensured) or LocalAtlasDb from a DSN or path."""
    if dsn.startswith(POSTGRES_DSN_PREFIXES):
        db = PostgresAtlasDb(dsn)
        db.ensure_schema()
        return db
    if dsn.startswith("sqlite:///"):
        return LocalAtlasDb(dsn.removeprefix("sqlite:///"))
    if "://" in dsn:
        raise ValueError("Atlas accepts a PostgreSQL DSN or a local SQLite path")
    return LocalAtlasDb(dsn)


def commit_stage_exclusion(
    *,
    db: AtlasDb,
    lock: SourceLock,
    source_id: str,
    stage: StageName,
    stage_commit_sha: str,
    input_pin: Mapping[str, Any],
    output_ref: Mapping[str, Any],
    exclusion_reason: ExclusionReason,
) -> StageReceipt:
    """Atomically record a failed stage receipt, mark the source Excluded, and release its lock."""
    with db.transaction() as tx:
        receipt = tx.insert_stage_receipt(
            source_id=source_id,
            stage=stage,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref={"disposition": "failed", "exclusion_reason": exclusion_reason, **dict(output_ref)},
        )
        tx.set_source_status(source_id, SourceStatus.EXCLUDED, exclusion_reason=exclusion_reason)
        tx.release_source_lock(lock)
    return receipt


def revoke_source(
    db: AtlasDb,
    *,
    source_id: str,
    stage: StageName,
    reason: str,
    revoked_by_stage: str = "atlas-revoke",
) -> RevocationEvent:
    """Authorized revocation (`atlas-revoke`) with transactional downstream cascade."""
    if not reason.strip():
        raise ValueError("revocation reason must be non-empty")
    with db.transaction() as tx:
        return tx.revoke_stages(
            source_id=source_id,
            stages=[stage],
            revoked_by_stage=revoked_by_stage,
            revoked_reason=reason,
        )


def deprecate_source(
    db: AtlasDb,
    *,
    source_id: str,
    replacement_source_id: str | None = None,
    reason: str,
) -> DeprecationEvent:
    """Atomically deprecate source_id (optionally pointing to replacement_source_id) with an audit record."""
    with db.transaction() as tx:
        return tx.deprecate_source(
            source_id=source_id,
            replacement_source_id=replacement_source_id,
            reason=reason,
        )


def compute_load_id(snapshot_inputs: SnapshotInputs) -> str:
    """Deterministic content-addressed load_id over current DB snapshot inputs."""
    return sha256_json(asdict(snapshot_inputs))
