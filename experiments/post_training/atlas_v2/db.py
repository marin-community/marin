# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas v2 database protocol, SQLite local backend, and Postgres backend."""

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError as SqlAlchemyIntegrityError

from experiments.post_training.atlas_v2.models import (
    AtlasCurrent,
    DuplicateGroupMember,
    DuplicateValidReceiptError,
    InfraActionItem,
    LoadMetadata,
    LoadSourceRecord,
    LockHeldError,
    ReceiptStatus,
    RegistryDigests,
    RegistryRow,
    ReleaseLock,
    ReleaseReceipt,
    ReleaseStageName,
    RevocationEvent,
    SourceLock,
    SourceStatus,
    StageName,
    StageReceipt,
    UpstreamHost,
    UpstreamPin,
    expand_cascade,
    sha256_json,
)

RELEASE_LOCK_KEY = "release"
SCHEMA_SQL_PATH = Path(__file__).with_name("schema.sql")

SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS atlas_source_registry (
    source_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('Pending', 'Available', 'Excluded', 'Deprecated')),
    exclusion_reason TEXT,
    replacement_source_id TEXT,
    spec_digest TEXT,
    upstream_digest TEXT,
    converter_digest TEXT,
    env_digest TEXT,
    grader_digest TEXT,
    modes_digest TEXT,
    modes_json TEXT,
    spec_commit_sha TEXT,
    on_main INTEGER NOT NULL DEFAULT 0,
    upstream_json TEXT,
    final_tasks_uri TEXT,
    final_tasks_sha256 TEXT,
    final_task_count INTEGER,
    commit_receipt_id TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS atlas_repackager_origins (
    source_id TEXT NOT NULL,
    upstream_repo TEXT NOT NULL,
    origin_host TEXT NOT NULL,
    origin_repo TEXT NOT NULL,
    origin_revision TEXT NOT NULL,
    PRIMARY KEY (source_id, upstream_repo)
);

CREATE TABLE IF NOT EXISTS atlas_source_locks (
    source_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    run_id TEXT NOT NULL,
    iris_job_id TEXT,
    acquired_at TEXT NOT NULL,
    lease_expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS atlas_stage_receipts (
    receipt_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('valid', 'revoked')),
    stage_commit_sha TEXT NOT NULL,
    input_pin TEXT NOT NULL,
    output_ref TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_by_stage TEXT,
    revoked_at TEXT,
    revoked_reason TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS atlas_stage_receipts_valid_uidx
    ON atlas_stage_receipts (source_id, stage)
    WHERE status = 'valid';

CREATE TABLE IF NOT EXISTS atlas_ingest_action_items (
    item_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    signature TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    affected_task_count INTEGER NOT NULL,
    evidence_uri TEXT NOT NULL,
    evidence_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS atlas_release_locks (
    lock_key TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    run_id TEXT NOT NULL,
    iris_job_id TEXT,
    acquired_at TEXT NOT NULL,
    lease_expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS atlas_loads (
    load_id TEXT PRIMARY KEY,
    main_commit_sha TEXT NOT NULL,
    run_id TEXT NOT NULL,
    available_sources INTEGER NOT NULL,
    pending_sources INTEGER NOT NULL,
    excluded_sources INTEGER NOT NULL,
    deprecated_sources INTEGER NOT NULL DEFAULT 0,
    total_tasks INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS atlas_load_sources (
    load_id TEXT NOT NULL REFERENCES atlas_loads (load_id),
    source_id TEXT NOT NULL,
    status TEXT NOT NULL,
    final_tasks_uri TEXT,
    final_tasks_sha256 TEXT,
    final_task_count INTEGER,
    commit_receipt_id TEXT,
    receipts_json TEXT NOT NULL,
    PRIMARY KEY (load_id, source_id)
);

CREATE TABLE IF NOT EXISTS atlas_release_receipts (
    receipt_id TEXT PRIMARY KEY,
    load_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    app_sha TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('valid', 'revoked')),
    stage_commit_sha TEXT NOT NULL,
    input_pin TEXT NOT NULL,
    output_ref TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_by_stage TEXT,
    revoked_at TEXT,
    revoked_reason TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS atlas_release_receipts_valid_uidx
    ON atlas_release_receipts (load_id, stage, app_sha)
    WHERE status = 'valid';

CREATE TABLE IF NOT EXISTS atlas_current (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    load_id TEXT NOT NULL,
    previous_load_id TEXT,
    app_sha TEXT NOT NULL,
    marina_revision TEXT NOT NULL,
    flipped_by_run_id TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS atlas_duplicate_groups (
    group_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    parent_source_id TEXT,
    overlap_fraction REAL NOT NULL,
    relation TEXT NOT NULL,
    computed_at TEXT NOT NULL,
    PRIMARY KEY (group_id, source_id)
);
"""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _to_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _from_iso(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    dt = datetime.fromisoformat(value)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def _to_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, default=str)


def _from_json(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


class AtlasTx(Protocol):
    """Transactional operations on Atlas state."""

    def insert_stage_receipt(
        self,
        *,
        source_id: str,
        stage: StageName,
        stage_commit_sha: str,
        input_pin: dict[str, Any],
        output_ref: dict[str, Any],
        status: ReceiptStatus = ReceiptStatus.VALID,
    ) -> StageReceipt: ...

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]: ...

    def upsert_registry_status(
        self,
        *,
        source_id: str,
        status: SourceStatus,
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
    ) -> None: ...

    def update_registry_digests(
        self,
        *,
        source_id: str,
        digests: RegistryDigests,
        spec_commit_sha: str,
        on_main: bool,
    ) -> None: ...

    def promote_registry_available(
        self,
        *,
        source_id: str,
        final_tasks_uri: str,
        final_tasks_sha256: str,
        final_task_count: int,
        commit_receipt_id: UUID,
    ) -> None: ...

    def revoke_stages(
        self,
        *,
        source_id: str,
        stages: Sequence[StageName],
        revoked_by_stage: str,
        revoked_reason: str,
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

    def release_source_lock(self, lock: SourceLock) -> None: ...

    def query_snapshot_inputs(self) -> list[dict[str, Any]]: ...

    def create_immutable_load_snapshot(
        self,
        *,
        load_id: str,
        main_commit_sha: str,
        run_id: UUID,
    ) -> dict[str, int]: ...

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        app_sha: str = "",
    ) -> ReleaseReceipt | None: ...

    def insert_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        stage_commit_sha: str,
        input_pin: dict[str, Any],
        output_ref: dict[str, Any],
        app_sha: str = "",
    ) -> ReleaseReceipt: ...

    def update_atlas_current(
        self,
        *,
        load_id: str,
        previous_load_id: str | None,
        app_sha: str,
        marina_revision: str,
        flipped_by_run_id: UUID,
    ) -> AtlasCurrent: ...

    def release_release_lock(self, lock: ReleaseLock) -> None: ...

    def upsert_duplicate_group_members(self, members: Sequence[DuplicateGroupMember]) -> None: ...


class AtlasDb(Protocol):
    """Single-source-of-truth database protocol for Atlas v2."""

    @property
    def readonly_dsn(self) -> str: ...

    def transaction(self) -> AbstractContextManager[AtlasTx]: ...

    def acquire_source_lock(
        self,
        *,
        source_id: str,
        stage: StageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int,
    ) -> SourceLock: ...

    def renew_source_lock(self, lock: SourceLock, ttl: int) -> SourceLock: ...

    def release_source_lock(self, lock: SourceLock) -> None: ...

    def source_lock_heartbeat(
        self,
        lock: SourceLock,
        interval: float = 60.0,
        ttl: int = 300,
    ) -> AbstractContextManager[None]: ...

    def acquire_release_lock(
        self,
        *,
        stage: ReleaseStageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int,
    ) -> ReleaseLock: ...

    def release_release_lock(self, lock: ReleaseLock) -> None: ...

    def get_valid_receipt(self, source_id: str, stage: StageName) -> StageReceipt | None: ...

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]: ...

    def get_registry_row(self, source_id: str) -> RegistryRow | None: ...

    def list_registry_rows(self) -> list[RegistryRow]: ...

    def count_active_locks(self) -> tuple[int, int]: ...

    def get_registry_digests(self, source_ids: Sequence[str]) -> dict[str, RegistryDigests]: ...

    def lookup_repackager_origin(self, source_id: str, upstream_repo: str) -> UpstreamPin | None: ...

    def register_repackager_origin(
        self,
        source_id: str,
        upstream_repo: str,
        origin: UpstreamPin,
    ) -> None: ...

    def list_ingest_action_items(self, run_id: UUID) -> list[InfraActionItem]: ...

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        app_sha: str = "",
    ) -> ReleaseReceipt | None: ...

    def get_atlas_current(self) -> AtlasCurrent | None: ...

    def get_current_live_counts(self) -> dict[str, int]: ...

    def list_duplicate_groups(self) -> list[DuplicateGroupMember]: ...

    def get_load_metadata(self, load_id: str) -> LoadMetadata | None: ...

    def list_load_sources(self, load_id: str) -> list[LoadSourceRecord]: ...

    def list_all_open_action_items(self) -> list[InfraActionItem]: ...


# ---------------------------------------------------------------------------
# Local SQLite Implementation (Exact Same Unique Index, Locking & Cascade)
# ---------------------------------------------------------------------------


class _LocalAtlasTx:
    def __init__(self, conn: sqlite3.Connection, now_fn: Callable[[], datetime]) -> None:
        self._conn = conn
        self._now = now_fn

    def _row_to_receipt(self, row: sqlite3.Row) -> StageReceipt:
        return StageReceipt(
            receipt_id=UUID(row["receipt_id"]),
            source_id=row["source_id"],
            stage=StageName(row["stage"]),
            status=ReceiptStatus(row["status"]),
            stage_commit_sha=row["stage_commit_sha"],
            input_pin=_from_json(row["input_pin"]),
            output_ref=_from_json(row["output_ref"]),
            created_at=_from_iso(row["created_at"]),
            revoked_by_stage=row["revoked_by_stage"],
            revoked_at=_from_iso(row["revoked_at"]) if row["revoked_at"] else None,
            revoked_reason=row["revoked_reason"],
        )

    def _row_to_release_receipt(self, row: sqlite3.Row) -> ReleaseReceipt:
        return ReleaseReceipt(
            receipt_id=UUID(row["receipt_id"]),
            load_id=row["load_id"],
            stage=ReleaseStageName(row["stage"]),
            app_sha=row["app_sha"],
            status=ReceiptStatus(row["status"]),
            stage_commit_sha=row["stage_commit_sha"],
            input_pin=_from_json(row["input_pin"]),
            output_ref=_from_json(row["output_ref"]),
            created_at=_from_iso(row["created_at"]),
            revoked_by_stage=row["revoked_by_stage"],
            revoked_at=_from_iso(row["revoked_at"]) if row["revoked_at"] else None,
            revoked_reason=row["revoked_reason"],
        )

    def insert_stage_receipt(
        self,
        *,
        source_id: str,
        stage: StageName,
        stage_commit_sha: str,
        input_pin: dict[str, Any],
        output_ref: dict[str, Any],
        status: ReceiptStatus = ReceiptStatus.VALID,
    ) -> StageReceipt:
        receipt_id = uuid4()
        now = self._now()
        try:
            self._conn.execute(
                """
                INSERT INTO atlas_stage_receipts (
                    receipt_id, source_id, stage, status, stage_commit_sha,
                    input_pin, output_ref, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(receipt_id),
                    source_id,
                    stage.value,
                    status.value,
                    stage_commit_sha,
                    _to_json(input_pin),
                    _to_json(output_ref),
                    _to_iso(now),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateValidReceiptError(f"Valid receipt already exists for ({source_id}, {stage.value})") from exc
        return StageReceipt(
            receipt_id=receipt_id,
            source_id=source_id,
            stage=stage,
            status=status,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref=output_ref,
            created_at=now,
        )

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]:
        if stages is None:
            rows = self._conn.execute(
                "SELECT * FROM atlas_stage_receipts WHERE source_id = ? AND status = 'valid'",
                (source_id,),
            ).fetchall()
        else:
            if not stages:
                return {}
            placeholders = ",".join("?" for _ in stages)
            rows = self._conn.execute(
                f"""
                SELECT * FROM atlas_stage_receipts
                WHERE source_id = ? AND status = 'valid' AND stage IN ({placeholders})
                """,
                (source_id, *[s.value for s in stages]),
            ).fetchall()
        return {StageName(r["stage"]): self._row_to_receipt(r) for r in rows}

    def upsert_registry_status(
        self,
        *,
        source_id: str,
        status: SourceStatus,
        exclusion_reason: str | None = None,
        replacement_source_id: str | None = None,
        upstream: UpstreamPin | None = None,
        digests: RegistryDigests | None = None,
        spec_commit_sha: str | None = None,
        on_main: bool | None = None,
    ) -> None:
        now_iso = _to_iso(self._now())
        existing = self._conn.execute(
            "SELECT * FROM atlas_source_registry WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        if existing is None:
            self._conn.execute(
                """
                INSERT INTO atlas_source_registry (
                    source_id, status, exclusion_reason, replacement_source_id,
                    spec_digest, upstream_digest, converter_digest,
                    env_digest, grader_digest, modes_digest, modes_json,
                    spec_commit_sha, on_main, upstream_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    status.value,
                    exclusion_reason,
                    replacement_source_id,
                    digests.spec_digest if digests else None,
                    digests.upstream_digest if digests else None,
                    digests.converter_digest if digests else None,
                    digests.env_digest if digests else None,
                    digests.grader_digest if digests else None,
                    digests.modes_digest if digests else None,
                    _to_json(digests.modes) if digests else None,
                    spec_commit_sha,
                    int(bool(on_main)) if on_main is not None else 0,
                    _to_json(upstream.to_dict()) if upstream else None,
                    now_iso,
                ),
            )
            return

        self._conn.execute(
            """
            UPDATE atlas_source_registry
            SET status = ?,
                exclusion_reason = ?,
                replacement_source_id = COALESCE(?, replacement_source_id),
                spec_digest = COALESCE(?, spec_digest),
                upstream_digest = COALESCE(?, upstream_digest),
                converter_digest = COALESCE(?, converter_digest),
                env_digest = CASE WHEN ? THEN ? ELSE env_digest END,
                grader_digest = COALESCE(?, grader_digest),
                modes_digest = COALESCE(?, modes_digest),
                modes_json = COALESCE(?, modes_json),
                spec_commit_sha = COALESCE(?, spec_commit_sha),
                on_main = COALESCE(?, on_main),
                upstream_json = COALESCE(?, upstream_json),
                updated_at = ?
            WHERE source_id = ?
            """,
            (
                status.value,
                exclusion_reason,
                replacement_source_id,
                digests.spec_digest if digests else None,
                digests.upstream_digest if digests else None,
                digests.converter_digest if digests else None,
                1 if digests is not None else 0,
                digests.env_digest if digests else None,
                digests.grader_digest if digests else None,
                digests.modes_digest if digests else None,
                _to_json(digests.modes) if digests else None,
                spec_commit_sha,
                int(on_main) if on_main is not None else None,
                _to_json(upstream.to_dict()) if upstream else None,
                now_iso,
                source_id,
            ),
        )

    def set_source_status(
        self,
        source_id: str,
        status: SourceStatus,
        exclusion_reason: str | None = None,
        replacement_source_id: str | None = None,
    ) -> None:
        self.upsert_registry_status(
            source_id=source_id,
            status=status,
            exclusion_reason=exclusion_reason,
            replacement_source_id=replacement_source_id,
        )

    def update_registry_digests(
        self,
        *,
        source_id: str,
        digests: RegistryDigests,
        spec_commit_sha: str,
        on_main: bool,
    ) -> None:
        now_iso = _to_iso(self._now())
        self._conn.execute(
            """
            UPDATE atlas_source_registry
            SET spec_digest = ?,
                upstream_digest = ?,
                converter_digest = ?,
                env_digest = ?,
                grader_digest = ?,
                modes_digest = ?,
                modes_json = ?,
                spec_commit_sha = ?,
                on_main = ?,
                updated_at = ?
            WHERE source_id = ?
            """,
            (
                digests.spec_digest,
                digests.upstream_digest,
                digests.converter_digest,
                digests.env_digest,
                digests.grader_digest,
                digests.modes_digest,
                _to_json(digests.modes),
                spec_commit_sha,
                int(on_main),
                now_iso,
                source_id,
            ),
        )

    def promote_registry_available(
        self,
        *,
        source_id: str,
        final_tasks_uri: str,
        final_tasks_sha256: str,
        final_task_count: int,
        commit_receipt_id: UUID,
    ) -> None:
        now_iso = _to_iso(self._now())
        self._conn.execute(
            """
            UPDATE atlas_source_registry
            SET status = ?,
                exclusion_reason = NULL,
                final_tasks_uri = ?,
                final_tasks_sha256 = ?,
                final_task_count = ?,
                commit_receipt_id = ?,
                updated_at = ?
            WHERE source_id = ?
            """,
            (
                SourceStatus.AVAILABLE.value,
                final_tasks_uri,
                final_tasks_sha256,
                final_task_count,
                str(commit_receipt_id),
                now_iso,
                source_id,
            ),
        )

    def revoke_stages(
        self,
        *,
        source_id: str,
        stages: Sequence[StageName],
        revoked_by_stage: str,
        revoked_reason: str,
    ) -> RevocationEvent:
        expanded = expand_cascade(list(stages))
        if not expanded:
            return RevocationEvent(source_id=source_id, revoked_stages=[], reasons=[revoked_reason])

        now_iso = _to_iso(self._now())
        placeholders = ",".join("?" for _ in expanded)
        rows = self._conn.execute(
            f"""
            SELECT stage FROM atlas_stage_receipts
            WHERE source_id = ? AND status = 'valid' AND stage IN ({placeholders})
            """,
            (source_id, *[s.value for s in expanded]),
        ).fetchall()
        actually_revoked = [StageName(r["stage"]) for r in rows]

        if actually_revoked:
            self._conn.execute(
                f"""
                UPDATE atlas_stage_receipts
                SET status = 'revoked',
                    revoked_by_stage = ?,
                    revoked_at = ?,
                    revoked_reason = ?
                WHERE source_id = ? AND status = 'valid' AND stage IN ({placeholders})
                """,
                (revoked_by_stage, now_iso, revoked_reason, source_id, *[s.value for s in expanded]),
            )

        # Any revocation of Stages 1..8 automatically demotes Available -> Pending
        # and also clears Excluded back to Pending so the source can re-run.
        demoted = False
        reg = self._conn.execute(
            "SELECT status FROM atlas_source_registry WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        if reg is not None:
            current_status = SourceStatus(reg["status"])
            touches_prereq = any(s != StageName.COMMIT_DB for s in expanded)
            if current_status == SourceStatus.AVAILABLE and (touches_prereq or StageName.COMMIT_DB in expanded):
                demoted = True
                self._conn.execute(
                    """
                    UPDATE atlas_source_registry
                    SET status = ?, exclusion_reason = NULL, updated_at = ?
                    WHERE source_id = ?
                    """,
                    (SourceStatus.PENDING.value, now_iso, source_id),
                )
            elif current_status == SourceStatus.EXCLUDED and actually_revoked:
                self._conn.execute(
                    """
                    UPDATE atlas_source_registry
                    SET status = ?, exclusion_reason = NULL, updated_at = ?
                    WHERE source_id = ?
                    """,
                    (SourceStatus.PENDING.value, now_iso, source_id),
                )

        return RevocationEvent(
            source_id=source_id,
            revoked_stages=actually_revoked,
            reasons=[revoked_reason],
            demoted_from_available=demoted,
        )

    def revoke_downstream_if_output_changed(
        self,
        *,
        source_id: str,
        by_stage: StageName,
        stages: Sequence[StageName],
        output_key: str,
        new_value: str,
    ) -> RevocationEvent | None:
        # Look up the most recent previously revoked receipt for `by_stage` to detect output drift.
        prev = self._conn.execute(
            """
            SELECT output_ref FROM atlas_stage_receipts
            WHERE source_id = ? AND stage = ? AND status = 'revoked'
            ORDER BY created_at DESC LIMIT 1
            """,
            (source_id, by_stage.value),
        ).fetchone()
        if prev is None:
            return None
        prev_out = _from_json(prev["output_ref"])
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
        now_iso = _to_iso(self._now())
        for item in items:
            self._conn.execute(
                """
                INSERT INTO atlas_ingest_action_items (
                    item_id, run_id, source_id, stage, signature, diagnosis,
                    affected_task_count, evidence_uri, evidence_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    str(run_id),
                    source_id,
                    stage.value,
                    item.signature,
                    item.diagnosis,
                    item.affected_task_count,
                    evidence_uri,
                    evidence_sha256,
                    now_iso,
                ),
            )

    def release_source_lock(self, lock: SourceLock) -> None:
        self._conn.execute(
            "DELETE FROM atlas_source_locks WHERE source_id = ? AND run_id = ?",
            (lock.source_id, str(lock.run_id)),
        )

    def query_snapshot_inputs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT source_id, status, final_tasks_uri, final_tasks_sha256,
                   final_task_count, commit_receipt_id
            FROM atlas_source_registry
            ORDER BY source_id ASC
            """
        ).fetchall()
        snapshot_inputs: list[dict[str, Any]] = []
        for row in rows:
            receipts = self.get_valid_receipts(row["source_id"])
            snapshot_inputs.append(
                {
                    "source_id": row["source_id"],
                    "status": row["status"],
                    "final_tasks_uri": row["final_tasks_uri"],
                    "final_tasks_sha256": row["final_tasks_sha256"],
                    "final_task_count": row["final_task_count"],
                    "commit_receipt_id": row["commit_receipt_id"],
                    "valid_receipts": {
                        s.value: str(r.receipt_id) for s, r in sorted(receipts.items(), key=lambda kv: kv[0].value)
                    },
                }
            )
        return snapshot_inputs

    def create_immutable_load_snapshot(
        self,
        *,
        load_id: str,
        main_commit_sha: str,
        run_id: UUID,
    ) -> dict[str, int]:
        now_iso = _to_iso(self._now())
        rows = self._conn.execute(
            """
            SELECT source_id, status, final_tasks_uri, final_tasks_sha256,
                   final_task_count, commit_receipt_id
            FROM atlas_source_registry
            ORDER BY source_id ASC
            """
        ).fetchall()
        available = sum(1 for r in rows if r["status"] == SourceStatus.AVAILABLE.value)
        pending = sum(1 for r in rows if r["status"] == SourceStatus.PENDING.value)
        excluded = sum(1 for r in rows if r["status"] == SourceStatus.EXCLUDED.value)
        deprecated = sum(1 for r in rows if r["status"] == SourceStatus.DEPRECATED.value)
        total_tasks = sum(int(r["final_task_count"] or 0) for r in rows if r["status"] == SourceStatus.AVAILABLE.value)

        self._conn.execute(
            """
            INSERT INTO atlas_loads (
                load_id, main_commit_sha, run_id,
                available_sources, pending_sources, excluded_sources,
                deprecated_sources, total_tasks, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (load_id, main_commit_sha, str(run_id), available, pending, excluded, deprecated, total_tasks, now_iso),
        )
        for row in rows:
            receipts = self.get_valid_receipts(row["source_id"])
            receipts_map = {s.value: str(r.receipt_id) for s, r in receipts.items()}
            self._conn.execute(
                """
                INSERT INTO atlas_load_sources (
                    load_id, source_id, status, final_tasks_uri, final_tasks_sha256,
                    final_task_count, commit_receipt_id, receipts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    load_id,
                    row["source_id"],
                    row["status"],
                    row["final_tasks_uri"],
                    row["final_tasks_sha256"],
                    row["final_task_count"],
                    row["commit_receipt_id"],
                    _to_json(receipts_map),
                ),
            )
        return {
            "available_sources": available,
            "pending_sources": pending,
            "excluded_sources": excluded,
            "deprecated_sources": deprecated,
            "total_tasks": total_tasks,
        }

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        app_sha: str = "",
    ) -> ReleaseReceipt | None:
        row = self._conn.execute(
            """
            SELECT * FROM atlas_release_receipts
            WHERE load_id = ? AND stage = ? AND app_sha = ? AND status = 'valid'
            """,
            (load_id, stage.value, app_sha),
        ).fetchone()
        return self._row_to_release_receipt(row) if row is not None else None

    def insert_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        stage_commit_sha: str,
        input_pin: dict[str, Any],
        output_ref: dict[str, Any],
        app_sha: str = "",
    ) -> ReleaseReceipt:
        receipt_id = uuid4()
        now = self._now()
        try:
            self._conn.execute(
                """
                INSERT INTO atlas_release_receipts (
                    receipt_id, load_id, stage, app_sha, status,
                    stage_commit_sha, input_pin, output_ref, created_at
                ) VALUES (?, ?, ?, ?, 'valid', ?, ?, ?, ?)
                """,
                (
                    str(receipt_id),
                    load_id,
                    stage.value,
                    app_sha,
                    stage_commit_sha,
                    _to_json(input_pin),
                    _to_json(output_ref),
                    _to_iso(now),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateValidReceiptError(
                f"Valid release receipt already exists for ({load_id}, {stage.value}, {app_sha})"
            ) from exc
        return ReleaseReceipt(
            receipt_id=receipt_id,
            load_id=load_id,
            stage=stage,
            app_sha=app_sha,
            status=ReceiptStatus.VALID,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref=output_ref,
            created_at=now,
        )

    def update_atlas_current(
        self,
        *,
        load_id: str,
        previous_load_id: str | None,
        app_sha: str,
        marina_revision: str,
        flipped_by_run_id: UUID,
    ) -> AtlasCurrent:
        now = self._now()
        self._conn.execute(
            """
            INSERT INTO atlas_current (
                singleton_id, load_id, previous_load_id, app_sha,
                marina_revision, flipped_by_run_id, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (singleton_id) DO UPDATE SET
                load_id = excluded.load_id,
                previous_load_id = excluded.previous_load_id,
                app_sha = excluded.app_sha,
                marina_revision = excluded.marina_revision,
                flipped_by_run_id = excluded.flipped_by_run_id,
                updated_at = excluded.updated_at
            """,
            (load_id, previous_load_id, app_sha, marina_revision, str(flipped_by_run_id), _to_iso(now)),
        )
        return AtlasCurrent(
            load_id=load_id,
            previous_load_id=previous_load_id,
            app_sha=app_sha,
            marina_revision=marina_revision,
            flipped_by_run_id=flipped_by_run_id,
            updated_at=now,
        )

    def release_release_lock(self, lock: ReleaseLock) -> None:
        self._conn.execute(
            "DELETE FROM atlas_release_locks WHERE lock_key = ? AND run_id = ?",
            (lock.lock_key, str(lock.run_id)),
        )

    def upsert_duplicate_group_members(self, members: Sequence[DuplicateGroupMember]) -> None:
        now_iso = _to_iso(self._now())
        for m in members:
            self._conn.execute(
                """
                INSERT INTO atlas_duplicate_groups (
                    group_id, source_id, parent_source_id, overlap_fraction, relation, computed_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (group_id, source_id) DO UPDATE SET
                    parent_source_id = excluded.parent_source_id,
                    overlap_fraction = excluded.overlap_fraction,
                    relation = excluded.relation,
                    computed_at = excluded.computed_at
                """,
                (m.group_id, m.source_id, m.parent_source_id, m.overlap_fraction, m.relation, now_iso),
            )


class LocalAtlasDb:
    """SQLite-backed AtlasDb with exact Postgres partial-unique-index and lock semantics."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        now_fn: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._db_path = str(db_path)
        self._now = now_fn
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SQLITE_DDL)

    @property
    def readonly_dsn(self) -> str:
        return f"sqlite:///{self._db_path}"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[AtlasTx]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                tx = _LocalAtlasTx(self._conn, self._now)
                yield tx
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def acquire_source_lock(
        self,
        *,
        source_id: str,
        stage: StageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int,
    ) -> SourceLock:
        with self._lock:
            now = self._now()
            expires = now + timedelta(seconds=ttl)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM atlas_source_locks WHERE source_id = ?",
                    (source_id,),
                ).fetchone()
                if row is not None:
                    existing_expires = _from_iso(row["lease_expires_at"])
                    if existing_expires > now and row["run_id"] != str(run_id):
                        self._conn.execute("ROLLBACK")
                        raise LockHeldError(
                            f"Source {source_id} locked by run={row['run_id']} stage={row['stage']} "
                            f"until {row['lease_expires_at']}"
                        )
                    self._conn.execute("DELETE FROM atlas_source_locks WHERE source_id = ?", (source_id,))
                self._conn.execute(
                    """
                    INSERT INTO atlas_source_locks (
                        source_id, stage, run_id, iris_job_id, acquired_at, lease_expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (source_id, stage.value, str(run_id), iris_job_id, _to_iso(now), _to_iso(expires)),
                )
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            return SourceLock(
                source_id=source_id,
                stage=stage,
                run_id=run_id,
                iris_job_id=iris_job_id,
                acquired_at=now,
                lease_expires_at=expires,
            )

    def renew_source_lock(self, lock: SourceLock, ttl: int) -> SourceLock:
        with self._lock:
            now = self._now()
            expires = now + timedelta(seconds=ttl)
            cur = self._conn.execute(
                """
                UPDATE atlas_source_locks
                SET lease_expires_at = ?
                WHERE source_id = ? AND run_id = ?
                """,
                (_to_iso(expires), lock.source_id, str(lock.run_id)),
            )
            if cur.rowcount == 0:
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
        with self._lock:
            self._conn.execute(
                "DELETE FROM atlas_source_locks WHERE source_id = ? AND run_id = ?",
                (lock.source_id, str(lock.run_id)),
            )

    @contextmanager
    def source_lock_heartbeat(
        self,
        lock: SourceLock,
        interval: float = 60.0,
        ttl: int = 300,
    ) -> Iterator[None]:
        stop = threading.Event()

        def _beat() -> None:
            while not stop.wait(interval):
                try:
                    self.renew_source_lock(lock, ttl=ttl)
                except LockHeldError:
                    return

        thread = threading.Thread(target=_beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=1.0)

    def acquire_release_lock(
        self,
        *,
        stage: ReleaseStageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int,
    ) -> ReleaseLock:
        with self._lock:
            now = self._now()
            expires = now + timedelta(seconds=ttl)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM atlas_release_locks WHERE lock_key = ?",
                    (RELEASE_LOCK_KEY,),
                ).fetchone()
                if row is not None:
                    existing_expires = _from_iso(row["lease_expires_at"])
                    if existing_expires > now and row["run_id"] != str(run_id):
                        self._conn.execute("ROLLBACK")
                        raise LockHeldError(f"Release lock held by run={row['run_id']} stage={row['stage']}")
                    self._conn.execute("DELETE FROM atlas_release_locks WHERE lock_key = ?", (RELEASE_LOCK_KEY,))
                self._conn.execute(
                    """
                    INSERT INTO atlas_release_locks (
                        lock_key, stage, run_id, iris_job_id, acquired_at, lease_expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (RELEASE_LOCK_KEY, stage.value, str(run_id), iris_job_id, _to_iso(now), _to_iso(expires)),
                )
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            return ReleaseLock(
                lock_key=RELEASE_LOCK_KEY,
                stage=stage,
                run_id=run_id,
                iris_job_id=iris_job_id,
                acquired_at=now,
                lease_expires_at=expires,
            )

    def release_release_lock(self, lock: ReleaseLock) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM atlas_release_locks WHERE lock_key = ? AND run_id = ?",
                (lock.lock_key, str(lock.run_id)),
            )

    def get_valid_receipt(self, source_id: str, stage: StageName) -> StageReceipt | None:
        with self._lock:
            tx = _LocalAtlasTx(self._conn, self._now)
            return tx.get_valid_receipts(source_id, [stage]).get(stage)

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]:
        with self._lock:
            tx = _LocalAtlasTx(self._conn, self._now)
            return tx.get_valid_receipts(source_id, stages)

    def _to_registry_row(self, row: sqlite3.Row) -> RegistryRow:
        return RegistryRow(
            source_id=row["source_id"],
            status=SourceStatus(row["status"]),
            exclusion_reason=row["exclusion_reason"],
            replacement_source_id=row["replacement_source_id"],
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
            commit_receipt_id=UUID(row["commit_receipt_id"]) if row["commit_receipt_id"] else None,
        )

    def get_registry_row(self, source_id: str) -> RegistryRow | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM atlas_source_registry WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            return self._to_registry_row(row) if row is not None else None

    def list_registry_rows(self) -> list[RegistryRow]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM atlas_source_registry ORDER BY source_id ASC").fetchall()
            return [self._to_registry_row(r) for r in rows]

    def count_active_locks(self) -> tuple[int, int]:
        with self._lock:
            src = int(self._conn.execute("SELECT COUNT(*) AS n FROM atlas_source_locks").fetchone()["n"])
            rel = int(self._conn.execute("SELECT COUNT(*) AS n FROM atlas_release_locks").fetchone()["n"])
            return src, rel

    def get_registry_digests(self, source_ids: Sequence[str]) -> dict[str, RegistryDigests]:
        if not source_ids:
            return {}
        with self._lock:
            placeholders = ",".join("?" for _ in source_ids)
            rows = self._conn.execute(
                f"""
                SELECT source_id, spec_digest, upstream_digest, converter_digest,
                       env_digest, grader_digest, modes_digest, modes_json
                FROM atlas_source_registry
                WHERE source_id IN ({placeholders}) AND spec_digest IS NOT NULL
                """,
                tuple(source_ids),
            ).fetchall()
            return {
                r["source_id"]: RegistryDigests(
                    spec_digest=r["spec_digest"],
                    upstream_digest=r["upstream_digest"],
                    converter_digest=r["converter_digest"],
                    env_digest=r["env_digest"],
                    grader_digest=r["grader_digest"],
                    modes_digest=r["modes_digest"] or "",
                    modes=_from_json(r["modes_json"]) if r["modes_json"] else {},
                )
                for r in rows
            }

    def lookup_repackager_origin(self, source_id: str, upstream_repo: str) -> UpstreamPin | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT origin_host, origin_repo, origin_revision
                FROM atlas_repackager_origins
                WHERE source_id = ? AND upstream_repo = ?
                """,
                (source_id, upstream_repo),
            ).fetchone()
            if row is None:
                return None
            return UpstreamPin(
                host=UpstreamHost(row["origin_host"]),
                repo=row["origin_repo"],
                revision=row["origin_revision"],
            )

    def register_repackager_origin(
        self,
        source_id: str,
        upstream_repo: str,
        origin: UpstreamPin,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO atlas_repackager_origins (
                    source_id, upstream_repo, origin_host, origin_repo, origin_revision
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (source_id, upstream_repo) DO UPDATE SET
                    origin_host = excluded.origin_host,
                    origin_repo = excluded.origin_repo,
                    origin_revision = excluded.origin_revision
                """,
                (source_id, upstream_repo, origin.host.value, origin.repo, origin.revision),
            )

    def list_ingest_action_items(self, run_id: UUID) -> list[InfraActionItem]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT signature, diagnosis, affected_task_count, source_id, stage,
                       evidence_uri, evidence_sha256
                FROM atlas_ingest_action_items
                WHERE run_id = ?
                ORDER BY created_at ASC
                """,
                (str(run_id),),
            ).fetchall()
            return [
                InfraActionItem(
                    signature=r["signature"],
                    diagnosis=r["diagnosis"],
                    affected_task_count=int(r["affected_task_count"]),
                    source_id=r["source_id"],
                    stage=r["stage"],
                    evidence_uri=r["evidence_uri"],
                    evidence_sha256=r["evidence_sha256"],
                )
                for r in rows
            ]

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        app_sha: str = "",
    ) -> ReleaseReceipt | None:
        with self._lock:
            tx = _LocalAtlasTx(self._conn, self._now)
            return tx.get_valid_release_receipt(load_id=load_id, stage=stage, app_sha=app_sha)

    def get_atlas_current(self) -> AtlasCurrent | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM atlas_current WHERE singleton_id = 1").fetchone()
            if row is None:
                return None
            return AtlasCurrent(
                load_id=row["load_id"],
                previous_load_id=row["previous_load_id"],
                app_sha=row["app_sha"],
                marina_revision=row["marina_revision"],
                flipped_by_run_id=UUID(row["flipped_by_run_id"]),
                updated_at=_from_iso(row["updated_at"]),
            )

    def get_current_live_counts(self) -> dict[str, int]:
        with self._lock:
            current = self.get_atlas_current()
            if current is None:
                return {"available_sources": 0, "pending_sources": 0, "excluded_sources": 0, "total_tasks": 0}
            row = self._conn.execute(
                """
                SELECT available_sources, pending_sources, excluded_sources, total_tasks
                FROM atlas_loads WHERE load_id = ?
                """,
                (current.load_id,),
            ).fetchone()
            if row is None:
                return {"available_sources": 0, "pending_sources": 0, "excluded_sources": 0, "total_tasks": 0}
            return {
                "available_sources": int(row["available_sources"]),
                "pending_sources": int(row["pending_sources"]),
                "excluded_sources": int(row["excluded_sources"]),
                "total_tasks": int(row["total_tasks"]),
            }

    def list_duplicate_groups(self) -> list[DuplicateGroupMember]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM atlas_duplicate_groups ORDER BY group_id ASC, source_id ASC"
            ).fetchall()
            return [
                DuplicateGroupMember(
                    group_id=r["group_id"],
                    source_id=r["source_id"],
                    parent_source_id=r["parent_source_id"],
                    overlap_fraction=float(r["overlap_fraction"]),
                    relation=r["relation"],
                )
                for r in rows
            ]

    def get_load_metadata(self, load_id: str) -> LoadMetadata | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM atlas_loads WHERE load_id = ?", (load_id,)).fetchone()
            if row is None:
                return None
            return LoadMetadata(
                load_id=row["load_id"],
                main_commit_sha=row["main_commit_sha"],
                run_id=UUID(row["run_id"]),
                available_sources=int(row["available_sources"]),
                pending_sources=int(row["pending_sources"]),
                excluded_sources=int(row["excluded_sources"]),
                deprecated_sources=int(row["deprecated_sources"]),
                total_tasks=int(row["total_tasks"]),
                created_at=_from_iso(row["created_at"]),
            )

    def list_load_sources(self, load_id: str) -> list[LoadSourceRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM atlas_load_sources WHERE load_id = ? ORDER BY source_id ASC",
                (load_id,),
            ).fetchall()
            return [
                LoadSourceRecord(
                    load_id=r["load_id"],
                    source_id=r["source_id"],
                    status=SourceStatus(r["status"]),
                    final_tasks_uri=r["final_tasks_uri"],
                    final_tasks_sha256=r["final_tasks_sha256"],
                    final_task_count=r["final_task_count"],
                    commit_receipt_id=UUID(r["commit_receipt_id"]) if r["commit_receipt_id"] else None,
                    receipts=_from_json(r["receipts_json"]) if r["receipts_json"] else {},
                )
                for r in rows
            ]

    def list_all_open_action_items(self) -> list[InfraActionItem]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT a.signature, a.diagnosis, a.affected_task_count, a.source_id, a.stage,
                       a.evidence_uri, a.evidence_sha256
                FROM atlas_ingest_action_items a
                JOIN atlas_source_registry r ON r.source_id = a.source_id
                WHERE r.status = 'Pending'
                ORDER BY a.created_at ASC
                """
            ).fetchall()
            return [
                InfraActionItem(
                    signature=r["signature"],
                    diagnosis=r["diagnosis"],
                    affected_task_count=int(r["affected_task_count"]),
                    source_id=r["source_id"],
                    stage=r["stage"],
                    evidence_uri=r["evidence_uri"],
                    evidence_sha256=r["evidence_sha256"],
                )
                for r in rows
            ]


# ---------------------------------------------------------------------------
# Postgres Implementation (SQLAlchemy + pg8000 / psycopg)
# ---------------------------------------------------------------------------


class _PostgresAtlasTx:
    def __init__(self, conn: Connection, now_fn: Callable[[], datetime]) -> None:
        self._conn = conn
        self._now = now_fn

    def _row_to_receipt(self, row: Any) -> StageReceipt:
        return StageReceipt(
            receipt_id=UUID(str(row["receipt_id"])),
            source_id=row["source_id"],
            stage=StageName(row["stage"]),
            status=ReceiptStatus(row["status"]),
            stage_commit_sha=row["stage_commit_sha"],
            input_pin=_from_json(row["input_pin"]),
            output_ref=_from_json(row["output_ref"]),
            created_at=_from_iso(row["created_at"]),
            revoked_by_stage=row["revoked_by_stage"],
            revoked_at=_from_iso(row["revoked_at"]) if row["revoked_at"] else None,
            revoked_reason=row["revoked_reason"],
        )

    def _row_to_release_receipt(self, row: Any) -> ReleaseReceipt:
        return ReleaseReceipt(
            receipt_id=UUID(str(row["receipt_id"])),
            load_id=row["load_id"],
            stage=ReleaseStageName(row["stage"]),
            app_sha=row["app_sha"],
            status=ReceiptStatus(row["status"]),
            stage_commit_sha=row["stage_commit_sha"],
            input_pin=_from_json(row["input_pin"]),
            output_ref=_from_json(row["output_ref"]),
            created_at=_from_iso(row["created_at"]),
            revoked_by_stage=row["revoked_by_stage"],
            revoked_at=_from_iso(row["revoked_at"]) if row["revoked_at"] else None,
            revoked_reason=row["revoked_reason"],
        )

    def insert_stage_receipt(
        self,
        *,
        source_id: str,
        stage: StageName,
        stage_commit_sha: str,
        input_pin: dict[str, Any],
        output_ref: dict[str, Any],
        status: ReceiptStatus = ReceiptStatus.VALID,
    ) -> StageReceipt:
        receipt_id = uuid4()
        now = self._now()
        try:
            self._conn.execute(
                text(
                    """
                    INSERT INTO atlas_stage_receipts (
                        receipt_id, source_id, stage, status, stage_commit_sha,
                        input_pin, output_ref, created_at
                    ) VALUES (
                        CAST(:receipt_id AS uuid), :source_id, :stage, :status, :stage_commit_sha,
                        CAST(:input_pin AS jsonb), CAST(:output_ref AS jsonb), :created_at
                    )
                    """
                ),
                {
                    "receipt_id": str(receipt_id),
                    "source_id": source_id,
                    "stage": stage.value,
                    "status": status.value,
                    "stage_commit_sha": stage_commit_sha,
                    "input_pin": _to_json(input_pin),
                    "output_ref": _to_json(output_ref),
                    "created_at": now,
                },
            )
        except SqlAlchemyIntegrityError as exc:
            raise DuplicateValidReceiptError(f"Valid receipt already exists for ({source_id}, {stage.value})") from exc
        return StageReceipt(
            receipt_id=receipt_id,
            source_id=source_id,
            stage=stage,
            status=status,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref=output_ref,
            created_at=now,
        )

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]:
        if stages is None:
            rows = (
                self._conn.execute(
                    text("SELECT * FROM atlas_stage_receipts WHERE source_id = :sid AND status = 'valid'"),
                    {"sid": source_id},
                )
                .mappings()
                .all()
            )
        else:
            if not stages:
                return {}
            rows = (
                self._conn.execute(
                    text(
                        """
                    SELECT * FROM atlas_stage_receipts
                    WHERE source_id = :sid AND status = 'valid' AND stage = ANY(CAST(:stages AS text[]))
                    """
                    ),
                    {"sid": source_id, "stages": [s.value for s in stages]},
                )
                .mappings()
                .all()
            )
        return {StageName(r["stage"]): self._row_to_receipt(r) for r in rows}

    def upsert_registry_status(
        self,
        *,
        source_id: str,
        status: SourceStatus,
        exclusion_reason: str | None = None,
        replacement_source_id: str | None = None,
        upstream: UpstreamPin | None = None,
        digests: RegistryDigests | None = None,
        spec_commit_sha: str | None = None,
        on_main: bool | None = None,
    ) -> None:
        now = self._now()
        self._conn.execute(
            text(
                """
                INSERT INTO atlas_source_registry (
                    source_id, status, exclusion_reason, replacement_source_id,
                    spec_digest, upstream_digest, converter_digest,
                    env_digest, grader_digest, modes_digest, modes_json,
                    spec_commit_sha, on_main, upstream_json, updated_at
                ) VALUES (
                    :source_id, :status, :exclusion_reason, :replacement_source_id,
                    :spec_digest, :upstream_digest, :converter_digest,
                    :env_digest, :grader_digest, :modes_digest, CAST(:modes_json AS jsonb),
                    :spec_commit_sha, :on_main, CAST(:upstream_json AS jsonb), :updated_at
                )
                ON CONFLICT (source_id) DO UPDATE SET
                    status = excluded.status,
                    exclusion_reason = excluded.exclusion_reason,
                    replacement_source_id = COALESCE(
                        excluded.replacement_source_id, atlas_source_registry.replacement_source_id
                    ),
                    spec_digest = COALESCE(excluded.spec_digest, atlas_source_registry.spec_digest),
                    upstream_digest = COALESCE(excluded.upstream_digest, atlas_source_registry.upstream_digest),
                    converter_digest = COALESCE(excluded.converter_digest, atlas_source_registry.converter_digest),
                    env_digest = CASE
                        WHEN :has_digests THEN excluded.env_digest
                        ELSE atlas_source_registry.env_digest
                    END,
                    grader_digest = COALESCE(excluded.grader_digest, atlas_source_registry.grader_digest),
                    modes_digest = COALESCE(excluded.modes_digest, atlas_source_registry.modes_digest),
                    modes_json = COALESCE(excluded.modes_json, atlas_source_registry.modes_json),
                    spec_commit_sha = COALESCE(excluded.spec_commit_sha, atlas_source_registry.spec_commit_sha),
                    on_main = COALESCE(:on_main_opt, atlas_source_registry.on_main),
                    upstream_json = COALESCE(excluded.upstream_json, atlas_source_registry.upstream_json),
                    updated_at = excluded.updated_at
                """
            ),
            {
                "source_id": source_id,
                "status": status.value,
                "exclusion_reason": exclusion_reason,
                "replacement_source_id": replacement_source_id,
                "spec_digest": digests.spec_digest if digests else None,
                "upstream_digest": digests.upstream_digest if digests else None,
                "converter_digest": digests.converter_digest if digests else None,
                "env_digest": digests.env_digest if digests else None,
                "grader_digest": digests.grader_digest if digests else None,
                "modes_digest": digests.modes_digest if digests else None,
                "modes_json": _to_json(digests.modes) if digests else None,
                "spec_commit_sha": spec_commit_sha,
                "on_main": bool(on_main) if on_main is not None else False,
                "on_main_opt": on_main,
                "has_digests": digests is not None,
                "upstream_json": _to_json(upstream.to_dict()) if upstream else None,
                "updated_at": now,
            },
        )

    def set_source_status(
        self,
        source_id: str,
        status: SourceStatus,
        exclusion_reason: str | None = None,
        replacement_source_id: str | None = None,
    ) -> None:
        self.upsert_registry_status(
            source_id=source_id,
            status=status,
            exclusion_reason=exclusion_reason,
            replacement_source_id=replacement_source_id,
        )

    def update_registry_digests(
        self,
        *,
        source_id: str,
        digests: RegistryDigests,
        spec_commit_sha: str,
        on_main: bool,
    ) -> None:
        self._conn.execute(
            text(
                """
                UPDATE atlas_source_registry
                SET spec_digest = :spec_digest,
                    upstream_digest = :upstream_digest,
                    converter_digest = :converter_digest,
                    env_digest = :env_digest,
                    grader_digest = :grader_digest,
                    modes_digest = :modes_digest,
                    modes_json = CAST(:modes_json AS jsonb),
                    spec_commit_sha = :spec_commit_sha,
                    on_main = :on_main,
                    updated_at = :updated_at
                WHERE source_id = :source_id
                """
            ),
            {
                "source_id": source_id,
                "spec_digest": digests.spec_digest,
                "upstream_digest": digests.upstream_digest,
                "converter_digest": digests.converter_digest,
                "env_digest": digests.env_digest,
                "grader_digest": digests.grader_digest,
                "modes_digest": digests.modes_digest,
                "modes_json": _to_json(digests.modes),
                "spec_commit_sha": spec_commit_sha,
                "on_main": on_main,
                "updated_at": self._now(),
            },
        )

    def promote_registry_available(
        self,
        *,
        source_id: str,
        final_tasks_uri: str,
        final_tasks_sha256: str,
        final_task_count: int,
        commit_receipt_id: UUID,
    ) -> None:
        self._conn.execute(
            text(
                """
                UPDATE atlas_source_registry
                SET status = :status,
                    exclusion_reason = NULL,
                    final_tasks_uri = :uri,
                    final_tasks_sha256 = :sha,
                    final_task_count = :cnt,
                    commit_receipt_id = CAST(:cid AS uuid),
                    updated_at = :now
                WHERE source_id = :sid
                """
            ),
            {
                "status": SourceStatus.AVAILABLE.value,
                "uri": final_tasks_uri,
                "sha": final_tasks_sha256,
                "cnt": final_task_count,
                "cid": str(commit_receipt_id),
                "now": self._now(),
                "sid": source_id,
            },
        )

    def revoke_stages(
        self,
        *,
        source_id: str,
        stages: Sequence[StageName],
        revoked_by_stage: str,
        revoked_reason: str,
    ) -> RevocationEvent:
        expanded = expand_cascade(list(stages))
        if not expanded:
            return RevocationEvent(source_id=source_id, revoked_stages=[], reasons=[revoked_reason])

        now = self._now()
        stage_values = [s.value for s in expanded]
        rows = (
            self._conn.execute(
                text(
                    """
                UPDATE atlas_stage_receipts
                SET status = 'revoked',
                    revoked_by_stage = :by_stage,
                    revoked_at = :now,
                    revoked_reason = :reason
                WHERE source_id = :sid AND status = 'valid' AND stage = ANY(CAST(:stages AS text[]))
                RETURNING stage
                """
                ),
                {
                    "by_stage": revoked_by_stage,
                    "now": now,
                    "reason": revoked_reason,
                    "sid": source_id,
                    "stages": stage_values,
                },
            )
            .mappings()
            .all()
        )
        actually_revoked = [StageName(r["stage"]) for r in rows]

        demoted = False
        reg = (
            self._conn.execute(
                text("SELECT status FROM atlas_source_registry WHERE source_id = :sid"),
                {"sid": source_id},
            )
            .mappings()
            .first()
        )
        if reg is not None:
            current_status = SourceStatus(reg["status"])
            touches_prereq = any(s != StageName.COMMIT_DB for s in expanded)
            if current_status == SourceStatus.AVAILABLE and (touches_prereq or StageName.COMMIT_DB in expanded):
                demoted = True
                self._conn.execute(
                    text(
                        """
                        UPDATE atlas_source_registry
                        SET status = :status, exclusion_reason = NULL, updated_at = :now
                        WHERE source_id = :sid
                        """
                    ),
                    {"status": SourceStatus.PENDING.value, "now": now, "sid": source_id},
                )
            elif current_status == SourceStatus.EXCLUDED and actually_revoked:
                self._conn.execute(
                    text(
                        """
                        UPDATE atlas_source_registry
                        SET status = :status, exclusion_reason = NULL, updated_at = :now
                        WHERE source_id = :sid
                        """
                    ),
                    {"status": SourceStatus.PENDING.value, "now": now, "sid": source_id},
                )
        return RevocationEvent(
            source_id=source_id,
            revoked_stages=actually_revoked,
            reasons=[revoked_reason],
            demoted_from_available=demoted,
        )

    def revoke_downstream_if_output_changed(
        self,
        *,
        source_id: str,
        by_stage: StageName,
        stages: Sequence[StageName],
        output_key: str,
        new_value: str,
    ) -> RevocationEvent | None:
        prev = (
            self._conn.execute(
                text(
                    """
                SELECT output_ref FROM atlas_stage_receipts
                WHERE source_id = :sid AND stage = :stage AND status = 'revoked'
                ORDER BY created_at DESC LIMIT 1
                """
                ),
                {"sid": source_id, "stage": by_stage.value},
            )
            .mappings()
            .first()
        )
        if prev is None:
            return None
        prev_out = _from_json(prev["output_ref"])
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
        now = self._now()
        for item in items:
            self._conn.execute(
                text(
                    """
                    INSERT INTO atlas_ingest_action_items (
                        item_id, run_id, source_id, stage, signature, diagnosis,
                        affected_task_count, evidence_uri, evidence_sha256, created_at
                    ) VALUES (
                        CAST(:item_id AS uuid), CAST(:run_id AS uuid), :source_id, :stage, :signature, :diagnosis,
                        :cnt, :uri, :sha, :now
                    )
                    """
                ),
                {
                    "item_id": str(uuid4()),
                    "run_id": str(run_id),
                    "source_id": source_id,
                    "stage": stage.value,
                    "signature": item.signature,
                    "diagnosis": item.diagnosis,
                    "cnt": item.affected_task_count,
                    "uri": evidence_uri,
                    "sha": evidence_sha256,
                    "now": now,
                },
            )

    def release_source_lock(self, lock: SourceLock) -> None:
        self._conn.execute(
            text("DELETE FROM atlas_source_locks WHERE source_id = :sid AND run_id = CAST(:rid AS uuid)"),
            {"sid": lock.source_id, "rid": str(lock.run_id)},
        )

    def query_snapshot_inputs(self) -> list[dict[str, Any]]:
        rows = (
            self._conn.execute(
                text(
                    """
                SELECT source_id, status, final_tasks_uri, final_tasks_sha256,
                       final_task_count, commit_receipt_id
                FROM atlas_source_registry
                ORDER BY source_id ASC
                """
                )
            )
            .mappings()
            .all()
        )
        result: list[dict[str, Any]] = []
        for row in rows:
            receipts = self.get_valid_receipts(row["source_id"])
            result.append(
                {
                    "source_id": row["source_id"],
                    "status": row["status"],
                    "final_tasks_uri": row["final_tasks_uri"],
                    "final_tasks_sha256": row["final_tasks_sha256"],
                    "final_task_count": row["final_task_count"],
                    "commit_receipt_id": str(row["commit_receipt_id"]) if row["commit_receipt_id"] else None,
                    "valid_receipts": {
                        s.value: str(r.receipt_id) for s, r in sorted(receipts.items(), key=lambda kv: kv[0].value)
                    },
                }
            )
        return result

    def create_immutable_load_snapshot(
        self,
        *,
        load_id: str,
        main_commit_sha: str,
        run_id: UUID,
    ) -> dict[str, int]:
        now = self._now()
        rows = (
            self._conn.execute(
                text(
                    """
                SELECT source_id, status, final_tasks_uri, final_tasks_sha256,
                       final_task_count, commit_receipt_id
                FROM atlas_source_registry
                ORDER BY source_id ASC
                """
                )
            )
            .mappings()
            .all()
        )
        available = sum(1 for r in rows if r["status"] == SourceStatus.AVAILABLE.value)
        pending = sum(1 for r in rows if r["status"] == SourceStatus.PENDING.value)
        excluded = sum(1 for r in rows if r["status"] == SourceStatus.EXCLUDED.value)
        deprecated = sum(1 for r in rows if r["status"] == SourceStatus.DEPRECATED.value)
        total_tasks = sum(int(r["final_task_count"] or 0) for r in rows if r["status"] == SourceStatus.AVAILABLE.value)
        self._conn.execute(
            text(
                """
                INSERT INTO atlas_loads (
                    load_id, main_commit_sha, run_id,
                    available_sources, pending_sources, excluded_sources,
                    deprecated_sources, total_tasks, created_at
                ) VALUES (:lid, :sha, CAST(:rid AS uuid), :avail, :pend, :excl, :depr, :tasks, :now)
                """
            ),
            {
                "lid": load_id,
                "sha": main_commit_sha,
                "rid": str(run_id),
                "avail": available,
                "pend": pending,
                "excl": excluded,
                "depr": deprecated,
                "tasks": total_tasks,
                "now": now,
            },
        )
        for row in rows:
            receipts = self.get_valid_receipts(row["source_id"])
            receipts_map = {s.value: str(r.receipt_id) for s, r in receipts.items()}
            self._conn.execute(
                text(
                    """
                    INSERT INTO atlas_load_sources (
                        load_id, source_id, status, final_tasks_uri, final_tasks_sha256,
                        final_task_count, commit_receipt_id, receipts_json
                    ) VALUES (
                        :lid, :sid, :status, :uri, :sha, :cnt, CAST(:cid AS uuid), CAST(:rjson AS jsonb)
                    )
                    """
                ),
                {
                    "lid": load_id,
                    "sid": row["source_id"],
                    "status": row["status"],
                    "uri": row["final_tasks_uri"],
                    "sha": row["final_tasks_sha256"],
                    "cnt": row["final_task_count"],
                    "cid": str(row["commit_receipt_id"]) if row["commit_receipt_id"] else None,
                    "rjson": _to_json(receipts_map),
                },
            )
        return {
            "available_sources": available,
            "pending_sources": pending,
            "excluded_sources": excluded,
            "deprecated_sources": deprecated,
            "total_tasks": total_tasks,
        }

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        app_sha: str = "",
    ) -> ReleaseReceipt | None:
        row = (
            self._conn.execute(
                text(
                    """
                SELECT * FROM atlas_release_receipts
                WHERE load_id = :lid AND stage = :stage AND app_sha = :app_sha AND status = 'valid'
                """
                ),
                {"lid": load_id, "stage": stage.value, "app_sha": app_sha},
            )
            .mappings()
            .first()
        )
        return self._row_to_release_receipt(row) if row is not None else None

    def insert_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        stage_commit_sha: str,
        input_pin: dict[str, Any],
        output_ref: dict[str, Any],
        app_sha: str = "",
    ) -> ReleaseReceipt:
        receipt_id = uuid4()
        now = self._now()
        try:
            self._conn.execute(
                text(
                    """
                    INSERT INTO atlas_release_receipts (
                        receipt_id, load_id, stage, app_sha, status,
                        stage_commit_sha, input_pin, output_ref, created_at
                    ) VALUES (
                        CAST(:rid AS uuid), :lid, :stage, :app_sha, 'valid',
                        :sha, CAST(:ipin AS jsonb), CAST(:oref AS jsonb), :now
                    )
                    """
                ),
                {
                    "rid": str(receipt_id),
                    "lid": load_id,
                    "stage": stage.value,
                    "app_sha": app_sha,
                    "sha": stage_commit_sha,
                    "ipin": _to_json(input_pin),
                    "oref": _to_json(output_ref),
                    "now": now,
                },
            )
        except SqlAlchemyIntegrityError as exc:
            raise DuplicateValidReceiptError(
                f"Valid release receipt already exists for ({load_id}, {stage.value}, {app_sha})"
            ) from exc
        return ReleaseReceipt(
            receipt_id=receipt_id,
            load_id=load_id,
            stage=stage,
            app_sha=app_sha,
            status=ReceiptStatus.VALID,
            stage_commit_sha=stage_commit_sha,
            input_pin=input_pin,
            output_ref=output_ref,
            created_at=now,
        )

    def update_atlas_current(
        self,
        *,
        load_id: str,
        previous_load_id: str | None,
        app_sha: str,
        marina_revision: str,
        flipped_by_run_id: UUID,
    ) -> AtlasCurrent:
        now = self._now()
        self._conn.execute(
            text(
                """
                INSERT INTO atlas_current (
                    singleton_id, load_id, previous_load_id, app_sha,
                    marina_revision, flipped_by_run_id, updated_at
                ) VALUES (1, :lid, :prev, :app_sha, :rev, CAST(:rid AS uuid), :now)
                ON CONFLICT (singleton_id) DO UPDATE SET
                    load_id = excluded.load_id,
                    previous_load_id = excluded.previous_load_id,
                    app_sha = excluded.app_sha,
                    marina_revision = excluded.marina_revision,
                    flipped_by_run_id = excluded.flipped_by_run_id,
                    updated_at = excluded.updated_at
                """
            ),
            {
                "lid": load_id,
                "prev": previous_load_id,
                "app_sha": app_sha,
                "rev": marina_revision,
                "rid": str(flipped_by_run_id),
                "now": now,
            },
        )
        return AtlasCurrent(
            load_id=load_id,
            previous_load_id=previous_load_id,
            app_sha=app_sha,
            marina_revision=marina_revision,
            flipped_by_run_id=flipped_by_run_id,
            updated_at=now,
        )

    def release_release_lock(self, lock: ReleaseLock) -> None:
        self._conn.execute(
            text("DELETE FROM atlas_release_locks WHERE lock_key = :k AND run_id = CAST(:rid AS uuid)"),
            {"k": lock.lock_key, "rid": str(lock.run_id)},
        )

    def upsert_duplicate_group_members(self, members: Sequence[DuplicateGroupMember]) -> None:
        now = self._now()
        for m in members:
            self._conn.execute(
                text(
                    """
                    INSERT INTO atlas_duplicate_groups (
                        group_id, source_id, parent_source_id, overlap_fraction, relation, computed_at
                    ) VALUES (:gid, :sid, :pid, :ov, :rel, :now)
                    ON CONFLICT (group_id, source_id) DO UPDATE SET
                        parent_source_id = excluded.parent_source_id,
                        overlap_fraction = excluded.overlap_fraction,
                        relation = excluded.relation,
                        computed_at = excluded.computed_at
                    """
                ),
                {
                    "gid": m.group_id,
                    "sid": m.source_id,
                    "pid": m.parent_source_id,
                    "ov": m.overlap_fraction,
                    "rel": m.relation,
                    "now": now,
                },
            )


class PostgresAtlasDb:
    """Postgres-backed AtlasDb using SQLAlchemy (compatible with pg8000 or psycopg)."""

    def __init__(
        self,
        dsn: str,
        *,
        readonly_dsn: str | None = None,
        now_fn: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._dsn = dsn
        self._readonly_dsn = readonly_dsn or dsn
        self._now = now_fn
        self._engine: Engine = create_engine(dsn, future=True)

    @property
    def readonly_dsn(self) -> str:
        return self._readonly_dsn

    def ensure_schema(self) -> None:
        ddl = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
        with self._engine.begin() as conn:
            for stmt in (s.strip() for s in ddl.split(";") if s.strip()):
                conn.execute(text(stmt))

    @contextmanager
    def transaction(self) -> Iterator[AtlasTx]:
        with self._engine.begin() as conn:
            yield _PostgresAtlasTx(conn, self._now)

    def acquire_source_lock(
        self,
        *,
        source_id: str,
        stage: StageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int,
    ) -> SourceLock:
        now = self._now()
        expires = now + timedelta(seconds=ttl)
        with self._engine.begin() as conn:
            row = conn.execute(
                text(
                    """
                    INSERT INTO atlas_source_locks (
                        source_id, stage, run_id, iris_job_id, acquired_at, lease_expires_at
                    ) VALUES (:sid, :stage, CAST(:rid AS uuid), :jid, :now, :exp)
                    ON CONFLICT (source_id) DO UPDATE SET
                        stage = excluded.stage,
                        run_id = excluded.run_id,
                        iris_job_id = excluded.iris_job_id,
                        acquired_at = excluded.acquired_at,
                        lease_expires_at = excluded.lease_expires_at
                    WHERE atlas_source_locks.lease_expires_at <= :now
                       OR atlas_source_locks.run_id = CAST(:rid AS uuid)
                    RETURNING source_id
                    """
                ),
                {
                    "sid": source_id,
                    "stage": stage.value,
                    "rid": str(run_id),
                    "jid": iris_job_id,
                    "now": now,
                    "exp": expires,
                },
            ).first()
            if row is None:
                raise LockHeldError(f"Source {source_id} is currently locked by another active job")
        return SourceLock(
            source_id=source_id,
            stage=stage,
            run_id=run_id,
            iris_job_id=iris_job_id,
            acquired_at=now,
            lease_expires_at=expires,
        )

    def renew_source_lock(self, lock: SourceLock, ttl: int) -> SourceLock:
        now = self._now()
        expires = now + timedelta(seconds=ttl)
        with self._engine.begin() as conn:
            res = conn.execute(
                text(
                    """
                    UPDATE atlas_source_locks
                    SET lease_expires_at = :exp
                    WHERE source_id = :sid AND run_id = CAST(:rid AS uuid)
                    """
                ),
                {"exp": expires, "sid": lock.source_id, "rid": str(lock.run_id)},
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
        with self._engine.begin() as conn:
            conn.execute(
                text("DELETE FROM atlas_source_locks WHERE source_id = :sid AND run_id = CAST(:rid AS uuid)"),
                {"sid": lock.source_id, "rid": str(lock.run_id)},
            )

    @contextmanager
    def source_lock_heartbeat(
        self,
        lock: SourceLock,
        interval: float = 60.0,
        ttl: int = 300,
    ) -> Iterator[None]:
        stop = threading.Event()

        def _beat() -> None:
            while not stop.wait(interval):
                try:
                    self.renew_source_lock(lock, ttl=ttl)
                except LockHeldError:
                    return

        thread = threading.Thread(target=_beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=1.0)

    def acquire_release_lock(
        self,
        *,
        stage: ReleaseStageName,
        run_id: UUID,
        iris_job_id: str | None,
        ttl: int,
    ) -> ReleaseLock:
        now = self._now()
        expires = now + timedelta(seconds=ttl)
        with self._engine.begin() as conn:
            row = conn.execute(
                text(
                    """
                    INSERT INTO atlas_release_locks (
                        lock_key, stage, run_id, iris_job_id, acquired_at, lease_expires_at
                    ) VALUES (:k, :stage, CAST(:rid AS uuid), :jid, :now, :exp)
                    ON CONFLICT (lock_key) DO UPDATE SET
                        stage = excluded.stage,
                        run_id = excluded.run_id,
                        iris_job_id = excluded.iris_job_id,
                        acquired_at = excluded.acquired_at,
                        lease_expires_at = excluded.lease_expires_at
                    WHERE atlas_release_locks.lease_expires_at <= :now
                       OR atlas_release_locks.run_id = CAST(:rid AS uuid)
                    RETURNING lock_key
                    """
                ),
                {
                    "k": RELEASE_LOCK_KEY,
                    "stage": stage.value,
                    "rid": str(run_id),
                    "jid": iris_job_id,
                    "now": now,
                    "exp": expires,
                },
            ).first()
            if row is None:
                raise LockHeldError("Global release lock is currently held by another active job")
        return ReleaseLock(
            lock_key=RELEASE_LOCK_KEY,
            stage=stage,
            run_id=run_id,
            iris_job_id=iris_job_id,
            acquired_at=now,
            lease_expires_at=expires,
        )

    def release_release_lock(self, lock: ReleaseLock) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                text("DELETE FROM atlas_release_locks WHERE lock_key = :k AND run_id = CAST(:rid AS uuid)"),
                {"k": lock.lock_key, "rid": str(lock.run_id)},
            )

    def get_valid_receipt(self, source_id: str, stage: StageName) -> StageReceipt | None:
        return self.get_valid_receipts(source_id, [stage]).get(stage)

    def get_valid_receipts(
        self,
        source_id: str,
        stages: Sequence[StageName] | None = None,
    ) -> dict[StageName, StageReceipt]:
        with self._engine.connect() as conn:
            return _PostgresAtlasTx(conn, self._now).get_valid_receipts(source_id, stages)

    def _to_registry_row(self, row: Any) -> RegistryRow:
        return RegistryRow(
            source_id=row["source_id"],
            status=SourceStatus(row["status"]),
            exclusion_reason=row["exclusion_reason"],
            replacement_source_id=row["replacement_source_id"],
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
        )

    def get_registry_row(self, source_id: str) -> RegistryRow | None:
        with self._engine.connect() as conn:
            row = (
                conn.execute(
                    text("SELECT * FROM atlas_source_registry WHERE source_id = :sid"),
                    {"sid": source_id},
                )
                .mappings()
                .first()
            )
            return self._to_registry_row(row) if row is not None else None

    def list_registry_rows(self) -> list[RegistryRow]:
        with self._engine.connect() as conn:
            rows = conn.execute(text("SELECT * FROM atlas_source_registry ORDER BY source_id ASC")).mappings().all()
            return [self._to_registry_row(r) for r in rows]

    def count_active_locks(self) -> tuple[int, int]:
        with self._engine.connect() as conn:
            src = int(conn.execute(text("SELECT COUNT(*) FROM atlas_source_locks")).scalar_one())
            rel = int(conn.execute(text("SELECT COUNT(*) FROM atlas_release_locks")).scalar_one())
            return src, rel

    def get_registry_digests(self, source_ids: Sequence[str]) -> dict[str, RegistryDigests]:
        if not source_ids:
            return {}
        with self._engine.connect() as conn:
            rows = (
                conn.execute(
                    text(
                        """
                    SELECT source_id, spec_digest, upstream_digest, converter_digest,
                           env_digest, grader_digest, modes_digest, modes_json
                    FROM atlas_source_registry
                    WHERE source_id = ANY(CAST(:sids AS text[])) AND spec_digest IS NOT NULL
                    """
                    ),
                    {"sids": list(source_ids)},
                )
                .mappings()
                .all()
            )
            return {
                r["source_id"]: RegistryDigests(
                    spec_digest=r["spec_digest"],
                    upstream_digest=r["upstream_digest"],
                    converter_digest=r["converter_digest"],
                    env_digest=r["env_digest"],
                    grader_digest=r["grader_digest"],
                    modes_digest=r["modes_digest"] or "",
                    modes=_from_json(r["modes_json"]) if r["modes_json"] else {},
                )
                for r in rows
            }

    def lookup_repackager_origin(self, source_id: str, upstream_repo: str) -> UpstreamPin | None:
        with self._engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        """
                    SELECT origin_host, origin_repo, origin_revision
                    FROM atlas_repackager_origins
                    WHERE source_id = :sid AND upstream_repo = :repo
                    """
                    ),
                    {"sid": source_id, "repo": upstream_repo},
                )
                .mappings()
                .first()
            )
            if row is None:
                return None
            return UpstreamPin(
                host=UpstreamHost(row["origin_host"]),
                repo=row["origin_repo"],
                revision=row["origin_revision"],
            )

    def register_repackager_origin(
        self,
        source_id: str,
        upstream_repo: str,
        origin: UpstreamPin,
    ) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO atlas_repackager_origins (
                        source_id, upstream_repo, origin_host, origin_repo, origin_revision
                    ) VALUES (:sid, :repo, :host, :orepo, :orev)
                    ON CONFLICT (source_id, upstream_repo) DO UPDATE SET
                        origin_host = excluded.origin_host,
                        origin_repo = excluded.origin_repo,
                        origin_revision = excluded.origin_revision
                    """
                ),
                {
                    "sid": source_id,
                    "repo": upstream_repo,
                    "host": origin.host.value,
                    "orepo": origin.repo,
                    "orev": origin.revision,
                },
            )

    def list_ingest_action_items(self, run_id: UUID) -> list[InfraActionItem]:
        with self._engine.connect() as conn:
            rows = (
                conn.execute(
                    text(
                        """
                    SELECT signature, diagnosis, affected_task_count, source_id, stage,
                           evidence_uri, evidence_sha256
                    FROM atlas_ingest_action_items
                    WHERE run_id = CAST(:rid AS uuid)
                    ORDER BY created_at ASC
                    """
                    ),
                    {"rid": str(run_id)},
                )
                .mappings()
                .all()
            )
            return [
                InfraActionItem(
                    signature=r["signature"],
                    diagnosis=r["diagnosis"],
                    affected_task_count=int(r["affected_task_count"]),
                    source_id=r["source_id"],
                    stage=r["stage"],
                    evidence_uri=r["evidence_uri"],
                    evidence_sha256=r["evidence_sha256"],
                )
                for r in rows
            ]

    def get_valid_release_receipt(
        self,
        *,
        load_id: str,
        stage: ReleaseStageName,
        app_sha: str = "",
    ) -> ReleaseReceipt | None:
        with self._engine.connect() as conn:
            return _PostgresAtlasTx(conn, self._now).get_valid_release_receipt(
                load_id=load_id, stage=stage, app_sha=app_sha
            )

    def get_atlas_current(self) -> AtlasCurrent | None:
        with self._engine.connect() as conn:
            row = conn.execute(text("SELECT * FROM atlas_current WHERE singleton_id = 1")).mappings().first()
            if row is None:
                return None
            return AtlasCurrent(
                load_id=row["load_id"],
                previous_load_id=row["previous_load_id"],
                app_sha=row["app_sha"],
                marina_revision=row["marina_revision"],
                flipped_by_run_id=UUID(str(row["flipped_by_run_id"])),
                updated_at=_from_iso(row["updated_at"]),
            )

    def get_current_live_counts(self) -> dict[str, int]:
        current = self.get_atlas_current()
        if current is None:
            return {"available_sources": 0, "pending_sources": 0, "excluded_sources": 0, "total_tasks": 0}
        with self._engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        """
                    SELECT available_sources, pending_sources, excluded_sources, total_tasks
                    FROM atlas_loads WHERE load_id = :lid
                    """
                    ),
                    {"lid": current.load_id},
                )
                .mappings()
                .first()
            )
            if row is None:
                return {"available_sources": 0, "pending_sources": 0, "excluded_sources": 0, "total_tasks": 0}
            return {
                "available_sources": int(row["available_sources"]),
                "pending_sources": int(row["pending_sources"]),
                "excluded_sources": int(row["excluded_sources"]),
                "total_tasks": int(row["total_tasks"]),
            }

    def list_duplicate_groups(self) -> list[DuplicateGroupMember]:
        with self._engine.connect() as conn:
            rows = (
                conn.execute(text("SELECT * FROM atlas_duplicate_groups ORDER BY group_id ASC, source_id ASC"))
                .mappings()
                .all()
            )
            return [
                DuplicateGroupMember(
                    group_id=r["group_id"],
                    source_id=r["source_id"],
                    parent_source_id=r["parent_source_id"],
                    overlap_fraction=float(r["overlap_fraction"]),
                    relation=r["relation"],
                )
                for r in rows
            ]

    def get_load_metadata(self, load_id: str) -> LoadMetadata | None:
        with self._engine.connect() as conn:
            row = (
                conn.execute(text("SELECT * FROM atlas_loads WHERE load_id = :lid"), {"lid": load_id}).mappings().first()
            )
            if row is None:
                return None
            return LoadMetadata(
                load_id=row["load_id"],
                main_commit_sha=row["main_commit_sha"],
                run_id=UUID(str(row["run_id"])),
                available_sources=int(row["available_sources"]),
                pending_sources=int(row["pending_sources"]),
                excluded_sources=int(row["excluded_sources"]),
                deprecated_sources=int(row["deprecated_sources"]),
                total_tasks=int(row["total_tasks"]),
                created_at=_from_iso(row["created_at"]),
            )

    def list_load_sources(self, load_id: str) -> list[LoadSourceRecord]:
        with self._engine.connect() as conn:
            rows = (
                conn.execute(
                    text("SELECT * FROM atlas_load_sources WHERE load_id = :lid ORDER BY source_id ASC"),
                    {"lid": load_id},
                )
                .mappings()
                .all()
            )
            return [
                LoadSourceRecord(
                    load_id=r["load_id"],
                    source_id=r["source_id"],
                    status=SourceStatus(r["status"]),
                    final_tasks_uri=r["final_tasks_uri"],
                    final_tasks_sha256=r["final_tasks_sha256"],
                    final_task_count=r["final_task_count"],
                    commit_receipt_id=UUID(str(r["commit_receipt_id"])) if r["commit_receipt_id"] else None,
                    receipts=_from_json(r["receipts_json"]) if r["receipts_json"] else {},
                )
                for r in rows
            ]

    def list_all_open_action_items(self) -> list[InfraActionItem]:
        with self._engine.connect() as conn:
            rows = (
                conn.execute(
                    text(
                        """
                        SELECT a.signature, a.diagnosis, a.affected_task_count, a.source_id, a.stage,
                               a.evidence_uri, a.evidence_sha256
                        FROM atlas_ingest_action_items a
                        JOIN atlas_source_registry r ON r.source_id = a.source_id
                        WHERE r.status = 'Pending'
                        ORDER BY a.created_at ASC
                        """
                    )
                )
                .mappings()
                .all()
            )
            return [
                InfraActionItem(
                    signature=r["signature"],
                    diagnosis=r["diagnosis"],
                    affected_task_count=int(r["affected_task_count"]),
                    source_id=r["source_id"],
                    stage=r["stage"],
                    evidence_uri=r["evidence_uri"],
                    evidence_sha256=r["evidence_sha256"],
                )
                for r in rows
            ]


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


def compute_load_id(snapshot_inputs: list[dict[str, Any]]) -> str:
    """Deterministic content-addressed load_id over current DB snapshot inputs."""
    return sha256_json(snapshot_inputs)
