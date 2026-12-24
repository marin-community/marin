# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Release Stage 1: snapshot_db (single-transaction immutable load_id freeze)."""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from itertools import batched
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from finestore.rl.status_taxonomy import USABLE_SOURCE_STATUSES, ExclusionReason

from experiments.post_training.atlas_v2.db import AtlasDb, compute_load_id
from experiments.post_training.atlas_v2.models import (
    ReleaseReceipt,
    ReleaseStageName,
    RLSource,
    SourceStatus,
    StageName,
)
from experiments.post_training.atlas_v2.stages.spec_sync import run_spec_sync

USABLE_STATUS_VALUES: frozenset[str] = frozenset(status.value for status in USABLE_SOURCE_STATUSES)


def run_snapshot_db(
    *,
    db: AtlasDb,
    specs: Sequence[RLSource],
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    main_commit_sha: str,
) -> ReleaseReceipt:
    """Reconcile origin/main specs via Stage 0, then freeze an immutable load_id in 1 transaction."""
    if specs:
        run_spec_sync(
            db,
            specs=specs,
            git_commit_sha=main_commit_sha,
            on_main=True,
            reconcile_removals=True,
        )

    lock = db.acquire_release_lock(
        stage=ReleaseStageName.SNAPSHOT_DB,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=300,
    )
    try:
        with db.transaction() as tx:
            snapshot_inputs = tx.query_snapshot_inputs()
            load_id = compute_load_id(snapshot_inputs)

            if existing := tx.get_valid_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.SNAPSHOT_DB,
            ):
                tx.release_release_lock(lock)
                return existing

            counts = tx.create_immutable_load_snapshot(
                load_id=load_id,
                snapshot_inputs=snapshot_inputs,
                main_commit_sha=main_commit_sha,
                run_id=run_id,
            )
            receipt = tx.insert_release_receipt(
                load_id=load_id,
                stage=ReleaseStageName.SNAPSHOT_DB,
                stage_commit_sha=stage_commit_sha,
                input_pin={"main_commit_sha": main_commit_sha},
                output_ref={
                    "load_id": load_id,
                    "main_commit_sha": main_commit_sha,
                    **counts,
                },
            )
            tx.release_release_lock(lock)
        return receipt
    except Exception:
        db.release_release_lock(lock)
        raise


def snapshot_and_flip_marina(
    query: Callable[[str, Mapping[str, Any]], Mapping[str, Any]],
    *,
    main_commit_sha: str,
    flip: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Freeze an immutable atlas_v2_loads snapshot over Marina applet_query and optionally flip live.

    Enforces the same status-count and USABLE_SOURCE_STATUSES task-count invariants as
    ``SqlAtlasDb.create_immutable_load_snapshot`` so non-promoted DRIFTED sources and their
    tasks are always preserved in every load.
    """
    registry = query(
        """
        SELECT source_id, status, exclusion_reason, replacement_source_id, parent_source_id,
               final_tasks_uri, final_tasks_sha256, final_task_count, commit_receipt_id,
               drift_json
        FROM atlas_v2_source_registry
        ORDER BY source_id
        """,
        {},
    )["rows"]

    receipts = query(
        """
        SELECT source_id, stage, receipt_id::text AS receipt_id
        FROM atlas_v2_stage_receipts
        WHERE status = 'valid'
        """,
        {},
    )["rows"]
    receipts_by_src: dict[str, dict[str, str]] = {}
    for rec in receipts:
        receipts_by_src.setdefault(rec["source_id"], {})[rec["stage"]] = rec["receipt_id"]

    dups = query(
        """
        SELECT group_id, source_id, parent_source_id, overlap_fraction, relation
        FROM atlas_v2_duplicate_groups
        """,
        {},
    )["rows"]
    dup_by_src: dict[str, dict[str, Any]] = {d["source_id"]: d for d in dups}

    open_actions = query(
        """
        SELECT item_id::text AS item_id, source_id, stage, signature, diagnosis,
               affected_task_count, evidence_uri, evidence_sha256
        FROM atlas_v2_ingest_action_items
        WHERE resolved_at IS NULL
        ORDER BY source_id, stage, signature
        """,
        {},
    )["rows"]

    load_sources: list[dict[str, Any]] = []
    counts = {
        "available_sources": 0,
        "drifted_sources": 0,
        "pending_sources": 0,
        "excluded_sources": 0,
        "deprecated_sources": 0,
        "total_tasks": 0,
    }
    for row in registry:
        sid = row["source_id"]
        st = row["status"]
        if st == SourceStatus.AVAILABLE.value:
            if StageName.QC_REVIEW.value not in receipts_by_src.get(sid, {}):
                raise ValueError(
                    f"Admission invariant violated: Available source {sid!r} has no valid qc_review receipt"
                )
            counts["available_sources"] += 1
        elif st == SourceStatus.DRIFTED.value:
            counts["drifted_sources"] += 1
        elif st == SourceStatus.PENDING.value:
            counts["pending_sources"] += 1
        elif st == SourceStatus.EXCLUDED.value:
            counts["excluded_sources"] += 1
        elif st == SourceStatus.DEPRECATED.value:
            counts["deprecated_sources"] += 1
        else:
            raise ValueError(f"Unknown source status {st!r} for {sid}")
        if st in USABLE_STATUS_VALUES:
            counts["total_tasks"] += int(row["final_task_count"] or 0)

        dup = dup_by_src.get(sid) or {}
        drift_val = row.get("drift_json")
        drift_str = json.dumps(drift_val, sort_keys=True) if isinstance(drift_val, (dict, list)) else drift_val
        load_sources.append(
            {
                "source_id": sid,
                "status": st,
                "exclusion_reason": row["exclusion_reason"],
                "replacement_source_id": row["replacement_source_id"],
                "duplicate_group_id": dup.get("group_id"),
                "parent_source_id": dup.get("parent_source_id") or row["parent_source_id"],
                "overlap_fraction": dup.get("overlap_fraction"),
                "relation": dup.get("relation"),
                "final_tasks_uri": row["final_tasks_uri"],
                "final_tasks_sha256": row["final_tasks_sha256"],
                "final_task_count": row["final_task_count"],
                "commit_receipt_id": row["commit_receipt_id"],
                "receipts_json": json.dumps(receipts_by_src.get(sid, {}), sort_keys=True),
                "drift_json": drift_str,
            }
        )

    total_counted = (
        counts["available_sources"]
        + counts["drifted_sources"]
        + counts["pending_sources"]
        + counts["excluded_sources"]
        + counts["deprecated_sources"]
    )
    if total_counted != len(registry) or len(load_sources) != len(registry):
        raise ValueError(f"Snapshot source count mismatch: counted={total_counted}, registry={len(registry)}")

    canonical = json.dumps(
        {"sources": load_sources, "open_actions": open_actions},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    load_id = hashlib.sha256(canonical).hexdigest()
    run_id = str(uuid4())

    if dry_run:
        return {
            "load_id": load_id,
            "dry_run": True,
            "flipped": False,
            "load_sources_count": len(load_sources),
            **counts,
        }

    query(
        """
        INSERT INTO atlas_v2_loads (
            load_id, main_commit_sha, run_id, available_sources, drifted_sources, pending_sources,
            excluded_sources, deprecated_sources, total_tasks, open_action_items_json
        ) VALUES (
            :load_id, :sha, CAST(:run_id AS UUID), :avail, :drifted, :pending,
            :excluded, :deprecated, :total_tasks, CAST(:actions AS JSONB)
        )
        ON CONFLICT (load_id) DO NOTHING
        """,
        {
            "load_id": load_id,
            "sha": main_commit_sha,
            "run_id": run_id,
            "avail": counts["available_sources"],
            "drifted": counts["drifted_sources"],
            "pending": counts["pending_sources"],
            "excluded": counts["excluded_sources"],
            "deprecated": counts["deprecated_sources"],
            "total_tasks": counts["total_tasks"],
            "actions": json.dumps(open_actions),
        },
    )

    for chunk in batched(load_sources, 50):
        query(
            """
            INSERT INTO atlas_v2_load_sources (
                load_id, source_id, status, exclusion_reason, replacement_source_id,
                duplicate_group_id, parent_source_id, overlap_fraction, relation,
                final_tasks_uri, final_tasks_sha256, final_task_count,
                commit_receipt_id, receipts_json, drift_json
            )
            SELECT
                :load_id, r.source_id, r.status, r.exclusion_reason, r.replacement_source_id,
                r.duplicate_group_id, r.parent_source_id, r.overlap_fraction, r.relation,
                r.final_tasks_uri, r.final_tasks_sha256, r.final_task_count,
                CAST(r.commit_receipt_id AS UUID), CAST(r.receipts_json AS JSONB),
                CAST(r.drift_json AS JSONB)
            FROM jsonb_to_recordset(CAST(:rows AS JSONB)) AS r(
                source_id TEXT, status TEXT, exclusion_reason TEXT, replacement_source_id TEXT,
                duplicate_group_id TEXT, parent_source_id TEXT, overlap_fraction DOUBLE PRECISION,
                relation TEXT, final_tasks_uri TEXT, final_tasks_sha256 TEXT,
                final_task_count INTEGER, commit_receipt_id TEXT, receipts_json TEXT,
                drift_json TEXT
            )
            ON CONFLICT (load_id, source_id) DO NOTHING
            """,
            {"load_id": load_id, "rows": json.dumps(list(chunk))},
        )

    query(
        """
        INSERT INTO atlas_v2_release_receipts (
            receipt_id, load_id, stage, status, stage_commit_sha, input_pin, output_ref
        ) VALUES (
            CAST(:rid AS UUID), :load_id, 'snapshot_db', 'valid', :sha,
            CAST(:pin AS JSONB), CAST(:out AS JSONB)
        )
        ON CONFLICT DO NOTHING
        """,
        {
            "rid": str(uuid5(NAMESPACE_URL, f"snapshot_db:{load_id}")),
            "load_id": load_id,
            "sha": main_commit_sha,
            "pin": json.dumps({"main_commit_sha": main_commit_sha}),
            "out": json.dumps({"load_id": load_id, **counts}),
        },
    )

    previous_load_id: str | None = None
    if flip:
        cur = query("SELECT load_id FROM atlas_v2_current WHERE singleton_id = 1", {})["rows"]
        previous_load_id = cur[0]["load_id"] if cur else None
        query(
            """
            INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id)
            VALUES (1, :load_id, :prev, CAST(:run_id AS UUID))
            ON CONFLICT (singleton_id) DO UPDATE SET
                previous_load_id = atlas_v2_current.load_id,
                load_id = EXCLUDED.load_id,
                flipped_by_run_id = EXCLUDED.flipped_by_run_id,
                updated_at = NOW()
            """,
            {"load_id": load_id, "prev": previous_load_id, "run_id": run_id},
        )
        query(
            """
            INSERT INTO atlas_v2_release_receipts (
                receipt_id, load_id, stage, status, stage_commit_sha, input_pin, output_ref
            ) VALUES (
                CAST(:rid AS UUID), :load_id, 'flip_live', 'valid', :sha,
                CAST(:pin AS JSONB), CAST(:out AS JSONB)
            )
            ON CONFLICT DO NOTHING
            """,
            {
                "rid": str(uuid5(NAMESPACE_URL, f"flip_live:{load_id}")),
                "load_id": load_id,
                "sha": main_commit_sha,
                "pin": json.dumps({"load_id": load_id, "previous_load_id": previous_load_id}),
                "out": json.dumps({"load_id": load_id, "flipped": True}),
            },
        )

    return {
        "load_id": load_id,
        "previous_load_id": previous_load_id,
        "flipped": flip,
        "load_sources_count": len(load_sources),
        **counts,
    }


def ensure_source_audit_events_table(
    query: Callable[[str, Mapping[str, Any]], Mapping[str, Any]],
) -> None:
    """Idempotently create atlas_v2_source_audit_events in Marina Postgres if missing."""
    query(
        """
        CREATE TABLE IF NOT EXISTS atlas_v2_source_audit_events (
            event_id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            source_id TEXT NOT NULL,
            previous_status TEXT NOT NULL,
            new_status TEXT NOT NULL,
            replacement_source_id TEXT,
            reason TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        {},
    )


def exclude_source_by_ruling_marina(
    query: Callable[[str, Mapping[str, Any]], Mapping[str, Any]],
    *,
    source_id: str,
    reason: str,
    exclusion_reason: str = ExclusionReason.CONSUMER_REJECTED.value,
) -> dict[str, Any]:
    """Exclude source_id in Marina Postgres under a user ruling and record an audit event."""
    if not reason.strip():
        raise ValueError("exclusion ruling reason must be non-empty")
    ExclusionReason(exclusion_reason)
    ensure_source_audit_events_table(query)

    rows = query(
        "SELECT source_id, status FROM atlas_v2_source_registry WHERE source_id = :sid",
        {"sid": source_id},
    )["rows"]
    if not rows:
        raise ValueError(f"Unknown source_id: {source_id!r}")
    previous_status = str(rows[0]["status"])
    event_id = str(uuid4())

    query(
        """
        UPDATE atlas_v2_source_registry
        SET status = 'Excluded',
            exclusion_reason = :excl_reason,
            replacement_source_id = NULL,
            drift_json = NULL,
            updated_at = NOW()
        WHERE source_id = :sid
        """,
        {"sid": source_id, "excl_reason": exclusion_reason},
    )
    query(
        """
        INSERT INTO atlas_v2_source_audit_events (
            event_id, event_type, source_id, previous_status, new_status,
            replacement_source_id, reason
        ) VALUES (
            :eid, 'exclude_by_ruling', :sid, :prev, 'Excluded', NULL, :reason
        )
        """,
        {"eid": event_id, "sid": source_id, "prev": previous_status, "reason": reason.strip()},
    )
    return {
        "event_id": event_id,
        "source_id": source_id,
        "previous_status": previous_status,
        "status": SourceStatus.EXCLUDED.value,
        "exclusion_reason": exclusion_reason,
        "reason": reason.strip(),
    }
