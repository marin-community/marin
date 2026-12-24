# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for exclude-by-ruling audit flow and Available qc_review admission invariant."""

from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from finestore.rl.status_taxonomy import ExclusionReason

from experiments.post_training.atlas_v2.db import LocalAtlasDb, exclude_source_by_ruling
from experiments.post_training.atlas_v2.models import SourceStatus, StageName
from experiments.post_training.atlas_v2.release.snapshot_db import snapshot_and_flip_marina


def _make_db(tmp_path: Path) -> LocalAtlasDb:
    return LocalAtlasDb(tmp_path / "atlas.db")


def test_exclude_source_by_ruling_updates_status_and_records_audit_event(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with db.transaction() as tx:
        tx.set_source_status("OpenAthena:structure-closure", SourceStatus.AVAILABLE)

    event = exclude_source_by_ruling(
        db,
        source_id="OpenAthena:structure-closure",
        reason="Snowball-only source (user ruling 2026-12-22)",
    )
    assert event.previous_status == SourceStatus.AVAILABLE
    assert event.exclusion_reason == ExclusionReason.CONSUMER_REJECTED.value
    assert event.reason == "Snowball-only source (user ruling 2026-12-22)"

    row = db.get_registry_row("OpenAthena:structure-closure")
    assert row is not None
    assert row.status == SourceStatus.EXCLUDED
    assert row.exclusion_reason == ExclusionReason.CONSUMER_REJECTED.value

    events = db.list_source_audit_events("OpenAthena:structure-closure")
    assert len(events) == 1
    assert events[0]["event_type"] == "exclude_by_ruling"
    assert events[0]["new_status"] == SourceStatus.EXCLUDED.value
    assert events[0]["reason"] == "Snowball-only source (user ruling 2026-12-22)"


def test_snapshot_refuses_available_source_without_qc_review_receipt(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    with db.transaction() as tx:
        tx.set_source_status("Example:no-qc", SourceStatus.AVAILABLE)

    with db.transaction() as tx:
        snap = tx.query_snapshot_inputs()
        with pytest.raises(ValueError, match="missing valid qc_review receipt"):
            tx.create_immutable_load_snapshot(
                load_id="test-load-no-qc",
                snapshot_inputs=snap,
                main_commit_sha="0" * 40,
                run_id=uuid4(),
            )


def test_snapshot_and_flip_marina_refuses_available_without_qc_receipt() -> None:
    def fake_query(sql: str, params: dict[str, Any]) -> dict[str, Any]:
        _ = params
        if "FROM atlas_v2_source_registry" in sql:
            return {
                "rows": [
                    {
                        "source_id": "Example:no-qc",
                        "status": "Available",
                        "exclusion_reason": None,
                        "replacement_source_id": None,
                        "parent_source_id": None,
                        "final_tasks_uri": "s3://bucket/tasks.parquet",
                        "final_tasks_sha256": "a" * 64,
                        "final_task_count": 10,
                        "commit_receipt_id": str(uuid4()),
                        "drift_json": None,
                    }
                ]
            }
        if "FROM atlas_v2_stage_receipts" in sql:
            return {
                "rows": [
                    {"source_id": "Example:no-qc", "stage": StageName.DEDUP.value, "receipt_id": str(uuid4())},
                ]
            }
        return {"rows": []}

    with pytest.raises(ValueError, match="has no valid qc_review receipt"):
        snapshot_and_flip_marina(fake_query, main_commit_sha="0" * 40, flip=False, dry_run=True)
