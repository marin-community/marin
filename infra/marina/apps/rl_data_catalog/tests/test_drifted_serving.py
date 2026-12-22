# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Drifted sources are served with their committed release and a typed caveat."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from marina.db import UrlDatabase, engine_for
from sqlalchemy import Engine, text

from infra.marina.apps.rl_data_catalog.migrate import apply_migrations
from infra.marina.apps.rl_data_catalog.server.app import create_api
from infra.marina.apps.rl_data_catalog.server.atlas_v2_bridge import (
    apply_atlas_v2_schema,
    overlay_v2_sources_payload,
)

APP = "drifted_atlas"
LOAD_ID = "load-drifted"
MAIN_COMMIT = "a" * 40
RUN_ID = str(uuid4())
QC_RECEIPT_ID = str(uuid4())
BASELINE_LOAD_ID = "load-baseline"
DRIFTED_SOURCE = "Marin:drifted"
AVAILABLE_SOURCE = "Marin:available"
PENDING_SOURCE = "Marin:pending"
DRIFT = {
    "entry_stage": "runtime_check",
    "changed_components": ["grader"],
    "old_digests": {"grader_digest": "1" * 64},
    "new_digests": {"grader_digest": "2" * 64},
    "spec_commit_sha": MAIN_COMMIT,
    "reason": "grader changed @ " + MAIN_COMMIT[:10],
    "detected_at": "2026-12-20T00:00:00+00:00",
}


@dataclass(frozen=True)
class _Services:
    """The API reads its engine from the applet services, so the test supplies one engine."""

    engine_: Engine

    def engine(self) -> Engine:
        return self.engine_


@pytest.fixture(scope="module")
def drifted_engine(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        apply_migrations(connection)
        apply_atlas_v2_schema(connection)
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def seeded(drifted_engine: Engine) -> Iterator[Engine]:
    with drifted_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_loads (load_id, catalog_root, snapshot_id, created_at, loaded_at) "
                "VALUES (:load_id, 'file:///fixture', :snapshot_id, NOW(), NOW())"
            ),
            {"load_id": BASELINE_LOAD_ID, "snapshot_id": "snapshot-fixture"},
        )
        connection.execute(
            text("UPDATE atlas_current SET load_id = :load_id WHERE name = 'latest'"), {"load_id": BASELINE_LOAD_ID}
        )
        connection.execute(
            text(
                """
            INSERT INTO atlas_v2_loads (
                load_id, main_commit_sha, run_id, available_sources, drifted_sources, pending_sources,
                excluded_sources, deprecated_sources, total_tasks, open_action_items_json, created_at
            ) VALUES (
                :load_id, :main_commit_sha, :run_id, 1, 1, 1, 0, 0, 300, '[]'::jsonb, NOW()
            )
            """
            ),
            {"load_id": LOAD_ID, "main_commit_sha": MAIN_COMMIT, "run_id": RUN_ID},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id) "
                "VALUES (1, :load_id, :previous_load_id, :run_id)"
            ),
            {"load_id": LOAD_ID, "previous_load_id": BASELINE_LOAD_ID, "run_id": RUN_ID},
        )
        rows = (
            (DRIFTED_SOURCE, "Drifted", 200, json.dumps({"qc_review": QC_RECEIPT_ID}), json.dumps(DRIFT)),
            (AVAILABLE_SOURCE, "Available", 100, "{}", None),
            (PENDING_SOURCE, "Pending", None, "{}", None),
        )
        for source_id, status, task_count, receipts_json, drift_json in rows:
            connection.execute(
                text(
                    """
                INSERT INTO atlas_v2_load_sources (
                    load_id, source_id, status, final_tasks_uri, final_tasks_sha256, final_task_count,
                    receipts_json, drift_json
                ) VALUES (
                    :load_id, :source_id, :status, :final_tasks_uri, :final_tasks_sha256, :final_task_count,
                    CAST(:receipts_json AS jsonb), CAST(:drift_json AS jsonb)
                )
                """
                ),
                {
                    "load_id": LOAD_ID,
                    "source_id": source_id,
                    "status": status,
                    "final_tasks_uri": f"file:///fixture/{source_id}/tasks.parquet" if task_count else None,
                    "final_tasks_sha256": "b" * 64 if task_count else None,
                    "final_task_count": task_count,
                    "receipts_json": receipts_json,
                    "drift_json": drift_json,
                },
            )
        connection.execute(
            text(
                """
            INSERT INTO atlas_v2_stage_receipts (
                receipt_id, source_id, stage, status, stage_commit_sha, input_pin, output_ref, created_at
            ) VALUES (
                :receipt_id, :source_id, 'qc_review', 'revoked', :main_commit_sha,
                '{}'::jsonb, '{}'::jsonb, NOW()
            )
            """
            ),
            {"receipt_id": QC_RECEIPT_ID, "source_id": DRIFTED_SOURCE, "main_commit_sha": MAIN_COMMIT},
        )
    yield drifted_engine


def test_status_reports_drifted_alongside_every_other_status(seeded: Engine) -> None:
    client = TestClient(create_api(_Services(seeded)))
    payload = client.get("/status").json()
    assert payload["status_counts"] == {
        "Available": 1,
        "Drifted": 1,
        "Pending": 1,
        "Excluded": 0,
        "Deprecated": 0,
        "Removed": 0,
    }
    assert payload["total_tasks"] == 300


def test_load_meta_reports_drifted_sources(seeded: Engine) -> None:
    client = TestClient(create_api(_Services(seeded)))
    payload = client.get("/load-meta").json()
    assert payload["drifted_sources"] == 1
    assert payload["available_sources"] == 1
    assert payload["total_tasks"] == 300


def test_taxonomy_types_drifted_as_its_own_status(seeded: Engine) -> None:
    client = TestClient(create_api(_Services(seeded)))
    statuses = client.get("/taxonomy").json()["status"]
    entry = statuses["Drifted"]
    assert entry["label"] == "Drifted"
    assert entry["meaning"] and entry["clears"]


def test_source_statuses_marks_drifted_rows_with_typed_drift(seeded: Engine) -> None:
    client = TestClient(create_api(_Services(seeded)))
    payload = client.get("/source-statuses").json()
    assert payload["counts"]["Drifted"] == 1
    rows = {row["id"]: row for row in payload["sources"]}
    drifted = rows[DRIFTED_SOURCE]
    assert drifted["status"] == "Drifted"
    assert drifted["drift"]["entry_stage"] == "runtime_check"
    assert drifted["drift"]["changed_components"] == ["grader"]
    assert drifted["drift"]["old_digests"] == {"grader_digest": "1" * 64}
    assert drifted["drift"]["new_digests"] == {"grader_digest": "2" * 64}
    assert drifted["drift"]["spec_commit_sha"] == MAIN_COMMIT
    assert "reason" not in drifted["drift"]
    assert drifted["stage"] is None
    assert drifted["exclusion_claims"] == []
    assert rows[AVAILABLE_SOURCE]["status"] == "Available"
    assert rows[PENDING_SOURCE]["status"] == "Pending"


def test_sources_payload_serves_the_drifted_release_without_drift_prose(seeded: Engine) -> None:
    with seeded.connect() as connection:
        added = (
            connection.execute(text("SELECT l.* FROM atlas_v2_loads l WHERE load_id = :load_id"), {"load_id": LOAD_ID})
            .mappings()
            .one()
        )
        payload = overlay_v2_sources_payload(connection, dict(added), {"sources": []})
    rows = {row["id"]: row for row in payload["sources"]}
    drifted = rows[DRIFTED_SOURCE]
    assert drifted["status"] == "Drifted"
    assert drifted["task_count"] == 200
    assert drifted["filtration"]["admitted_count"] == 200
    assert "drift" not in drifted
    assert payload["counts"]["Drifted"] == 1


def test_source_page_describes_the_drifted_status_without_drift_prose(seeded: Engine) -> None:
    client = TestClient(create_api(_Services(seeded)))
    payload = client.get("/source", params={"source_id": DRIFTED_SOURCE}).json()
    assert payload["curation"]["status"] == "Drifted"
    assert "drift" not in payload["curation"]
    assert payload["curation"]["task_count"] == 200
