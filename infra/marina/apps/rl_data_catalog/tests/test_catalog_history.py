# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing page's ingest history reports every retained load's totals."""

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
from infra.marina.apps.rl_data_catalog.server.atlas_v2_bridge import apply_atlas_v2_schema

APP = "catalog_history"
FIRST_LOAD = "load-history-1"
SECOND_LOAD = "load-history-2"
V2_LOAD = "load-history-v2"
V2_SECOND_LOAD = "load-history-v2-2"


@dataclass(frozen=True)
class _Services:
    engine_: Engine

    def engine(self) -> Engine:
        return self.engine_


def insert_legacy_load(connection, load_id: str, created_at: str, sources: list[tuple[str, str, int]]) -> None:
    """Freeze one legacy load with per-source status and admitted count."""
    connection.execute(
        text(
            "INSERT INTO atlas_loads (load_id, catalog_root, snapshot_id, created_at, loaded_at) "
            "VALUES (:load_id, 'file:///fixture', :snapshot_id, :created_at, :created_at)"
        ),
        {"load_id": load_id, "snapshot_id": f"snapshot-{load_id}", "created_at": created_at},
    )
    for source_id, status, unique_count in sources:
        connection.execute(
            text(
                "INSERT INTO atlas_sources (load_id, id, declaration, latest_attempt_status, diagnostics) "
                "VALUES (:load_id, :id, CAST(:declaration AS JSONB), 'skipped', '[]'::jsonb)"
            ),
            {
                "load_id": load_id,
                "id": source_id,
                "declaration": json.dumps(
                    {"id": source_id, "status": status, "within_source_dedup": {"unique_count": unique_count}}
                ),
            },
        )
        connection.execute(
            text(
                "INSERT INTO atlas_source_lifecycle (load_id, id, status, stage, record) "
                "VALUES (:load_id, :id, :status, :stage, '{}'::jsonb)"
            ),
            {
                "load_id": load_id,
                "id": source_id,
                "status": status,
                "stage": "Intake queued" if status == "Pending" else None,
            },
        )


@pytest.fixture(scope="module")
def seeded(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        apply_migrations(connection)
        apply_atlas_v2_schema(connection)
        insert_legacy_load(
            connection,
            FIRST_LOAD,
            "2026-11-01T00:00:00+00:00",
            [("Marin:first", "Available", 120), ("Marin:pending", "Pending", 40)],
        )
        insert_legacy_load(
            connection,
            SECOND_LOAD,
            "2026-11-15T00:00:00+00:00",
            [("Marin:first", "Available", 120), ("Marin:gone", "Excluded", 7)],
        )
        connection.execute(
            text("UPDATE atlas_current SET load_id = :load_id WHERE name = 'latest'"), {"load_id": SECOND_LOAD}
        )
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def client(seeded: Engine) -> Iterator[TestClient]:
    with TestClient(create_api(_Services(seeded))) as test_client:
        yield test_client


def test_legacy_history_lists_every_retained_load(client: TestClient) -> None:
    payload = client.get("/catalog-history").json()
    assert payload["basis"] == "atlas_loads"
    assert [load["load_id"] for load in payload["loads"]] == [FIRST_LOAD, SECOND_LOAD]
    first, second = payload["loads"]
    assert first["created_at"] == "2026-11-01T00:00:00+00:00"
    assert (first["available_sources"], first["pending_sources"], first["total_tasks"]) == (1, 1, 120)
    # An Excluded source admits nothing even though its row carries a population.
    assert (second["available_sources"], second["excluded_sources"], second["total_tasks"]) == (1, 1, 120)
    # One source was carried by both retained loads; the other two by one each.
    assert payload["revision_counts"] == [{"revisions": 1, "sources": 2}, {"revisions": 2, "sources": 1}]


def test_v2_loads_replace_the_legacy_history(client: TestClient, seeded: Engine) -> None:
    with seeded.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_v2_loads (load_id, main_commit_sha, run_id, available_sources, drifted_sources, "
                "pending_sources, excluded_sources, deprecated_sources, total_tasks, open_action_items_json, "
                "created_at) VALUES (:load_id, :sha, :run_id, 3, 1, 2, 4, 0, 900, '[]'::jsonb, "
                "'2026-12-01T00:00:00+00:00')"
            ),
            {"load_id": V2_LOAD, "sha": "d" * 40, "run_id": str(uuid4())},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id) "
                "VALUES (1, :load_id, :previous_load_id, :run_id)"
            ),
            {"load_id": V2_LOAD, "previous_load_id": SECOND_LOAD, "run_id": str(uuid4())},
        )

    payload = client.get("/catalog-history").json()
    assert payload["basis"] == "atlas_v2_loads"
    assert payload["loads"] == [
        {
            "load_id": V2_LOAD,
            "created_at": "2026-12-01T00:00:00+00:00",
            "available_sources": 3,
            "pending_sources": 2,
            "excluded_sources": 4,
            "deprecated_sources": 0,
            "total_tasks": 900,
        }
    ]
    assert payload["revision_counts"] == []


def test_v2_revision_counts_follow_retained_loads(client: TestClient, seeded: Engine) -> None:
    with seeded.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_v2_loads (load_id, main_commit_sha, run_id, available_sources, drifted_sources, "
                "pending_sources, excluded_sources, deprecated_sources, total_tasks, open_action_items_json, "
                "created_at) VALUES (:load_id, :sha, :run_id, 4, 0, 0, 0, 0, 1000, '[]'::jsonb, "
                "'2026-12-02T00:00:00+00:00')"
            ),
            {"load_id": V2_SECOND_LOAD, "sha": "e" * 40, "run_id": str(uuid4())},
        )
        for load_id, source_id in [
            (V2_LOAD, "Marin:carried"),
            (V2_SECOND_LOAD, "Marin:carried"),
            (V2_SECOND_LOAD, "Marin:new"),
        ]:
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_load_sources (load_id, source_id, status, receipts_json) "
                    "VALUES (:load_id, :source_id, 'Available', '{}'::jsonb)"
                ),
                {"load_id": load_id, "source_id": source_id},
            )

    payload = client.get("/catalog-history").json()
    assert payload["revision_counts"] == [{"revisions": 1, "sources": 1}, {"revisions": 2, "sources": 1}]
