# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The served catalog reports verified unique task counts beside the raw ones."""

import json
from collections.abc import Iterator, Sequence
from uuid import uuid4

import pytest
from marina.applets import AppletServices
from marina.db import UrlDatabase, engine_for
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from starlette.testclient import TestClient

from infra.marina.apps.rl_data_catalog.server.app import create_api, migrate
from infra.marina.apps.rl_data_catalog.server.dedup import (
    apply_dedup_schema,
    dedup_source_counts,
    dedup_status_fields,
    load_dedup_snapshot,
)

APP = "rl_data_catalog"
DEDUP_MAP_URI = "s3://marin-us-east-02a/marin/rl-data/atlas/cross_source_dedup/load-1/task_duplicates.parquet"
MANIFEST = {
    "raw_total_tasks": 4_969_740,
    "unique_total_tasks": 4_396_926,
    "total_duplicate_tasks": 572_814,
    "exact_duplicate_tasks": 333_829,
    "subset_duplicate_tasks": 238_985,
    "duplicate_map_uri": DEDUP_MAP_URI,
}


def stage_load(engine: Engine, source_ids: Sequence[str]) -> str:
    """Stage a load with the given declared sources and serve it as the latest catalog."""
    load_id = uuid4().hex
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO atlas_loads (load_id, catalog_root, snapshot_id, created_at)
                VALUES (:load_id, 's3://catalog/fixture', :snapshot_id, NOW())
            """
            ),
            {"load_id": load_id, "snapshot_id": f"snapshot-{load_id}"},
        )
        connection.execute(
            text("UPDATE atlas_current SET load_id = :load_id WHERE name = 'latest'"),
            {"load_id": load_id},
        )
        for source_id in source_ids:
            connection.execute(
                text(
                    """
                    INSERT INTO atlas_sources (load_id, id, declaration, latest_attempt_status, diagnostics)
                    VALUES (
                        :load_id, :source_id, CAST(:declaration AS JSONB), 'unassessed', '{}'::jsonb
                    )
                """
                ),
                {
                    "load_id": load_id,
                    "source_id": source_id,
                    "declaration": json.dumps({"id": source_id, "display_name": source_id}),
                },
            )
    return load_id


def stage_load_with_dedup(
    engine: Engine,
    totals: dict[str, object],
    source_stats: Sequence[dict[str, object]],
    source_ids: Sequence[str],
) -> str:
    """Stage a load, then write its dedup snapshot through the sync entry point."""
    load_id = stage_load(engine, source_ids)
    with engine.begin() as connection:
        load_dedup_snapshot(connection, load_id=load_id, totals=totals, source_stats=source_stats)
    return load_id


@pytest.fixture(scope="module")
def engine(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        migrate(connection)
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def client(engine: Engine, database_url: str) -> Iterator[TestClient]:
    services = AppletServices(uuid4(), 1, UrlDatabase(url=database_url), APP, "", APP, assume_role=False)
    with TestClient(create_api(services)) as test_client:
        yield test_client


def test_status_reports_unknown_totals_for_a_load_without_dedup_rows(engine: Engine, client: TestClient):
    load_id = stage_load(engine, ["curated"])

    status = client.get("/status").json()

    assert status["load_id"] == load_id
    assert status["total_tasks"] is None
    assert status["raw_total_tasks"] is None
    assert status["duplicate_tasks_exact"] is None
    assert status["duplicate_tasks_subset"] is None
    assert status["dedup_map_uri"] is None


def test_status_reports_unique_totals_from_the_dedup_snapshot(engine: Engine, client: TestClient):
    stage_load_with_dedup(engine, MANIFEST, [], ["curated"])

    status = client.get("/status").json()

    assert status["total_tasks"] == 4_396_926
    assert status["raw_total_tasks"] == 4_969_740
    assert status["duplicate_tasks_exact"] == 333_829
    assert status["duplicate_tasks_subset"] == 238_985
    assert status["dedup_map_uri"] == DEDUP_MAP_URI


def test_sources_report_their_own_unique_counts(engine: Engine, client: TestClient):
    stage_load_with_dedup(
        engine,
        MANIFEST,
        [
            {
                "source_id": "curated",
                "status": "complete",
                "raw_task_count": 1_000,
                "unique_task_count": 800,
                "duplicate_task_count": 200,
                "exact_duplicate_count": 150,
                "subset_duplicate_count": 50,
            }
        ],
        ["curated", "declared"],
    )

    sources = {source["id"]: source for source in client.get("/sources").json()["sources"]}

    assert sources["curated"]["unique_task_count"] == 800
    assert sources["curated"]["duplicate_task_count"] == 200
    assert sources["declared"]["unique_task_count"] is None
    assert sources["declared"]["duplicate_task_count"] is None


def test_resyncing_a_load_replaces_its_dedup_rows(engine: Engine, client: TestClient):
    load_id = stage_load(engine, ["curated", "declared"])
    with engine.begin() as connection:
        load_dedup_snapshot(
            connection,
            load_id=load_id,
            totals={
                "raw_total_tasks": 12,
                "unique_total_tasks": 10,
                "total_duplicate_tasks": 2,
                "exact_duplicate_tasks": 1,
                "subset_duplicate_tasks": 1,
                "duplicate_map_uri": "s3://maps/first.parquet",
            },
            source_stats=[
                {
                    "source_id": "curated",
                    "status": "complete",
                    "raw_task_count": 12,
                    "unique_task_count": 10,
                    "duplicate_task_count": 2,
                    "exact_duplicate_count": 1,
                    "subset_duplicate_count": 1,
                }
            ],
        )
    with engine.begin() as connection:
        load_dedup_snapshot(
            connection,
            load_id=load_id,
            totals={
                "raw_total_tasks": 12,
                "unique_total_tasks": 9,
                "total_duplicate_tasks": 3,
                "exact_duplicate_tasks": 2,
                "subset_duplicate_tasks": 1,
                "duplicate_map_uri": "s3://maps/second.parquet",
            },
            source_stats=[
                {
                    "source_id": "declared",
                    "status": "complete",
                    "raw_task_count": 7,
                    "unique_task_count": 4,
                    "duplicate_task_count": 3,
                    "exact_duplicate_count": 2,
                    "subset_duplicate_count": 1,
                }
            ],
        )

    status = client.get("/status").json()
    sources = {source["id"]: source for source in client.get("/sources").json()["sources"]}
    with engine.connect() as connection:
        stored_rows = connection.execute(
            text("SELECT COUNT(*) FROM atlas_dedup_sources WHERE load_id = :load_id"), {"load_id": load_id}
        ).scalar_one()

    assert status["total_tasks"] == 9
    assert status["duplicate_tasks_exact"] == 2
    assert status["dedup_map_uri"] == "s3://maps/second.parquet"
    assert sources["declared"]["unique_task_count"] == 4
    assert sources["curated"]["unique_task_count"] is None
    assert stored_rows == 1


def test_the_snapshot_round_trips_on_a_local_sqlite_copy():
    """A local SQLite copy of the catalog runs the same statements the sync script applies."""
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        apply_dedup_schema(connection)
        load_dedup_snapshot(
            connection,
            load_id="load-1",
            totals=MANIFEST,
            source_stats=[
                {
                    "source_id": "curated",
                    "status": "complete",
                    "raw_task_count": 1_000,
                    "unique_task_count": 800,
                    "duplicate_task_count": 200,
                    "exact_duplicate_count": 150,
                    "subset_duplicate_count": 50,
                }
            ],
        )
        assert dedup_status_fields(connection, "load-1")["total_tasks"] == 4_396_926
        assert dedup_source_counts(connection, "load-1") == {
            "curated": {"unique_task_count": 800, "duplicate_task_count": 200}
        }

        load_dedup_snapshot(
            connection,
            load_id="load-1",
            totals={**MANIFEST, "unique_total_tasks": 4_396_900},
            source_stats=[],
        )
        assert dedup_status_fields(connection, "load-1")["total_tasks"] == 4_396_900
        assert dedup_source_counts(connection, "load-1") == {}
