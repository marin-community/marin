# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The served catalog reports verified unique task counts beside the raw ones."""

from collections.abc import Iterator
from dataclasses import dataclass
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from marina.db import UrlDatabase, engine_for
from sqlalchemy import Engine, text

from infra.marina.apps.rl_data_catalog.migrate import apply_migrations
from infra.marina.apps.rl_data_catalog.server.app import _with_dedup_counts, create_api
from infra.marina.apps.rl_data_catalog.server.atlas_v2_bridge import apply_atlas_v2_schema
from infra.marina.apps.rl_data_catalog.server.dedup import (
    DedupTotals,
    SourceDedupCounts,
    load_dedup_snapshot,
)

APP = "dedup_projection"
LOAD_ID = "load-dedup"
BASELINE_LOAD_ID = "load-dedup-baseline"
RAW_TOTAL = 4_969_740
TOTALS = DedupTotals(
    raw_total_tasks=RAW_TOTAL,
    unique_total_tasks=4_396_926,
    exact_duplicate_tasks=333_829,
    subset_duplicate_tasks=238_985,
    duplicate_map_uri="s3://marin-us-east-02a/marin/rl-data/atlas/cross_source_dedup/load/duplicate_map.parquet",
    duplicate_map_sha256="0903fc704cf3349ca9b36e4a51d0be49794240fd50c5fe880955cbc49da46132",
)


@dataclass(frozen=True)
class _Services:
    """The API reads its engine from the applet services, so the test supplies one engine."""

    engine_: Engine

    def engine(self) -> Engine:
        return self.engine_


@pytest.fixture(scope="module")
def seeded(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        apply_migrations(connection)
        apply_atlas_v2_schema(connection)
        connection.execute(
            text(
                "INSERT INTO atlas_loads (load_id, catalog_root, snapshot_id, created_at, loaded_at) "
                "VALUES (:load_id, 'file:///fixture', :snapshot_id, NOW(), NOW())"
            ),
            {"load_id": BASELINE_LOAD_ID, "snapshot_id": "snapshot-dedup"},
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
                :load_id, :main_commit_sha, :run_id, 2, 0, 0, 0, 0, :total_tasks, '[]'::jsonb, NOW()
            )
            """
            ),
            {"load_id": LOAD_ID, "main_commit_sha": "c" * 40, "run_id": str(uuid4()), "total_tasks": RAW_TOTAL},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id) "
                "VALUES (1, :load_id, :previous_load_id, :run_id)"
            ),
            {"load_id": LOAD_ID, "previous_load_id": BASELINE_LOAD_ID, "run_id": str(uuid4())},
        )
        for source_id in ("Marin:available-a", "Marin:available-b"):
            connection.execute(
                text(
                    """
                INSERT INTO atlas_v2_load_sources (load_id, source_id, status, receipts_json)
                VALUES (:load_id, :source_id, 'Available', '{}'::jsonb)
                """
                ),
                {"load_id": LOAD_ID, "source_id": source_id},
            )
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def client(seeded: Engine) -> Iterator[TestClient]:
    with TestClient(create_api(_Services(seeded))) as test_client:
        yield test_client


def snapshot(engine: Engine) -> None:
    with engine.begin() as connection:
        load_dedup_snapshot(
            connection,
            load_id=LOAD_ID,
            totals=TOTALS,
            source_stats=[
                SourceDedupCounts(
                    source_id="Marin:available-a",
                    raw_task_count=2_000,
                    unique_task_count=1_500,
                    duplicate_task_count=500,
                    exact_duplicate_count=400,
                    subset_duplicate_count=100,
                )
            ],
        )


def test_status_reports_the_unique_count_beside_the_raw_count(client: TestClient, seeded: Engine) -> None:
    before = client.get("/status").json()
    assert before["total_tasks"] == RAW_TOTAL
    assert before["duplicate_tasks_exact"] is None
    assert before["dedup_map_uri"] is None

    snapshot(seeded)

    after = client.get("/status").json()
    assert after["total_tasks"] == 4_396_926
    assert after["raw_total_tasks"] == RAW_TOTAL
    assert after["duplicate_tasks_exact"] == 333_829
    assert after["duplicate_tasks_subset"] == 238_985
    assert after["dedup_map_uri"] == TOTALS.duplicate_map_uri


def test_source_entries_carry_their_own_unique_and_duplicate_counts() -> None:
    counts = {
        "Marin:available-a": SourceDedupCounts(
            source_id="Marin:available-a",
            raw_task_count=2_000,
            unique_task_count=1_500,
            duplicate_task_count=500,
            exact_duplicate_count=400,
            subset_duplicate_count=100,
        )
    }
    payload = _with_dedup_counts(
        {"sources": [{"id": "Marin:available-a", "task_count": 2_000}, {"id": "Marin:available-b", "task_count": 7}]},
        counts,
    )

    first, second = payload["sources"]
    assert (first["unique_task_count"], first["duplicate_task_count"]) == (1_500, 500)
    # A source the snapshot does not cover reports unknown counts, never its raw count.
    assert (second["unique_task_count"], second["duplicate_task_count"]) == (None, None)
