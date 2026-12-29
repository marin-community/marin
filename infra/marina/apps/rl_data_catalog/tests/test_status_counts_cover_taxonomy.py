# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Every taxonomy status carries an integer count on every endpoint the status page reads."""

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
    v2_status_counts,
)
from infra.marina.apps.rl_data_catalog.server.typed_status import SourceStatus

APP = "status_counts_atlas"
LOAD_ID = "load-status-counts"
BASELINE_LOAD_ID = "load-status-counts-baseline"
MAIN_COMMIT = "c" * 40
RUN_ID = str(uuid4())
TAXONOMY_STATUSES = frozenset(status.value for status in SourceStatus)
"""The status set the app counts, which is what these assertions cover.

Read from the app's own taxonomy module: a runtime whose installed finestore
predates this branch's status taxonomy still serves the complete status set.
"""
EXPECTED_COUNTS = {
    "Available": 2,
    "Drifted": 1,
    "Pending": 3,
    "Excluded": 4,
    "Deprecated": 1,
    "Removed": 0,
}
"""The seeded load's counters; ``Removed`` has no load-row column and must read as 0."""

LOAD_SOURCES = (
    ("Marin:available-a", "Available"),
    ("Marin:available-b", "Available"),
    ("Marin:drifted", "Drifted"),
    ("Marin:pending-a", "Pending"),
    ("Marin:pending-b", "Pending"),
    ("Marin:pending-c", "Pending"),
    ("Marin:excluded-a", "Excluded"),
    ("Marin:excluded-b", "Excluded"),
    ("Marin:excluded-c", "Excluded"),
    ("Marin:excluded-d", "Excluded"),
    ("Marin:deprecated", "Deprecated"),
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
            {"load_id": BASELINE_LOAD_ID, "snapshot_id": "snapshot-status-counts"},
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
                :load_id, :main_commit_sha, :run_id, 2, 1, 3, 4, 1, 120, '[]'::jsonb, NOW()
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
        for source_id, status in LOAD_SOURCES:
            connection.execute(
                text(
                    """
                INSERT INTO atlas_v2_load_sources (load_id, source_id, status, receipts_json)
                VALUES (:load_id, :source_id, :status, '{}'::jsonb)
                """
                ),
                {"load_id": LOAD_ID, "source_id": source_id, "status": status},
            )
    yield engine
    engine.dispose()


def _assert_covers_taxonomy(counts: dict[str, int]) -> None:
    assert set(counts) == TAXONOMY_STATUSES
    assert all(type(count) is int for count in counts.values())
    assert counts == EXPECTED_COUNTS


def test_status_endpoint_counts_every_taxonomy_status(seeded: Engine) -> None:
    client = TestClient(create_api(_Services(seeded)))

    _assert_covers_taxonomy(client.get("/status").json()["status_counts"])


def test_source_statuses_counts_every_taxonomy_status(seeded: Engine) -> None:
    client = TestClient(create_api(_Services(seeded)))

    _assert_covers_taxonomy(client.get("/source-statuses").json()["counts"])


def test_v2_status_counts_reads_a_status_the_load_row_omits_as_zero(seeded: Engine) -> None:
    with seeded.connect() as connection:
        load = (
            connection.execute(text("SELECT l.* FROM atlas_v2_loads l WHERE load_id = :load_id"), {"load_id": LOAD_ID})
            .mappings()
            .one()
        )

    assert "removed_sources" not in load

    _assert_covers_taxonomy(v2_status_counts(dict(load)))


def test_sources_payload_counts_every_taxonomy_status(seeded: Engine) -> None:
    with seeded.connect() as connection:
        load = (
            connection.execute(text("SELECT l.* FROM atlas_v2_loads l WHERE load_id = :load_id"), {"load_id": LOAD_ID})
            .mappings()
            .one()
        )
        payload = overlay_v2_sources_payload(connection, dict(load), {"sources": []})

    _assert_covers_taxonomy(payload["counts"])
