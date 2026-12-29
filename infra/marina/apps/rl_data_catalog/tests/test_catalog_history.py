# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing page's release history, first-available dates and revision counts."""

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
EMPTY_LOAD = "load-history-empty"
V2_LOAD = "load-history-v2"
V2_SECOND_LOAD = "load-history-v2-2"
V2_EVAL_LOAD = "load-history-v2-eval"
UNRELEASED_LOAD = "load-history-v2-unreleased"
UNRELEASED_AVAILABLE_LOAD = "load-history-v2-unreleased-available"


@dataclass(frozen=True)
class _Services:
    engine_: Engine

    def engine(self) -> Engine:
        return self.engine_


def insert_legacy_load(connection, load_id: str, created_at: str, sources: list[dict]) -> None:
    """Freeze one legacy load with per-source declarations and lifecycle rows."""
    connection.execute(
        text(
            "INSERT INTO atlas_loads (load_id, catalog_root, snapshot_id, created_at, loaded_at) "
            "VALUES (:load_id, 'file:///fixture', :snapshot_id, :created_at, :created_at)"
        ),
        {"load_id": load_id, "snapshot_id": f"snapshot-{load_id}", "created_at": created_at},
    )
    for source in sources:
        declaration = {
            "id": source["id"],
            "status": source["status"],
            "intended_use": source["use"],
            "dataset_revision": source["revision"],
            "within_source_dedup": {"unique_count": source["tasks"]},
        }
        connection.execute(
            text(
                "INSERT INTO atlas_sources (load_id, id, declaration, latest_attempt_status, diagnostics) "
                "VALUES (:load_id, :id, CAST(:declaration AS JSONB), 'skipped', '[]'::jsonb)"
            ),
            {"load_id": load_id, "id": source["id"], "declaration": json.dumps(declaration)},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_source_lifecycle (load_id, id, status, stage, record) "
                "VALUES (:load_id, :id, :status, :stage, CAST(:record AS JSONB))"
            ),
            {
                "load_id": load_id,
                "id": source["id"],
                "status": source["status"],
                "stage": "Intake queued" if source["status"] == "Pending" else None,
                "record": json.dumps({"intended_use": source["use"]}),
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
            [
                {"id": "Marin:first", "status": "Available", "use": "train", "revision": "aaa", "tasks": 120},
                {"id": "Marin:pending", "status": "Pending", "use": "eval", "revision": "", "tasks": 40},
            ],
        )
        insert_legacy_load(
            connection,
            SECOND_LOAD,
            "2026-11-15T00:00:00+00:00",
            [
                {"id": "Marin:first", "status": "Available", "use": "train", "revision": "bbb", "tasks": 120},
                {"id": "Marin:eval", "status": "Available", "use": "eval", "revision": "ccc", "tasks": 30},
                {"id": "Marin:gone", "status": "Excluded", "use": "train", "revision": "", "tasks": 7},
            ],
        )
        insert_legacy_load(connection, EMPTY_LOAD, "2026-11-20T00:00:00+00:00", [])
        connection.execute(
            text("UPDATE atlas_current SET load_id = :load_id WHERE name = 'latest'"), {"load_id": SECOND_LOAD}
        )
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def client(seeded: Engine) -> Iterator[TestClient]:
    with TestClient(create_api(_Services(seeded))) as test_client:
        yield test_client


def test_legacy_releases_report_totals_and_split(client: TestClient) -> None:
    payload = client.get("/catalog-history").json()
    assert payload["basis"] == "atlas_loads"
    # A load whose frozen source rows were pruned reports no release at all.
    assert [release["load_id"] for release in payload["releases"]] == [FIRST_LOAD, SECOND_LOAD]
    first, second = payload["releases"]
    assert first["released_at"] == "2026-11-01T00:00:00+00:00"
    assert (first["available_sources"], first["pending_sources"], first["train_tasks"]) == (1, 1, 120)
    # An Excluded source admits nothing even though its row carries a population.
    assert (second["available_sources"], second["excluded_sources"]) == (2, 1)
    assert (second["train_tasks"], second["eval_tasks"], second["total_tasks"]) == (120, 30, 150)


def test_legacy_first_available_and_revisions(client: TestClient) -> None:
    payload = client.get("/catalog-history").json()
    assert payload["first_available"] == [
        {"source_id": "Marin:eval", "first_available": "2026-11-15"},
        {"source_id": "Marin:first", "first_available": "2026-11-01"},
    ]
    assert payload["revision_histogram"] == [
        {"revisions": 1, "sources": 3},
        {"revisions": 2, "sources": 1},
    ]
    assert "revision_top" not in payload
    assert payload["recent_changes"] == []


def release_load(connection, load_id: str) -> None:
    """Record the receipt the release pipeline writes when it flips a load live."""
    connection.execute(
        text(
            "INSERT INTO atlas_v2_release_receipts (receipt_id, load_id, stage, status, stage_commit_sha, "
            "input_pin, output_ref) VALUES (:receipt_id, :load_id, 'flip_live', 'valid', :sha, '{}'::jsonb, "
            "'{}'::jsonb)"
        ),
        {"receipt_id": str(uuid4()), "load_id": load_id, "sha": "c" * 40},
    )


def test_v2_releases_extend_the_legacy_history(client: TestClient, seeded: Engine) -> None:
    with seeded.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_v2_loads (load_id, main_commit_sha, run_id, available_sources, drifted_sources, "
                "pending_sources, excluded_sources, deprecated_sources, total_tasks, open_action_items_json, "
                "created_at) VALUES (:load_id, :sha, :run_id, 1, 1, 0, 0, 0, 500, '[]'::jsonb, "
                "'2026-12-01T00:00:00+00:00')"
            ),
            {"load_id": V2_LOAD, "sha": "d" * 40, "run_id": str(uuid4())},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_load_sources (load_id, source_id, status, final_task_count, intended_use, "
                "receipts_json) VALUES (:load_id, 'Marin:first', 'Available', 500, NULL, '{}'::jsonb)"
            ),
            {"load_id": V2_LOAD},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_load_sources (load_id, source_id, status, final_task_count, intended_use, "
                "receipts_json) VALUES (:load_id, 'Marin:drifted', 'Drifted', 70, 'train', '{}'::jsonb)"
            ),
            {"load_id": V2_LOAD},
        )
        release_load(connection, V2_LOAD)
        connection.execute(
            text(
                "INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id) "
                "VALUES (1, :load_id, :previous_load_id, :run_id)"
            ),
            {"load_id": V2_LOAD, "previous_load_id": SECOND_LOAD, "run_id": str(uuid4())},
        )

    payload = client.get("/catalog-history").json()
    assert payload["basis"] == "atlas_v2_loads"
    # The curve keeps the retained legacy releases and appends every released v2 load.
    assert [release["load_id"] for release in payload["releases"]] == [FIRST_LOAD, SECOND_LOAD, V2_LOAD]
    assert payload["releases"][-1] == (
        {
            "load_id": V2_LOAD,
            "released_at": "2026-12-01T00:00:00+00:00",
            "available_sources": 1,
            "pending_sources": 0,
            "excluded_sources": 0,
            "deprecated_sources": 0,
            "drifted_sources": 1,
            "train_tasks": 500,
            "eval_tasks": 0,
            "total_tasks": 500,
            "drift_reason": None,
            "drift_detected_at": None,
        }
    )
    # The load row states no use, so the served declaration supplies it; the
    # merged first-available list keeps the earliest release per source.
    assert payload["first_available"] == [
        {"source_id": "Marin:eval", "first_available": "2026-11-15"},
        {"source_id": "Marin:first", "first_available": "2026-11-01"},
    ]
    assert payload["revision_histogram"] == []


def test_unreleased_v2_loads_stay_out_of_the_history(client: TestClient, seeded: Engine) -> None:
    """A load row exists before the release flip; only the flip makes it a release."""
    with seeded.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_v2_loads (load_id, main_commit_sha, run_id, available_sources, drifted_sources, "
                "pending_sources, excluded_sources, deprecated_sources, total_tasks, open_action_items_json, "
                "created_at) VALUES (:load_id, :sha, :run_id, 40, 80, 2, 4, 0, 100, '[]'::jsonb, "
                "'2026-12-01T12:00:00+00:00')"
            ),
            {"load_id": UNRELEASED_LOAD, "sha": "f" * 40, "run_id": str(uuid4())},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_load_sources (load_id, source_id, status, final_task_count, intended_use, "
                "receipts_json) VALUES (:load_id, 'Marin:first', 'Pending', NULL, NULL, '{}'::jsonb)"
            ),
            {"load_id": UNRELEASED_LOAD},
        )

    payload = client.get("/catalog-history").json()
    assert UNRELEASED_LOAD not in [release["load_id"] for release in payload["releases"]]


def test_v2_revision_counts_follow_published_pins(client: TestClient, seeded: Engine) -> None:
    with seeded.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_v2_loads (load_id, main_commit_sha, run_id, available_sources, drifted_sources, "
                "pending_sources, excluded_sources, deprecated_sources, total_tasks, open_action_items_json, "
                "created_at) VALUES (:load_id, :sha, :run_id, 2, 0, 0, 0, 0, 730, '[]'::jsonb, "
                "'2026-12-02T00:00:00+00:00')"
            ),
            {"load_id": V2_SECOND_LOAD, "sha": "e" * 40, "run_id": str(uuid4())},
        )
        receipts = [
            ("Marin:first", "archive", "valid", {"resolved_revision": "rev-a"}),
            ("Marin:first", "archive", "revoked", {"resolved_revision": "rev-b"}),
            ("Marin:first", "commit_db", "valid", {"final_tasks_sha256": "hash-1"}),
            ("Marin:first", "commit_db", "revoked", {"final_tasks_sha256": "hash-2"}),
            ("Marin:second", "archive", "valid", {"resolved_revision": "rev-a"}),
        ]
        for source_id, stage, status, output in receipts:
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_stage_receipts (receipt_id, source_id, stage, status, stage_commit_sha, "
                    "input_pin, output_ref) VALUES (:receipt_id, :source_id, :stage, :status, :sha, '{}'::jsonb, "
                    "CAST(:output AS JSONB))"
                ),
                {
                    "receipt_id": str(uuid4()),
                    "source_id": source_id,
                    "stage": stage,
                    "status": status,
                    "sha": "a" * 40,
                    "output": json.dumps(output),
                },
            )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_load_sources (load_id, source_id, status, final_task_count, intended_use, "
                "receipts_json, drift_json) VALUES (:load_id, 'Marin:second', 'Available', 250, 'eval', '{}'::jsonb, "
                "NULL)"
            ),
            {"load_id": V2_SECOND_LOAD},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_load_sources (load_id, source_id, status, final_task_count, intended_use, "
                "receipts_json, drift_json) VALUES (:load_id, 'Marin:first', 'Available', 480, 'train', '{}'::jsonb, "
                "NULL)"
            ),
            {"load_id": V2_SECOND_LOAD},
        )
        release_load(connection, V2_SECOND_LOAD)

    payload = client.get("/catalog-history").json()
    assert payload["revision_histogram"] == [
        {"revisions": 1, "sources": 1},
        {"revisions": 4, "sources": 1},
    ]
    # Only sources an earlier release already carried report a change. The
    # release before this one froze no use for the source, so the newly declared
    # use is part of the change even though one side is empty.
    assert payload["recent_changes"] == [
        {
            "source_id": "Marin:first",
            "released_at": "2026-12-02T00:00:00+00:00",
            "change": "Tasks 500 → 480 · Use none → train",
        }
    ]
    # Every released load keeps its own split; the v2 loads carry the eval task.
    assert [release["eval_tasks"] for release in payload["releases"]] == [0, 30, 0, 250]


def test_a_later_declared_use_does_not_rewrite_an_earlier_release_split(client: TestClient, seeded: Engine) -> None:
    """The frozen release keeps its own use; the current declaration only fills gaps."""
    with seeded.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_v2_loads (load_id, main_commit_sha, run_id, available_sources, drifted_sources, "
                "pending_sources, excluded_sources, deprecated_sources, total_tasks, open_action_items_json, "
                "created_at) VALUES (:load_id, :sha, :run_id, 1, 0, 0, 0, 0, 40, '[]'::jsonb, "
                "'2026-12-03T00:00:00+00:00')"
            ),
            {"load_id": V2_EVAL_LOAD, "sha": "b" * 40, "run_id": str(uuid4())},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_load_sources (load_id, source_id, status, final_task_count, intended_use, "
                "receipts_json) VALUES (:load_id, 'Marin:first', 'Available', 40, 'eval', '{}'::jsonb)"
            ),
            {"load_id": V2_EVAL_LOAD},
        )
        release_load(connection, V2_EVAL_LOAD)

    payload = client.get("/catalog-history").json()
    # The selected legacy catalog still declares Marin:first as train; the
    # release froze it as eval, and that release's own split keeps it there.
    assert payload["releases"][-1]["released_at"] == "2026-12-03T00:00:00+00:00"
    assert (payload["releases"][-1]["train_tasks"], payload["releases"][-1]["eval_tasks"]) == (0, 40)


def test_an_unflipped_load_does_not_set_a_first_available_date(client: TestClient, seeded: Engine) -> None:
    """A staged load served nothing, so its Available rows claim no release date."""
    before = client.get("/catalog-history").json()["first_available"]
    with seeded.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_v2_loads (load_id, main_commit_sha, run_id, available_sources, drifted_sources, "
                "pending_sources, excluded_sources, deprecated_sources, total_tasks, open_action_items_json, "
                "created_at) VALUES (:load_id, :sha, :run_id, 1, 0, 0, 0, 0, 90, '[]'::jsonb, "
                "'2026-11-01T00:00:00+00:00')"
            ),
            {"load_id": UNRELEASED_AVAILABLE_LOAD, "sha": "9" * 40, "run_id": str(uuid4())},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_load_sources (load_id, source_id, status, final_task_count, intended_use, "
                "receipts_json) VALUES (:load_id, 'Marin:staged', 'Available', 90, 'train', '{}'::jsonb)"
            ),
            {"load_id": UNRELEASED_AVAILABLE_LOAD},
        )

    payload = client.get("/catalog-history").json()
    assert payload["first_available"] == before
    assert "Marin:staged" not in [entry["source_id"] for entry in payload["first_available"]]
