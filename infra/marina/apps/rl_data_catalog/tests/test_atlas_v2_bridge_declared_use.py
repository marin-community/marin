# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Atlas v2 bridge serving a source's declared use and tags."""

import json
from collections.abc import Iterator
from uuid import uuid4

import pytest
from marina.db import UrlDatabase, engine_for
from rl_data_catalog.migrate import apply_migrations
from rl_data_catalog.migrations import m0009_source_declaration
from rl_data_catalog.server.atlas_v2_bridge import (
    active_v2_load,
    apply_atlas_v2_schema,
    overlay_v2_source_statuses,
    overlay_v2_sources_payload,
    v2_source_response,
)
from sqlalchemy import Engine, text

APP = "atlas_v2_declared_use"
LEGACY_APP = "atlas_v2_declared_use_migration"
LOAD_ID = "load-declared-use"
MAIN_COMMIT = "c" * 40
RUN_ID = str(uuid4())

DECLARED_EVAL = "Evalchemy:declared-eval"
UNDECLARED = "TaskTrove:undeclared"
CHILD = "TaskTrove:declared-eval-subset"
DECLARED_TAGS = ["eval", "benchmark", "source:evalchemy", "single-turn"]


def _insert_source(connection, source_id: str, intended_use: str | None, declared_tags: list[str] | None) -> None:
    connection.execute(
        text(
            """
            INSERT INTO atlas_v2_load_sources (
                load_id, source_id, status, final_tasks_uri, final_tasks_sha256, final_task_count,
                receipts_json, drift_json, intended_use, declared_tags_json
            ) VALUES (
                :load_id, :source_id, 'Available', :final_tasks_uri, :final_tasks_sha256, 12,
                CAST(:receipts_json AS jsonb), NULL, :intended_use, CAST(:declared_tags_json AS jsonb)
            )
            """
        ),
        {
            "load_id": LOAD_ID,
            "source_id": source_id,
            "final_tasks_uri": f"file:///fixture/{source_id}/tasks.parquet",
            "final_tasks_sha256": "d" * 64,
            "receipts_json": json.dumps({}),
            "intended_use": intended_use,
            "declared_tags_json": json.dumps(declared_tags) if declared_tags is not None else None,
        },
    )


@pytest.fixture(scope="module")
def declared_use_engine(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        apply_migrations(connection)
        apply_atlas_v2_schema(connection)
        connection.execute(
            text(
                """
            INSERT INTO atlas_v2_loads (
                load_id, main_commit_sha, run_id, available_sources, drifted_sources, pending_sources,
                excluded_sources, deprecated_sources, total_tasks, open_action_items_json, created_at
            ) VALUES (
                :load_id, :main_commit_sha, :run_id, 2, 0, 0, 0, 0, 36, '[]'::jsonb, NOW()
            )
            """
            ),
            {"load_id": LOAD_ID, "main_commit_sha": MAIN_COMMIT, "run_id": RUN_ID},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id) "
                "VALUES (1, :load_id, NULL, :run_id)"
            ),
            {"load_id": LOAD_ID, "run_id": RUN_ID},
        )
        _insert_source(connection, DECLARED_EVAL, "eval", DECLARED_TAGS)
        _insert_source(connection, UNDECLARED, None, None)
        _insert_source(connection, CHILD, "eval", None)
        connection.execute(
            text(
                "INSERT INTO atlas_v2_source_registry (source_id, status, parent_source_id) VALUES "
                "(:eval, 'Available', NULL), (:undeclared, 'Available', NULL), (:child, 'Available', :eval)"
            ),
            {"eval": DECLARED_EVAL, "undeclared": UNDECLARED, "child": CHILD},
        )
    yield engine
    engine.dispose()


def test_an_eval_declared_source_serves_eval_and_its_declared_tags(declared_use_engine: Engine) -> None:
    with declared_use_engine.connect() as connection:
        load = active_v2_load(connection)
        assert load is not None
        payload = overlay_v2_sources_payload(connection, load, {"sources": []})
        statuses = overlay_v2_source_statuses(connection, load, [])
        detail = v2_source_response(connection, load, DECLARED_EVAL)
    rows = {row["id"]: row for row in payload["sources"]}

    declared_row = rows[DECLARED_EVAL]
    assert declared_row["intended_use"] == "eval"
    assert declared_row["is_benchmark"] is True
    assert declared_row["tags"] == sorted({*DECLARED_TAGS, "atlas-v2"})
    assert declared_row["parent_source_id"] is None
    assert detail is not None
    assert detail["declaration"]["intended_use"] == "eval"

    # The registry's hierarchy rides on every served row: a subset child names
    # its top-level parent, so the dashboard can fold its tasks and count 484
    # top-level Available sources instead of the 520 served rows.
    assert rows[CHILD]["parent_source_id"] == DECLARED_EVAL
    assert rows[UNDECLARED]["parent_source_id"] is None

    declared_status = next(record for record in statuses if record["id"] == DECLARED_EVAL)
    assert declared_status["intended_use"] == "eval"
    assert declared_status["tags"] == sorted({*DECLARED_TAGS, "atlas-v2"})
    assert declared_status["parent_source_id"] is None
    child_status = next(record for record in statuses if record["id"] == CHILD)
    assert child_status["parent_source_id"] == DECLARED_EVAL

    # A source that declares no use is served as Eval: the landing page has two
    # uses only, so its totals split into Train plus Eval with no third category.
    undeclared_row = rows[UNDECLARED]
    assert undeclared_row["intended_use"] == "eval"
    assert undeclared_row["is_benchmark"] is False
    assert undeclared_row["tags"] == ["atlas-v2"]
    undeclared_status = next(record for record in statuses if record["id"] == UNDECLARED)
    assert undeclared_status["intended_use"] == "eval"


def _load_source_columns(connection) -> set[str]:
    return {
        str(row[0])
        for row in connection.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = 'atlas_v2_load_sources'"
            )
        )
    }


def test_migration_adds_the_declaration_columns_to_an_existing_load_sources_table(
    database_url: str,
) -> None:
    engine = engine_for(UrlDatabase(url=database_url), LEGACY_APP)
    try:
        with engine.begin() as connection:
            apply_atlas_v2_schema(connection)
            connection.execute(text("ALTER TABLE atlas_v2_load_sources DROP COLUMN intended_use"))
            connection.execute(text("ALTER TABLE atlas_v2_load_sources DROP COLUMN declared_tags_json"))
            m0009_source_declaration.upgrade(connection)
            m0009_source_declaration.upgrade(connection)
            columns = _load_source_columns(connection)
    finally:
        engine.dispose()
    assert {"intended_use", "declared_tags_json"} <= columns
