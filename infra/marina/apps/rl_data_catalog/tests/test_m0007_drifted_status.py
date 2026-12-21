# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""m0007 admits the Drifted status on an already-installed database."""

from collections.abc import Iterator
from uuid import uuid4

import pytest
from marina.db import UrlDatabase, engine_for
from sqlalchemy import Engine, text

from infra.marina.apps.rl_data_catalog.migrate import apply_migrations

APP = "drifted_migration"

# The m0006-era registry DDL a live database already carries: status excludes Drifted.
INSTALLED_REGISTRY_DDL = """
CREATE TABLE atlas_v2_source_registry (
    source_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('Pending', 'Available', 'Excluded', 'Deprecated', 'Removed')),
    exclusion_reason TEXT,
    replacement_source_id TEXT,
    parent_source_id TEXT,
    spec_digest TEXT,
    upstream_digest TEXT,
    converter_digest TEXT,
    env_digest TEXT,
    grader_digest TEXT,
    modes_digest TEXT,
    modes_json JSONB,
    spec_commit_sha TEXT,
    on_main BOOLEAN NOT NULL DEFAULT FALSE,
    upstream_json JSONB,
    final_tasks_uri TEXT,
    final_tasks_sha256 TEXT,
    final_task_count INTEGER,
    commit_receipt_id UUID,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""


@pytest.fixture(scope="module")
def installed_engine(database_url: str) -> Iterator[Engine]:
    engine = engine_for(UrlDatabase(url=database_url), APP)
    with engine.begin() as connection:
        connection.execute(text(INSTALLED_REGISTRY_DDL))
        connection.execute(
            text(
                "INSERT INTO atlas_v2_source_registry (source_id, status) VALUES ('Marin:served', 'Available')"
            )
        )
        apply_migrations(connection)
    yield engine
    engine.dispose()


def test_m0007_widens_the_installed_status_constraint(installed_engine: Engine) -> None:
    with installed_engine.begin() as connection:
        connection.execute(
            text("UPDATE atlas_v2_source_registry SET status = 'Drifted' WHERE source_id = 'Marin:served'")
        )
        drifted = connection.execute(
            text("SELECT status FROM atlas_v2_source_registry WHERE source_id = 'Marin:served'")
        ).scalar_one()
    assert drifted == "Drifted"


def test_m0007_adds_the_drift_metadata_columns(installed_engine: Engine) -> None:
    with installed_engine.connect() as connection:
        columns = {
            (table, column)
            for table, column in connection.execute(
                text(
                    "SELECT table_name, column_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() "
                    "AND (table_name, column_name) IN ("
                    "('atlas_v2_source_registry', 'drift_json'), "
                    "('atlas_v2_load_sources', 'drift_json'), "
                    "('atlas_v2_loads', 'drifted_sources'))"
                )
            )
        }
    assert columns == {
        ("atlas_v2_source_registry", "drift_json"),
        ("atlas_v2_load_sources", "drift_json"),
        ("atlas_v2_loads", "drifted_sources"),
    }


def test_m0007_is_idempotent_on_a_migrated_database(installed_engine: Engine) -> None:
    with installed_engine.begin() as connection:
        apply_migrations(connection)
        # A second widening pass must leave exactly one status CHECK behind.
        status_checks = [
            str(row[0])
            for row in connection.execute(
                text(
                    """
                SELECT pg_get_constraintdef(c.oid)
                FROM pg_constraint c
                JOIN pg_class t ON t.oid = c.conrelid
                JOIN pg_namespace n ON n.oid = t.relnamespace
                WHERE c.contype = 'c' AND t.relname = 'atlas_v2_source_registry'
                  AND n.nspname = current_schema() AND pg_get_constraintdef(c.oid) LIKE '%status%'
                """
                )
            )
        ]
        connection.execute(
            text("INSERT INTO atlas_v2_source_registry (source_id, status) VALUES (:source_id, 'Drifted')"),
            {"source_id": f"Marin:drifted-{uuid4().hex[:8]}"},
        )
    assert len(status_checks) == 1
    assert "Drifted" in status_checks[0]
