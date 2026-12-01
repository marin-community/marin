# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A published cut stays exact while later declarations and loads move forward."""

import json
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import pytest
from marina.applets import validate_query
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError

from experiments.post_training.task_curation.published_projection_audit import audit_published_projections
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.history_staging import Query
from infra.marina.apps.rl_data_catalog.migrate import apply_migrations
from infra.marina.apps.rl_data_catalog.release_evidence import catalog_selections, verify_preservation
from infra.marina.apps.rl_data_catalog.server.load_seals import SEALED_LOAD_SQLSTATE
from infra.marina.apps.rl_data_catalog.server.schema import SCHEMA_SQL


@dataclass(frozen=True)
class PublishedFixture:
    cut: SimpleNamespace
    query: Query
    declaration: dict
    engine: Engine
    schema: str


@pytest.fixture
def published_cut(database_url, tmp_path):
    engine = create_engine(database_url)
    schema = "published_projection_" + uuid4().hex
    with engine.begin() as connection:
        connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
        connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}"')
        for statement in SCHEMA_SQL.split(";"):
            if statement.strip():
                connection.execute(text(statement))

    def query(sql, parameters):
        validate_query(sql)
        with engine.begin() as connection:
            connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}"')
            result = connection.execute(text(sql), parameters)
            return {"rows": list(map(dict, result.mappings())) if result.returns_rows else []}

    declaration = {"id": "Marin:one", "origin": "Marin", "status": "Available", "actor_census_input": None}
    for load in ("published", "in-flight", "staging"):
        query(
            "INSERT INTO atlas_loads(load_id,catalog_root,snapshot_id,created_at) VALUES (:load,'fixture',:load,NOW())",
            {"load": load},
        )
        query(
            "INSERT INTO atlas_sources(load_id,id,declaration,latest_attempt_status,diagnostics) "
            "VALUES (:load,'Marin:one',CAST(:declaration AS JSONB),'unmeasured','{}')",
            {"load": load, "declaration": json.dumps(declaration)},
        )
        query(
            "INSERT INTO curriculum_loads(load_id,release_id,release_uri,manifest) "
            "VALUES (:load,'release','fixture','{}')",
            {"load": load},
        )
        query(
            "INSERT INTO curriculum_sources VALUES (:load,'Marin:one',CAST(:declaration AS JSONB),'Marin',NULL)",
            {"load": load, "declaration": json.dumps(declaration)},
        )
    query("UPDATE atlas_current SET load_id='in-flight' WHERE name='latest'", {})
    query(
        "INSERT INTO atlas_published_releases VALUES "
        "('manifest', 'release', 'fixture', 1, 'published', 'published', '{}')",
        {},
    )
    query(
        "INSERT INTO atlas_packets VALUES ('published', 'pipeline', 'task', 'original')",
        {},
    )
    with engine.begin() as connection:
        connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}"')
        apply_migrations(connection)

    declarations = seal(str(tmp_path / "declarations.json"), {"Marin:one": declaration})
    cut = SimpleNamespace(
        release=SimpleNamespace(
            catalog_load_id="published",
            curriculum_load_id="published",
            lifecycle_schema_version=0,
            canonical=SimpleNamespace(declarations=declarations),
        )
    )
    try:
        yield PublishedFixture(cut, query, declaration, engine, schema)
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        engine.dispose()


def test_inflight_rows_do_not_redefine_the_published_cut(published_cut):
    cut, query, declaration = published_cut.cut, published_cut.query, published_cut.declaration
    query("UPDATE atlas_sources SET declaration='{}' WHERE load_id='in-flight'", {})
    query("DELETE FROM curriculum_sources WHERE load_id='in-flight'", {})
    current = {"Marin:one": {**declaration, "dataset_revision": "new"}, "Marin:intake": {"status": "Pending"}}
    result = audit_published_projections(cut, query, current, {}, "in-flight")
    assert result.findings == result.contract_gaps == ()
    assert result.pending_next_build == ("Marin:intake", "Marin:one")
    assert result.in_flight
    assert query("SELECT load_id FROM atlas_current WHERE name='latest'", {})["rows"] == [{"load_id": "in-flight"}]


@pytest.mark.parametrize(
    "mutation",
    [
        "UPDATE atlas_sources SET declaration='{}' WHERE load_id='published'",
        "UPDATE atlas_packets SET packet='changed' WHERE load_id='published'",
        "UPDATE atlas_packets SET load_id='staging' WHERE load_id='published'",
        "INSERT INTO atlas_packets VALUES ('published', 'pipeline', 'new', 'new')",
        "DELETE FROM curriculum_sources WHERE load_id='published'",
        "UPDATE curriculum_loads SET manifest=jsonb_build_object('changed', TRUE) WHERE load_id='published'",
        "TRUNCATE atlas_packets",
        "UPDATE atlas_load_seals SET sealed=FALSE WHERE load_id='published'",
    ],
)
def test_postgres_rejects_published_mutations(published_cut, mutation):
    with pytest.raises(DBAPIError) as error:
        published_cut.query(mutation, {})
    assert error.value.orig.args[0]["C"] == SEALED_LOAD_SQLSTATE


def test_sealing_a_load_fences_older_writer_snapshots(published_cut):
    query = published_cut.query
    query("INSERT INTO atlas_packets VALUES ('staging', 'pipeline', 'task', 'draft')", {})
    with published_cut.engine.connect().execution_options(isolation_level="REPEATABLE READ") as writer:
        writer.exec_driver_sql(f'SET LOCAL search_path TO "{published_cut.schema}"')
        assert writer.exec_driver_sql("SELECT packet FROM atlas_packets WHERE load_id='staging'").scalar() == "draft"
        query(
            "INSERT INTO atlas_published_releases VALUES "
            "('new-manifest', 'next', 'fixture', 2, 'staging', 'staging', '{}')",
            {},
        )
        with pytest.raises(DBAPIError) as error:
            writer.exec_driver_sql("UPDATE atlas_packets SET packet='changed' WHERE load_id='staging'")
        assert error.value.orig.args[0]["C"] == "40001"
    with pytest.raises(DBAPIError) as error:
        query("UPDATE atlas_packets SET packet='changed' WHERE load_id='staging'", {})
    assert error.value.orig.args[0]["C"] == SEALED_LOAD_SQLSTATE


def test_release_selection_preservation(published_cut):
    query = published_cut.query
    before = catalog_selections(query)
    query("UPDATE atlas_current SET load_id='staging' WHERE name='latest'", {})
    after = catalog_selections(query)
    with pytest.raises(ValueError):
        verify_preservation(before, after)
    verify_preservation(before, after, refresh_snapshot="staging")


def test_later_app_release_skips_applied_migrations(published_cut):
    before = published_cut.query("SELECT * FROM schema_migrations ORDER BY name", {})["rows"]
    assert [row["name"] for row in before] == ["m0001_baseline", "m0002_publication_integrity"]
    with published_cut.engine.begin() as connection:
        connection.exec_driver_sql(f'SET LOCAL search_path TO "{published_cut.schema}"')
        apply_migrations(connection)
    assert published_cut.query("SELECT * FROM schema_migrations ORDER BY name", {})["rows"] == before


def test_selecting_an_identity_measurement_freezes_its_reviews(published_cut):
    query = published_cut.query
    insert_review = (
        "INSERT INTO atlas_identity_measurement_reviews VALUES ('published', :measurement, 'left', :right, '{}') "
        "ON CONFLICT DO NOTHING"
    )
    for measurement in ("first", "second"):
        query(
            "INSERT INTO atlas_identity_measurements (load_id, measurement_id, metadata) "
            "VALUES ('published', :measurement, '{}')",
            {"measurement": measurement},
        )
        query(insert_review, {"measurement": measurement, "right": "right"})
        query(
            "INSERT INTO atlas_identity_measurement_current VALUES ('published', :measurement) "
            "ON CONFLICT (load_id) DO UPDATE SET measurement_id=EXCLUDED.measurement_id",
            {"measurement": measurement},
        )
    query(insert_review, {"measurement": "first", "right": "right"})
    with pytest.raises(DBAPIError) as error:
        query(insert_review, {"measurement": "first", "right": "additional"})
    assert error.value.orig.args[0]["C"] == SEALED_LOAD_SQLSTATE


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO atlas_published_releases VALUES "
        "('broken', 'broken', 'fixture', 2, 'missing', 'published', '{}')",
        "INSERT INTO atlas_publication_current VALUES ('fixture', 'missing')",
        "INSERT INTO atlas_identity_measurement_current VALUES ('published', 'missing')",
    ],
)
def test_release_pointers_require_existing_targets(published_cut, statement):
    with pytest.raises(DBAPIError) as error:
        published_cut.query(statement, {})
    assert error.value.orig.args[0]["C"] == "23503"
