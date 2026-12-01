# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A published cut stays exact while later declarations and loads move forward."""

import json
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import pytest
from click.testing import CliRunner
from marina.applets import validate_query
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError

from experiments.post_training.task_curation.published_projection_audit import audit_published_projections
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.history_staging import Query
from infra.marina.apps.rl_data_catalog import load_reviews
from infra.marina.apps.rl_data_catalog.migrate import apply_migrations
from infra.marina.apps.rl_data_catalog.migrations.m0001_baseline import SCHEMA_SQL
from infra.marina.apps.rl_data_catalog.release_evidence import (
    catalog_selections,
    seal_release_selection,
    verify_selection_preservation,
)
from infra.marina.apps.rl_data_catalog.server.load_seals import SEALED_LOAD_SQLSTATE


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
    query("INSERT INTO atlas_review_batches VALUES ('published','pipeline','batch','{}',1)", {})
    query("INSERT INTO atlas_review_batch_chunks VALUES ('published','pipeline','batch',0,'evidence')", {})
    query("INSERT INTO atlas_review_batch_tasks VALUES ('published','pipeline','task','batch')", {})
    query("INSERT INTO atlas_raw_reviews VALUES ('published','pipeline','task','{}',NULL)", {})
    query("INSERT INTO curriculum_tasks VALUES ('published','Marin:one','task','hash','done','description','{}')", {})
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
        "UPDATE atlas_raw_reviews SET record='{}' WHERE load_id='published'",
        "DELETE FROM curriculum_tasks WHERE load_id='published'",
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
    query("UPDATE atlas_current SET load_id='staging' WHERE name='latest'", {})
    query("UPDATE curriculum_current SET load_id='staging' WHERE name='latest'", {})
    publication = (
        "INSERT INTO atlas_published_releases VALUES "
        "('new-manifest', 'next', 'fixture', 2, 'staging', 'staging', '{}')"
    )
    with pytest.raises(DBAPIError) as error:
        query(publication, {})
    assert error.value.orig.args[0]["C"] == SEALED_LOAD_SQLSTATE
    with published_cut.engine.connect().execution_options(isolation_level="REPEATABLE READ") as writer:
        writer.exec_driver_sql(f'SET LOCAL search_path TO "{published_cut.schema}"')
        assert writer.exec_driver_sql("SELECT packet FROM atlas_packets WHERE load_id='staging'").scalar() == "draft"
        seal_release_selection(query, catalog_selections(query))
        with pytest.raises(DBAPIError) as error:
            writer.exec_driver_sql("UPDATE atlas_packets SET packet='changed' WHERE load_id='staging'")
        assert error.value.orig.args[0]["C"] == "40001"
    with pytest.raises(DBAPIError) as error:
        query("UPDATE atlas_packets SET packet='changed' WHERE load_id='staging'", {})
    assert error.value.orig.args[0]["C"] == SEALED_LOAD_SQLSTATE
    query(publication, {})


def test_release_selection_preservation(published_cut):
    query = published_cut.query
    before = catalog_selections(query)
    query("UPDATE atlas_current SET load_id='staging' WHERE name='latest'", {})
    after = catalog_selections(query)
    with pytest.raises(ValueError):
        verify_selection_preservation(before, after)
    verify_selection_preservation(before, after, refresh_snapshot="staging")


def test_retention_prunes_payloads_and_preserves_publication_records(published_cut):
    query = published_cut.query
    prune = "SELECT atlas_prune_load(:kind,'published','{\"uri\":\"s3://release/atlas.dump\"}') AS status"
    query("INSERT INTO atlas_packets VALUES ('staging','pipeline','task','other load')", {})
    for kind, table in (("catalog", "atlas_packets"), ("curriculum", "curriculum_tasks")):
        parameters = {"kind": kind}
        assert query("SELECT atlas_retention_status(:kind,'published') AS status", parameters)["rows"] == [
            {"status": "eligible"}
        ]
        assert query(prune, parameters)["rows"] == [{"status": "pruned"}]
        assert query(f"SELECT load_id FROM {table} WHERE load_id='published'", {})["rows"] == []
        assert query(prune, parameters)["rows"] == [{"status": "archived"}]
    assert query("SELECT 1 FROM atlas_review_batch_chunks WHERE load_id='published'", {})["rows"] == []
    assert query("SELECT 1 FROM atlas_raw_reviews WHERE load_id='published'", {})["rows"] == []
    assert query("SELECT packet FROM atlas_packets WHERE load_id='staging'", {})["rows"] == [{"packet": "other load"}]
    assert query("SELECT manifest_sha256 FROM atlas_published_releases", {})["rows"] == [{"manifest_sha256": "manifest"}]
    assert query("SELECT load_id FROM atlas_loads WHERE load_id='published'", {})["rows"] == [{"load_id": "published"}]
    with pytest.raises(DBAPIError, match="has been archived"):
        query("UPDATE curriculum_current SET previous_load_id='published'", {})
    with pytest.raises(DBAPIError, match="has been archived"):
        query("INSERT INTO atlas_publication_current VALUES ('fixture','manifest')", {})


@pytest.mark.parametrize(
    ("kind", "pin", "reason"),
    [
        ("catalog", "UPDATE atlas_current SET load_id='published'", "selected"),
        ("curriculum", "UPDATE curriculum_current SET previous_load_id='published'", "selected"),
        ("catalog", "INSERT INTO atlas_publication_current VALUES ('fixture','manifest')", "current publication"),
        (
            "catalog",
            "INSERT INTO atlas_audit_samples VALUES "
            "('sample','source','pipeline','published','random','seed',1,'{}','user')",
            "audit samples",
        ),
    ],
)
def test_retention_refuses_loads_still_in_use(published_cut, kind, pin, reason):
    query = published_cut.query
    query(pin, {})
    parameters = {"kind": kind}
    assert query("SELECT atlas_retention_status(:kind,'published') AS status", parameters)["rows"] == [
        {"status": reason}
    ]
    with pytest.raises(DBAPIError, match=reason):
        query("SELECT atlas_prune_load(:kind,'published','{}')", parameters)
    assert query("SELECT 1 FROM atlas_pruned_loads", {})["rows"] == []


def test_retention_fences_older_selection_transactions(published_cut):
    with published_cut.engine.connect().execution_options(isolation_level="REPEATABLE READ") as writer:
        writer.exec_driver_sql(f'SET LOCAL search_path TO "{published_cut.schema}"')
        writer.exec_driver_sql("SELECT 1 FROM atlas_load_seals WHERE load_id='published'")
        published_cut.query("SELECT atlas_prune_load('catalog','published','{}')", {})
        with pytest.raises(DBAPIError) as error:
            writer.exec_driver_sql("UPDATE atlas_current SET load_id='published'")
        assert error.value.orig.args[0]["C"] == "40001"


def test_migration_runner_skips_applied_upgrades(published_cut):
    before = published_cut.query("SELECT * FROM schema_migrations ORDER BY name", {})["rows"]
    assert before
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


def test_review_loader_rejects_a_sealed_target_before_reading_artifacts(published_cut, tmp_path, monkeypatch):
    monkeypatch.setattr(load_reviews, "applet_query", lambda *_args: published_cut.query)
    monkeypatch.setattr(load_reviews, "configure_coreweave_s3", lambda: pytest.fail("attempted artifact access"))
    receipt = tmp_path / "review-receipt.json"
    result = CliRunner().invoke(
        load_reviews.main,
        [
            "--artifact",
            str(tmp_path / "absent-review.json"),
            "0" * 64,
            "--source-id",
            "Marin:one",
            "--load-id",
            "published",
            "--app-id",
            "fixture",
            "--receipt",
            str(receipt),
        ],
    )
    assert result.exit_code == 1
    assert not receipt.exists()
