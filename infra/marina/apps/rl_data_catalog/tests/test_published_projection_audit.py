# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A published cut stays exact while later declarations and loads move forward."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from marina.applets import validate_query
from sqlalchemy import create_engine, text

from experiments.post_training.task_curation.published_projection_audit import audit_published_projections
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from infra.marina.apps.rl_data_catalog.load import served_declaration_projection
from infra.marina.apps.rl_data_catalog.release_evidence import catalog_load_evidence
from infra.marina.apps.rl_data_catalog.server.schema import SCHEMA_SQL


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
    alignment = {"source_id": "Marin:one", "task_count": 3, "assignments": [{"subject_id": "math", "count": 3}]}
    release = {"inventory": [declaration], "sources": [alignment]}
    release_ref = seal(str(tmp_path / "curriculum.json"), release)
    for load in ("published", "in-flight"):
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
            "INSERT INTO curriculum_loads(load_id,release_id,release_uri,manifest) VALUES (:load,'release',:uri,'{}')",
            {"load": load, "uri": release_ref.uri},
        )
        query(
            "INSERT INTO curriculum_sources VALUES (:load,'Marin:one',CAST(:declaration AS JSONB),'Marin',"
            "CAST(:alignment AS JSONB))",
            {
                "load": load,
                "declaration": json.dumps(served_declaration_projection(declaration)),
                "alignment": json.dumps(alignment),
            },
        )
    query("UPDATE atlas_current SET load_id='in-flight' WHERE name='latest'", {})
    import_row = query(
        "SELECT load_id,release_id,release_uri,md5(manifest::text) AS manifest_checksum "
        "FROM curriculum_loads WHERE load_id='published'",
        {},
    )["rows"]
    checker = seal(
        str(tmp_path / "checker.json"),
        {
            "passed": True,
            "evidence_after": {
                "archives": [catalog_load_evidence(query, "published")],
                "releases": import_row,
            },
        },
    )
    postpublish = seal(
        str(tmp_path / "postpublish.json"), {"passed": True, "checker_receipt": checker.model_dump(mode="json")}
    )
    declarations = seal(str(tmp_path / "declarations.json"), {"Marin:one": declaration})
    cut = SimpleNamespace(
        release=SimpleNamespace(
            catalog_load_id="published",
            curriculum_load_id="published",
            lifecycle_schema_version=0,
            canonical=SimpleNamespace(declarations=declarations, composed_release=release_ref),
            checks=SimpleNamespace(postpublish=postpublish),
        )
    )
    try:
        yield cut, query, declaration
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        engine.dispose()


def test_inflight_rows_do_not_redefine_the_published_cut(published_cut):
    cut, query, declaration = published_cut
    query("UPDATE atlas_sources SET declaration='{}' WHERE load_id='in-flight'", {})
    query("DELETE FROM curriculum_sources WHERE load_id='in-flight'", {})
    current = {"Marin:one": {**declaration, "dataset_revision": "new"}, "Marin:intake": {"status": "Pending"}}
    result = audit_published_projections(cut, query, current, {}, "in-flight")
    assert result.findings == result.contract_gaps == ()
    assert result.pending_next_build == ("Marin:intake", "Marin:one")
    assert result.in_flight
    assert query("SELECT load_id FROM atlas_current WHERE name='latest'", {})["rows"] == [{"load_id": "in-flight"}]


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ("UPDATE atlas_sources SET declaration='{}' WHERE load_id='published'", "source_checksum"),
        ("UPDATE curriculum_sources SET alignment='{}' WHERE load_id='published'", "alignment"),
        ("DELETE FROM curriculum_sources WHERE load_id='published'", "missing"),
        (
            "UPDATE curriculum_loads SET manifest=jsonb_build_object('changed', TRUE) WHERE load_id='published'",
            "import",
        ),
    ],
)
def test_published_mutations_fail_even_with_a_newer_active_load(published_cut, mutation, expected):
    cut, query, declaration = published_cut
    query(mutation, {})
    result = audit_published_projections(cut, query, {"Marin:one": declaration}, {}, "in-flight")
    assert any(expected in finding for finding in result.findings)
    assert result.pending_next_build == ()
