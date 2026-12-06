# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The released package must serve staged evidence it was never taught about.

The v45 outage: a catalog load staged typed lifecycle rows whose decontamination
receipts carried ``ruled_dropped_tasks`` (added after v45 was frozen), and the
released factory rejected the field with ``extra_forbidden`` — every
``/sources`` request answered 500. These tests pin the regression from both
sides: the maintained factory serves the new evidence, and a frozen old model
without the field reproduces the exact rejection the hosted revision showed.
"""

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from finestore.rl.curation import CurationCatalog, LexicalContaminationEvidence
from finestore.rl.lifecycle import LifecycleRow
from finestore.rl.status_taxonomy import (
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
    PendingStage,
)
from marina.applets import (
    AppletServices,
    AppletStore,
    package_applet,
    read_applet_package,
)
from marina.client import MarinaRequestError
from marina.database_setup import APPLET_READER_ROLE, ensure_applet_provisioning
from marina.db import UrlDatabase, grant_read_on_connection
from marina.journeys import running_kernel
from marina.server import MarinaConfig
from marina.testing import isolated_database
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from experiments.post_training.task_curation.release_stages import probe_released_factory as released_probe_module
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.published_release import (
    CanonicalEvidence,
    PublicationChecks,
    PublicEvidence,
    PublicLocation,
    PublishedCut,
    PublishedRelease,
)
from experiments.post_training.task_curation.tests.admission_fixtures import load_fixture_catalog
from infra.marina.apps.rl_data_catalog.migrations.m0001_baseline import SCHEMA_SQL
from infra.marina.apps.rl_data_catalog.server.atlas_v2_bridge import (
    active_v2_load,
    overlay_v2_source_statuses,
    overlay_v2_sources_payload,
    v2_assessment_response,
    v2_source_response,
)
from infra.marina.apps.rl_data_catalog.release_gateway import (
    CandidateApi,
    GatewayConnection,
    GatewayServices,
    ReleasedFactoryProbe,
    pin_target_load,
    probe_candidate_compatibility,
    probe_released_compatibility,
    require_read_only,
)
from infra.marina.apps.rl_data_catalog.server.app import create_api
from infra.marina.apps.rl_data_catalog.server.lifecycle import served_lifecycle_row
from infra.marina.apps.rl_data_catalog.server.source_counts import NO_ORACLE_POLICY_SHA256
from infra.marina.tests.test_rl_data_catalog import (
    catalog_backend_map,
    catalog_identity_map,
    publish_sample,
)
from lib.taskcompendium.tests.decontamination_fixtures import decontamination_evidence

PIN = "f" * 40
TARGET_LOAD = "target"
PRIOR_LOAD = "prior"


class FrozenV45Receipt(BaseModel):
    """The receipt exactly as the frozen v45 package defined it.

    v45's ``LexicalReceipt`` carries six fields and forbids extras, so a staged
    receipt with ``ruled_dropped_tasks`` fails validation with
    ``extra_forbidden`` — the recorded outage signature.
    """

    model_config = ConfigDict(extra="forbid")

    use: Literal["train", "eval", "benchmark"]
    status: str
    retained_tasks: int = Field(ge=0)
    dropped_tasks: int = Field(ge=0)
    duplicate_dropped_tasks: int = Field(default=0, ge=0)
    release: dict | None


def typed_receipt() -> dict:
    """A staged receipt in the current evidence shape, including the new field."""
    evidence = json.loads(decontamination_evidence("fixture/data", PIN, 3).model_dump_json())
    return evidence["receipt"]


def staged_sources() -> list[dict]:
    """The outage's minimal footprint: one Available source carrying the new evidence."""
    evidence = json.loads(decontamination_evidence("fixture/data", PIN, 3).model_dump_json())
    return [
        {
            "id": "Marin:fixture",
            "display_name": "Marin · fixture",
            "origin": "Marin",
            "status": "Available",
            "stage": None,
            "dataset_id": "fixture/data",
            "dataset_revision": PIN,
            "lexical_contamination": evidence,
        }
    ]


@pytest.fixture
def staged_database(database_url):
    engine = create_engine(database_url)
    schema = "outage_fixture_" + uuid4().hex
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
            connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}"')
            for statement in SCHEMA_SQL.split(";"):
                if statement.strip():
                    connection.execute(text(statement))
        query = _query_for(engine, schema)
        _stage_two_loads(query)
        yield query
    finally:
        engine.dispose()


def _query_for(engine, schema):
    def query(sql, parameters):
        with engine.begin() as connection:
            connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}"')
            result = connection.execute(text(sql), parameters)
            return {
                "rows": list(map(dict, result.mappings())) if result.returns_rows else [],
                "row_count": result.rowcount,
            }

    return query


def _stage_two_loads(query) -> None:
    """One prior selected load and one staged target load, exactly like a release.

    The staged target carries the full lifecycle-mixed population the release
    serves: one Available source with the typed receipt the frozen v45 factory
    rejects, one legitimate Pending source (typed stage, owned), and one
    claim-only Excluded source (base row with typed Reasons, no declaration) —
    the shapes the outage-reproduction probe must serve without relabeling any
    of them.
    """
    for load in (PRIOR_LOAD, TARGET_LOAD):
        query(
            "INSERT INTO atlas_loads(load_id,catalog_root,snapshot_id,created_at) "
            f"VALUES ('{load}','fixture','snapshot-{load}',NOW())",
            {},
        )
    lifecycle = LifecycleRow(id="Marin:fixture", display_name="Marin · fixture", status="Available")
    query(
        "INSERT INTO atlas_sources(load_id,id,declaration,latest_attempt_status,diagnostics) "
        f"VALUES ('{TARGET_LOAD}','{lifecycle.id}',CAST(:declaration AS JSONB),'unmeasured','{{}}')",
        {"declaration": json.dumps(_declaration())},
    )
    query(
        "INSERT INTO atlas_source_lifecycle(load_id,id,status,stage,record) VALUES "
        f"('{TARGET_LOAD}','{lifecycle.id}','Available',NULL,CAST(:record AS JSONB))",
        {"record": json.dumps(lifecycle.storage_row()["record"])},
    )
    pending = LifecycleRow(
        id="Marin:pending",
        display_name="Marin · pending",
        status="Pending",
        stage=PendingStage.MEASUREMENTS_PENDING,
        owner="fixture-owner",
    )
    query(
        "INSERT INTO atlas_source_lifecycle(load_id,id,status,stage,record) VALUES "
        f"('{TARGET_LOAD}','{pending.id}','Pending','{pending.stage.value}',CAST(:record AS JSONB))",
        {"record": json.dumps(pending.storage_row()["record"])},
    )
    excluded = LifecycleRow(
        id="Marin:excluded",
        display_name="Marin · excluded",
        status="Excluded",
        exclusion_claims=(
            ExclusionClaim(
                reason=ExclusionReason.CONSUMER_REJECTED,
                evidence=ExclusionEvidence(
                    kind=ExclusionEvidenceKind.CHECK_OUTPUT,
                    message="fixture exclusion ruling",
                    uri="s3://fixture/consumer-ruling.json",
                ),
            ),
        ),
    )
    query(
        "INSERT INTO atlas_source_lifecycle(load_id,id,status,stage,record) VALUES "
        f"('{TARGET_LOAD}','{excluded.id}','Excluded',NULL,CAST(:record AS JSONB))",
        {"record": json.dumps(excluded.storage_row()["record"])},
    )
    query(
        "INSERT INTO atlas_source_count_evidence(load_id,id,record) VALUES "
        f"('{TARGET_LOAD}','Marin:fixture',CAST(:record AS JSONB))",
        {"record": json.dumps(_count_evidence())},
    )
    query(f"UPDATE atlas_current SET load_id='{PRIOR_LOAD}' WHERE name='latest'", {})


def _declaration() -> dict:
    """The staged declaration carrying the typed receipt the old factory rejects."""
    binding = {
        "dataset_id": "fixture/data",
        "dataset_revision": PIN,
        "converter_version": "1",
        "converter_revision": "a" * 40,
        "measured_tasks": 2,
        "task_specs_sha256": "b" * 64,
        "evidence_url": "s3://fixture/actor/.artifact.json",
        "carry_forward": None,
    }
    return {
        "id": "Marin:fixture",
        "display_name": "Marin · fixture",
        "origin": "Marin",
        "status": "Available",
        "dataset_id": "fixture/data",
        "dataset_revision": PIN,
        "pipeline": {"version": "1"},
        "intended_use": "train",
        "actor_census_input": binding,
        "within_source_dedup": {"unique_count": 2},
        "lexical_contamination": staged_sources()[0]["lexical_contamination"],
    }


def _count_evidence() -> dict:
    """Admission count evidence matching the census binding above."""
    return {
        "source_id": "Marin:fixture",
        "input": _declaration()["actor_census_input"],
        "intended_use": "train",
        "oracle_tasks": 0,
        "static_blocked_tasks": 0,
        "policy": {"uri": "s3://fixture/policy.json", "sha256": NO_ORACLE_POLICY_SHA256},
        "oracle_inventory": {"uri": "s3://fixture/inventory.json", "sha256": "c" * 64},
        "static_audit": {"uri": "s3://fixture/static.json", "sha256": "d" * 64},
    }


def test_typed_receipt_reproduces_the_v45_extra_forbidden_rejection():
    """The frozen model without the new field rejects it exactly as the hosted v45 did."""
    with pytest.raises(ValidationError) as error:
        FrozenV45Receipt.model_validate(typed_receipt())
    problems = json.loads(error.value.json())
    assert any(
        problem["type"] == "extra_forbidden" and problem["loc"] == ["ruled_dropped_tasks"] for problem in problems
    ), problems


def test_maintained_receipt_model_accepts_the_typed_evidence():
    """The maintained model parses the same receipt without error."""
    evidence = staged_sources()[0]["lexical_contamination"]
    parsed = LexicalContaminationEvidence.model_validate(evidence)
    assert parsed.receipt is not None and parsed.receipt.ruled_dropped_tasks == 0


def test_maintained_factory_serves_the_staged_target_load(staged_database):
    """The current factory answers over the pinned transport, never touching selection."""
    services = GatewayServices(staged_database, target_load_id=TARGET_LOAD)
    client = TestClient(create_api(cast(AppletServices, services)))
    try:
        statuses = client.get("/source-statuses").json()
        assert statuses["counts"] == {"Available": 1, "Pending": 1, "Excluded": 1, "Deprecated": 0}
        assert client.get("/sources?projection=table").status_code == 200
        assert client.get("/sources").status_code == 200
        assert client.get("/taxonomy").status_code == 200
    finally:
        client.close()
    selected = staged_database("SELECT load_id FROM atlas_current WHERE name='latest'", {})["rows"]
    assert selected == [{"load_id": PRIOR_LOAD}]


def test_pinned_reads_answer_as_the_target_load_without_selecting_it(staged_database):
    """Every pinned current-load read sees the target load while selection stays prior."""
    connection = GatewayConnection(staged_database, target_load_id=TARGET_LOAD)
    selected = connection.execute(text("SELECT load_id FROM atlas_current WHERE name='latest'"))
    assert selected.scalars().all() == [TARGET_LOAD]
    raw = staged_database("SELECT load_id FROM atlas_current WHERE name='latest'", {})["rows"]
    assert raw == [{"load_id": PRIOR_LOAD}]


def test_pinning_covers_every_current_relation_shape(staged_database):
    """Aliased, bare, and AS-aliased references all pin; other relations stay untouched."""
    connection = GatewayConnection(staged_database, target_load_id=TARGET_LOAD)
    catalog = connection.execute(
        text("SELECT l.snapshot_id FROM atlas_current c JOIN atlas_loads l USING (load_id)")
    ).mappings()
    assert [row["snapshot_id"] for row in catalog] == [f"snapshot-{TARGET_LOAD}"]
    aliased = connection.execute(
        text("SELECT s.id FROM atlas_sources s JOIN atlas_current selected USING (load_id)")
    ).mappings()
    assert [row["snapshot_id"] if "snapshot_id" in row else row["id"] for row in aliased] == ["Marin:fixture"]


def test_transport_rejects_writable_ctes_and_multi_statement_sql():
    """The textual checks are the contract; the role boundary is proven elsewhere."""
    for sql in (
        "WITH moved AS (INSERT INTO atlas_current VALUES ('latest','x') RETURNING *) SELECT * FROM moved",
        "SELECT 1; DELETE FROM atlas_sources",
        "UPDATE atlas_current SET load_id='x' WHERE name='latest'",
    ):
        with pytest.raises(ValueError, match=r"cannot mutate|one statement"):
            require_read_only(sql)


def test_read_only_transport_refuses_server_side_writes_the_gateway_cannot_see(tmp_path, database_url):
    """A SELECT calling a SECURITY DEFINER writing function is refused by Postgres itself.

    The gateway's textual checks are the shape contract, not the security
    boundary: this runs the probe's read path through Marina's read-only applet
    query mode against a real database where a writing function exists, and the
    read-only transaction mode — not any prefix check — refuses it.
    """
    database = UrlDatabase(database_url)
    store = AppletStore(database)
    admin = create_engine(database_url)
    try:
        ensure_applet_provisioning(store.engine)
        store.migrate()
        package = read_applet_package(package_applet(_released_app_dir(tmp_path / "ro-probe", frozen=False)))
        declared = UUID(package.manifest.applet_id)
        applet_id = store.publish(package, "probe-test", declared).applet_id
        # Stage the fixture population through a direct admin connection (the paced
        # writer transport rejects raw DDL), then plant a SECURITY DEFINER function
        # that writes: a plain SELECT can call it.
        schema = store.schema(applet_id)
        with admin.begin() as connection:
            connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}", public')
            for statement in SCHEMA_SQL.split(";"):
                if statement.strip():
                    connection.execute(text(statement))
            for load in (PRIOR_LOAD, TARGET_LOAD):
                connection.execute(
                    text(
                        "INSERT INTO atlas_loads(load_id,catalog_root,snapshot_id,created_at) "
                        "VALUES (:load,'fixture','snapshot-'||:load,NOW())"
                    ),
                    {"load": load},
                )
            connection.execute(text("UPDATE atlas_current SET load_id=:load WHERE name='latest'"), {"load": PRIOR_LOAD})
            connection.execute(
                text(
                    "CREATE OR REPLACE FUNCTION move_selection() RETURNS void LANGUAGE SQL SECURITY DEFINER AS "
                    "$$ UPDATE atlas_current SET load_id = 'smuggled' WHERE name = 'latest' $$"
                )
            )
            # The reader grants ran at publish time, before these tables existed; the
            # admin connection re-grants so the read-only engine reads what it staged.
            grant_read_on_connection(connection, schema, APPLET_READER_ROLE)

        with pytest.raises(DBAPIError, match="read-only transaction"):
            store.query(applet_id, "SELECT move_selection()", {}, read_only=True)
        rows = store.query(applet_id, "SELECT load_id FROM atlas_current WHERE name='latest'", {}, read_only=True)
        assert rows["rows"] == [{"load_id": PRIOR_LOAD}], "the smuggled write must not have landed"
    finally:
        store.close()
        admin.dispose()


def test_pinning_never_touches_similar_relations():
    assert pin_target_load("SELECT * FROM atlas_current_notes") == "SELECT * FROM atlas_current_notes"


def test_pinning_never_rewrites_references_inside_string_literals():
    """Literals are values: a pinned rewrite there would silently change served data."""
    literal = "SELECT note FROM rules WHERE note = 'join atlas_current now'"
    assert pin_target_load(literal) == literal
    escaped = "SELECT note FROM rules WHERE note = 'it''s atlas_current'"
    assert pin_target_load(escaped) == escaped
    dollar = "SELECT $$ atlas_current $$ AS body FROM rules WHERE atlas_current.name = 'latest'"
    assert pin_target_load(dollar) == (
        "SELECT $$ atlas_current $$ AS body FROM rules WHERE " + pin_target_load("atlas_current.name = 'latest'")
    )


def test_pinning_refuses_schema_qualified_current_references():
    """A qualifier names a different catalog than the one being staged; refuse it."""
    with pytest.raises(ValueError, match="qualifies atlas_current"):
        pin_target_load("SELECT * FROM public.atlas_current")


def _released_app_dir(tmp_path, frozen: bool) -> Path:
    """Build one minimal released app directory, frozen to v45's receipt model or current.

    The frozen variant re-creates the outage's mechanism: its served projection
    validates staged decontamination receipts with ``extra="forbid"``, without the
    ``ruled_dropped_tasks`` field v45 never knew. This is a package-level
    reproduction, not an import of another tree: the frozen model is defined here
    from the six-field receipt v45 shipped.
    """
    app_dir = tmp_path / ("frozen" if frozen else "current")
    (app_dir / "server").mkdir(parents=True)
    (app_dir / "dist").mkdir()
    (app_dir / "applet.toml").write_text(
        'applet_id = "fb11c931-5861-4878-8bb5-a964d652b45f"\n'
        'title = "RL Data Atlas"\n'
        'description = "fixture"\n'
        'python_entrypoint = "server.app:create_api"\n'
    )
    (app_dir / "dist" / "index.html").write_text("<!doctype html><title>Atlas</title>\n")
    (app_dir / "server" / "app.py").write_text(
        textwrap.dedent(
            """\
            from typing import Literal

            from fastapi import FastAPI
            from pydantic import BaseModel, ConfigDict, Field
            from sqlalchemy import text


            class FrozenReceipt(BaseModel):
                model_config = ConfigDict(extra="forbid")

                use: Literal["train", "eval", "benchmark"]
                status: str
                retained_tasks: int = Field(ge=0)
                dropped_tasks: int = Field(ge=0)
                duplicate_dropped_tasks: int = Field(default=0, ge=0)
                release: dict | None


            def loaded_catalog(connection):
                row = (
                    connection.execute(
                        text(
                            "SELECT l.* FROM atlas_current c JOIN atlas_loads l USING (load_id)"
                            " WHERE c.name = 'latest'"
                        )
                    )
                    .mappings()
                    .one_or_none()
                )
                if row is None:
                    raise RuntimeError("no catalog selected")
                return dict(row)


            def create_api(services):
                engine = services.engine()
                api = FastAPI()

                def served() -> tuple:
                    with engine.connect() as connection:
                        row = (
                            connection.execute(
                                text(
                                    "SELECT l.snapshot_id FROM atlas_current c "
                                    "JOIN atlas_loads l USING (load_id) WHERE c.name = 'latest'"
                                )
                            )
                            .mappings()
                            .one()
                        )
                        rows = connection.execute(
                            text(
                                "SELECT s.declaration FROM atlas_sources s "
                                "JOIN atlas_current c USING (load_id) WHERE c.name = 'latest'"
                            ),
                            {},
                        ).mappings()
                        return row["snapshot_id"], [dict(item)["declaration"] for item in rows]

                def validate_served(declarations: list) -> None:
                    if {FROZEN}:
                        for declaration in declarations:
                            receipt = (declaration.get("lexical_contamination") or {}).get("receipt")
                            if receipt is not None:
                                FrozenReceipt.model_validate(receipt)

                @api.get("/sources")
                def sources() -> dict:
                    snapshot_id, declarations = served()
                    validate_served(declarations)
                    return {"sources": declarations, "snapshot_id": snapshot_id, "counts": {}}

                @api.get("/source-statuses")
                def source_statuses() -> dict:
                    snapshot_id, declarations = served()
                    validate_served(declarations)
                    return {"sources": declarations, "snapshot_id": snapshot_id}

                @api.get("/taxonomy")
                def taxonomy() -> dict:
                    return {"status": {}, "use": {}}

                return api
            """
        ).replace("{FROZEN}", "True" if frozen else "False")
    )
    return app_dir


def test_probe_reproduces_the_v45_outage_and_blocks_selection(tmp_path, staged_database):
    """The frozen released factory 500s on the staged typed receipt; the probe fails closed.

    This is the exact outage mechanism as a package-level test: v45's served
    projection validated staged receipts against a frozen model without
    ``ruled_dropped_tasks``, every ``/sources`` request raised ``extra_forbidden``
    and answered 500. The probe surfaces that failure and reports it, so the load
    is never selected behind a revision that cannot serve it.
    """
    applet_id = UUID("fb11c931-5861-4878-8bb5-a964d652b45f")
    frozen = read_applet_package(package_applet(_released_app_dir(tmp_path, frozen=True)))
    probe = ReleasedFactoryProbe(
        query=staged_database,
        target_load_id=TARGET_LOAD,
        applet_id=applet_id,
        version=45,
        package=frozen,
    )
    try:
        assert probe.status("api/sources") == 500
        assert probe.status("api/source-statuses") == 500
    finally:
        probe.close()
    current = read_applet_package(package_applet(_released_app_dir(tmp_path, frozen=False)))
    served = probe_released_compatibility(
        staged_database,
        target_load_id=TARGET_LOAD,
        applet_id=applet_id,
        version=46,
        package=current,
        expected_snapshot_id=f"snapshot-{TARGET_LOAD}",
    )
    assert served["served_sources"] == 1
    # The minimal released package serves only the intersection shape: counts
    # newer factories add are not required, exactly as the probe contract reads.
    assert served["served_counts"] == {}
    selected = staged_database("SELECT load_id FROM atlas_current WHERE name='latest'", {})["rows"]
    assert selected == [{"load_id": PRIOR_LOAD}]


def test_failing_probe_blocks_seal_and_selection_leaving_a_resumable_candidate(database_url):
    """A probe failure fails the load before the lifecycle seal and selection.

    This is the guard's placement contract: the callback runs after the staged
    rows validate but before ``atlas_lifecycle_loads`` records the seal, so a
    candidate the released package cannot serve stays resumable (no seal) and
    unselected — the state the v45 outage made impossible to reach safely.
    """
    engine = create_engine(database_url)
    schema = "probe_order_" + uuid4().hex
    with engine.begin() as connection:
        connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')

    def query(sql, parameters):
        with engine.begin() as connection:
            connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}"')
            result = connection.execute(text(sql), parameters)
            return {
                "rows": [dict(row) for row in result.mappings()] if result.returns_rows else [],
                "row_count": result.rowcount,
            }

    try:
        for statement in SCHEMA_SQL.split(";"):
            if statement.strip():
                query(statement, {})

        root = f"/tmp/atlas-probe-{schema}"
        publish_sample(root, "probe-fixture-v1")
        catalog = CurationCatalog(root)
        probe_calls: list[tuple[str, str]] = []

        def reject(load_id: str, snapshot_id: str) -> dict:
            probe_calls.append((load_id, snapshot_id))
            raise RuntimeError("probe rejects this candidate")

        with pytest.raises(RuntimeError, match="probe rejects this candidate"):
            load_fixture_catalog(
                catalog,
                query,
                catalog_backend_map(catalog),
                catalog_identity_map(catalog),
                compatibility_probe=reject,
            )
        assert probe_calls, "the probe must run during the load"
        seal_rows = query("SELECT load_id FROM atlas_lifecycle_loads", {})["rows"]
        assert not seal_rows, "a failed probe must leave the candidate unsealed"
        selected = query("SELECT load_id FROM atlas_current WHERE name='latest'", {})["rows"]
        assert selected == [{"load_id": None}] or selected == [], "a failed probe must leave nothing selected"
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        engine.dispose()


def test_passing_probe_seals_and_selects_the_load(database_url):
    """A passing probe lets the load complete: sealed, selected, and reported."""
    engine = create_engine(database_url)
    schema = "probe_pass_" + uuid4().hex
    with engine.begin() as connection:
        connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')

    def query(sql, parameters):
        with engine.begin() as connection:
            connection.exec_driver_sql(f'SET LOCAL search_path TO "{schema}"')
            result = connection.execute(text(sql), parameters)
            return {
                "rows": [dict(row) for row in result.mappings()] if result.returns_rows else [],
                "row_count": result.rowcount,
            }

    try:
        for statement in SCHEMA_SQL.split(";"):
            if statement.strip():
                query(statement, {})

        root = f"/tmp/atlas-probe-{schema}"
        publish_sample(root, "probe-fixture-v1")
        catalog = CurationCatalog(root)

        def accept(load_id: str, snapshot_id: str) -> dict:
            return {"target_load_id": load_id, "snapshot_id": snapshot_id, "served_sources": 1}

        result = load_fixture_catalog(
            catalog,
            query,
            catalog_backend_map(catalog),
            catalog_identity_map(catalog),
            compatibility_probe=accept,
        )
        assert result["changed"] is True
        sealed = query("SELECT load_id FROM atlas_lifecycle_loads", {})["rows"]
        assert sealed == [{"load_id": result["load_id"]}], "a passed probe must leave the load sealed"
        selected = query("SELECT load_id FROM atlas_current WHERE name='latest'", {})["rows"]
        assert selected == [{"load_id": result["load_id"]}]
    finally:
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        engine.dispose()


def _published_cut() -> "PublishedCut":
    """A selected publication binding the preview applet at a concrete hosted revision."""
    release = PublishedRelease(
        release_id="r-fixture",
        source_revision="rev-1",
        code_revision="rev-1",
        catalog_load_id=TARGET_LOAD,
        catalog_root="/tmp/catalog",
        curriculum_load_id="curriculum",
        snapshot_id="snapshot-target",
        lifecycle_schema_version=0,
        canonical=CanonicalEvidence(
            declarations=ArtifactRef(uri="s3://fixture/declarations.json", sha256="1" * 64),
            census=ArtifactRef(uri="s3://fixture/census.json", sha256="2" * 64),
            source_counts=ArtifactRef(uri="s3://fixture/counts.json", sha256="3" * 64),
            identity=ArtifactRef(uri="s3://fixture/identity.json", sha256="4" * 64),
            backend=ArtifactRef(uri="s3://fixture/backend.json", sha256="5" * 64),
            composed_release=ArtifactRef(uri="s3://fixture/composed.json", sha256="6" * 64),
            composed_coverage=ArtifactRef(uri="s3://fixture/coverage.json", sha256="7" * 64),
        ),
        public=PublicEvidence(
            location=PublicLocation(
                root="https://atlas.example.test",
                revision=46,
                applet_id="c9742a15-fb46-4d56-bc88-aa916351ebd3",
            ),
            provenance=ArtifactRef(uri="s3://fixture/provenance.json", sha256="a" * 64),
        ),
        checks=PublicationChecks(
            preflight=ArtifactRef(uri="s3://fixture/preflight.json", sha256="8" * 64),
            hosted=ArtifactRef(uri="s3://fixture/hosted.json", sha256="9" * 64),
            strict_after=ArtifactRef(uri="s3://fixture/strict.json", sha256="a" * 64),
            postpublish=ArtifactRef(uri="s3://fixture/postpublish.json", sha256="b" * 64),
            exposure=ArtifactRef(uri="s3://fixture/exposure.json", sha256="c" * 64),
        ),
        package=ArtifactRef(uri="s3://fixture/package-receipt.json", sha256="d" * 64),
        published_at="2026-11-30T12:00:00+00:00",
    )
    return PublishedCut(reference=ArtifactRef(uri="s3://fixture/published.json", sha256="b" * 64), release=release)


def test_hosted_smoke_fails_explicitly_when_the_hosted_revision_cannot_serve(monkeypatch):
    """A hosted 500 fails the smoke loudly after selection; there is no rollback."""
    monkeypatch.setattr(
        released_probe_module,
        "app_details",
        lambda service_url, applet_id, session: {"current_version": 46, "mode": "public"},
    )
    fetched: list[str] = []

    def refuse(root: str, method: str, path: str, **kwargs):
        fetched.append(path)
        if path.endswith("/api/sources?projection=table") or path.endswith("/api/sources"):
            raise MarinaRequestError(500, "Internal Server Error")
        return {"sources": [{"id": "Marin:fixture"}], "snapshot_id": "snapshot-target"}

    monkeypatch.setattr(released_probe_module, "marina_request", refuse)
    monkeypatch.setattr(
        released_probe_module,
        "anonymous_hosted_get",
        lambda root, path: SimpleNamespace(status_code=200, text='{"sources": []}'),
    )
    with pytest.raises(ValueError, match="hosted catalog smoke failed after selection"):
        released_probe_module.verify_hosted_catalog(
            _published_cut(),
            "c9742a15-fb46-4d56-bc88-aa916351ebd3",
            service_url="https://marina.example.test",
            snapshot_id="snapshot-target",
        )
    assert any("sources" in path for path in fetched), "the smoke must actually read the hosted routes"


def test_probe_requires_the_oracle_inventory_as_a_package_asset(tmp_path):
    """A package without its inventory static asset fails the load before selection."""
    package = read_applet_package(package_applet(_released_app_dir(tmp_path, frozen=False)))
    assert "dist/measurements/oracle-inventory.json" not in package.files
    with pytest.raises(ValueError, match=r"carries no measurements/oracle-inventory\.json"):
        released_probe_module.verify_package_oracle_inventory(package)
    shipped = read_applet_package(
        package_applet(
            _released_app_dir(tmp_path / "with-inventory", frozen=False),
            extra_files={"dist/measurements/oracle-inventory.json": b'{"sources": []}'},
        )
    )
    assert released_probe_module.verify_package_oracle_inventory(shipped)["sources"] == []


def test_the_probe_fetches_the_released_package_through_the_export_route(tmp_path, database_url):
    """The maintained fetch chain answers the real export route, digest proven.

    This is the production provenance path end to end against a live Marina
    server: the probe's package fetch goes through the authenticated export
    contract — never a release receipt's staging directory and never database
    credentials — and the bytes it returns are the registered package with the
    oracle inventory the hosted site serves.
    """
    with isolated_database(database_url) as isolated_url:
        database = UrlDatabase(isolated_url)
        store = AppletStore(database)
        ensure_applet_provisioning(store.engine)
        store.migrate()
        package = read_applet_package(
            package_applet(
                _released_app_dir(tmp_path / "exported", frozen=False),
                extra_files={"dist/measurements/oracle-inventory.json": b'{"sources": ["Marin:fixture"]}'},
            )
        )
        declared = UUID(package.manifest.applet_id)
        published = store.publish(package, "probe-test", declared)
        config = MarinaConfig(data_root=str(tmp_path / "data"), iap_audience=None, database=database)
        try:
            with running_kernel(config) as kernel:
                fetched = released_probe_module.marina_package_fetch(kernel.origin, str(declared), published.version)
                assert fetched.digest == package.digest
                assert fetched.files == package.files
                assert released_probe_module.verify_package_oracle_inventory(fetched)["sources"] == ["Marin:fixture"]
        finally:
            store.close()


def test_hosted_smoke_requires_an_exact_200_for_the_anonymous_oracle_inventory(monkeypatch):
    """The oracle inventory is a static public asset: anonymous GET must answer exactly 200."""
    monkeypatch.setattr(
        released_probe_module,
        "app_details",
        lambda service_url, applet_id, session: {"current_version": 46, "mode": "public"},
    )
    monkeypatch.setattr(
        released_probe_module,
        "marina_request",
        lambda root, method, path, **kwargs: {
            "sources": [{"id": "Marin:fixture"}],
            "snapshot_id": "snapshot-target",
        },
    )
    monkeypatch.setattr(
        released_probe_module,
        "anonymous_hosted_get",
        lambda root, path: SimpleNamespace(status_code=404, text="not found"),
    )
    with pytest.raises(ValueError, match=r"oracle-inventory.*anonymous HTTP 404"):
        released_probe_module.verify_hosted_catalog(
            _published_cut(),
            "c9742a15-fb46-4d56-bc88-aa916351ebd3",
            service_url="https://marina.example.test",
            snapshot_id="snapshot-target",
        )


def test_hosted_smoke_records_the_served_state_on_success(monkeypatch):
    """A healthy hosted revision passes and records what it served."""
    monkeypatch.setattr(
        released_probe_module,
        "app_details",
        lambda service_url, applet_id, session: {"current_version": 46, "mode": "public"},
    )

    def serve(root: str, method: str, path: str, **kwargs):
        if "/api/taxonomy" in path:
            return {"status": {}, "use": {}}
        return {"sources": [{"id": "Marin:fixture"}, {"id": "Marin:other"}], "snapshot_id": "snapshot-target"}

    monkeypatch.setattr(released_probe_module, "marina_request", serve)
    monkeypatch.setattr(
        released_probe_module,
        "anonymous_hosted_get",
        lambda root, path: SimpleNamespace(status_code=200, text='{"sources": ["Marin:fixture"]}'),
    )
    summary = released_probe_module.verify_hosted_catalog(
        _published_cut(),
        "c9742a15-fb46-4d56-bc88-aa916351ebd3",
        service_url="https://marina.example.test",
        snapshot_id="snapshot-target",
    )
    assert summary["hosted_revision"] == 46
    assert summary["snapshot_id"] == "snapshot-target"
    assert summary["served_sources"] == 2
    assert summary["routes"] == list(released_probe_module.HOSTED_ROUTES)
    assert summary["oracle_inventory"] == "measurements/oracle-inventory.json"


def test_served_lifecycle_row_tolerates_pre_migration_note_evidence_and_extra_fields():
    """The v47 outage: pre-migration ``evidence.kind == 'note'`` rows must not 500 live serving.

    Write/load validation (``LifecycleRow.model_validate``) stays strict and rejects
    unbacked ``note`` evidence and unknown extra fields; serve-time ``served_lifecycle_row``
    logs the drift and normalizes the row so ``/sources`` and ``/source-statuses`` stay 200.
    """
    legacy_row = {
        "id": "Anthropic:hh_rlhf/harmless-base",
        "display_name": "Anthropic · hh_rlhf/harmless-base",
        "status": "Excluded",
        "stage": None,
        "owner": None,
        "exclusion_claims": [
            {
                "reason": "grader-missing",
                "evidence": {
                    "kind": "note",
                    "uri": None,
                    "sha256": None,
                    "expected": None,
                    "message": "Pre-migration note evidence from Nov 29 catalog load.",
                },
            }
        ],
        "pending_claims": [],
        "consumer_findings": [],
        "intended_use": None,
        "data_restriction": "open",
        "content_withheld": False,
        "method_tags": [],
        "replacement_source_id": None,
        "notes": "",
        "future_field_from_newer_load": {"unexpected": True},
    }
    with pytest.raises(ValidationError):
        LifecycleRow.model_validate(legacy_row)

    served = served_lifecycle_row(legacy_row)
    assert served["id"] == "Anthropic:hh_rlhf/harmless-base"
    assert served["status"] == "Excluded"
    assert served["exclusion_claims"][0]["reason"] == "grader-missing"
    assert "future_field_from_newer_load" not in served


def test_candidate_api_serves_live_db_with_legacy_note_lifecycle_rows(staged_database):
    """Candidate app routes stay 200 when the live DB still holds pre-migration ``note`` rows."""
    legacy_record = {
        "display_name": "Anthropic · hh_rlhf/harmless-base",
        "owner": None,
        "exclusion_claims": [
            {
                "reason": "grader-missing",
                "evidence": {
                    "kind": "note",
                    "uri": None,
                    "sha256": None,
                    "expected": None,
                    "message": "Pre-migration note evidence.",
                },
            }
        ],
        "pending_claims": [],
        "consumer_findings": [],
        "intended_use": None,
        "data_restriction": "open",
        "content_withheld": False,
        "method_tags": [],
        "replacement_source_id": None,
        "notes": "",
    }
    staged_database(
        "UPDATE atlas_current SET load_id = :load_id WHERE name = 'latest'",
        {"load_id": TARGET_LOAD},
    )
    staged_database(
        "INSERT INTO atlas_source_lifecycle (load_id, id, status, stage, record) "
        "VALUES (:load_id, :id, 'Excluded', NULL, CAST(:record AS jsonb))",
        {
            "load_id": TARGET_LOAD,
            "id": "Anthropic:hh_rlhf/harmless-base",
            "record": json.dumps(legacy_record),
        },
    )
    api = CandidateApi(staged_database)
    try:
        table = api.get("api/sources?projection=table")
        statuses = api.get("api/source-statuses")
        taxonomy = api.get("api/taxonomy")
    finally:
        api.close()
    assert table["sources"]
    assert any(row["id"] == "Anthropic:hh_rlhf/harmless-base" for row in statuses["sources"])
    assert taxonomy


def test_probe_candidate_compatibility_blocks_broken_candidate_before_publish(staged_database, tmp_path):
    """Symmetric counterpart to the v45 test: a broken candidate package fails probe before publish."""
    package_dir = tmp_path / "broken_candidate"
    (package_dir / "server").mkdir(parents=True)
    (package_dir / "dist").mkdir(parents=True)
    (package_dir / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
    (package_dir / "applet.toml").write_text(
        'title = "Broken Candidate"\n'
        'description = "Broken candidate fixture"\n'
        'python_entrypoint = "server.app:create_api"\n',
        encoding="utf-8",
    )
    (package_dir / "server" / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "server" / "app.py").write_text(
        textwrap.dedent(
            """
            from fastapi import FastAPI

            def create_api(services):
                api = FastAPI()

                @api.get("/sources")
                def sources():
                    raise RuntimeError("simulated v47 LifecycleRow ValidationError")

                return api
            """
        ),
        encoding="utf-8",
    )
    package = read_applet_package(package_applet(package_dir))
    with pytest.raises(MarinaRequestError) as error:
        probe_candidate_compatibility(staged_database, uuid4(), 48, package)
    assert error.value.status_code == 500


def test_probe_candidate_compatibility_rejects_malformed_oracle_inventory_asset(staged_database, tmp_path):
    """The v48 outage: a malformed dist/measurements/oracle-inventory.json must fail before publish."""
    package_dir = tmp_path / "bad_oracle_asset"
    (package_dir / "server").mkdir(parents=True)
    (package_dir / "dist" / "measurements").mkdir(parents=True)
    (package_dir / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
    (package_dir / "dist" / "measurements" / "oracle-inventory.json").write_text(
        '{"detail":"Not authenticated"}',
        encoding="utf-8",
    )
    (package_dir / "applet.toml").write_text(
        'title = "Bad Oracle Asset"\n'
        'description = "Fixture reproducing malformed oracle-inventory.json"\n'
        'python_entrypoint = "server.app:create_api"\n',
        encoding="utf-8",
    )
    (package_dir / "server" / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "server" / "app.py").write_text(
        textwrap.dedent(
            """
            from fastapi import FastAPI

            def create_api(services):
                api = FastAPI()

                @api.get("/sources")
                def sources():
                    return {"sources": [{"id": "Marin:fixture"}], "snapshot_id": "snap"}

                @api.get("/source-statuses")
                def source_statuses():
                    return {"sources": [{"id": "Marin:fixture"}], "counts": {"Available": 1}}

                @api.get("/taxonomy")
                def taxonomy():
                    return {"status": {"Available": {}}}

                return api
            """
        ),
        encoding="utf-8",
    )
    package = read_applet_package(package_applet(package_dir))
    with pytest.raises(ValueError, match=r"oracle-inventory\.json: expected object with list 'sources'"):
        probe_candidate_compatibility(staged_database, uuid4(), 49, package)


def test_browser_bound_oracle_inventory_tolerates_missing_sources_array():
    """The v48 browser crash: boundOracleInventory/boundProgress must return null when .sources is absent."""
    from playwright.sync_api import sync_playwright

    common_js = (
        Path(__file__).resolve().parents[1] / "dist" / "common.js"
    ).read_text(encoding="utf-8")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page()
            page.set_content("<html><body></body></html>")
            page.add_script_tag(content=common_js)
            result = page.evaluate(
                """() => {
                    const source = {
                        id: "Marin:fixture",
                        dataset_id: "fixture/data",
                        dataset_revision: "abc",
                        within_source_dedup: {unique_count: 10},
                        actor_census_input: {measured_tasks: 10},
                    };
                    return {
                        oracleMissing: boundOracleInventory(source, {detail: "Not authenticated"}),
                        oracleNull: boundOracleInventory(source, null),
                        progressMissing: boundProgress(source, {detail: "Not authenticated"}),
                        progressNull: boundProgress(source, null),
                    };
                }"""
            )
            assert result == {
                "oracleMissing": None,
                "oracleNull": None,
                "progressMissing": None,
                "progressNull": None,
            }
        finally:
            browser.close()


def test_atlas_v2_bridge_includes_newly_promoted_available_sources_in_main_view() -> None:
    """Every Available source in /source-statuses must also appear in /sources for the main view."""
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_loads (
                    load_id TEXT PRIMARY KEY,
                    main_commit_sha TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    available_sources INTEGER NOT NULL,
                    pending_sources INTEGER NOT NULL,
                    excluded_sources INTEGER NOT NULL,
                    deprecated_sources INTEGER NOT NULL DEFAULT 0,
                    total_tasks INTEGER NOT NULL,
                    open_action_items_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL DEFAULT '2026-12-06T00:00:00Z'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_current (
                    singleton_id INTEGER PRIMARY KEY,
                    load_id TEXT NOT NULL,
                    previous_load_id TEXT,
                    flipped_by_run_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT '2026-12-06T00:00:00Z'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_load_sources (
                    load_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    exclusion_reason TEXT,
                    replacement_source_id TEXT,
                    duplicate_group_id TEXT,
                    parent_source_id TEXT,
                    overlap_fraction REAL,
                    relation TEXT,
                    final_tasks_uri TEXT,
                    final_tasks_sha256 TEXT,
                    final_task_count INTEGER,
                    commit_receipt_id TEXT,
                    receipts_json TEXT NOT NULL,
                    PRIMARY KEY (load_id, source_id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_loads (
                    load_id, main_commit_sha, run_id, available_sources,
                    pending_sources, excluded_sources, deprecated_sources, total_tasks
                ) VALUES (
                    'load-v52', 'deadbeef', '00000000-0000-0000-0000-000000000001',
                    2, 0, 0, 0, 5000
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id)
                VALUES (1, 'load-v52', NULL, '00000000-0000-0000-0000-000000000001')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_load_sources (
                    load_id, source_id, status, final_tasks_uri, final_tasks_sha256,
                    final_task_count, receipts_json
                ) VALUES
                ('load-v52', 'existing:src', 'Available', 's3://b/existing.parquet', 'sha1', 1000, '{}'),
                (
                    'load-v52',
                    'Marin:forge-main-20261117',
                    'Available',
                    's3://b/forge.parquet',
                    'sha2',
                    4000,
                    '{"dedup": {"grader_type": "mixed", "shared_vs_separate_grader": "separate"}, "runtime_check": {"oracle_status": "not_available", "oracle_pass_rate": null, "dropped_task_ids": []}, "decontaminate": {"contamination_status": "NO ISSUES"}, "qc_review": {"qc_tier": "SAMPLE", "verdict": "Good"}}'
                ),
                (
                    'load-v52',
                    'project-numina:NuminaMath-LEAN',
                    'Available',
                    's3://b/numina.parquet',
                    'sha3',
                    4030,
                    '{"dedup": {"grader_type": "rule_based", "shared_vs_separate_grader": "separate"}, "runtime_check": {"oracle_status": "tested", "oracle_pass_rate": 0.95, "dropped_task_ids": []}, "decontaminate": {"contamination_status": "NO ISSUES"}, "qc_review": {"qc_tier": "SAMPLE", "verdict": "Good"}}'
                )
                """
            )
        )
        v2_load = active_v2_load(conn)
        assert v2_load is not None

        legacy_statuses = [
            {"id": "existing:src", "display_name": "existing · src", "status": "Available", "intended_use": "train"},
            {
                "id": "Marin:forge-main-20261117",
                "display_name": "Marin · forge-main-20261117",
                "status": "Excluded",
                "intended_use": "train",
                "exclusion_claims": [{"reason": "delivery-contract-missing"}],
            },
        ]
        legacy_sources_payload = {
            "sources": [
                {"id": "existing:src", "display_name": "existing · src", "status": "Available", "task_count": 1000}
            ]
        }

        served_statuses = overlay_v2_source_statuses(conn, v2_load, legacy_statuses)
        served_sources = overlay_v2_sources_payload(
            conn,
            v2_load,
            legacy_sources_payload,
            lifecycle_rows={row["id"]: row for row in legacy_statuses},
        )

    available_status_ids = {row["id"] for row in served_statuses if row["status"] == "Available"}
    available_main_ids = {row["id"] for row in served_sources["sources"] if row["status"] == "Available"}
    assert available_status_ids == {"existing:src", "Marin:forge-main-20261117", "project-numina:NuminaMath-LEAN"}
    assert available_status_ids <= available_main_ids

    valid_graders = {"llm-judge", "exact-match", "math-verify", "unit-tests", "script", "reward-model", "none", "mixed"}
    valid_filtration_states = {
        "unmeasured", "excluded", "pending", "pending_oracle", "pending_static",
        "static_retained", "static_blocked", "complete", "carried",
    }

    forge = next(row for row in served_sources["sources"] if row["id"] == "Marin:forge-main-20261117")
    assert forge["display_name"] == "Marin · forge-main-20261117"
    assert forge["intended_use"] == "train"
    assert forge["task_count"] == 4000
    assert forge["filtration"]["example_count"] == 4000
    assert forge["filtration"]["population_count"] == 4000
    assert forge["filtration"]["admitted_count"] == 4000
    assert forge["filtration"]["excluded_count"] == 0
    assert forge["filtration"]["state"] == "static_retained"
    assert forge["filtration"]["state"] in valid_filtration_states
    assert forge["grader_type"] == "mixed"
    assert forge["grader_type"] in valid_graders
    assert forge["grading_environment"]["required_counts"] == {"separate": 4000}
    assert forge["quality"] != "QUICK"
    assert forge["result"] is None
    assert forge["issue_rate"] is None
    assert forge["assessment"]["status"] != "complete"

    numina = next(row for row in served_sources["sources"] if row["id"] == "project-numina:NuminaMath-LEAN")
    assert numina["filtration"]["state"] == "complete"
    assert numina["grader_type"] == "script"
    assert numina["grader_type"] in valid_graders
    assert numina["grading_environment"]["required_counts"] == {"separate": 4030}
    assert numina["result"] is None
    assert numina["assessment"]["status"] != "complete"


def test_atlas_v2_bridge_frozen_receipts_real_assessment_and_duplicate_groups() -> None:
    """Frozen load receipts must survive later revocations, serve real QC samples, and attach duplicate groups."""
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_loads (
                    load_id TEXT PRIMARY KEY,
                    main_commit_sha TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    available_sources INTEGER NOT NULL,
                    pending_sources INTEGER NOT NULL,
                    excluded_sources INTEGER NOT NULL,
                    deprecated_sources INTEGER NOT NULL DEFAULT 0,
                    total_tasks INTEGER NOT NULL,
                    open_action_items_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL DEFAULT '2026-12-06T00:00:00Z'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_current (
                    singleton_id INTEGER PRIMARY KEY,
                    load_id TEXT NOT NULL,
                    previous_load_id TEXT,
                    flipped_by_run_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT '2026-12-06T00:00:00Z'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_load_sources (
                    load_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    exclusion_reason TEXT,
                    replacement_source_id TEXT,
                    duplicate_group_id TEXT,
                    parent_source_id TEXT,
                    overlap_fraction REAL,
                    relation TEXT,
                    final_tasks_uri TEXT,
                    final_tasks_sha256 TEXT,
                    final_task_count INTEGER,
                    commit_receipt_id TEXT,
                    receipts_json TEXT NOT NULL,
                    PRIMARY KEY (load_id, source_id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_stage_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    output_ref TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT '2026-12-06T00:00:00Z'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE atlas_v2_duplicate_groups (
                    group_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    parent_source_id TEXT,
                    overlap_fraction REAL,
                    relation TEXT,
                    PRIMARY KEY (group_id, source_id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_loads (
                    load_id, main_commit_sha, run_id, available_sources,
                    pending_sources, excluded_sources, deprecated_sources, total_tasks
                ) VALUES (
                    'load-v58', 'deadbeef', '00000000-0000-0000-0000-000000000002',
                    2, 0, 0, 0, 200
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_current (singleton_id, load_id, previous_load_id, flipped_by_run_id)
                VALUES (1, 'load-v58', NULL, '00000000-0000-0000-0000-000000000002')
                """
            )
        )
        # Note: r-dedup-1 is already marked 'revoked' (simulating a mid-reingest revoke after freeze).
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_stage_receipts (receipt_id, source_id, stage, status, output_ref) VALUES
                ('r-dedup-1', 'TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2', 'dedup', 'revoked',
                 '{"grader_type": "rule_based", "shared_vs_separate_grader": "separate"}'),
                ('r-qc-2', 'TaskTrove:tasktrove-nl2bash-rebuilt-v1', 'qc_review', 'valid',
                 '{"qc_tier": "SAMPLE", "verdict": "Good", "panel_size": 2, "issue_rate": 0.0, "judge_model": "glm-5.3", "sample_rows": [{"task_id": "t1", "verdict": "good", "status": "reviewed", "explanation": "clean"}, {"task_id": "t2", "verdict": "good", "status": "reviewed", "explanation": "clean"}]}'),
                ('r-decon-2', 'TaskTrove:tasktrove-nl2bash-rebuilt-v1', 'decontaminate', 'valid',
                 '{"contamination_status": "NO ISSUES", "input_tasks": 100, "contaminated_tasks": 0, "per_benchmark_counts": {}}')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_duplicate_groups (group_id, source_id, parent_source_id, overlap_fraction, relation) VALUES
                ('dup-nl2bash', 'TaskTrove:tasktrove-nl2bash-rebuilt-v1', 'TaskTrove:tasktrove-nl2bash-rebuilt-v1', 1.0, 'canonical'),
                ('dup-nl2bash', 'TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2', 'TaskTrove:tasktrove-nl2bash-rebuilt-v1', 0.94, 'near_duplicate')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO atlas_v2_load_sources (
                    load_id, source_id, status, duplicate_group_id, final_tasks_uri,
                    final_tasks_sha256, final_task_count, receipts_json
                ) VALUES
                ('load-v58', 'TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2', 'Available', 'dup-nl2bash',
                 's3://b/nl2bash-v2.parquet', 'sha1', 100, '{"dedup": "r-dedup-1"}'),
                ('load-v58', 'TaskTrove:tasktrove-nl2bash-rebuilt-v1', 'Available', 'dup-nl2bash',
                 's3://b/nl2bash-rebuilt.parquet', 'sha2', 100, '{"qc_review": "r-qc-2", "decontaminate": "r-decon-2"}')
                """
            )
        )

        v2_load = active_v2_load(conn)
        assert v2_load is not None
        served_sources = overlay_v2_sources_payload(
            conn,
            v2_load,
            {"sources": []},
            lifecycle_rows={},
        )
        by_id = {row["id"]: row for row in served_sources["sources"]}

        dc = by_id["TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2"]
        assert dc["grader_type"] == "script"
        assert dc["grading_environment"]["required_counts"] == {"separate": 100}
        assert dc["duplicate_group"]["group_id"] == "dup-nl2bash"
        assert dc["duplicate_group"]["canonical_source_id"] == "TaskTrove:tasktrove-nl2bash-rebuilt-v1"
        assert len(dc["duplicate_group"]["members"]) == 2
        assert v2_assessment_response(conn, v2_load, dc["id"]) is None

        rebuilt = by_id["TaskTrove:tasktrove-nl2bash-rebuilt-v1"]
        assert rebuilt["result"] == "GOOD"
        assert rebuilt["issue_rate"] == 0.0
        assert rebuilt["assessment"]["status"] == "complete"
        assert rebuilt["lexical_contamination"]["contaminated_tasks"] == 0
        assert rebuilt["lexical_contamination"]["measured_tasks"] == 100
        assert rebuilt["duplicate_group"]["group_id"] == "dup-nl2bash"
        assert rebuilt["duplicate_group"]["canonical_source_id"] == "TaskTrove:tasktrove-nl2bash-rebuilt-v1"

        assessment = v2_assessment_response(conn, v2_load, rebuilt["id"])
        assert assessment is not None
        assert assessment["source"] == "TaskTrove · tasktrove-nl2bash-rebuilt-v1"
        assert assessment["result"] == "GOOD"
        assert assessment["review_completeness"]["reviewed"] == 2
        assert assessment["report"]["counts"]["item_count"] == 2

        source_info = v2_source_response(conn, v2_load, rebuilt["id"])
        assert source_info is not None
        assert source_info["source_id"] == rebuilt["id"]
        assert source_info["declaration"]["data_restriction"] == "open"
        assert source_info["assessment"]["sample_items"] == 2
        assert source_info["duplicate_group"]["group_id"] == "dup-nl2bash"


