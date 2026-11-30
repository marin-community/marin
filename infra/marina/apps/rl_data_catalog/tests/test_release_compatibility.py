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
from typing import Literal, cast
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from finestore.rl.curation import CurationCatalog, LexicalContaminationEvidence
from finestore.rl.lifecycle import LifecycleRow
from marina.applets import AppletServices, package_applet, read_applet_package
from marina.client import MarinaRequestError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import create_engine, text

from experiments.post_training.task_curation.release_stages import probe_released_factory as released_probe_module
from experiments.post_training.task_curation.tests.admission_fixtures import load_fixture_catalog
from infra.marina.apps.rl_data_catalog.release_gateway import (
    GatewayConnection,
    GatewayServices,
    ReleasedFactoryProbe,
    pin_target_load,
    probe_released_compatibility,
    require_read_only,
)
from infra.marina.apps.rl_data_catalog.server.app import create_api
from infra.marina.apps.rl_data_catalog.server.schema import SCHEMA_SQL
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
    """One prior selected load and one staged target load, exactly like a release."""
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
        assert statuses["counts"] == {"Available": 1, "Pending": 0, "Excluded": 0, "Deprecated": 0}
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


def test_pinning_never_touches_similar_relations():
    assert pin_target_load("SELECT * FROM atlas_current_notes") == "SELECT * FROM atlas_current_notes"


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


def _publication_document() -> dict:
    """A publication binding the preview applet at a concrete hosted revision."""
    return {
        "public": {
            "location": {
                "root": "https://atlas.example.test",
                "revision": 46,
                "applet_id": "c9742a15-fb46-4d56-bc88-aa916351ebd3",
            }
        }
    }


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
    with pytest.raises(ValueError, match="hosted catalog smoke failed after selection"):
        released_probe_module.verify_hosted_catalog(
            _publication_document(),
            "c9742a15-fb46-4d56-bc88-aa916351ebd3",
            service_url="https://marina.example.test",
            snapshot_id="snapshot-target",
        )
    assert any("sources" in path for path in fetched), "the smoke must actually read the hosted routes"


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
    summary = released_probe_module.verify_hosted_catalog(
        _publication_document(),
        "c9742a15-fb46-4d56-bc88-aa916351ebd3",
        service_url="https://marina.example.test",
        snapshot_id="snapshot-target",
    )
    assert summary["hosted_revision"] == 46
    assert summary["snapshot_id"] == "snapshot-target"
    assert summary["served_sources"] == 2
    assert summary["routes"] == list(released_probe_module.HOSTED_ROUTES)
