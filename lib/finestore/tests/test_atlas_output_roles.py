# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from uuid import UUID, uuid4

import pytest
from finestore.atlas.inputs import RunBinding
from finestore.testing.atlas import AtlasFixture, census, take_over
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def output_stage(
    engine: Engine, case: AtlasFixture, *, kind: str = "artifact", inputs: tuple[RunBinding, ...] = ()
) -> dict[str, str]:
    take_over(engine, case)
    values = {
        "contract": str(uuid4()),
        "run": str(uuid4()),
        "request": str(uuid4()),
        "completion": str(uuid4()),
        "execution": case.execution,
        "work": case.work,
        "policy": case.policy,
        "kind": kind,
    }
    with engine.begin() as connection:
        for statement in (
            "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
            "VALUES (:contract,'output_contract',:contract,'1',repeat('a',64))",
            "INSERT INTO atlas_ledger.output_contract_definition (definition_id,schema_name,schema_version,format) "
            "VALUES (:contract,'fixture',1,'parquet')",
            "INSERT INTO atlas_ledger.output_role_requirement (definition_id,role,kind,minimum_count,maximum_count) "
            "VALUES (:contract,'tasks',:kind,1,1)",
            "INSERT INTO atlas_ledger.run "
            "(id,execution_id,work_item_id,stage_key,attempt,code_revision,code_tree_sha256,"
            "code_clean,reuse_key,output_contract_id) "
            "VALUES (:run,:execution,:work,'roles',1,repeat('a',40),repeat('a',64),TRUE,repeat('b',64),:contract)",
        ):
            connection.execute(text(statement), values)
        for binding in inputs:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.run_binding (id,run_id,role,measurement_id,evidence_id,digest) "
                    "VALUES (:id,:run,:role,:measurement,:evidence,:digest)"
                ),
                {
                    "id": str(uuid4()),
                    "run": values["run"],
                    "role": binding.role,
                    "digest": binding.digest,
                    "measurement": str(binding.id) if binding.kind == "measurement" else None,
                    "evidence": str(binding.id) if binding.kind == "evidence" else None,
                },
            )
    return values


def candidate(engine: Engine, values: dict[str, str], *, role: str, invalidated: bool = False) -> str:
    registration, artifact, verified = (str(uuid4()) for _ in range(3))
    values = values | {"registration": registration, "artifact": artifact, "verified": verified, "role": role}
    with engine.begin() as connection:
        for statement in (
            "INSERT INTO atlas_ledger.artifact "
            "(id,kind,uri,object_version,region,sha256,bytes,produced_by_run_id,output_contract_id) "
            "VALUES (:artifact,'tasks',:artifact,'immutable','fixture',repeat('a',64),10,:run,:contract)",
            "INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) VALUES ('artifact',:artifact)",
            "INSERT INTO atlas_ledger.transition "
            "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,"
            "to_state,fencing_token,actor,reason) "
            "VALUES "
            "(:verified,'artifact',:artifact,1,0,'verified','uninitialized','verified',0,"
            "'service:new','verified payload')",
            "INSERT INTO atlas_ledger.output_registration "
            "(id,artifact_id,run_id,role,verification_event_id,work_item_id,fencing_token,owner) "
            "VALUES (:registration,:artifact,:run,:role,:verified,:work,2,'service:new')",
        ):
            connection.execute(text(statement), values)
        if invalidated:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.transition "
                    "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,"
                    "event,from_state,to_state,"
                    "fencing_token,actor,reason) VALUES "
                    "(:invalid,'artifact',:artifact,2,1,:verified,'invalidated','verified',"
                    "'invalidated',0,'service:verifier','checksum no longer matches')"
                ),
                values | {"invalid": str(uuid4())},
            )
    return registration


def finish(connection: Connection, values: dict[str, str], registrations: tuple[str, ...], *, role: str) -> None:
    for statement in (
        "INSERT INTO atlas_ledger.command_receipt (request_id,command,request_sha256,actor,policy_id) "
        "VALUES (:request,'finish_stage',repeat('a',64),'service:new',:policy)",
        "INSERT INTO atlas_ledger.stage_completion "
        "(id,execution_id,stage_key,run_id,generation,command_request_id,reuse_key,work_item_id,fencing_token,owner) "
        "VALUES (:completion,:execution,'roles',:run,1,:request,repeat('b',64),:work,2,'service:new')",
        "INSERT INTO atlas_ledger.finish_stage_result (request_id,completion_id) VALUES (:request,:completion)",
    ):
        connection.execute(text(statement), values)
    for registration in registrations:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.stage_output (completion_id,registration_id,role,run_id) "
                "VALUES (:completion,:registration,:role,:run)"
            ),
            values | {"registration": registration, "role": role},
        )


@pytest.mark.parametrize("count", [0, 1, 2])
def test_finish_stage_enforces_required_output_cardinality(atlas_engine: Engine, atlas_case: AtlasFixture, count: int):
    values = output_stage(atlas_engine, atlas_case)
    registrations = tuple(candidate(atlas_engine, values, role="tasks") for _ in range(count))
    if count == 1:
        with atlas_engine.begin() as connection:
            finish(connection, values, registrations, role="tasks")
    else:
        with pytest.raises(DBAPIError, match="stage output roles do not match"):
            with atlas_engine.begin() as connection:
                finish(connection, values, registrations, role="tasks")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == count
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == (
            1 if count == 1 else 0
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == (
            1 if count == 1 else 0
        )


def test_role_from_another_contract_cannot_satisfy_stage_output(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = output_stage(atlas_engine, atlas_case)
    other = str(uuid4())
    with atlas_engine.begin() as connection:
        for statement in (
            "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
            "VALUES (:id,'output_contract',:id,'1',repeat('b',64))",
            "INSERT INTO atlas_ledger.output_contract_definition (definition_id,schema_name,schema_version,format) "
            "VALUES (:id,'other',1,'parquet')",
            "INSERT INTO atlas_ledger.output_role_requirement (definition_id,role,kind,minimum_count,maximum_count) "
            "VALUES (:id,'alien','artifact',1,1)",
        ):
            connection.execute(text(statement), {"id": other})
    registration = candidate(atlas_engine, values, role="alien")
    with pytest.raises(DBAPIError, match="stage output roles do not match"):
        with atlas_engine.begin() as connection:
            finish(connection, values, (registration,), role="alien")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 0


def test_invalidated_candidate_cannot_become_a_consumable_output(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = output_stage(atlas_engine, atlas_case)
    registration = candidate(atlas_engine, values, role="tasks", invalidated=True)
    with pytest.raises(DBAPIError, match="stage output is mismatched or no longer verified"):
        with atlas_engine.begin() as connection:
            finish(connection, values, (registration,), role="tasks")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_registration").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 0


def test_artifact_invalidation_serializes_with_completion(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = output_stage(atlas_engine, atlas_case)
    registration = candidate(atlas_engine, values, role="tasks")
    contender = create_engine(atlas_engine.url, connect_args={"startup_params": {"lock_timeout": "100ms"}})
    try:
        with atlas_engine.begin() as connection:
            finish(connection, values, (registration,), role="tasks")
            connection.exec_driver_sql("SET CONSTRAINTS ALL IMMEDIATE")
            with pytest.raises(DBAPIError) as error:
                with contender.begin() as other:
                    other.execute(
                        text(
                            "SELECT h.aggregate_id FROM atlas_ledger.aggregate_head h "
                            "JOIN atlas_ledger.output_registration r ON r.artifact_id=h.aggregate_id "
                            "WHERE h.aggregate_type='artifact' AND r.id=:id FOR UPDATE OF h"
                        ),
                        {"id": registration},
                    ).one()
            assert error.value.orig.args[0]["C"] == "55P03"
        with atlas_engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.committed_output").scalar_one() == 1
    finally:
        contender.dispose()


@pytest.mark.parametrize("outcome", ["infra", "failed", "unavailable"])
def test_unverified_measurement_cannot_complete_stage(atlas_engine: Engine, atlas_case: AtlasFixture, outcome: str):
    values = output_stage(atlas_engine, atlas_case, kind="measurement")
    measurement = census(atlas_engine, replace(atlas_case, run=values["run"]), outcome)
    with pytest.raises(DBAPIError):
        with atlas_engine.begin() as connection:
            finish(connection, values, (), role="tasks")
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.stage_evidence (completion_id,role,measurement_id) "
                    "VALUES (:completion,'tasks',:measurement)"
                ),
                values | {"measurement": measurement},
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 0


def test_output_contract_without_declared_roles_cannot_commit(atlas_engine: Engine, atlas_case: AtlasFixture):
    contract = str(uuid4())
    with pytest.raises(DBAPIError):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
                    "VALUES (:id,'output_contract',:id,'1',repeat('a',64))"
                ),
                {"id": contract},
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.output_contract_definition "
                    "(definition_id,schema_name,schema_version,format) VALUES (:id,'empty',1,'none')"
                ),
                {"id": contract},
            )
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.definition WHERE id=:id"), {"id": contract}
            ).scalar_one()
            == 0
        )


def receipt_fact(engine: Engine, case: AtlasFixture, *, verified: bool) -> str:
    evidence = str(uuid4())
    values = {"id": evidence, "run": case.run, "contract": case.contract, "verified": verified}
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO atlas_ledger.evidence (id,kind,run_id) VALUES (:id,'receipt',:run)"), values
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.receipt_evidence "
                "(evidence_id,contract_id,stage_key,input_sha256,output_sha256,producer_revision,verified) "
                "VALUES (:id,:contract,'receipt',repeat('a',64),repeat('b',64),repeat('a',40),:verified)"
            ),
            values,
        )
        if verified:
            connection.execute(
                text("INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) " "VALUES ('evidence',:id)"),
                values,
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.transition "
                    "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,"
                    "to_state,fencing_token,actor,reason) "
                    "VALUES (:event,'evidence',:id,1,0,'verified','uninitialized','verified',0,"
                    "'service:verifier','verified receipt')"
                ),
                values | {"event": str(uuid4())},
            )
    return evidence


def verified_subject(engine: Engine, case: AtlasFixture, kind: str) -> str:
    return census(engine, case, "measured") if kind == "measurement" else receipt_fact(engine, case, verified=True)


def finish_evidence(connection: Connection, values: dict[str, str], subject: str, kind: str) -> None:
    finish(connection, values, (), role="tasks")
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.stage_evidence (completion_id,role,measurement_id,evidence_id) "
            "VALUES (:completion,'tasks',:measurement,:evidence)"
        ),
        values
        | {
            "measurement": subject if kind == "measurement" else None,
            "evidence": subject if kind == "evidence" else None,
        },
    )


@pytest.mark.parametrize("kind", ["measurement", "evidence"])
def test_verified_same_run_evidence_completes_stage(atlas_engine: Engine, atlas_case: AtlasFixture, kind: str):
    values = output_stage(atlas_engine, atlas_case, kind=kind)
    subject = verified_subject(atlas_engine, replace(atlas_case, run=values["run"]), kind)
    with atlas_engine.begin() as connection:
        finish_evidence(connection, values, subject, kind)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 1


@pytest.mark.parametrize("kind", ["measurement", "evidence"])
@pytest.mark.parametrize("bound", [False, True])
def test_foreign_run_evidence_requires_a_sealed_input_binding(
    atlas_engine: Engine, atlas_case: AtlasFixture, kind: str, bound: bool
):
    subject = verified_subject(atlas_engine, atlas_case, kind)
    binding = RunBinding(role="prior-proof", kind=kind, id=UUID(subject), digest="a" * 64)
    values = output_stage(atlas_engine, atlas_case, kind=kind, inputs=(binding,) if bound else ())
    if bound:
        with atlas_engine.begin() as connection:
            finish_evidence(connection, values, subject, kind)
    else:
        with pytest.raises(DBAPIError, match="stage evidence must be verified"):
            with atlas_engine.begin() as connection:
                finish_evidence(connection, values, subject, kind)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == int(
            bound
        )


@pytest.mark.parametrize("kind", ["measurement", "evidence"])
def test_invalidated_bound_input_cannot_complete_stage(atlas_engine: Engine, atlas_case: AtlasFixture, kind: str):
    subject = verified_subject(atlas_engine, atlas_case, kind)
    binding = RunBinding(role="prior-proof", kind=kind, id=UUID(subject), digest="a" * 64)
    values = output_stage(atlas_engine, atlas_case, kind=kind, inputs=(binding,))
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,from_state,to_state,"
                "fencing_token,actor,reason) SELECT :event,aggregate_type,aggregate_id,2,1,"
                "event_id,'invalidated','verified',"
                "'invalidated',0,'service:verifier','input invalidated' FROM atlas_ledger.aggregate_head "
                "WHERE aggregate_type=:kind AND aggregate_id=:id"
            ),
            {"id": subject, "kind": kind, "event": str(uuid4())},
        )
    with pytest.raises(DBAPIError, match="stage evidence must be verified"):
        with atlas_engine.begin() as connection:
            finish_evidence(connection, values, subject, kind)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 0


def test_unverified_receipt_cannot_complete_stage(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = output_stage(atlas_engine, atlas_case, kind="evidence")
    subject = receipt_fact(atlas_engine, replace(atlas_case, run=values["run"]), verified=False)
    with pytest.raises(DBAPIError, match="stage evidence must be verified"):
        with atlas_engine.begin() as connection:
            finish_evidence(connection, values, subject, "evidence")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 0


@pytest.mark.parametrize("kind", ["measurement", "evidence"])
def test_cited_evidence_heads_are_locked_until_completion_commit(
    atlas_engine: Engine, atlas_case: AtlasFixture, kind: str
):
    values = output_stage(atlas_engine, atlas_case, kind=kind)
    subject = verified_subject(atlas_engine, replace(atlas_case, run=values["run"]), kind)
    contender = create_engine(atlas_engine.url, connect_args={"startup_params": {"lock_timeout": "100ms"}})
    try:
        with atlas_engine.begin() as connection:
            finish_evidence(connection, values, subject, kind)
            connection.exec_driver_sql("SET CONSTRAINTS ALL IMMEDIATE")
            with pytest.raises(DBAPIError) as error:
                with contender.begin() as other:
                    other.execute(
                        text(
                            "SELECT aggregate_id FROM atlas_ledger.aggregate_head "
                            "WHERE aggregate_type=:kind AND aggregate_id=:id FOR UPDATE"
                        ),
                        {"id": subject, "kind": kind},
                    ).one()
            assert error.value.orig.args[0]["C"] == "55P03"
        with atlas_engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 1
    finally:
        contender.dispose()


def test_failed_superseding_attempt_does_not_block_verified_stage_evidence(
    atlas_engine: Engine, atlas_case: AtlasFixture
):
    values = output_stage(atlas_engine, atlas_case, kind="measurement")
    subject = census(atlas_engine, replace(atlas_case, run=values["run"]), "measured")
    with atlas_engine.begin() as connection:
        later = str(uuid4())
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.measurement "
                "(id,kind,protocol_definition_id,run_id,outcome,reason_code,"
                "subject_population_id,verified,supersedes_id) "
                "VALUES (:id,'census',:protocol,:run,'infra','retry_failed',:population,FALSE,:prior)"
            ),
            {
                "id": later,
                "protocol": atlas_case.protocol,
                "run": values["run"],
                "population": atlas_case.population,
                "prior": subject,
            },
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.census_measurement " "(measurement_id,population_id) VALUES (:id,:population)"
            ),
            {"id": later, "population": atlas_case.population},
        )
    with atlas_engine.begin() as connection:
        finish_evidence(connection, values, subject, "measurement")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.stage_completion").scalar_one() == 1
