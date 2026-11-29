# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from finestore.testing.atlas import AtlasFixture, take_over
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def output_stage(engine: Engine, case: AtlasFixture) -> dict[str, str]:
    take_over(engine, case)
    values = {
        "contract": str(uuid4()),
        "run": str(uuid4()),
        "request": str(uuid4()),
        "completion": str(uuid4()),
        "execution": case.execution,
        "work": case.work,
        "policy": case.policy,
    }
    with engine.begin() as connection:
        for statement in (
            "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
            "VALUES (:contract,'output_contract',:contract,'1',repeat('a',64))",
            "INSERT INTO atlas_ledger.output_contract_definition (definition_id,schema_name,schema_version,format) "
            "VALUES (:contract,'fixture',1,'parquet')",
            "INSERT INTO atlas_ledger.output_role_requirement (definition_id,role,kind,minimum_count,maximum_count) "
            "VALUES (:contract,'tasks','artifact',1,1)",
            "INSERT INTO atlas_ledger.run "
            "(id,execution_id,work_item_id,stage_key,attempt,code_revision,code_tree_sha256,"
            "code_clean,reuse_key,output_contract_id) "
            "VALUES (:run,:execution,:work,'roles',1,repeat('a',40),repeat('a',64),TRUE,repeat('b',64),:contract)",
        ):
            connection.execute(text(statement), values)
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
