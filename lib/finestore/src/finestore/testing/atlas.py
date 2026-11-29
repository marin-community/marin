# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Small relational Atlas fixture for real PostgreSQL behavior tests."""

from dataclasses import dataclass, fields
from uuid import uuid4

from sqlalchemy import Connection, Engine, text


@dataclass(frozen=True)
class AtlasFixture:
    source: str
    version: str
    contract: str
    policy: str
    protocol: str
    execution: str
    work: str
    run: str
    artifact: str
    population: str
    other_population: str
    lease_event: str


def seed_atlas(connection: Connection) -> AtlasFixture:
    case = AtlasFixture(**{field.name: str(uuid4()) for field in fields(AtlasFixture)})
    values = {field.name: getattr(case, field.name) for field in fields(case)}
    statements = (
        "INSERT INTO atlas_ledger.source (id,canonical_id,display_name,upstream_url) "
        "VALUES (:source,:source,'fixture','https://example.invalid/source')",
        "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) VALUES "
        "(:contract,'output_contract','fixture','1',repeat('a',64)),"
        "(:policy,'policy','fixture','1',repeat('b',64)),"
        "(:protocol,'protocol','fixture','1',repeat('c',64))",
        "INSERT INTO atlas_ledger.output_contract_definition "
        "(definition_id,schema_name,schema_version,format) VALUES (:contract,'fixture',1,'parquet')",
        "INSERT INTO atlas_ledger.policy_definition "
        "(definition_id,policy_description,evaluator_entrypoint,evaluator_revision) "
        "VALUES (:policy,'fixture policy','fixture.policy',repeat('a',40))",
        "INSERT INTO atlas_ledger.protocol_definition "
        "(definition_id,protocol_description,required_count,evaluator_entrypoint,evaluator_revision) "
        "VALUES (:protocol,'fixture protocol',2,'fixture.protocol',repeat('a',40))",
        "INSERT INTO atlas_ledger.execution "
        "(id,workflow,source_id,intended_use,policy_id,requested_by,request_sha256,retry_budget,cost_budget_microunits) "
        "VALUES (:execution,'ingest',:source,'train',:policy,'service:fixture',repeat('a',64),1,100)",
        "INSERT INTO atlas_ledger.work_item (id,execution_id,source_id,kind,priority,idempotency_key) "
        "VALUES (:work,:execution,:source,'intake',1,:work)",
        "INSERT INTO atlas_ledger.run "
        "(id,execution_id,work_item_id,stage_key,attempt,code_revision,code_tree_sha256,"
        "code_clean,reuse_key,output_contract_id) "
        "VALUES (:run,:execution,:work,'convert',1,repeat('a',40),repeat('a',64),TRUE,repeat('b',64),:contract)",
        "INSERT INTO atlas_ledger.artifact "
        "(id,kind,uri,object_version,region,sha256,bytes,rows,produced_by_run_id,output_contract_id) "
        "VALUES (:artifact,'tasks','s3://fixture/tasks','1','fixture',repeat('a',64),20,2,:run,:contract)",
        "INSERT INTO atlas_ledger.source_version "
        "(id,source_id,intended_use,upstream_repository,full_revision,identity_sha256,files_manifest_sha256) "
        "VALUES (:version,:source,'train','fixture',repeat('a',40),repeat('a',64),repeat('b',64))",
        "INSERT INTO atlas_ledger.population "
        "(id,source_version_id,role,task_count,membership_digest,membership_artifact_id,produced_by_run_id) "
        "VALUES (:population,:version,'sample_panel',2,repeat('a',64),:artifact,:run),"
        "(:other_population,:version,'retained',2,repeat('b',64),:artifact,:run)",
        "INSERT INTO atlas_ledger.task_identity (task_id,identity_definition_id) "
        "VALUES (repeat('1',64),:protocol),(repeat('2',64),:protocol)",
        "INSERT INTO atlas_ledger.task_index "
        "(population_id,task_id,identity_definition_id,task_version,payload_artifact_id,payload_row) "
        "VALUES (:population,repeat('1',64),:protocol,repeat('a',64),:artifact,0),"
        "(:population,repeat('2',64),:protocol,repeat('b',64),:artifact,1),"
        "(:other_population,repeat('1',64),:protocol,repeat('a',64),:artifact,0),"
        "(:other_population,repeat('2',64),:protocol,repeat('b',64),:artifact,1)",
        "INSERT INTO atlas_ledger.task_occurrence "
        "(population_id,ordinal,task_id,upstream_task_id,task_version,payload_artifact_id,payload_row) "
        "VALUES (:population,0,repeat('1',64),'one',repeat('a',64),:artifact,0),"
        "(:population,1,repeat('2',64),'two',repeat('b',64),:artifact,1),"
        "(:other_population,0,repeat('1',64),'other-one',repeat('a',64),:artifact,0),"
        "(:other_population,1,repeat('2',64),'other-two',repeat('b',64),:artifact,1)",
        "INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) VALUES ('work_item',:work)",
        "INSERT INTO atlas_ledger.transition "
        "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
        "fencing_token,actor,reason,owner,lease_expires_at) VALUES "
        "(:lease_event,'work_item',:work,1,0,'claimed','uninitialized','claimed',1,"
        "'service:old','fixture lease','service:old',clock_timestamp()-interval '1 hour')",
    )
    for statement in statements:
        connection.execute(text(statement), values)
    return case


def seed_reviewer(connection: Connection) -> str:
    reviewer, rubric, backend = (str(uuid4()) for _ in range(3))
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) VALUES "
            "(:reviewer,'reviewer','fixture','1',repeat('d',64)),"
            "(:rubric,'rubric','fixture','1',repeat('e',64)),"
            "(:backend,'backend_profile','fixture','1',repeat('f',64))"
        ),
        {"reviewer": reviewer, "rubric": rubric, "backend": backend},
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.rubric_definition (definition_id,rubric_text,parser_contract_id) "
            "SELECT :rubric,'fixture rubric',definition_id FROM atlas_ledger.output_contract_definition"
        ),
        {"rubric": rubric},
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.backend_profile_definition "
            "(definition_id,backend,region,cpu_millicores,memory_bytes,disk_bytes,"
            "gpu_count,network_mode,container_profile) "
            "VALUES (:backend,'fixture','fixture',1000,1000,0,0,'disabled','sandbox')"
        ),
        {"backend": backend},
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.reviewer_definition "
            "(definition_id,model_identity,model_revision,tokenizer_revision,chat_template_sha256,prompt_text,"
            "rubric_definition_id,serving_profile_id) "
            "VALUES (:reviewer,'fixture','1','1',repeat('a',64),'fixture prompt',:rubric,:backend)"
        ),
        {"reviewer": reviewer, "rubric": rubric, "backend": backend},
    )
    return reviewer


def take_over(engine: Engine, case: AtlasFixture) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,"
                "from_state,to_state,fencing_token,actor,reason,owner,lease_expires_at) VALUES "
                "(:id,'work_item',:work,2,1,:prior,'claimed','claimed','claimed',2,'service:new',"
                "'takeover','service:new',clock_timestamp()+interval '1 hour')"
            ),
            {"id": str(uuid4()), "work": case.work, "prior": case.lease_event},
        )


def verify_artifact(engine: Engine, case: AtlasFixture) -> str:
    event = str(uuid4())
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) " "VALUES ('artifact',:id)"),
            {"id": case.artifact},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
                "fencing_token,actor,reason) VALUES (:event,'artifact',:id,1,0,'verified',"
                "'uninitialized','verified',0,'service:verifier','digest checked')"
            ),
            {"id": case.artifact, "event": event},
        )
    return event


def census(engine: Engine, case: AtlasFixture, outcome: str) -> str:
    measurement = str(uuid4())
    event = str(uuid4()) if outcome == "measured" else None
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.measurement "
                "(id,kind,protocol_definition_id,run_id,outcome,reason_code,subject_population_id,"
                "verified,verification_event_id) "
                "VALUES (:id,'census',:protocol,:run,:outcome,'fixture',:population,:verified,:event)"
            ),
            {
                "id": measurement,
                "protocol": case.protocol,
                "run": case.run,
                "outcome": outcome,
                "population": case.population,
                "verified": event is not None,
                "event": event,
            },
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.census_measurement "
                "(measurement_id,population_id,assessed_count) VALUES (:id,:population,:count)"
            ),
            {"id": measurement, "population": case.population, "count": 2 if event else None},
        )
        if event is not None:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) " "VALUES ('measurement',:id)"
                ),
                {"id": measurement},
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.transition "
                    "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
                    "fencing_token,actor,reason) VALUES (:event,'measurement',:id,1,0,'verified',"
                    "'uninitialized','verified',0,'service:verifier','typed evidence checked')"
                ),
                {"id": measurement, "event": event},
            )
    return measurement


def seed_admission(connection: Connection, case: AtlasFixture) -> tuple[str, str]:
    transition, admission = str(uuid4()), str(uuid4())
    values = {
        "transition": transition,
        "admission": admission,
        "source": case.source,
        "version": case.version,
        "population": case.population,
        "policy": case.policy,
    }
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.decision "
            "(id,kind,source_id,source_version_id,authority,policy_id,reason_code,reason_text) VALUES "
            "(:transition,'transition',:source,:version,'service:fixture',:policy,'qualified','all claims cleared'),"
            "(:admission,'admission',:source,:version,'service:fixture',:policy,'qualified','qualified population')"
        ),
        values,
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.transition_decision "
            "(decision_id,source_id,source_version_id,from_state,to_state,expected_revision,admitted_population_id) "
            "VALUES (:transition,:source,:version,'Excluded','Admitted',0,:population)"
        ),
        values,
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.admission_decision (decision_id,population_id,transition_decision_id) "
            "VALUES (:admission,:population,:transition)"
        ),
        values,
    )
    return transition, admission
