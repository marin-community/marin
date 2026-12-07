# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A sealed workspace and exact dispatch contract for real PostgreSQL tests."""

from dataclasses import replace
from uuid import UUID, uuid4

from sqlalchemy import Connection, Engine, text

from finestore.atlas.dispatch import (
    DispatchPlan,
    DispatchResources,
    DispatchRetries,
    SecretReference,
    dispatch_plan_sha256,
)
from finestore.atlas.dispatch_store import register_dispatch_contract
from finestore.testing.atlas import AtlasFixture, take_over


def seed_dispatch_plan(
    connection: Connection, case: AtlasFixture, intent_id: str, *, maximum_cost_microunits: int
) -> DispatchPlan:
    workspace = str(uuid4())
    values = {"workspace": workspace, "run": case.run, "contract": case.contract, "event": str(uuid4())}
    for statement in (
        "INSERT INTO atlas_ledger.artifact "
        "(id,kind,uri,object_version,region,sha256,bytes,produced_by_run_id,output_contract_id) "
        "VALUES (:workspace,'workspace',:workspace,'immutable','fixture',repeat('a',64),10,:run,:contract)",
        "INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) VALUES ('artifact',:workspace)",
        "INSERT INTO atlas_ledger.transition "
        "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,"
        "to_state,fencing_token,actor,reason) "
        "VALUES "
        "(:event,'artifact',:workspace,1,0,'verified','uninitialized','verified',0,"
        "'service:fixture','sealed workspace')",
    ):
        connection.execute(text(statement), values)
    plan = DispatchPlan(
        contract_version=1,
        intent_id=UUID(intent_id),
        target_cluster="fixture",
        scheduler_job_name=f"/fixture/original-parent/atlas-{UUID(intent_id).hex}",
        entrypoint_definition_id=UUID(case.policy),
        workspace_artifact_id=UUID(workspace),
        environment_definition_id=None,
        argv=("python", "-m", "fixture.root", "--label", "exact spaces; $literal", ""),
        resources=DispatchResources(
            cpu_millicores=1000,
            memory_bytes=1_000_000,
            disk_bytes=10_000_000,
            gpu_count=0,
            gpu_kind=None,
            region="fixture",
            container_profile="sandbox",
            network_mode="disabled",
        ),
        retries=DispatchRetries(
            failure_retries=1,
            preemption_retries=0,
            max_task_failures=1,
            timeout_seconds=300,
            scheduling_timeout_seconds=60,
        ),
        secrets=(SecretReference(environment_name="FIXTURE_TOKEN", provider="environment", reference="FIXTURE_TOKEN"),),
        maximum_cost_microunits=maximum_cost_microunits,
    )
    return plan


def seed_dispatch_intent(
    connection: Connection, case: AtlasFixture, *, intent_id: str, request_sha256: str
) -> dict[str, str]:
    values = {name: str(uuid4()) for name in ("request", "observation", "event")}
    values |= {
        "intent": intent_id,
        "work": case.work,
        "run": case.run,
        "execution": case.execution,
        "policy": case.policy,
        "plan_sha256": request_sha256,
    }
    values["lease"] = str(
        connection.execute(
            text(
                "SELECT event_id FROM atlas_ledger.aggregate_head WHERE "
                "aggregate_type='work_item' AND aggregate_id=:work"
            ),
            values,
        ).scalar_one()
    )
    for statement in (
        "INSERT INTO atlas_ledger.command_receipt (request_id,command,request_sha256,actor,policy_id) "
        "VALUES (:request,'start_work',repeat('a',64),'service:new',:policy)",
        "INSERT INTO atlas_ledger.start_work_result "
        "(request_id,execution_id,run_id,work_item_id,lease_event_id) VALUES (:request,:execution,:run,:work,:lease)",
        "INSERT INTO atlas_ledger.dispatch_intent "
        "(id,execution_id,run_id,command_request_id,target_cluster,entrypoint_definition_id,"
        "request_sha256,work_item_id,fencing_token,owner) VALUES "
        "(:intent,:execution,:run,:request,'fixture',:policy,:plan_sha256,:work,2,'service:new')",
    ):
        connection.execute(text(statement), values)
    return values


def seed_dispatched_run(
    engine: Engine,
    case: AtlasFixture,
    *,
    maximum_cost_microunits: int,
    scheduler_job_name: str | None = None,
    failure_retries: int = 1,
) -> dict[str, str]:
    take_over(engine, case)
    with engine.begin() as connection:
        intent_id = str(uuid4())
        plan = seed_dispatch_plan(connection, case, intent_id, maximum_cost_microunits=maximum_cost_microunits)
        plan = plan.model_copy(update={"retries": plan.retries.model_copy(update={"failure_retries": failure_retries})})
        if scheduler_job_name is not None:
            plan = plan.model_copy(update={"scheduler_job_name": scheduler_job_name})
        values = seed_dispatch_intent(connection, case, intent_id=intent_id, request_sha256=dispatch_plan_sha256(plan))
        values["scheduler_job"] = plan.scheduler_job_name
        register_dispatch_contract(connection, plan)
    return values


def seed_another_stage(engine: Engine, case: AtlasFixture, *, stage_key: str) -> AtlasFixture:
    """Add a separate work item in the same execution's budget domain."""
    other = replace(case, work=str(uuid4()), run=str(uuid4()), lease_event=str(uuid4()))
    values = {
        "work": other.work,
        "run": other.run,
        "execution": case.execution,
        "source": case.source,
        "contract": case.contract,
        "event": other.lease_event,
        "stage": stage_key,
    }
    with engine.begin() as connection:
        for statement in (
            "INSERT INTO atlas_ledger.work_item (id,execution_id,source_id,kind,priority,idempotency_key) "
            "VALUES (:work,:execution,:source,'intake',1,:work)",
            "INSERT INTO atlas_ledger.run "
            "(id,execution_id,work_item_id,stage_key,attempt,code_revision,code_tree_sha256,"
            "code_clean,reuse_key,output_contract_id) "
            "VALUES (:run,:execution,:work,:stage,1,repeat('a',40),repeat('a',64),TRUE,repeat('b',64),:contract)",
            "INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) VALUES ('work_item',:work)",
            "INSERT INTO atlas_ledger.transition "
            "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,fencing_token,"
            "actor,reason,owner,lease_expires_at) VALUES (:event,'work_item',:work,1,0,'claimed','uninitialized',"
            "'claimed',1,'service:old','fixture lease','service:old',clock_timestamp()-interval '1 hour')",
        ):
            connection.execute(text(statement), values)
    return other
