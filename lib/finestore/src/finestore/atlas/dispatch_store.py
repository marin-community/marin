# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Persist and reconstruct sealed dispatch contracts within PostgreSQL transactions."""

from uuid import UUID

from sqlalchemy import Connection, text

from finestore.atlas.dispatch import (
    DispatchPlan,
    DispatchResources,
    DispatchRetries,
    SecretReference,
    dispatch_plan_sha256,
)


def register_dispatch_contract(connection: Connection, plan: DispatchPlan) -> None:
    """Attach exact inputs and reserve budget in the intent's creation transaction.

    PostgreSQL checks the current work fence, aggregate budget, verified workspace
    and contiguous argv, then seals the descriptor and references on commit.
    Resolving a secret or submitting a job belongs outside this transaction.
    """
    intent = connection.execute(
        text(
            "SELECT request_sha256,target_cluster,entrypoint_definition_id FROM "
            "atlas_ledger.dispatch_intent WHERE id=:id"
        ),
        {"id": str(plan.intent_id)},
    ).one()
    if (intent.request_sha256, intent.target_cluster, str(intent.entrypoint_definition_id)) != (
        dispatch_plan_sha256(plan),
        plan.target_cluster,
        str(plan.entrypoint_definition_id),
    ):
        raise ValueError("dispatch descriptor differs from its persisted intent")
    values = (
        plan.resources.model_dump()
        | plan.retries.model_dump()
        | {
            "intent": str(plan.intent_id),
            "version": plan.contract_version,
            "scheduler_job": plan.scheduler_job_name,
            "workspace": str(plan.workspace_artifact_id),
            "environment": str(plan.environment_definition_id) if plan.environment_definition_id is not None else None,
            "cost": plan.maximum_cost_microunits,
        }
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.dispatch_descriptor "
            "(intent_id,contract_version,scheduler_job_name,workspace_artifact_id,environment_definition_id,"
            "cpu_millicores,memory_bytes,disk_bytes,"
            "gpu_count,gpu_kind,region,container_profile,network_mode,failure_retries,preemption_retries,"
            "max_task_failures,timeout_seconds,scheduling_timeout_seconds) VALUES "
            "(:intent,:version,:scheduler_job,:workspace,:environment,:cpu_millicores,:memory_bytes,:disk_bytes,"
            ":gpu_count,:gpu_kind,"
            ":region,:container_profile,:network_mode,:failure_retries,:preemption_retries,:max_task_failures,"
            ":timeout_seconds,:scheduling_timeout_seconds)"
        ),
        values,
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.dispatch_argument (intent_id,ordinal,argument) VALUES (:intent,:ordinal,:argument)"
        ),
        [{"intent": values["intent"], "ordinal": ordinal, "argument": arg} for ordinal, arg in enumerate(plan.argv)],
    )
    if plan.secrets:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_secret_reference "
                "(intent_id,ordinal,environment_name,provider,reference) "
                "VALUES (:intent,:ordinal,:environment_name,:provider,:reference)"
            ),
            [
                reference.model_dump() | {"intent": values["intent"], "ordinal": ordinal}
                for ordinal, reference in enumerate(plan.secrets)
            ],
        )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.budget_reservation "
            "(intent_id,execution_id,run_id,work_item_id,fencing_token,owner,maximum_cost_microunits) "
            "SELECT id,execution_id,run_id,work_item_id,fencing_token,owner,:cost "
            "FROM atlas_ledger.dispatch_intent WHERE id=:intent"
        ),
        values,
    )


def load_dispatch_contract(connection: Connection, intent_id: UUID) -> DispatchPlan:
    """Reconstruct the exact descriptor after CLI loss, without resolving secrets."""
    values = {"intent": str(intent_id)}
    row = (
        connection.execute(
            text(
                "SELECT d.*,b.maximum_cost_microunits,i.target_cluster,i.entrypoint_definition_id,i.request_sha256 "
                "FROM atlas_ledger.dispatch_descriptor d JOIN atlas_ledger.dispatch_intent i ON i.id=d.intent_id "
                "JOIN atlas_ledger.budget_reservation b ON b.intent_id=d.intent_id WHERE d.intent_id=:intent"
            ),
            values,
        )
        .mappings()
        .one()
    )
    argv = tuple(
        connection.execute(
            text("SELECT argument FROM atlas_ledger.dispatch_argument WHERE intent_id=:intent ORDER BY ordinal"),
            values,
        ).scalars()
    )
    secrets = tuple(
        SecretReference.model_validate(dict(reference))
        for reference in connection.execute(
            text(
                "SELECT environment_name,provider,reference FROM atlas_ledger.dispatch_secret_reference "
                "WHERE intent_id=:intent ORDER BY ordinal"
            ),
            values,
        ).mappings()
    )
    plan = DispatchPlan(
        contract_version=row["contract_version"],
        intent_id=intent_id,
        target_cluster=row["target_cluster"],
        scheduler_job_name=row["scheduler_job_name"],
        entrypoint_definition_id=row["entrypoint_definition_id"],
        workspace_artifact_id=row["workspace_artifact_id"],
        environment_definition_id=row["environment_definition_id"],
        argv=argv,
        resources=DispatchResources.model_validate({field: row[field] for field in DispatchResources.model_fields}),
        retries=DispatchRetries.model_validate({field: row[field] for field in DispatchRetries.model_fields}),
        secrets=secrets,
        maximum_cost_microunits=row["maximum_cost_microunits"],
    )
    if dispatch_plan_sha256(plan) != row["request_sha256"]:
        raise ValueError("stored dispatch descriptor differs from its intent digest")
    return plan
