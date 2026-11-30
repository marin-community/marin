# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claim a stage and persist its recoverable dispatch before any scheduler call."""

from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from sqlalchemy import Connection, text

from finestore.atlas.commands import StartWork, WorkStarted
from finestore.atlas.dispatch import dispatch_plan_sha256
from finestore.atlas.dispatch_store import register_dispatch_contract
from finestore.atlas.execution_budget import check_retry_capacity
from finestore.atlas.execution_store import ExecutionConflict, Head, check_revision, create_head, event, head, insert_row
from finestore.atlas.run_inputs import bind_inputs, stage_reuse_key
from finestore.atlas.transactions import CommandTransaction
from finestore.atlas.types import Lease, Workflow

WORK_KIND = {
    Workflow.INGEST: "intake",
    Workflow.REPAIR: "repair",
    Workflow.DRIFT: "drift",
    Workflow.BUILD: "build",
    Workflow.QC: "review",
    Workflow.DIFFICULTY: "difficulty",
}


def start_work(transaction: CommandTransaction, command: StartWork) -> WorkStarted:
    connection = transaction.connection
    request = command.context.request_id
    if not transaction.replayed:
        _start(connection, command, transaction.request_sha256)
    row = (
        connection.execute(
            text(
                "SELECT r.*,t.revision,t.fencing_token,t.owner,t.lease_expires_at FROM atlas_ledger.start_work_result r "
                "JOIN atlas_ledger.transition t ON t.id=r.lease_event_id WHERE r.request_id=:request"
            ),
            {"request": str(request)},
        )
        .mappings()
        .one()
    )
    return WorkStarted(
        receipt=transaction.receipt(),
        execution_id=row["execution_id"],
        run_id=row["run_id"],
        lease=Lease(
            work_item_id=row["work_item_id"],
            revision=row["revision"],
            fencing_token=row["fencing_token"],
            owner=row["owner"],
            expires_at=row["lease_expires_at"],
        ),
    )


def _source(connection: Connection, command: StartWork, continuing: bool) -> None:
    if command.source_id is None:
        if command.workflow in (Workflow.INGEST, Workflow.REPAIR) or command.candidate is not None:
            raise ExecutionConflict("ingest and repair require exactly one source")
        return
    source = (
        connection.execute(text("SELECT * FROM atlas_ledger.source WHERE id=:id"), {"id": str(command.source_id)})
        .mappings()
        .one_or_none()
    )
    if command.workflow == Workflow.INGEST and not continuing:
        candidate = command.candidate
        if (
            source is not None
            or candidate is None
            or candidate.id != command.source_id
            or command.source_version_id is not None
        ):
            raise ExecutionConflict("ingest requires a catalog-unknown source candidate")
        known = connection.execute(
            text(
                "SELECT 1 FROM atlas_ledger.source_alias WHERE alias=:name "
                "UNION ALL SELECT 1 FROM atlas_ledger.source WHERE canonical_id=:name"
            ),
            {"name": candidate.canonical_id},
        ).first()
        if known is not None or command.expected_registration is not None or command.expected_lifecycle is not None:
            raise ExecutionConflict("ingest source is already known or has a starting lifecycle")
        insert_row(connection, "source", candidate.model_dump())
        registration = create_head(connection, "source_registration", candidate.id)
        event(
            connection,
            registration,
            kind="source_registration",
            action="registered",
            state="registered",
            actor=command.context.actor,
            request=command.context.request_id,
            reason="unknown source intake",
        )
        create_head(connection, "source_lifecycle", candidate.id)
        return
    if source is None or command.candidate is not None:
        raise ExecutionConflict("existing work requires an existing source, without a new candidate")
    registration = head(connection, "source_registration", command.source_id)
    lifecycle = head(connection, "source_lifecycle", command.source_id)
    check_revision(registration, command.expected_registration)
    check_revision(lifecycle, command.expected_lifecycle)
    if registration.state != "registered":
        raise ExecutionConflict("source is not registered in this ledger authority")
    if command.workflow == Workflow.INGEST and lifecycle.state not in ("uninitialized", "Unknown", "Pending"):
        raise ExecutionConflict("ingest continuation is no longer eligible")
    if command.workflow == Workflow.REPAIR:
        if command.source_version_id is None:
            raise ExecutionConflict("repair requires a real pinned version")
        version = connection.execute(
            text(
                "SELECT full_revision,intended_use FROM atlas_ledger.source_version "
                "WHERE id=:version AND source_id=:source "
                "AND atlas_ledger.has_open_claims(:source,id)"
            ),
            {"version": str(command.source_version_id), "source": str(command.source_id)},
        ).first()
        if lifecycle.state != "Excluded" or version is None or version.intended_use != command.intended_use:
            raise ExecutionConflict("repair requires a pinned Excluded source with open typed Reasons")


@dataclass(frozen=True)
class WorkClaim:
    event_id: UUID
    fencing_token: int


def _start(connection: Connection, command: StartWork, request_sha256: str) -> None:
    _execution(connection, command, request_sha256)
    held = _work(connection, command)
    prior = _stage(connection, command)
    claim = _claim(connection, command, held)
    _record_run(connection, command, prior)
    _record_dispatch(connection, command, claim)


def _execution(connection: Connection, command: StartWork, request_sha256: str) -> None:
    stage, actor = command.stage, command.context.actor
    execution = (
        connection.execute(
            text("SELECT * FROM atlas_ledger.execution WHERE id=:id FOR NO KEY UPDATE"),
            {"id": str(command.execution_id)},
        )
        .mappings()
        .one_or_none()
    )
    _source(connection, command, execution is not None)
    if execution is None:
        if stage.attempt != 1:
            raise ExecutionConflict("a new execution starts at attempt one")
        insert_row(
            connection,
            "execution",
            {
                "id": command.execution_id,
                "workflow": command.workflow,
                "source_id": command.source_id,
                "intended_use": command.intended_use,
                "policy_id": command.context.policy_id,
                "requested_by": actor,
                "request_sha256": request_sha256,
                "retry_budget": command.retry_budget,
                "cost_budget_microunits": command.cost_budget_microunits,
            },
        )
    elif tuple(
        execution[k]
        for k in ("workflow", "source_id", "intended_use", "policy_id", "retry_budget", "cost_budget_microunits")
    ) != (
        command.workflow,
        command.source_id,
        command.intended_use,
        command.context.policy_id,
        command.retry_budget,
        command.cost_budget_microunits,
    ):
        raise ExecutionConflict("execution inputs and budgets are immutable")


def _work(connection: Connection, command: StartWork) -> Head:
    active = connection.execute(
        text(
            "SELECT w.id FROM atlas_ledger.work_item w JOIN atlas_ledger.aggregate_head h "
            "ON h.aggregate_type='work_item' AND h.aggregate_id=w.id "
            "WHERE w.source_id=:source AND w.id<>:work AND h.owner IS NOT NULL "
            "AND (h.lease_expires_at>clock_timestamp() OR EXISTS "
            "(SELECT 1 FROM atlas_ledger.dispatch_claim d WHERE d.work_item_id=w.id AND "
            "((d.state='RUNNING' AND d.lease_expires_at>atlas_ledger.dispatch_clock()) OR "
            "(d.state='SUBMITTED' AND d.start_deadline_at>atlas_ledger.dispatch_clock())))) LIMIT 1"
        ),
        {"source": str(command.source_id) if command.source_id else None, "work": str(command.work_item_id)},
    ).first()
    if active is not None:
        raise ExecutionConflict("another active lane owns this source")
    work = (
        connection.execute(text("SELECT * FROM atlas_ledger.work_item WHERE id=:id"), {"id": str(command.work_item_id)})
        .mappings()
        .one_or_none()
    )
    if work is None:
        insert_row(
            connection,
            "work_item",
            {
                "id": command.work_item_id,
                "execution_id": command.execution_id,
                "source_id": command.source_id,
                "source_version_id": command.source_version_id,
                "kind": WORK_KIND[command.workflow],
                "priority": 0,
                "idempotency_key": command.idempotency_key,
            },
        )
        held = create_head(connection, "work_item", command.work_item_id)
    else:
        if (work["execution_id"], work["source_id"], work["source_version_id"], work["idempotency_key"]) != (
            command.execution_id,
            command.source_id,
            command.source_version_id,
            command.idempotency_key,
        ):
            raise ExecutionConflict("work identity belongs to different immutable inputs")
        held = head(connection, "work_item", command.work_item_id)
    return held


def _stage(connection: Connection, command: StartWork) -> UUID | None:
    stage = command.stage
    prior = connection.execute(
        text(
            "SELECT id,attempt FROM atlas_ledger.run WHERE execution_id=:execution AND stage_key=:stage "
            "ORDER BY attempt DESC LIMIT 1"
        ),
        {"execution": str(command.execution_id), "stage": stage.stage_key},
    ).first()
    if stage.attempt != (prior.attempt + 1 if prior else 1) or stage.attempt > command.retry_budget + 1:
        raise ExecutionConflict("stage attempt is stale or exceeds the execution retry budget")
    check_retry_capacity(
        connection,
        command.execution_id,
        limit=command.retry_budget,
        additional=int(stage.attempt > 1)
        + command.dispatch.retries.failure_retries
        + command.dispatch.retries.preemption_retries,
    )
    definitions = (
        stage.output_contract_id,
        command.dispatch.entrypoint_definition_id,
        command.dispatch.environment_definition_id,
    )
    for definition in definitions:
        if (
            definition is not None
            and connection.execute(
                text("SELECT 1 FROM atlas_ledger.definition_retirement WHERE definition_id=:id"), {"id": str(definition)}
            ).first()
        ):
            raise ExecutionConflict("stage contract, entrypoint or runtime definition is retired")
    if not stage.code.clean:
        raise ExecutionConflict("execution requires a clean code identity")
    contract_digest = connection.execute(
        text("SELECT digest FROM atlas_ledger.definition WHERE id=:id"), {"id": str(stage.output_contract_id)}
    ).scalar_one()
    if stage_reuse_key(stage, contract_digest) != stage.reuse_key:
        raise ExecutionConflict("reuse key does not describe the stage inputs, definitions, code and output contract")
    return UUID(str(prior.id)) if prior is not None else None


def _claim(connection: Connection, command: StartWork, held: Head) -> WorkClaim:
    actor = command.context.actor
    now = connection.exec_driver_sql("SELECT clock_timestamp()").scalar_one()
    fence = max(
        held.fencing_token + 1, connection.exec_driver_sql("SELECT nextval('atlas_ledger.fencing_token')").scalar_one()
    )
    lease_event = event(
        connection,
        held,
        kind="work_item",
        action="claimed",
        state="claimed",
        actor=actor,
        request=command.context.request_id,
        reason="stage ownership",
        owner=actor,
        expires_at=now + timedelta(seconds=command.lease_duration),
        fencing_token=fence,
    )
    return WorkClaim(lease_event, fence)


def _record_run(connection: Connection, command: StartWork, prior: UUID | None) -> None:
    stage, actor = command.stage, command.context.actor
    insert_row(
        connection,
        "run",
        {
            "id": stage.run_id,
            "execution_id": command.execution_id,
            "work_item_id": command.work_item_id,
            "stage_key": stage.stage_key,
            "attempt": stage.attempt,
            "code_revision": stage.code.revision,
            "code_tree_sha256": stage.code.tree_sha256,
            "code_clean": stage.code.clean,
            "reuse_key": stage.reuse_key,
            "output_contract_id": stage.output_contract_id,
            "retry_of_run_id": prior,
        },
    )
    bind_inputs(connection, stage.run_id, stage.bindings)
    running = create_head(connection, "run", stage.run_id)
    event(
        connection,
        running,
        kind="run",
        action="started",
        state="started",
        actor=actor,
        request=command.context.request_id,
        reason="stage attempt started",
    )


def _record_dispatch(connection: Connection, command: StartWork, claim: WorkClaim) -> None:
    stage, actor = command.stage, command.context.actor
    insert_row(
        connection,
        "dispatch_intent",
        {
            "id": command.dispatch.intent_id,
            "execution_id": command.execution_id,
            "run_id": stage.run_id,
            "command_request_id": command.context.request_id,
            "target_cluster": command.dispatch.target_cluster,
            "entrypoint_definition_id": command.dispatch.entrypoint_definition_id,
            "request_sha256": dispatch_plan_sha256(command.dispatch),
            "work_item_id": command.work_item_id,
            "fencing_token": claim.fencing_token,
            "owner": actor,
        },
    )
    register_dispatch_contract(connection, command.dispatch)
    insert_row(
        connection,
        "start_work_result",
        {
            "request_id": command.context.request_id,
            "execution_id": command.execution_id,
            "run_id": stage.run_id,
            "work_item_id": command.work_item_id,
            "lease_event_id": claim.event_id,
        },
    )
