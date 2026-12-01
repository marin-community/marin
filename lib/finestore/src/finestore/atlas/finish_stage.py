# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Commit one stage completion and its typed evidence in the command transaction."""

from uuid import UUID

from sqlalchemy import text

from finestore.atlas.commands import FinishStage, StageFinished
from finestore.atlas.dispatch_fencing import command_fencing_token
from finestore.atlas.evidence import ReceiptEvidence
from finestore.atlas.execution_store import (
    ExecutionConflict,
    check_lease,
    check_revision,
    check_run_fence,
    create_head,
    event,
    head,
    insert_row,
)
from finestore.atlas.transactions import CommandTransaction


def finish_stage(transaction: CommandTransaction, command: FinishStage) -> StageFinished:
    connection = transaction.connection
    if not transaction.replayed:
        check_lease(connection, command.lease, command.context.actor)
        check_run_fence(connection, command.run.aggregate_id, command.lease, command.context.policy_id)
        run = (
            connection.execute(
                text("SELECT * FROM atlas_ledger.run WHERE id=:run AND work_item_id=:work"),
                {"run": str(command.run.aggregate_id), "work": str(command.lease.work_item_id)},
            )
            .mappings()
            .one()
        )
        current = head(connection, "run", command.run.aggregate_id)
        check_revision(current, command.run)
        if current.state != "started" or (
            run["reuse_key"],
            run["code_revision"],
            run["code_tree_sha256"],
            run["code_clean"],
        ) != (command.reuse_key, command.code.revision, command.code.tree_sha256, command.code.clean):
            raise ExecutionConflict("stage code, reuse key or running revision differs from the request")
        cited = {value.id for value in command.evidence if value.kind == "evidence"}
        if any(candidate.id not in cited for candidate in command.evidence_candidates):
            raise ExecutionConflict("every new evidence candidate must be cited by this completion")
        for candidate in command.evidence_candidates:
            # The service independently verifies these typed receipts before taking database locks.
            if not isinstance(candidate.payload, ReceiptEvidence) or not candidate.payload.verified:
                raise ExecutionConflict("execution completion accepts only verified stage-receipt candidates")
            payload = candidate.payload
            if (payload.stage_key, payload.contract_id, payload.producer_revision) != (
                run["stage_key"],
                run["output_contract_id"],
                run["code_revision"],
            ):
                raise ExecutionConflict("receipt does not describe this stage's code and output contract")
            provenance = candidate.import_provenance
            insert_row(
                connection,
                "evidence",
                {
                    "id": candidate.id,
                    "kind": payload.kind,
                    "run_id": command.run.aggregate_id,
                    "source_uri": provenance.source_uri if provenance else None,
                    "source_sha256": provenance.source_sha256 if provenance else None,
                    "imported_by_run_id": provenance.imported_by_run_id if provenance else None,
                },
            )
            insert_row(
                connection, "receipt_evidence", payload.model_dump(exclude={"outputs"}) | {"evidence_id": candidate.id}
            )
            for output in payload.outputs:
                insert_row(connection, "receipt_output", output.model_dump() | {"evidence_id": candidate.id})
            evidence_head = create_head(connection, "evidence", candidate.id)
            event(
                connection,
                evidence_head,
                kind="evidence",
                action="verified",
                state="verified",
                actor=command.context.actor,
                request=command.context.request_id,
                reason="independently verified typed stage receipt",
            )
        completion = command.completion_intent_id
        insert_row(
            connection,
            "stage_completion",
            {
                "id": completion,
                "execution_id": run["execution_id"],
                "stage_key": run["stage_key"],
                "run_id": command.run.aggregate_id,
                "generation": command.stage_generation,
                "supersedes_id": command.supersedes_completion_id,
                "command_request_id": command.context.request_id,
                "reuse_key": command.reuse_key,
                "work_item_id": command.lease.work_item_id,
                "fencing_token": command_fencing_token(command),
                "owner": command.lease.owner,
            },
        )
        for output in command.outputs:
            insert_row(
                connection,
                "stage_output",
                output.model_dump() | {"completion_id": completion, "run_id": command.run.aggregate_id},
            )
        for evidence in command.evidence:
            insert_row(
                connection,
                "stage_evidence",
                {"completion_id": completion, "role": evidence.role, f"{evidence.kind}_id": evidence.id},
            )
        event(
            connection,
            current,
            kind="run",
            action="completed",
            state="completed",
            actor=command.context.actor,
            request=command.context.request_id,
            reason="verified stage outputs committed",
        )
        # Work completion is reconciled with the root's terminal receipt, rather than inferred here.
        insert_row(
            connection, "finish_stage_result", {"request_id": command.context.request_id, "completion_id": completion}
        )
    artifacts = connection.execute(
        text(
            "SELECT o.artifact_id FROM atlas_ledger.finish_stage_result r "
            "JOIN atlas_ledger.stage_output s ON s.completion_id=r.completion_id "
            "JOIN atlas_ledger.output_registration o ON o.id=s.registration_id "
            "WHERE r.request_id=:request ORDER BY o.artifact_id"
        ),
        {"request": str(command.context.request_id)},
    ).scalars()
    return StageFinished(
        receipt=transaction.receipt(),
        run_id=command.run.aggregate_id,
        artifact_ids=tuple(UUID(str(value)) for value in artifacts),
    )
