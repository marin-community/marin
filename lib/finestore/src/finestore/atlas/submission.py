# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit a committed intent once; recover ambiguous outcomes by readback only."""

from typing import Protocol
from uuid import UUID

from sqlalchemy import Engine, text

from finestore.atlas.dispatch import DispatchPlan
from finestore.atlas.dispatch_store import load_dispatch_contract
from finestore.atlas.execution_store import ExecutionConflict, insert_row
from finestore.atlas.reconciliation import DispatchScheduler, reconcile_open_dispatches


class DispatchSubmitter(Protocol):
    def submit(self, plan: DispatchPlan) -> None:
        """Submit exactly the persisted job identity; duplicate names must be rejected."""
        ...


def submit_once(
    engine: Engine, scheduler: DispatchScheduler, submitter: DispatchSubmitter, intent_id: UUID, *, actor: str
) -> bool:
    """Return whether this caller made the first submission attempt.

    No transaction spans external I/O. Once the marker commits, later calls only
    reconcile. A crash between marker and RPC therefore remains unresolved unless
    the provider can supply definitive non-acceptance; absence alone is insufficient.
    """
    reconcile_open_dispatches(engine, scheduler, actor=actor)
    with engine.begin() as connection:
        connection.exec_driver_sql("SELECT revision FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE").one()
        intent = (
            connection.execute(text("SELECT * FROM atlas_ledger.dispatch_intent WHERE id=:id"), {"id": str(intent_id)})
            .mappings()
            .one()
        )
        connection.execute(
            text(
                "SELECT 1 FROM atlas_ledger.aggregate_head WHERE aggregate_type='work_item' "
                "AND aggregate_id=:id FOR UPDATE"
            ),
            {"id": str(intent["work_item_id"])},
        ).one()
        connection.execute(
            text("SELECT id FROM atlas_ledger.dispatch_intent WHERE id=:id FOR UPDATE"), {"id": str(intent_id)}
        ).one()
        attempted = connection.execute(
            text("SELECT 1 FROM atlas_ledger.dispatch_attempt WHERE intent_id=:id"), {"id": str(intent_id)}
        ).first()
        observed = connection.execute(
            text(
                "SELECT 1 FROM atlas_ledger.dispatch_observation WHERE intent_id=:id "
                "AND outcome IN ('accepted','reconciled','terminal','rejected')"
            ),
            {"id": str(intent_id)},
        ).first()
        if attempted or observed:
            return False
        if actor != intent["owner"]:
            raise ExecutionConflict("only the intent's authenticated owner can submit")
        plan = load_dispatch_contract(connection, intent_id)
        retired = connection.execute(
            text(
                "SELECT 1 FROM atlas_ledger.definition_retirement r "
                "WHERE r.definition_id=:entrypoint OR r.definition_id IN "
                "(SELECT policy_id FROM atlas_ledger.execution WHERE id=:execution)"
            ),
            {"entrypoint": str(plan.entrypoint_definition_id), "execution": str(intent["execution_id"])},
        ).first()
        if retired:
            raise ExecutionConflict("dispatch policy or entrypoint definition is retired")
        insert_row(
            connection,
            "dispatch_attempt",
            {
                "intent_id": intent_id,
                "work_item_id": intent["work_item_id"],
                "fencing_token": intent["fencing_token"],
                "owner": actor,
            },
        )
    submitter.submit(plan)
    reconcile_open_dispatches(engine, scheduler, actor=actor)
    return True
