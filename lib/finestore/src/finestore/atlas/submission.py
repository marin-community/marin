# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare outside locks, then fence and mark the first remote submission attempt."""

from contextlib import AbstractContextManager
from typing import Protocol
from uuid import UUID

from sqlalchemy import Connection, Engine, text

from finestore.atlas.dispatch import DispatchPlan
from finestore.atlas.dispatch_store import load_dispatch_contract
from finestore.atlas.execution_budget import check_dispatch_capacity
from finestore.atlas.execution_store import ExecutionConflict, check_run_definitions, head, insert_row
from finestore.atlas.reconciliation import DispatchScheduler, reconcile_open_dispatches
from finestore.atlas.run_inputs import check_verified_input, revalidate_run_inputs


class PreparedDispatch(Protocol):
    def submit(self) -> None:
        """Send only the prepared scheduler RPC; no local materialization remains."""
        ...


class DispatchSubmitter(Protocol):
    def prepare(self, plan: DispatchPlan) -> AbstractContextManager[PreparedDispatch]:
        """Validate and materialize local inputs, without attempting remote submission."""
        ...


def _already_attempted(connection: Connection, intent_id: UUID) -> bool:
    return (
        connection.execute(
            text(
                "SELECT 1 FROM atlas_ledger.dispatch_attempt WHERE intent_id=:id UNION ALL "
                "SELECT 1 FROM atlas_ledger.dispatch_observation WHERE intent_id=:id "
                "AND outcome IN ('accepted','reconciled','terminal','rejected')"
            ),
            {"id": str(intent_id)},
        ).first()
        is not None
    )


def submit_once(
    engine: Engine, scheduler: DispatchScheduler, submitter: DispatchSubmitter, intent_id: UUID, *, actor: str
) -> bool:
    """Prepare before the marker; retain uncertainty after an attempted RPC.

    Local failures do not burn an attempt. A crash between committing the marker
    and sending the RPC still stays unresolved without a durable scheduler receipt.
    """
    reconcile_open_dispatches(engine, scheduler, actor=actor)
    with engine.connect() as connection:
        if _already_attempted(connection, intent_id):
            return False
        owner = connection.execute(
            text("SELECT owner FROM atlas_ledger.dispatch_intent WHERE id=:id"), {"id": str(intent_id)}
        ).scalar_one()
        if owner != actor:
            raise ExecutionConflict("only the intent's authenticated owner can prepare submission")
        plan = load_dispatch_contract(connection, intent_id)
    with submitter.prepare(plan) as prepared:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "SELECT revision FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE"
            ).one()
            intent = (
                connection.execute(
                    text("SELECT * FROM atlas_ledger.dispatch_intent WHERE id=:id"), {"id": str(intent_id)}
                )
                .mappings()
                .one()
            )
            held = head(connection, "work_item", intent["work_item_id"])
            connection.execute(
                text("SELECT id FROM atlas_ledger.dispatch_intent WHERE id=:id FOR UPDATE"), {"id": str(intent_id)}
            ).one()
            if _already_attempted(connection, intent_id):
                return False
            now = connection.exec_driver_sql("SELECT clock_timestamp()").scalar_one()
            if (
                actor != intent["owner"]
                or held.owner != actor
                or held.fencing_token != intent["fencing_token"]
                or held.lease_expires_at is None
                or held.lease_expires_at <= now
            ):
                raise ExecutionConflict("dispatch owner or lease is stale")
            check_dispatch_capacity(connection, intent["execution_id"])
            check_run_definitions(connection, intent["run_id"])
            check_verified_input(connection, "artifact", plan.workspace_artifact_id)
            revalidate_run_inputs(connection, intent["run_id"])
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
        prepared.submit()
    reconcile_open_dispatches(engine, scheduler, actor=actor)
    return True
