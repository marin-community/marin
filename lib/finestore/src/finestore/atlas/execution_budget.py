# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execution capacity includes retained reservations and late observed usage."""

from enum import StrEnum
from uuid import UUID

from sqlalchemy import Connection, text

from finestore.atlas.execution_store import ExecutionConflict


class CapacityKind(StrEnum):
    COST = "cost"
    RETRY = "retry"


class CapacityExceeded(ExecutionConflict):
    """A current execution cap was exceeded; no reservation is discarded."""

    def __init__(self, kind: CapacityKind, exposure: int, limit: int):
        self.kind, self.exposure, self.limit = kind, exposure, limit
        super().__init__(f"execution {kind.value} budget exhausted ({exposure}>{limit})")


def retry_exposure(connection: Connection, execution_id: UUID) -> int:
    reserved = connection.execute(
        text(
            "SELECT COALESCE(sum(COALESCE(t.failure_attempts+t.preemption_attempts,"
            "d.failure_retries+d.preemption_retries)),0) FROM atlas_ledger.dispatch_intent i "
            "JOIN atlas_ledger.dispatch_descriptor d ON d.intent_id=i.id "
            "LEFT JOIN LATERAL (SELECT x.failure_attempts,x.preemption_attempts "
            "FROM atlas_ledger.dispatch_observation o "
            "JOIN atlas_ledger.dispatch_terminal_result x ON x.observation_id=o.id "
            "WHERE o.intent_id=i.id ORDER BY o.observed_at DESC,o.id DESC LIMIT 1) t ON TRUE "
            "WHERE i.execution_id=:execution"
        ),
        {"execution": str(execution_id)},
    ).scalar_one()
    run_retries = connection.execute(
        text("SELECT count(*) FROM atlas_ledger.run WHERE execution_id=:execution AND attempt>1"),
        {"execution": str(execution_id)},
    ).scalar_one()
    return int(reserved) + run_retries


def check_retry_capacity(connection: Connection, execution_id: UUID, *, limit: int, additional: int) -> None:
    exposure = retry_exposure(connection, execution_id) + additional
    if exposure > limit:
        raise CapacityExceeded(CapacityKind.RETRY, exposure, limit)


def check_dispatch_capacity(connection: Connection, execution_id: UUID) -> None:
    """Serialize against usage/settlement, then check already-reserved exposure."""
    execution = connection.execute(
        text("SELECT cost_budget_microunits,retry_budget FROM atlas_ledger.execution WHERE id=:id FOR NO KEY UPDATE"),
        {"id": str(execution_id)},
    ).one()
    committed = connection.execute(
        text(
            "SELECT COALESCE(sum(greatest(COALESCE(u.spent,0),CASE WHEN s.intent_id IS NULL "
            "THEN COALESCE(b.maximum_cost_microunits,0) ELSE 0 END)),0) FROM atlas_ledger.run r "
            "LEFT JOIN atlas_ledger.budget_reservation b ON b.run_id=r.id "
            "LEFT JOIN atlas_ledger.budget_settlement s ON s.intent_id=b.intent_id "
            "LEFT JOIN (SELECT run_id,sum(cost_microunits) AS spent FROM atlas_ledger.run_usage GROUP BY run_id) u "
            "ON u.run_id=r.id WHERE r.execution_id=:id"
        ),
        {"id": str(execution_id)},
    ).scalar_one()
    if committed > execution.cost_budget_microunits:
        raise CapacityExceeded(CapacityKind.COST, int(committed), execution.cost_budget_microunits)
    check_retry_capacity(connection, execution_id, limit=execution.retry_budget, additional=0)
