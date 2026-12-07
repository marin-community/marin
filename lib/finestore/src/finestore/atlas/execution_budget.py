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
    return int(
        connection.execute(
            text("SELECT atlas_ledger.dispatch_retry_exposure(:execution)"),
            {"execution": str(execution_id)},
        ).scalar_one()
    )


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
        text("SELECT atlas_ledger.dispatch_cost_exposure(:id)"),
        {"id": str(execution_id)},
    ).scalar_one()
    if committed > execution.cost_budget_microunits:
        raise CapacityExceeded(CapacityKind.COST, int(committed), execution.cost_budget_microunits)
    check_retry_capacity(connection, execution_id, limit=execution.retry_budget, additional=0)
