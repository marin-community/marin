# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Persist verified final-metering receipts and settle their reservations."""

from uuid import UUID

from sqlalchemy import Connection, text

from finestore.atlas.metering import MeteringCompletion


def register_metering_completion(connection: Connection, completion: MeteringCompletion, *, actor: str) -> None:
    """Register a provider readback and exact usage links in the caller's transaction.

    The binding verifies provider authority before this call. PostgreSQL locks the
    execution budget, checks the receipt's subject and totals, and seals its links.
    This records no estimate for an unknown terminal cost and performs no I/O.
    """
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.metering_completion "
            "(id,contract_version,intent_id,run_id,terminal_observation_id,provider,external_receipt_id,"
            "actual_cost_microunits,usage_event_count,provider_completed_at,recorded_by) "
            "VALUES (:id,:version,:intent,:run,:terminal,:provider,:external,:cost,:count,:completed,:actor)"
        ),
        {
            "id": str(completion.id),
            "version": completion.contract_version,
            "intent": str(completion.intent_id),
            "run": str(completion.run_id),
            "terminal": str(completion.terminal_observation_id),
            "provider": completion.provider,
            "external": completion.external_receipt_id,
            "cost": completion.actual_cost_microunits,
            "count": len(completion.usage_event_ids),
            "completed": completion.provider_completed_at,
            "actor": actor,
        },
    )
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.metering_completion_usage (completion_id,usage_id,run_id) "
            "VALUES (:completion,:usage,:run)"
        ),
        [
            {"completion": str(completion.id), "usage": str(usage), "run": str(completion.run_id)}
            for usage in completion.usage_event_ids
        ],
    )


def settle_metered_reservation(connection: Connection, completion_id: UUID, *, actor: str) -> None:
    """Release unused reservation using one verified final-metering receipt."""
    completion = connection.execute(
        text(
            "SELECT intent_id,id,terminal_observation_id,actual_cost_microunits "
            "FROM atlas_ledger.metering_completion WHERE id=:id"
        ),
        {"id": str(completion_id)},
    ).one()
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.budget_settlement "
            "(intent_id,metering_completion_id,terminal_observation_id,actual_cost_microunits,actor) "
            "VALUES (:intent,:completion,:terminal,:cost,:actor)"
        ),
        {
            "intent": str(completion.intent_id),
            "completion": str(completion.id),
            "terminal": str(completion.terminal_observation_id),
            "cost": completion.actual_cost_microunits,
            "actor": actor,
        },
    )
