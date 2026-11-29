# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Definitive pre-start rejection receipts and their typed known-zero usage."""

from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field
from sqlalchemy import Connection, text

from finestore.atlas.metering import MeteringCompletion
from finestore.atlas.metering_store import register_metering_completion, settle_metered_reservation
from finestore.atlas.types import ErrorClass, Record


class RejectedDispatch(Record):
    """Authenticated proof that this dispatch was never accepted or started."""

    scheduler_job: str = Field(pattern=r".*\S.*")
    provider: str = Field(pattern=r".*\S.*")
    external_receipt_id: str = Field(pattern=r".*\S.*")
    observed_at: AwareDatetime
    error_class: ErrorClass
    reason_code: str = Field(pattern=r"^[A-Za-z0-9_]+$")


def record_rejection_usage(
    connection: Connection,
    *,
    intent_id: UUID,
    run_id: UUID,
    observation_id: UUID,
    rejection: RejectedDispatch,
    actor: str,
) -> None:
    """Record a rejection-backed zero event and settle it in the caller's transaction.

    Timeouts, missing jobs and ambiguous responses do not prove pre-start rejection.
    The binding must authenticate a definitive provider receipt before this call.
    """
    usage_id = uuid4()
    values = {
        "observation": str(observation_id),
        "usage": str(usage_id),
        "run": str(run_id),
        "provider": rejection.provider,
        "external": rejection.external_receipt_id,
        "observed": rejection.observed_at,
        "reason": rejection.reason_code,
        "actor": actor,
    }
    for statement in (
        "INSERT INTO atlas_ledger.dispatch_rejection "
        "(observation_id,provider,external_receipt_id,provider_observed_at,reason_code,recorded_by) "
        "VALUES (:observation,:provider,:external,:observed,:reason,:actor)",
        "INSERT INTO atlas_ledger.run_usage "
        "(id,run_id,external_event_id,chip_milliseconds,input_tokens,output_tokens,cost_microunits) "
        "VALUES (:usage,:run,'prestart-rejection:' || :external,0,0,0,0)",
        "INSERT INTO atlas_ledger.known_zero_usage (usage_id,rejection_observation_id) VALUES (:usage,:observation)",
    ):
        connection.execute(text(statement), values)
    completion = MeteringCompletion(
        contract_version=1,
        id=uuid4(),
        intent_id=intent_id,
        run_id=run_id,
        terminal_observation_id=observation_id,
        provider=rejection.provider,
        external_receipt_id=rejection.external_receipt_id,
        actual_cost_microunits=0,
        usage_event_ids=(usage_id,),
        provider_completed_at=rejection.observed_at,
    )
    register_metering_completion(connection, completion, actor=actor)
    settle_metered_reservation(connection, completion.id, actor=actor)
