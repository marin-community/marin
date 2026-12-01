# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PostgreSQL startup claims; scheduler admission is not execution authority."""

from enum import StrEnum
from uuid import UUID

from pydantic import AwareDatetime
from sqlalchemy import Connection, Engine, text

from finestore.atlas.types import DispatchFence, Record


class DispatchState(StrEnum):
    SUBMITTED = "SUBMITTED"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    SUCCEEDED = "SUCCEEDED"
    CANCELLED = "CANCELLED"


class DispatchClaimLost(RuntimeError):
    """The process no longer owns an unexpired dispatch claim."""


class DispatchClaim(Record):
    request_id: UUID
    run_id: UUID
    work_item_id: UUID
    execution_id: UUID
    base_job_name: str
    job_name: str
    generation: int
    state: DispatchState
    claim_epoch: int
    native_replica: int | None
    native_attempt: int | None
    native_attempt_uid: str | None
    incarnation_id: UUID | None
    lease_expires_at: AwareDatetime | None
    start_deadline_at: AwareDatetime
    revision: int
    event_id: UUID
    actor: str
    reason_code: str
    exit_code: int | None
    heartbeat_seconds: int

    def fence(self) -> DispatchFence:
        if self.state != DispatchState.RUNNING or self.incarnation_id is None:
            raise DispatchClaimLost("dispatch has no running process claim")
        return DispatchFence(
            request_id=self.request_id, claim_epoch=self.claim_epoch, incarnation_id=self.incarnation_id
        )


def request_dispatch(connection: Connection, request_id: UUID, *, actor: str) -> DispatchClaim:
    """Persist SUBMITTED against the sealed intent before any launch RPC."""
    connection.execute(
        text(
            "INSERT INTO atlas_ledger.dispatch_claim "
            "(request_id,run_id,work_item_id,execution_id,base_job_name,job_name,actor) "
            "SELECT i.id,i.run_id,i.work_item_id,i.execution_id,d.scheduler_job_name,d.scheduler_job_name,i.owner "
            "FROM atlas_ledger.dispatch_intent i JOIN atlas_ledger.dispatch_descriptor d ON d.intent_id=i.id "
            "WHERE i.id=:request AND i.owner=:actor ON CONFLICT (request_id) DO NOTHING"
        ),
        {"request": str(request_id), "actor": actor},
    )
    row = (
        connection.execute(
            text(
                "SELECT c.*,atlas_ledger.dispatch_heartbeat_seconds() AS heartbeat_seconds "
                "FROM atlas_ledger.dispatch_claim c WHERE request_id=:request AND actor=:actor"
            ),
            {"request": str(request_id), "actor": actor},
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise PermissionError("dispatch request is not owned by the authenticated actor")
    return DispatchClaim.model_validate(dict(row))


def claim_dispatch(
    engine: Engine,
    request_id: UUID,
    *,
    generation: int,
    job_name: str,
    native_replica: int,
    native_attempt: int,
    native_attempt_uid: str,
    incarnation_id: UUID,
    actor: str,
) -> DispatchClaim | None:
    """Win the conditional database UPDATE or return without task authority.

    The native attempt identity is the simulated provider binding until the
    authority transport verifies it. A strictly higher attempt of the same task
    supersedes a live lease; a same-attempt duplicate loses.
    """
    with engine.begin() as connection:
        row = (
            connection.execute(
                text(
                    "SELECT c.*,atlas_ledger.dispatch_heartbeat_seconds() AS heartbeat_seconds "
                    "FROM atlas_ledger.claim_dispatch(:request,:generation,:job,:replica,:attempt,:uid,"
                    ":incarnation,:actor) c"
                ),
                {
                    "request": str(request_id),
                    "generation": generation,
                    "job": job_name,
                    "replica": native_replica,
                    "attempt": native_attempt,
                    "uid": native_attempt_uid,
                    "incarnation": str(incarnation_id),
                    "actor": actor,
                },
            )
            .mappings()
            .one_or_none()
        )
        return DispatchClaim.model_validate(dict(row)) if row else None


def renew_dispatch_claim(engine: Engine, fence: DispatchFence, *, actor: str) -> DispatchClaim:
    """Renew only the same live epoch and incarnation; never revive expiry."""
    with engine.begin() as connection:
        row = (
            connection.execute(
                text(
                    "SELECT c.*,atlas_ledger.dispatch_heartbeat_seconds() AS heartbeat_seconds "
                    "FROM atlas_ledger.renew_dispatch_claim(:request,:epoch,:incarnation,:actor) c"
                ),
                {
                    "request": str(fence.request_id),
                    "epoch": fence.claim_epoch,
                    "incarnation": str(fence.incarnation_id),
                    "actor": actor,
                },
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise DispatchClaimLost("dispatch renewal lost its epoch or lease")
        return DispatchClaim.model_validate(dict(row))


def expire_dispatch_claims(engine: Engine) -> tuple[UUID, ...]:
    """Reconcile database deadlines, without an Iris status lookup."""
    with engine.begin() as connection:
        requests = connection.execute(
            text(
                "SELECT request_id FROM atlas_ledger.dispatch_claim WHERE state IN ('SUBMITTED','RUNNING') "
                "ORDER BY request_id"
            )
        ).scalars()
        expired = []
        for request in requests:
            if connection.execute(
                text("SELECT atlas_ledger.expire_dispatch_claim(:request)"), {"request": str(request)}
            ).scalar_one():
                expired.append(UUID(str(request)))
        return tuple(expired)


def retry_dispatch_claim(engine: Engine, request_id: UUID, *, actor: str) -> DispatchClaim:
    with engine.begin() as connection:
        row = (
            connection.execute(
                text(
                    "SELECT c.*,atlas_ledger.dispatch_heartbeat_seconds() AS heartbeat_seconds "
                    "FROM atlas_ledger.retry_dispatch_claim(:request,:actor) c"
                ),
                {"request": str(request_id), "actor": actor},
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise DispatchClaimLost("dispatch is not failed and retryable for this actor")
        return DispatchClaim.model_validate(dict(row))
