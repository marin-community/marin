# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PostgreSQL startup claims; scheduler admission is not execution authority."""

from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field
from sqlalchemy import Connection, Engine, text

from finestore.atlas.dispatch_fencing import fence_params
from finestore.atlas.types import DispatchFence, Record


class DispatchState(StrEnum):
    SUBMITTED = "SUBMITTED"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    SUCCEEDED = "SUCCEEDED"
    CANCELLED = "CANCELLED"


class DispatchClaimLost(RuntimeError):
    """The process no longer owns an unexpired dispatch claim."""


class NativeAttempt(Record):
    """The provider's task slot and attempt UID binding for one process claim."""

    replica: int = Field(ge=0)
    attempt: int = Field(ge=0)
    uid: str = Field(min_length=1)


class OwnerLease(Record):
    """The durable reconciler's singleton lease; it owns no work head."""

    singleton: bool
    actor: str
    incarnation_id: UUID
    claim_epoch: int
    lease_expires_at: AwareDatetime


ANONYMOUS_INCARNATION = UUID(int=0)


def adopt_owner_lease(engine: Engine, actor: str) -> OwnerLease | None:
    """Take the reconciler lease, or return None while a live owner holds it."""
    with engine.begin() as connection:
        row = (
            connection.execute(
                text("SELECT * FROM atlas_ledger.adopt_owner_lease(:actor,:incarnation)"),
                {"actor": actor, "incarnation": str(uuid4())},
            )
            .mappings()
            .one_or_none()
        )
        return OwnerLease.model_validate(dict(row)) if row else None


def renew_owner_lease(engine: Engine, lease: OwnerLease) -> OwnerLease:
    """Renew the reconciler lease; zero rows fence this owner."""
    with engine.begin() as connection:
        row = (
            connection.execute(
                text("SELECT * FROM atlas_ledger.renew_owner_lease(:epoch,:incarnation,:actor)"),
                {
                    "epoch": lease.claim_epoch,
                    "incarnation": str(lease.incarnation_id),
                    "actor": lease.actor,
                },
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise DispatchClaimLost("the owner lease expired or belongs to another actor")
        return OwnerLease.model_validate(dict(row))


class DispatchSuspect(Record):
    """One held suspect row awaiting positive proof of the attempt's fate."""

    request_id: UUID
    claim_epoch: int
    incarnation_id: UUID
    reason_code: str


def prune_settled_dispatch_history(engine: Engine, request_id: UUID) -> int:
    """The deliberate maintenance prune of a settled dispatch's readback history.

    Only non-immutable observation history is prunable, and only for a settled
    claim with a terminal work head; the function fails closed otherwise.
    """
    with engine.begin() as connection:
        pruned = connection.execute(
            text("SELECT atlas_ledger.prune_settled_dispatch_history(:request)"),
            {"request": str(request_id)},
        ).scalar_one()
        return int(pruned)


def open_dispatch_suspects(engine: Engine) -> tuple[DispatchSuspect, ...]:
    """The suspect rows without closure; closure needs positive proof."""
    with engine.connect() as connection:
        return tuple(
            DispatchSuspect.model_validate(dict(row))
            for row in connection.execute(
                text(
                    "SELECT s.request_id,s.claim_epoch,s.incarnation_id,s.reason_code "
                    "FROM atlas_ledger.dispatch_suspect s LEFT JOIN atlas_ledger.dispatch_suspect_closure c "
                    "ON c.request_id=s.request_id AND c.claim_epoch=s.claim_epoch AND c.incarnation_id=s.incarnation_id "
                    "WHERE c.request_id IS NULL ORDER BY s.request_id,s.claim_epoch"
                )
            ).mappings()
        )


def close_dispatch_suspect(
    engine: Engine,
    request_id: UUID,
    *,
    claim_epoch: int,
    incarnation_id: UUID,
    actor: str,
    proof_kind: str,
    proof_reference: UUID,
) -> bool:
    """Close a suspect with one of the positive proof kinds; timeout is not proof."""
    with engine.begin() as connection:
        closed = connection.execute(
            text("SELECT atlas_ledger.close_suspect_dispatch(:request,:epoch,:incarnation,:actor,:kind,:proof)"),
            {
                "request": str(request_id),
                "epoch": claim_epoch,
                "incarnation": str(incarnation_id),
                "actor": actor,
                "kind": proof_kind,
                "proof": str(proof_reference),
            },
        ).scalar_one()
        return bool(closed)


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
                _CLAIM_PROJECTION.format("atlas_ledger.dispatch_claim") + " WHERE request_id=:request AND actor=:actor"
            ),
            {"request": str(request_id), "actor": actor},
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise PermissionError("dispatch request is not owned by the authenticated actor")
    return DispatchClaim.model_validate(dict(row))


_CLAIM_PROJECTION = "SELECT c.*,atlas_ledger.dispatch_heartbeat_seconds() AS heartbeat_seconds FROM {} c"


def _dispatch_claim_row(connection: Connection, function: str, values: dict) -> dict | None:
    row = connection.execute(text(_CLAIM_PROJECTION.format(function)), values).mappings().one_or_none()
    return dict(row) if row else None


def claim_dispatch(
    engine: Engine,
    request_id: UUID,
    *,
    generation: int,
    job_name: str,
    native: NativeAttempt,
    incarnation_id: UUID,
    actor: str,
) -> DispatchClaim | None:
    """Win the conditional database UPDATE or return without task authority.

    The native attempt identity is the simulated provider binding until the
    authority transport verifies it. A strictly higher attempt of the same task
    supersedes a live lease; a same-attempt duplicate loses.
    """
    with engine.begin() as connection:
        return claim_dispatch_in(
            connection,
            request_id,
            generation=generation,
            job_name=job_name,
            native=native,
            incarnation_id=incarnation_id,
            actor=actor,
        )


def claim_dispatch_in(
    connection: Connection,
    request_id: UUID,
    *,
    generation: int,
    job_name: str,
    native: NativeAttempt,
    incarnation_id: UUID,
    actor: str,
) -> DispatchClaim | None:
    """Claim within the caller's transaction; the authority service composes it."""
    row = _dispatch_claim_row(
        connection,
        "atlas_ledger.claim_dispatch(:request,:generation,:job,:replica,:attempt,:uid,:incarnation,:actor)",
        {
            "request": str(request_id),
            "generation": generation,
            "job": job_name,
            "replica": native.replica,
            "attempt": native.attempt,
            "uid": native.uid,
            "incarnation": str(incarnation_id),
            "actor": actor,
        },
    )
    return DispatchClaim.model_validate(row) if row else None


def renew_dispatch_claim(engine: Engine, fence: DispatchFence, *, actor: str) -> DispatchClaim:
    """Renew only the same live epoch and incarnation; never revive expiry."""
    with engine.begin() as connection:
        return renew_dispatch_claim_in(connection, fence, actor=actor)


def renew_dispatch_claim_in(connection: Connection, fence: DispatchFence, *, actor: str) -> DispatchClaim:
    """Renew within the caller's transaction; the authority service composes it."""
    row = _dispatch_claim_row(
        connection,
        "atlas_ledger.renew_dispatch_claim(:request,:epoch,:incarnation,:actor)",
        fence_params(fence, actor),
    )
    if row is None:
        raise DispatchClaimLost("dispatch renewal lost its epoch or lease")
    return DispatchClaim.model_validate(row)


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
        row = _dispatch_claim_row(
            connection,
            "atlas_ledger.retry_dispatch_claim(:request,:actor)",
            {"request": str(request_id), "actor": actor},
        )
        if row is None:
            raise DispatchClaimLost("dispatch is not failed and retryable for this actor")
        return DispatchClaim.model_validate(row)


def confirm_superseded_dispatch(engine: Engine, fence: DispatchFence, *, actor: str) -> str:
    """Record a lost attempt's termination without touching the current owner.

    The claim row already belongs to the takeover attempt; this appends an
    immutable per-incarnation disposition, derived from the database state, and
    returns its reason code.
    """
    with engine.begin() as connection:
        reason = connection.execute(
            text("SELECT atlas_ledger.confirm_superseded_dispatch(:request,:epoch,:incarnation,:actor)"),
            fence_params(fence, actor),
        ).scalar_one()
        return str(reason)
