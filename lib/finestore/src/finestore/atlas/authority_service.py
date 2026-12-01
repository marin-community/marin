# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed authority handlers: the DB layer the transport service will wrap.

Every handler derives its authority from the stored grant records — the
enrollment, the capability and the immutable invocation receipts. Possession
is verified read-only before acting; the receipt is recorded afterwards, and
the unique per-subject challenge constraints make single-use atomic. A claim
invocation binds to the enrollment (no capability exists yet); every other
method binds to the capability and its live claim epoch, so a superseded
attempt's capability is fenced immediately.

No sockets, TLS or deployment live here: the future service binary is a thin
authenticated wrapper over these calls. Native identity verification remains
the transport gate; the enrollment secret and supervisor key arrive as
fixture-provided bytes until then.
"""

from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from uuid import UUID, uuid4

from pydantic import AwareDatetime
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from finestore.atlas.dispatch_claims import (
    DispatchClaim,
    NativeAttempt,
    claim_dispatch_in,
    renew_dispatch_claim_in,
)
from finestore.atlas.types import DispatchFence, Record

CLAIM_OPERATION = "claim"
RENEW_OPERATION = "renew"
APPEND_OPERATION = "append_ledger"
FLIP_OPERATION = "flip_pointer"

CAPABILITY_LIFETIME_SECONDS = 900
ENROLLMENT_LIFETIME_SECONDS = 7 * 24 * 3600
# The closed command union: stage output and completion handlers only.
STAGE_COMMANDS = ("register_output", "finish_stage")


class AuthorityRefusal(RuntimeError):
    """A typed refusal: the stored grants do not authorize this invocation."""


class PossessionStatus(StrEnum):
    """The named outcomes of a read-only possession check."""

    FRESH = "fresh"
    PRIOR = "prior"


class AuthorityCapability(Record):
    id: UUID
    enrollment_id: UUID
    claim_epoch: int
    incarnation_id: UUID
    supervisor_key_fingerprint: str
    operations: tuple[str, ...]
    audience: str
    expires_at: AwareDatetime


@dataclass(frozen=True)
class AuthorityService:
    """The typed RPC surface: authenticate, verify possession, then act.

    The transport derives the actor from the verified caller; the library
    receives it as an explicit constructor value.
    """

    engine: Engine
    actor: str
    audience: str = "atlas-authority"

    def enroll(
        self, request_id: UUID, generation: int, enrollment_secret: str, operations: list[str] | None = None
    ) -> UUID:
        """Persist one enrollment grant for a dispatched generation.

        The flip_pointer operation is separately granted publish scope and is
        never part of the default stage set.
        """
        with self.engine.begin() as connection:
            enrollment = connection.execute(
                text("SELECT atlas_ledger.enroll_authority_request(:request,:generation,:hash,:ops,:audience,:secs)"),
                {
                    "request": str(request_id),
                    "generation": generation,
                    "hash": _digest(enrollment_secret),
                    "ops": operations or [CLAIM_OPERATION, RENEW_OPERATION, APPEND_OPERATION],
                    "audience": self.audience,
                    "secs": ENROLLMENT_LIFETIME_SECONDS,
                },
            ).scalar_one()
            return UUID(str(enrollment))

    def claim(
        self,
        request_id: UUID,
        *,
        generation: int,
        job_name: str,
        native: NativeAttempt,
        enrollment_secret: str,
        supervisor_key: str,
        invocation_id: UUID | None = None,
        operations: list[str] | None = None,
    ) -> DispatchClaim:
        """Authenticate the enrollment, win the claim, mint the capability.

        The conditional claim and the capability mint commit in one
        transaction; a replayed invocation returns the original claim instead
        of claiming again, and a losing duplicate is a typed refusal that
        mints nothing.
        """
        invocation_id = invocation_id or uuid4()
        enrollment_hash = _digest(enrollment_secret)
        fingerprint = _digest(supervisor_key)
        body = _digest(f"claim:{request_id}:{generation}")
        challenge = _challenge(invocation_id)
        status = self._possess(enrollment_hash, None, invocation_id, "claim", body, challenge, CLAIM_OPERATION)
        if status is PossessionStatus.PRIOR:
            return self._prior_claim(invocation_id, request_id)
        incarnation_id = uuid4()
        try:
            with self.engine.begin() as connection:
                claimed = claim_dispatch_in(
                    connection,
                    request_id,
                    generation=generation,
                    job_name=job_name,
                    native=native,
                    incarnation_id=incarnation_id,
                    actor=self.actor,
                )
                if claimed is None:
                    raise AuthorityRefusal("the stored grants do not authorize this claim")
                self._mint_capability_in(connection, claimed, enrollment_hash, fingerprint, operations)
                self._record_in(
                    connection,
                    enrollment_hash,
                    None,
                    invocation_id,
                    "claim",
                    body,
                    challenge,
                    claimed.claim_epoch,
                    claimed.incarnation_id,
                )
        except DBAPIError as error:
            code = _sqlstate(error)
            if code in {"23514", "40001"}:
                raise AuthorityRefusal(_refusal(error)) from error
            raise
        return claimed

    def renew(self, fence: DispatchFence, *, invocation_id: UUID | None = None) -> DispatchClaim:
        """Possess, renew, and record the lease receipt in one transaction."""
        invocation_id = invocation_id or uuid4()
        capability = self._capability(fence)
        body = _digest(f"renew:{fence.request_id}:{fence.claim_epoch}")
        challenge = _challenge(invocation_id)
        status = self._possess(None, capability, invocation_id, "renew", body, challenge, RENEW_OPERATION)
        if status is PossessionStatus.PRIOR:
            return self._prior_claim(invocation_id, fence.request_id)
        with self.engine.begin() as connection:
            renewed = renew_dispatch_claim_in(connection, fence, actor=self.actor)
            self._record_in(
                connection,
                None,
                capability,
                invocation_id,
                "renew",
                body,
                challenge,
                renewed.claim_epoch,
                renewed.incarnation_id,
            )
        return renewed

    def append_ledger(self, fence: DispatchFence, command: str, body: str) -> str:
        """Authorize a stage command; the transport dispatches what is accepted.

        Possession and union membership are the authority decision; the
        returned token binds the accepted command for the caller's receipt.
        """
        self._possess(
            None, self._capability(fence), uuid4(), command, _digest(body), _challenge(uuid4()), APPEND_OPERATION
        )
        if command not in STAGE_COMMANDS:
            raise AuthorityRefusal(f"command {command!r} is not in the closed union")
        return f"accepted:{command}:{_digest(body)[:16]}"

    def flip_pointer(self, fence: DispatchFence, binding_id: UUID, *, invocation_id: UUID | None = None) -> int:
        """Publish through a prepared binding whose loads are both sealed.

        The capability must carry the separately granted flip_pointer
        operation; possession is verified read-only, then the pointer flip and
        its invocation receipt commit in one transaction. An unsealed pair is
        a typed refusal.
        """
        invocation_id = invocation_id or uuid4()
        capability = self._capability(fence, FLIP_OPERATION)
        body = _digest(f"flip_pointer:{binding_id}")
        challenge = _challenge(invocation_id)
        self._possess(None, capability, invocation_id, "flip_pointer", body, challenge, FLIP_OPERATION)
        try:
            with self.engine.begin() as connection:
                new_revision = connection.execute(
                    text("SELECT atlas_ledger.flip_release_pointer(:binding,:actor)"),
                    {"binding": str(binding_id), "actor": self.actor},
                ).scalar_one()
                self._record_in(
                    connection,
                    None,
                    capability,
                    invocation_id,
                    "flip_pointer",
                    body,
                    challenge,
                    fence.claim_epoch,
                    fence.incarnation_id,
                )
        except DBAPIError as error:
            code = _sqlstate(error)
            if code in {"28000", "23514", "40001", "55000"}:
                raise AuthorityRefusal(_refusal(error)) from error
            raise
        return int(new_revision)

    def prepare_publication(
        self,
        catalog_load_id: str,
        curriculum_load_id: str,
        *,
        expected_revision: int,
        manifest_digest: str,
    ) -> UUID:
        """Prepare a publication binding; a re-prepare supersedes the pending one."""
        with self.engine.begin() as connection:
            binding = connection.execute(
                text("SELECT atlas_ledger.prepare_publication(:catalog,:curriculum,:revision,:digest,:actor)"),
                {
                    "catalog": catalog_load_id,
                    "curriculum": curriculum_load_id,
                    "revision": expected_revision,
                    "digest": manifest_digest,
                    "actor": self.actor,
                },
            ).scalar_one()
            return UUID(str(binding))

    def invalidate_publication(self, binding_id: UUID) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                text("SELECT atlas_ledger.invalidate_publication(:binding,:actor)"),
                {"binding": str(binding_id), "actor": self.actor},
            )

    # internal helpers

    def _capability(self, fence: DispatchFence, operation: str | None = None) -> UUID:
        with self.engine.connect() as connection:
            row = connection.execute(
                text(
                    "SELECT c.id FROM atlas_ledger.authority_capability c "
                    "JOIN atlas_ledger.authority_enrollment e ON e.id=c.enrollment_id "
                    "WHERE e.request_id=:request AND c.claim_epoch=:epoch AND c.incarnation_id=:incarnation "
                    "AND (CAST(:operation AS TEXT) IS NULL OR CAST(:operation AS TEXT) = ANY (c.operations))"
                ),
                {
                    "request": str(fence.request_id),
                    "epoch": fence.claim_epoch,
                    "incarnation": str(fence.incarnation_id),
                    "operation": operation,
                },
            ).scalar_one_or_none()
        if row is None:
            raise AuthorityRefusal("no capability is minted for this claim")
        return UUID(str(row))

    def _possess(
        self,
        enrollment_hash: str | None,
        capability: UUID | None,
        invocation_id: UUID,
        method: str,
        body: str,
        challenge: str,
        operation: str,
    ) -> PossessionStatus:
        try:
            with self.engine.begin() as connection:
                status = connection.execute(
                    text(
                        "SELECT atlas_ledger.authority_possession("
                        ":hash,:capability,:invocation,:rpc,:body,:challenge,:operation)"
                    ),
                    {
                        "hash": enrollment_hash,
                        "capability": str(capability) if capability else None,
                        "invocation": str(invocation_id),
                        "rpc": method,
                        "body": body,
                        "challenge": challenge,
                        "operation": operation,
                    },
                ).scalar_one()
        except DBAPIError as error:
            code = _sqlstate(error)
            if code in {"28000", "40001", "23514"}:
                raise AuthorityRefusal(_refusal(error)) from error
            raise
        return PossessionStatus(status)

    def _record_in(
        self,
        connection,
        enrollment_hash: str | None,
        capability: UUID | None,
        invocation_id: UUID,
        method: str,
        body: str,
        challenge: str,
        response_epoch: int,
        response_incarnation: UUID,
    ) -> None:
        connection.execute(
            text(
                "SELECT atlas_ledger.authority_record_invocation("
                ":hash,:capability,:invocation,:rpc,:body,:challenge,:response_epoch,:response_incarnation)"
            ),
            {
                "hash": enrollment_hash,
                "capability": str(capability) if capability else None,
                "invocation": str(invocation_id),
                "rpc": method,
                "body": body,
                "challenge": challenge,
                "response_epoch": response_epoch,
                "response_incarnation": str(response_incarnation),
            },
        )

    def _prior_claim(self, invocation_id: UUID, request_id: UUID) -> DispatchClaim:
        """A replayed invocation returns its original grant, never a new claim."""
        with self.engine.begin() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT c.*,atlas_ledger.dispatch_heartbeat_seconds() AS heartbeat_seconds "
                        "FROM atlas_ledger.authority_invocation_receipt r "
                        "JOIN atlas_ledger.dispatch_claim c ON c.request_id=:request "
                        "   AND c.claim_epoch=r.response_epoch AND c.incarnation_id=r.response_incarnation "
                        "WHERE r.invocation_id=:invocation"
                    ),
                    {"request": str(request_id), "invocation": str(invocation_id)},
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise AuthorityRefusal("the replayed invocation has no recoverable grant")
        return DispatchClaim.model_validate(dict(row))

    def _mint_capability_in(
        self,
        connection,
        claimed: DispatchClaim,
        enrollment_hash: str,
        fingerprint: str,
        operations: list[str] | None = None,
    ) -> AuthorityCapability:
        row = (
            connection.execute(
                text(
                    "SELECT id,enrollment_id,claim_epoch,incarnation_id,"
                    "supervisor_key_fingerprint,operations,audience,expires_at "
                    "FROM atlas_ledger.mint_authority_capability("
                    ":hash,:epoch,:incarnation,:fingerprint,:ops,:audience,:secs)"
                ),
                {
                    "hash": enrollment_hash,
                    "epoch": claimed.claim_epoch,
                    "incarnation": str(claimed.incarnation_id),
                    "fingerprint": fingerprint,
                    "ops": operations or [CLAIM_OPERATION, RENEW_OPERATION, APPEND_OPERATION],
                    "audience": self.audience,
                    "secs": CAPABILITY_LIFETIME_SECONDS,
                },
            )
            .mappings()
            .one()
        )
        return AuthorityCapability.model_validate(dict(row))


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def _error_fields(error: DBAPIError) -> dict:
    """The pg8000 error fields when they carry the typed dictionary payload."""
    fields = getattr(error.orig, "args", ())
    first = fields[0] if fields else None
    return first if isinstance(first, dict) else {}


def _sqlstate(error: DBAPIError) -> str | None:
    return _error_fields(error).get("C")


def _refusal(error: DBAPIError) -> str:
    return str(_error_fields(error).get("M", error))


def _challenge(invocation_id: UUID) -> str:
    """The simulated server challenge bound to this invocation id."""
    return _digest(f"challenge:{invocation_id}")
