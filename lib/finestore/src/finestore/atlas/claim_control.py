# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Authority-side claim commands; worker transports never receive this database engine."""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import Engine, text

from finestore.atlas.dispatch_claims import DispatchClaim, DispatchClaimLost, claim_dispatch, renew_dispatch_claim
from finestore.atlas.types import DispatchFence


@dataclass(frozen=True)
class PostgresClaimControl:
    engine: Engine
    authenticated_actor: str

    def claim(
        self,
        request_id: UUID,
        generation: int,
        job_name: str,
        native_replica: int,
        native_attempt: int,
        native_attempt_uid: str,
        incarnation_id: UUID,
    ) -> DispatchClaim | None:
        """Authenticate the expected job and atomically grant one process claim."""
        return claim_dispatch(
            self.engine,
            request_id,
            generation=generation,
            job_name=job_name,
            native_replica=native_replica,
            native_attempt=native_attempt,
            native_attempt_uid=native_attempt_uid,
            incarnation_id=incarnation_id,
            actor=self.authenticated_actor,
        )

    def renew(self, fence: DispatchFence) -> DispatchClaim:
        return renew_dispatch_claim(self.engine, fence, actor=self.authenticated_actor)

    def complete(self, fence: DispatchFence) -> None:
        """Confirm committed evidence, rather than trusting the child's exit status."""
        with self.engine.begin() as connection:
            accepted = connection.execute(
                text("SELECT atlas_ledger.complete_dispatch_claim(:request,:epoch,:incarnation,:actor)"),
                {
                    "request": str(fence.request_id),
                    "epoch": fence.claim_epoch,
                    "incarnation": str(fence.incarnation_id),
                    "actor": self.authenticated_actor,
                },
            ).scalar_one()
            if not accepted:
                raise DispatchClaimLost("no matching committed stage completion for this claim")

    def fail(self, fence: DispatchFence, exit_code: int) -> None:
        with self.engine.begin() as connection:
            accepted = connection.execute(
                text("SELECT atlas_ledger.fail_dispatch_claim(:request,:epoch,:incarnation,:actor,:exit_code)"),
                {
                    "request": str(fence.request_id),
                    "epoch": fence.claim_epoch,
                    "incarnation": str(fence.incarnation_id),
                    "actor": self.authenticated_actor,
                    "exit_code": exit_code,
                },
            ).scalar_one()
            if not accepted:
                raise DispatchClaimLost("failure report no longer owns the dispatch claim")
