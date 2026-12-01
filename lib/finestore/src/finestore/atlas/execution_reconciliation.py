# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explicit reconciliation boundaries for claim-owned work and provider readbacks."""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy import Engine

from finestore.atlas.dispatch_claims import (
    DispatchSuspect,
    OwnerLease,
    adopt_owner_lease,
    expire_dispatch_claims,
    open_dispatch_suspects,
    renew_owner_lease,
)
from finestore.atlas.reconciliation import DispatchScheduler, reconcile_open_dispatches


class ExecutionReconciler(Protocol):
    def reconcile(self) -> None: ...


@dataclass(frozen=True)
class ClaimReconciliation:
    engine: Engine

    def reconcile(self) -> None:
        expire_dispatch_claims(self.engine)


@dataclass(frozen=True)
class ProviderReconciliation:
    """Drive reconciliation from provider receipts instead of claim control."""

    engine: Engine
    scheduler: DispatchScheduler
    actor: str

    def reconcile(self) -> None:
        reconcile_open_dispatches(self.engine, self.scheduler, actor=self.actor)


@dataclass(frozen=True)
class OwnerPass:
    lease: OwnerLease
    terminal_intent_ids: tuple[UUID, ...]
    unresolved_intent_ids: tuple[UUID, ...]
    suspects: tuple[DispatchSuspect, ...]


@dataclass(frozen=True)
class OwnerRecovery:
    """One durable-owner pass: adopt, reconcile, expire, and report suspects."""

    engine: Engine
    scheduler: DispatchScheduler
    actor: str

    def recover(self, lease: OwnerLease | None = None) -> OwnerPass | None:
        """Renew a held owner lease, or adopt one after a restart.

        A held lease that is lost raises ``DispatchClaimLost`` instead of
        adopting behind another owner's back; a fresh adopt returns None while
        another live owner holds the lease. Suspects are reported, never
        silently closed: closure needs positive proof.
        """
        current = renew_owner_lease(self.engine, lease) if lease is not None else None
        if current is None:
            current = adopt_owner_lease(self.engine, self.actor)
        if current is None:
            return None
        ClaimReconciliation(self.engine).reconcile()
        reconciliation = reconcile_open_dispatches(self.engine, self.scheduler, actor=self.actor)
        return OwnerPass(
            lease=current,
            suspects=open_dispatch_suspects(self.engine),
            terminal_intent_ids=reconciliation.terminal_intent_ids,
            unresolved_intent_ids=reconciliation.unresolved_intent_ids,
        )
