# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explicit reconciliation boundaries for claim-owned work and earlier recovery fixtures."""

from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import Engine

from finestore.atlas.dispatch_claims import expire_dispatch_claims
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
    """Keep the earlier provider-receipt recovery harness reproducible during cutover."""

    engine: Engine
    scheduler: DispatchScheduler
    actor: str

    def reconcile(self) -> None:
        reconcile_open_dispatches(self.engine, self.scheduler, actor=self.actor)
