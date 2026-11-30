# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execution commands over a single ledger authority, with external I/O before locks."""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy import Engine, text

from finestore.atlas.claim_control import PostgresClaimControl
from finestore.atlas.commands import FinishStage, OutputRegistered, RegisterOutput, StageFinished, StartWork, WorkStarted
from finestore.atlas.execution_reconciliation import ExecutionReconciler
from finestore.atlas.finish_stage import finish_stage
from finestore.atlas.output_store import register_output
from finestore.atlas.start_work import start_work
from finestore.atlas.transactions import CommandAuthorityError, command_transaction


class OutputVerifier(Protocol):
    def verify_output(self, command: RegisterOutput) -> None:
        """Verify bytes/version, region, path, contract and any proposed version/task index."""
        ...

    def verify_receipts(self, command: FinishStage) -> None:
        """Independently verify all typed receipt candidates and their exact subjects."""
        ...


class IntakeAuthority(Protocol):
    def check(self, command: StartWork) -> None:
        """Fail closed unless this ledger owns the starting source authority.

        A scratch binding explicitly permits only its isolated database. Production
        bindings require the approved atomic catalog-authority switch first.
        """
        ...


@dataclass(frozen=True)
class ExecutionService:
    """Concrete execution subset; policy/lifecycle and release handlers remain separate."""

    engine: Engine
    reconciler: ExecutionReconciler
    verifier: OutputVerifier
    intake_authority: IntakeAuthority
    authenticated_actor: str

    def _authenticate(self, actor: str) -> None:
        if actor != self.authenticated_actor:
            raise CommandAuthorityError("request actor differs from the authenticated caller")

    def reconcile(self) -> None:
        self.reconciler.reconcile()

    def start_work(self, command: StartWork) -> WorkStarted:
        self._authenticate(command.context.actor)
        self.reconcile()
        self.intake_authority.check(command)
        with command_transaction(self.engine, command, authenticated_actor=self.authenticated_actor) as transaction:
            result = start_work(transaction, command)
        return result

    def register_output(self, command: RegisterOutput) -> OutputRegistered:
        self._authenticate(command.context.actor)
        self.reconcile()
        # The first transaction can replay without depending on object availability.
        # Independent verification for a new command happens before the write transaction.
        if not self._has_receipt(command.context.request_id):
            self.verifier.verify_output(command)
        with command_transaction(self.engine, command, authenticated_actor=self.authenticated_actor) as transaction:
            result = register_output(transaction, command)
        return result

    def finish_stage(self, command: FinishStage) -> StageFinished:
        self._authenticate(command.context.actor)
        self.reconcile()
        if not self._has_receipt(command.context.request_id):
            self.verifier.verify_receipts(command)
        with command_transaction(self.engine, command, authenticated_actor=self.authenticated_actor) as transaction:
            result = finish_stage(transaction, command)
        if command.context.dispatch_fence is not None:
            PostgresClaimControl(self.engine, self.authenticated_actor).complete(command.context.dispatch_fence)
        return result

    def _has_receipt(self, request_id: UUID) -> bool:
        with self.engine.connect() as connection:
            return (
                connection.execute(
                    text("SELECT 1 FROM atlas_ledger.command_receipt WHERE request_id=:id"), {"id": str(request_id)}
                ).first()
                is not None
            )
