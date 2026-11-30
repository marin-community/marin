# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atomic command receipts for transaction handlers, independent of external adapters."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from uuid import UUID

from rigging.telemetry.serialization import json_bytes
from sqlalchemy import Connection, Engine, text

from finestore.atlas.commands import Command
from finestore.atlas.dispatch_fencing import enter_dispatch_write
from finestore.atlas.types import CommandReceipt


class RequestConflict(ValueError):
    """A request ID already belongs to a different command body."""


class CommandAuthorityError(ValueError):
    """The authenticated identity or pinned policy does not match the request."""


@dataclass(frozen=True)
class CommandTransaction:
    connection: Connection
    request_id: UUID
    request_sha256: str
    recorded_at: datetime
    replayed: bool

    def receipt(self) -> CommandReceipt:
        """Read the original receipt, including its deterministically ordered events."""
        events = self.connection.execute(
            text("SELECT event_id FROM atlas_ledger.command_event WHERE request_id=:request ORDER BY event_id"),
            {"request": str(self.request_id)},
        ).scalars()
        return CommandReceipt(
            request_id=self.request_id,
            request_sha256=self.request_sha256,
            event_ids=tuple(UUID(str(event)) for event in events),
            recorded_at=self.recorded_at,
        )


@contextmanager
def command_transaction(engine: Engine, command: Command, *, authenticated_actor: str) -> Iterator[CommandTransaction]:
    """Reserve a request or replay its result within one PostgreSQL transaction.

    The binding authenticates the actor and reconciles open dispatches before
    entering. Handlers check eligibility, leases and evidence inside this scope.
    A new command must insert its typed result before leaving; PostgreSQL rejects
    a receipt without that result. A replay only reads the original typed result.
    Nothing returned inside the scope is durable until the scope exits normally.
    """
    if command.context.actor != authenticated_actor:
        raise CommandAuthorityError("command actor differs from the authenticated caller")
    digest = sha256(json_bytes({"command": command.command_name, "body": command.model_dump(mode="json")})).hexdigest()
    values = {
        "request": str(command.context.request_id),
        "command": command.command_name,
        "digest": digest,
        "actor": authenticated_actor,
        "policy": str(command.context.policy_id),
    }
    with engine.begin() as connection:
        inserted = connection.execute(
            text(
                "INSERT INTO atlas_ledger.command_receipt (request_id,command,request_sha256,actor,policy_id) "
                "VALUES (:request,:command,:digest,:actor,:policy) ON CONFLICT (request_id) DO NOTHING "
                "RETURNING recorded_at"
            ),
            values,
        ).scalar_one_or_none()
        row = connection.execute(
            text(
                "SELECT command,request_sha256,recorded_at FROM atlas_ledger.command_receipt WHERE request_id=:request"
            ),
            values,
        ).one()
        if (row.command, row.request_sha256) != (command.command_name, digest):
            raise RequestConflict("request ID already records different command content")
        if inserted is not None:
            if command.context.dispatch_fence is not None:
                enter_dispatch_write(
                    connection,
                    command.context.dispatch_fence,
                    actor=authenticated_actor,
                    command_request_id=command.context.request_id,
                )
            connection.exec_driver_sql(
                "SELECT revision FROM atlas_ledger.authority_head WHERE singleton FOR UPDATE"
            ).one()
            policy = connection.execute(
                text(
                    "SELECT d.digest FROM atlas_ledger.definition d "
                    "JOIN atlas_ledger.policy_definition p ON p.definition_id=d.id "
                    "WHERE d.id=:policy AND NOT EXISTS "
                    "(SELECT 1 FROM atlas_ledger.definition_retirement r WHERE r.definition_id=d.id)"
                ),
                values,
            ).scalar_one_or_none()
            if policy != command.context.policy_sha256:
                raise CommandAuthorityError("policy digest is unknown, mismatched or retired")
        yield CommandTransaction(
            connection=connection,
            request_id=command.context.request_id,
            request_sha256=digest,
            recorded_at=row.recorded_at,
            replayed=inserted is None,
        )
