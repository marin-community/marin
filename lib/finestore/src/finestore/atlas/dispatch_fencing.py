# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Short PostgreSQL write scopes validated again at transaction commit."""

from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

from sqlalchemy import Connection, Engine, text

from finestore.atlas.commands import Command
from finestore.atlas.types import DispatchFence


def enter_dispatch_write(
    connection: Connection, fence: DispatchFence, *, actor: str, command_request_id: UUID | None = None
) -> None:
    """Bind this transaction to the live claim, using the database clock."""
    connection.execute(
        text("SELECT atlas_ledger.enter_dispatch_write(:request,:epoch,:incarnation,:actor,:command)"),
        {
            "request": str(fence.request_id),
            "epoch": fence.claim_epoch,
            "incarnation": str(fence.incarnation_id),
            "actor": actor,
            "command": str(command_request_id) if command_request_id else None,
        },
    )


def command_fencing_token(command: Command) -> int:
    """The unified head token a command's rows carry: the dispatch epoch when fenced."""
    if command.context.dispatch_fence is not None:
        return command.context.dispatch_fence.claim_epoch
    return command.lease.fencing_token


def fence_params(fence: DispatchFence, actor: str) -> dict[str, str]:
    """The bound claim identity a fenced call must present, once."""
    return {
        "request": str(fence.request_id),
        "epoch": str(fence.claim_epoch),
        "incarnation": str(fence.incarnation_id),
        "actor": actor,
    }


@contextmanager
def dispatch_write_scope(engine: Engine, fence: DispatchFence, *, actor: str) -> Iterator[Connection]:
    """Roll back stale writes, including a lease that expires before commit."""
    with engine.begin() as connection:
        enter_dispatch_write(connection, fence, actor=actor)
        yield connection
