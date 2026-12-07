# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Relational writes shared by execution command handlers."""

from collections.abc import Mapping
from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import Connection, text

from finestore.atlas.types import ExpectedHead, Lease, Record


class ExecutionConflict(ValueError):
    """Current ledger state no longer permits the requested execution effect."""


class Head(Record):
    aggregate_id: UUID
    revision: int
    event_id: UUID | None
    state: str
    fencing_token: int
    owner: str | None
    lease_expires_at: datetime | None


def insert_row(connection: Connection, table: str, values: Mapping[str, object]) -> None:
    """Insert a typed handler's row; table and columns are internal constants."""
    parameters = {key: str(value) if isinstance(value, UUID) else value for key, value in values.items()}
    connection.execute(
        text(f"INSERT INTO atlas_ledger.{table} ({','.join(values)}) VALUES ({','.join(':'+k for k in values)})"),
        parameters,
    )


def head(connection: Connection, kind: str, identity: UUID) -> Head:
    row = (
        connection.execute(
            text(
                "SELECT aggregate_id,revision,event_id,state,fencing_token,owner,lease_expires_at "
                "FROM atlas_ledger.aggregate_head WHERE aggregate_type=:kind AND aggregate_id=:id FOR UPDATE"
            ),
            {"kind": kind, "id": str(identity)},
        )
        .mappings()
        .one()
    )
    return Head.model_validate(dict(row))


def create_head(connection: Connection, kind: str, identity: UUID) -> Head:
    insert_row(connection, "aggregate_head", {"aggregate_type": kind, "aggregate_id": identity})
    return head(connection, kind, identity)


def check_revision(current: Head, expected: ExpectedHead | None) -> None:
    if expected is None or (current.aggregate_id, current.revision) != (expected.aggregate_id, expected.revision):
        raise ExecutionConflict("aggregate revision differs from the request")


def check_lease(connection: Connection, lease: Lease, actor: str) -> Head:
    held = head(connection, "work_item", lease.work_item_id)
    dispatch = connection.execute(
        text(
            "SELECT request_id FROM atlas_ledger.dispatch_claim WHERE work_item_id=:work "
            "ORDER BY (request_id::text IS NOT DISTINCT FROM "
            "nullif(current_setting('atlas.dispatch_request',TRUE),'')) DESC,request_id LIMIT 1"
        ),
        {"work": str(lease.work_item_id)},
    ).scalar_one_or_none()
    if dispatch is not None:
        # The dispatch fence is the current execution authority: it validates the
        # live claim and the unified head token, superseding the original lease.
        connection.execute(
            text(
                "SELECT atlas_ledger.require_dispatch_fence(:dispatch,"
                "nullif(current_setting('atlas.claim_epoch',TRUE),'')::bigint,"
                "nullif(current_setting('atlas.claim_incarnation',TRUE),'')::uuid,:actor)"
            ),
            {"dispatch": str(dispatch), "actor": actor},
        )
        if held.owner != actor:
            raise ExecutionConflict("work lease is stale, expired or belongs to another caller")
        return held
    now = connection.exec_driver_sql("SELECT clock_timestamp()").scalar_one()
    if (
        (held.revision, held.fencing_token, held.owner, held.lease_expires_at)
        != (lease.revision, lease.fencing_token, actor, lease.expires_at)
        or lease.owner != actor
        or lease.expires_at <= now
    ):
        raise ExecutionConflict("work lease is stale, expired or belongs to another caller")
    return held


def check_run_fence(connection: Connection, run_id: UUID, lease: Lease, policy_id: UUID) -> None:
    owned = connection.execute(
        text(
            "SELECT 1 FROM atlas_ledger.dispatch_intent WHERE run_id=:run AND work_item_id=:work "
            "AND fencing_token=:fence AND owner=:owner"
        ),
        {"run": str(run_id), "work": str(lease.work_item_id), "fence": lease.fencing_token, "owner": lease.owner},
    ).first()
    if owned is None:
        raise ExecutionConflict("run belongs to a different dispatch fence")
    policy = connection.execute(
        text(
            "SELECT e.policy_id FROM atlas_ledger.execution e "
            "JOIN atlas_ledger.run r ON r.execution_id=e.id WHERE r.id=:run"
        ),
        {"run": str(run_id)},
    ).scalar_one()
    if policy != policy_id:
        raise ExecutionConflict("request policy differs from the pinned execution policy")
    check_run_definitions(connection, run_id)


def check_run_definitions(connection: Connection, run_id: UUID) -> None:
    """Validate every immutable executable definition while authority is locked."""
    retired = connection.execute(
        text(
            "SELECT 1 FROM atlas_ledger.definition_retirement d WHERE d.definition_id IN "
            "(SELECT output_contract_id FROM atlas_ledger.run WHERE id=:run "
            "UNION SELECT definition_id FROM atlas_ledger.run_binding WHERE run_id=:run "
            "UNION SELECT entrypoint_definition_id FROM atlas_ledger.dispatch_intent WHERE run_id=:run "
            "UNION SELECT e.policy_id FROM atlas_ledger.execution e JOIN atlas_ledger.run r "
            "ON r.execution_id=e.id WHERE r.id=:run "
            "UNION SELECT environment_definition_id FROM atlas_ledger.dispatch_descriptor x "
            "JOIN atlas_ledger.dispatch_intent i ON i.id=x.intent_id WHERE i.run_id=:run)"
        ),
        {"run": str(run_id)},
    ).first()
    if retired:
        raise ExecutionConflict("stage input, output contract, entrypoint or runtime definition is retired")


def event(
    connection: Connection,
    current: Head,
    *,
    kind: str,
    action: str,
    state: str,
    actor: str,
    request: UUID,
    reason: str,
    owner: str | None = None,
    expires_at: datetime | None = None,
    fencing_token: int | None = None,
) -> UUID:
    identity = uuid4()
    insert_row(
        connection,
        "transition",
        {
            "id": identity,
            "aggregate_type": kind,
            "aggregate_id": current.aggregate_id,
            "revision": current.revision + 1,
            "expected_revision": current.revision,
            "previous_event_id": current.event_id,
            "event": action,
            "from_state": current.state,
            "to_state": state,
            "fencing_token": current.fencing_token if fencing_token is None else fencing_token,
            "actor": actor,
            "reason": reason,
            "owner": owner,
            "lease_expires_at": expires_at,
            "command_request_id": request,
        },
    )
    insert_row(connection, "command_event", {"request_id": request, "event_id": identity})
    return identity
