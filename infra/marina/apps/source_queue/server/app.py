# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source queue: the Atlas ingest sources tracked in marin-community/marin#12649.

The queue keeps two ordered lists in Postgres: RL sources, which carry a Marin
development priority, and SFT sources, which are ordered only. Every change is
appended to ``source_events``, so the queue keeps its own audit history. Atlas
availability is read from https://atlas.oa.dev; it checks a row off as ingested
and never overrides a rejection a person recorded.
"""

import hashlib
import logging
import time
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from marina.applets import AppletServices
from pydantic import BaseModel, Field
from rigging.server_auth import get_verified_identity
from sqlalchemy import Connection, bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from .priorities import PRIORITIES
from .seed_data import SOURCES

ATLAS_SOURCES = "https://atlas.oa.dev/api/sources"
ATLAS_STATUS = "https://atlas.oa.dev/api/status"
ATLAS_TIMEOUT = 60
ATLAS_STATUS_SECONDS = 600
AVAILABLE = "Available"
RECONCILE_ACTOR = "system:atlas-reconcile"
PRIORITY_ACTOR = "system:approved-priorities"
SEED_ACTOR = "system:seed"
MAX_ORDER = 10_000
logger = logging.getLogger(__name__)


class Kind(StrEnum):
    RL = "rl"
    SFT = "sft"


class State(StrEnum):
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    INGESTED = "ingested"
    REJECTED = "rejected"


class Priority(StrEnum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


OPEN_STATES = frozenset({State.NOT_STARTED, State.IN_PROGRESS, State.BLOCKED, State.REJECTED})


class SourceEdit(BaseModel):
    """Fields a person may change on an existing source."""

    name: str | None = Field(default=None, min_length=1, max_length=300)
    url: str | None = Field(default=None, max_length=2000)
    category: str | None = Field(default=None, max_length=200)
    license_notes: str | None = Field(default=None, max_length=2000)
    owner: str | None = Field(default=None, max_length=200)
    notes: str | None = Field(default=None, max_length=8000)
    priority: Priority | None = None
    priority_reason: str | None = Field(default=None, max_length=2000)
    state: State | None = None


class NewSource(BaseModel):
    name: str = Field(min_length=1, max_length=300)
    kind: Kind
    url: str | None = Field(default=None, max_length=2000)
    priority: Priority | None = None
    priority_reason: str | None = Field(default=None, max_length=2000)
    category: str | None = Field(default=None, max_length=200)
    license_notes: str | None = Field(default=None, max_length=2000)
    owner: str | None = Field(default=None, max_length=200)
    notes: str | None = Field(default=None, max_length=8000)


class Reorder(BaseModel):
    kind: Kind
    ids: list[int] = Field(min_length=1, max_length=MAX_ORDER)


class Note(BaseModel):
    note: str | None = Field(default=None, max_length=2000)


def migrate(connection: Connection) -> None:
    """Create the queue tables and insert the #12649 rows once."""
    connection.execute(
        text(
            """
        CREATE TABLE IF NOT EXISTS sources (
            id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            key text NOT NULL UNIQUE,
            name text NOT NULL,
            url text,
            kind text NOT NULL CHECK (kind IN ('rl', 'sft')),
            state text NOT NULL CHECK (state IN ('not_started', 'in_progress', 'blocked', 'ingested', 'rejected')),
            priority text CHECK (priority IN ('P0', 'P1', 'P2', 'P3')),
            priority_reason text,
            needs_review text,
            position integer NOT NULL,
            category text,
            license_notes text,
            owner text,
            notes text,
            atlas_source_id text,
            atlas_status text,
            issue_priority text,
            origin text NOT NULL,
            origin_label text,
            task_count integer,
            ingested_by text,
            ingested_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
    """
        )
    )
    connection.execute(text("CREATE INDEX IF NOT EXISTS sources_order ON sources (kind, position)"))
    connection.execute(
        text(
            """
        CREATE TABLE IF NOT EXISTS source_events (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            source_id integer,
            source_key text NOT NULL,
            actor text NOT NULL,
            action text NOT NULL,
            field text,
            before jsonb,
            after jsonb,
            note text,
            at timestamptz NOT NULL DEFAULT now()
        )
    """
        )
    )
    connection.execute(text("CREATE INDEX IF NOT EXISTS source_events_source ON source_events (source_id, id)"))
    connection.execute(
        text(
            """
        CREATE TABLE IF NOT EXISTS queue_meta (
            singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
            atlas_reconciled_at timestamptz,
            atlas_load_id text,
            atlas_counts jsonb,
            priorities_version text
        )
    """
        )
    )
    connection.execute(text("ALTER TABLE sources ADD COLUMN IF NOT EXISTS needs_review text"))
    connection.execute(text("ALTER TABLE queue_meta ADD COLUMN IF NOT EXISTS priorities_version text"))
    connection.execute(text("INSERT INTO queue_meta DEFAULT VALUES ON CONFLICT DO NOTHING"))
    seed_sources(connection)
    load_priorities(connection)


def seed_sources(connection: Connection) -> None:
    """Insert the issue's rows once, recording where each row came from."""
    seeded = {row.key for row in connection.execute(text("SELECT key FROM sources"))}
    positions = {
        row.kind: row.position
        for row in connection.execute(text("SELECT kind, max(position) AS position FROM sources GROUP BY kind"))
    }
    reconciled_at = connection.execute(text("SELECT atlas_reconciled_at FROM queue_meta")).scalar_one()
    for source in SOURCES:
        if source["key"] in seeded:
            continue
        position = positions.get(source["kind"], 0) + 1
        positions[source["kind"]] = position
        source_id = connection.execute(
            text(
                """
            INSERT INTO sources (
                key, name, url, kind, state, position, category, license_notes, owner, notes,
                atlas_source_id, atlas_status, issue_priority, origin, origin_label, task_count,
                ingested_by, ingested_at
            ) VALUES (
                :key, :name, :url, :kind, :state, :position, :category, :license_notes, :owner, :notes,
                :atlas_source_id, :atlas_status, :issue_priority, :origin, :origin_label, :task_count,
                :ingested_by, :ingested_at
            ) ON CONFLICT (key) DO NOTHING RETURNING id
        """
            ),
            {
                **source,
                "position": position,
                "ingested_at": (reconciled_at or datetime.now(UTC)) if source["ingested_by"] else None,
            },
        ).scalar_one_or_none()
        if source_id is None:
            continue
        record_event(
            connection,
            source_id=source_id,
            source_key=source["key"],
            actor=SEED_ACTOR,
            action="import",
            note=f"seeded from the #12649 {source['origin']} table",
        )
        if source["ingested_by"]:
            record_event(
                connection,
                source_id=source_id,
                source_key=source["key"],
                actor=RECONCILE_ACTOR,
                action="check_off",
                field="state",
                after={"state": State.INGESTED.value},
                note="Atlas reports this source Available",
            )


def priorities_version() -> str:
    """Identify the approved table, so a changed table loads and an unchanged one does not."""
    table = "|".join(f"{entry.key}:{entry.priority}:{entry.needs_review}" for entry in PRIORITIES)
    return hashlib.sha256(table.encode()).hexdigest()[:16]


def load_priorities(connection: Connection) -> None:
    """Fill in each RL source's approved priority without overwriting a person's choice."""
    version = priorities_version()
    if connection.execute(text("SELECT priorities_version FROM queue_meta")).scalar_one() == version:
        return
    for entry in PRIORITIES:
        updated = connection.execute(
            text(
                """
                UPDATE sources SET priority = :priority, priority_reason = :reason,
                    needs_review = :review, updated_at = now()
                WHERE key = :key AND kind = 'rl' AND priority IS NULL RETURNING id
            """
            ),
            {
                "priority": entry.priority,
                "reason": entry.priority_reason,
                "review": entry.needs_review,
                "key": entry.key,
            },
        ).scalar_one_or_none()
        if updated is None:
            continue
        record_event(
            connection,
            source_id=updated,
            source_key=entry.key,
            actor=PRIORITY_ACTOR,
            action="reprioritize",
            field="priority",
            after={"priority": entry.priority, "needs_review": entry.needs_review},
            note="approved priority for Marin development",
        )
    connection.execute(text("UPDATE queue_meta SET priorities_version = :version"), {"version": version})


def record_event(
    connection: Connection,
    *,
    source_id: int | None,
    source_key: str,
    actor: str,
    action: str,
    field: str | None = None,
    before: Any = None,
    after: Any = None,
    note: str | None = None,
) -> None:
    """Append one audit record."""
    connection.execute(
        text(
            """
            INSERT INTO source_events (source_id, source_key, actor, action, field, before, after, note)
            VALUES (:source_id, :source_key, :actor, :action, :field, :before, :after, :note)
        """
        ).bindparams(bindparam("before", type_=JSONB), bindparam("after", type_=JSONB)),
        {
            "source_id": source_id,
            "source_key": source_key,
            "actor": actor,
            "action": action,
            "field": field,
            "before": before,
            "after": after,
            "note": note,
        },
    )


def caller() -> str:
    """Return the identity recorded in the audit history."""
    identity = get_verified_identity()
    return identity.user_id if identity is not None else "local"


def source_row(connection: Connection, source_id: int) -> Any:
    row = connection.execute(text("SELECT * FROM sources WHERE id = :id"), {"id": source_id}).mappings().first()
    if row is None:
        raise HTTPException(404, "Unknown source")
    return row


def source_payload(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "key": row.key,
        "name": row.name,
        "url": row.url,
        "kind": row.kind,
        "state": row.state,
        "priority": row.priority,
        "priority_reason": row.priority_reason,
        "needs_review": row.needs_review,
        "position": row.position,
        "category": row.category,
        "license_notes": row.license_notes,
        "owner": row.owner,
        "notes": row.notes,
        "atlas_source_id": row.atlas_source_id,
        "atlas_status": row.atlas_status,
        "issue_priority": row.issue_priority,
        "origin": row.origin,
        "origin_label": row.origin_label,
        "task_count": row.task_count,
        "ingested_by": row.ingested_by,
        "ingested_at": row.ingested_at,
        "updated_at": row.updated_at,
    }


def queue_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize each queue by state, plus the RL priorities."""

    def tally(field: str, kind: str) -> dict[str, int]:
        values: dict[str, int] = {}
        for row in rows:
            if row["kind"] != kind:
                continue
            value = str(row[field] or "unset")
            values[value] = values.get(value, 0) + 1
        return values

    return {
        "total": len(rows),
        "rl": {
            "total": sum(1 for row in rows if row["kind"] == Kind.RL),
            "state": tally("state", Kind.RL),
            "priority": tally("priority", Kind.RL),
        },
        "sft": {"total": sum(1 for row in rows if row["kind"] == Kind.SFT), "state": tally("state", Kind.SFT)},
        "atlas_available": sum(1 for row in rows if row["atlas_status"] == AVAILABLE),
    }


def board_payload(connection: Connection) -> dict[str, Any]:
    rows = [source_payload(row) for row in connection.execute(text("SELECT * FROM sources ORDER BY kind, position, id"))]
    meta = connection.execute(text("SELECT * FROM queue_meta")).mappings().one()
    return {
        "sources": rows,
        "counts": queue_counts(rows),
        "atlas": {
            "reconciled_at": meta["atlas_reconciled_at"],
            "load_id": meta["atlas_load_id"],
            "counts": meta["atlas_counts"],
            "url": ATLAS_STATUS,
        },
    }


def add_source(connection: Connection, payload: NewSource, actor: str) -> dict[str, Any]:
    """Insert a hand-added source at the end of its queue."""
    key = f"manual:{payload.kind}:{payload.name.lower().replace(' ', '-')[:80]}"
    if connection.execute(text("SELECT 1 FROM sources WHERE key = :key"), {"key": key}).first():
        raise HTTPException(409, "A source with that name is already queued")
    position = connection.execute(
        text("SELECT COALESCE(max(position), 0) + 1 FROM sources WHERE kind = :kind"), {"kind": payload.kind}
    ).scalar_one()
    row = (
        connection.execute(
            text(
                """
            INSERT INTO sources (key, name, url, kind, state, priority, priority_reason, position,
                category, license_notes, owner, notes, origin)
            VALUES (:key, :name, :url, :kind, 'not_started', :priority, :priority_reason, :position,
                :category, :license_notes, :owner, :notes, 'manual')
            RETURNING *
        """
            ),
            {
                **payload.model_dump(),
                "key": key,
                "position": position,
                "priority": payload.priority.value if payload.priority else None,
            },
        )
        .mappings()
        .one()
    )
    record_event(
        connection,
        source_id=row["id"],
        source_key=key,
        actor=actor,
        action="add",
        after={"name": payload.name, "kind": payload.kind.value},
    )
    return dict(row)


def edit_source(connection: Connection, source_id: int, changes: dict[str, Any], actor: str) -> list[str]:
    """Apply the requested field changes and record each real change."""
    if not changes:
        raise HTTPException(400, "No fields to change")
    current = source_row(connection, source_id)
    if current["kind"] == Kind.SFT and "priority" in changes:
        raise HTTPException(400, "SFT sources are ordered, not prioritized")
    if "state" in changes:
        if changes["state"] is None:
            raise HTTPException(400, "State cannot be cleared")
        if State(changes["state"]) not in OPEN_STATES:
            raise HTTPException(400, "Use check-off or reopen to change the ingested state")
    assignments = ", ".join(f"{name} = :{name}" for name in changes)
    connection.execute(
        text(f"UPDATE sources SET {assignments}, updated_at = now() WHERE id = :id"),
        {**changes, "id": source_id},
    )
    changed = []
    for name, value in changes.items():
        previous = current[name]
        previous = previous.value if isinstance(previous, StrEnum) else previous
        wanted = value.value if isinstance(value, StrEnum) else value
        if previous == wanted:
            continue
        changed.append(name)
        record_event(
            connection,
            source_id=source_id,
            source_key=current["key"],
            actor=actor,
            action="reprioritize" if name == "priority" else "edit",
            field=name,
            before={name: previous},
            after={name: wanted},
        )
    return changed


def mark_ingested(connection: Connection, source_id: int, actor: str, note: str | None) -> None:
    """Check a source off as ingested and record who did it."""
    current = source_row(connection, source_id)
    connection.execute(
        text(
            """
            UPDATE sources SET state = 'ingested', ingested_by = :actor, ingested_at = now(),
                updated_at = now() WHERE id = :id
        """
        ),
        {"actor": actor, "id": source_id},
    )
    record_event(
        connection,
        source_id=source_id,
        source_key=current["key"],
        actor=actor,
        action="check_off",
        field="state",
        before={"state": current["state"]},
        after={"state": State.INGESTED.value},
        note=note,
    )


def reopen_source(connection: Connection, source_id: int, actor: str, note: str | None) -> None:
    """Return a source to the queue, clearing who checked it off."""
    current = source_row(connection, source_id)
    connection.execute(
        text(
            """
            UPDATE sources SET state = 'not_started', ingested_by = NULL, ingested_at = NULL,
                updated_at = now() WHERE id = :id
        """
        ),
        {"id": source_id},
    )
    record_event(
        connection,
        source_id=source_id,
        source_key=current["key"],
        actor=actor,
        action="reopen",
        field="state",
        before={"state": current["state"], "ingested_by": current["ingested_by"]},
        after={"state": State.NOT_STARTED.value},
        note=note,
    )


def clear_review(connection: Connection, source_id: int, actor: str) -> None:
    """Drop the needs-review flag once a person has looked at the row."""
    current = source_row(connection, source_id)
    if current["needs_review"] is None:
        return
    connection.execute(
        text("UPDATE sources SET needs_review = NULL, updated_at = now() WHERE id = :id"), {"id": source_id}
    )
    record_event(
        connection,
        source_id=source_id,
        source_key=current["key"],
        actor=actor,
        action="review",
        field="needs_review",
        before={"needs_review": current["needs_review"]},
        after={"needs_review": None},
    )


def reorder_queue(connection: Connection, kind: Kind, ids: list[int], actor: str) -> int:
    """Rewrite one queue's order, appending any source the caller left out."""
    if len(set(ids)) != len(ids):
        raise HTTPException(400, "Duplicate ids in the new order")
    rows = {
        row.id: row
        for row in connection.execute(
            text("SELECT id, position FROM sources WHERE kind = :kind ORDER BY position, id"), {"kind": kind}
        )
    }
    if set(ids) - set(rows):
        raise HTTPException(400, "The order names a source outside this queue")
    ordered = ids + [row_id for row_id in rows if row_id not in ids]
    for index, row_id in enumerate(ordered, start=1):
        if rows[row_id].position == index:
            continue
        connection.execute(
            text("UPDATE sources SET position = :position, updated_at = now() WHERE id = :id"),
            {"position": index, "id": row_id},
        )
    record_event(
        connection,
        source_id=None,
        source_key=f"queue:{kind}",
        actor=actor,
        action="reorder",
        after={"order": ordered},
    )
    return len(ordered)


def atlas_counts(cache: dict[str, Any]) -> dict[str, Any] | None:
    """Read Atlas's live status counts, caching them and tolerating an outage."""
    if time.monotonic() - cache["at"] < ATLAS_STATUS_SECONDS:
        return cache["payload"]
    try:
        response = httpx.get(ATLAS_STATUS, timeout=5, follow_redirects=True)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as error:
        logger.warning("Atlas status unavailable: %s", type(error).__name__)
        return cache["payload"]
    cache.update({"at": time.monotonic(), "payload": payload})
    return payload


def atlas_catalog() -> tuple[dict[str, dict[str, Any]], str | None, dict[str, Any]]:
    """Fetch the Atlas catalog of Available sources, keyed by source id."""
    response = httpx.get(ATLAS_SOURCES, timeout=ATLAS_TIMEOUT, follow_redirects=True)
    response.raise_for_status()
    payload = response.json()
    catalog = {source["id"]: source for source in payload["sources"]}
    return catalog, payload.get("load_id"), payload.get("counts") or {}


def apply_atlas(connection: Connection, catalog: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Record Atlas availability and check off the sources Atlas reports Available.

    A source a person rejected stays rejected; the queue reports the conflict
    instead of silently reversing the decision.
    """
    rows = list(connection.execute(text("SELECT id, key, atlas_source_id, atlas_status, state FROM sources")))
    ingested = 0
    for row in rows:
        if row.atlas_source_id is None:
            continue
        record = catalog.get(row.atlas_source_id)
        status = record["status"] if record else None
        if status == row.atlas_status:
            continue
        connection.execute(
            text("UPDATE sources SET atlas_status = :status, updated_at = now() WHERE id = :id"),
            {"status": status, "id": row.id},
        )
        record_event(
            connection,
            source_id=row.id,
            source_key=row.key,
            actor=RECONCILE_ACTOR,
            action="atlas_status",
            field="atlas_status",
            before={"atlas_status": row.atlas_status},
            after={"atlas_status": status},
            note="live Atlas catalog",
        )
        if status == AVAILABLE and row.state in OPEN_STATES - {State.REJECTED}:
            connection.execute(
                text(
                    """
                    UPDATE sources SET state = 'ingested', ingested_by = :actor, ingested_at = now(),
                        updated_at = now() WHERE id = :id
                """
                ),
                {"actor": RECONCILE_ACTOR, "id": row.id},
            )
            record_event(
                connection,
                source_id=row.id,
                source_key=row.key,
                actor=RECONCILE_ACTOR,
                action="check_off",
                field="state",
                before={"state": row.state},
                after={"state": State.INGESTED.value},
                note="Atlas reports this source Available",
            )
            ingested += 1
    available = connection.execute(
        text("SELECT count(*) FROM sources WHERE atlas_status = :status"), {"status": AVAILABLE}
    ).scalar_one()
    return {
        "atlas_available": available,
        "atlas_newly_ingested": ingested,
        "matched": sum(1 for row in rows if row.atlas_source_id in catalog),
    }


def create_api(services: AppletServices) -> FastAPI:
    """Serve the queue board and its mutations."""
    api = FastAPI()
    engine = services.engine()
    status_cache: dict[str, Any] = {"at": 0.0, "payload": None}

    @api.get("/board")
    def board() -> dict[str, Any]:
        with engine.connect() as connection:
            payload = board_payload(connection)
        payload["atlas"]["live"] = atlas_counts(status_cache)
        return payload

    @api.post("/reconcile")
    def reconcile() -> dict[str, Any]:
        catalog, load_id, atlas_count = atlas_catalog()
        with engine.begin() as connection:
            result = apply_atlas(connection, catalog)
            connection.execute(
                text(
                    """
                    UPDATE queue_meta SET atlas_reconciled_at = now(), atlas_load_id = :load_id,
                        atlas_counts = :counts
                """
                ).bindparams(bindparam("counts", type_=JSONB)),
                {"load_id": load_id, "counts": atlas_count},
            )
            record_event(
                connection,
                source_id=None,
                source_key="queue:atlas",
                actor=caller(),
                action="reconcile",
                after={**result, "load_id": load_id},
                note="live Atlas catalog",
            )
        return {**result, "load_id": load_id, "atlas_counts": atlas_count}

    @api.get("/history")
    def history(source_id: int | None = None, limit: int = 100) -> dict[str, Any]:
        query = "SELECT * FROM source_events"
        parameters: dict[str, Any] = {"limit": max(1, min(limit, 500))}
        if source_id is not None:
            query += " WHERE source_id = :source_id"
            parameters["source_id"] = source_id
        query += " ORDER BY id DESC LIMIT :limit"
        with engine.connect() as connection:
            return {"events": [dict(row) for row in connection.execute(text(query), parameters).mappings()]}

    @api.post("/sources", status_code=201)
    def add(payload: NewSource) -> dict[str, Any]:
        with engine.begin() as connection:
            return add_source(connection, payload, caller())

    @api.patch("/sources/{source_id}")
    def edit(source_id: int, payload: SourceEdit) -> dict[str, Any]:
        with engine.begin() as connection:
            changed = edit_source(connection, source_id, payload.model_dump(exclude_unset=True), caller())
        return {"id": source_id, "changed": changed}

    @api.post("/sources/{source_id}/check-off")
    def check_off(source_id: int, payload: Note) -> dict[str, Any]:
        with engine.begin() as connection:
            mark_ingested(connection, source_id, caller(), payload.note)
        return {"id": source_id, "state": State.INGESTED.value}

    @api.post("/sources/{source_id}/reopen")
    def reopen(source_id: int, payload: Note) -> dict[str, Any]:
        with engine.begin() as connection:
            reopen_source(connection, source_id, caller(), payload.note)
        return {"id": source_id, "state": State.NOT_STARTED.value}

    @api.post("/sources/{source_id}/reviewed")
    def reviewed(source_id: int) -> dict[str, Any]:
        with engine.begin() as connection:
            clear_review(connection, source_id, caller())
        return {"id": source_id, "needs_review": None}

    @api.post("/order")
    def reorder(payload: Reorder) -> dict[str, Any]:
        with engine.begin() as connection:
            return {"kind": payload.kind, "ordered": reorder_queue(connection, payload.kind, payload.ids, caller())}

    @api.get("/revision")
    def revision() -> dict[str, Any]:
        return {"version": services.version, "caller": caller()}

    return api
