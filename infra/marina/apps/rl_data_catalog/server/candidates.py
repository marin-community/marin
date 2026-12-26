# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the sources the Atlas catalog holds no row for in any status."""

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from ..untracked_candidates import (  # noqa: TID252
    CANDIDATES_TABLE,
    LOADS_TABLE,
    PRIORITIES_TABLE,
    AtlasIdentity,
    CandidatePriority,
    ProposedUse,
    atlas_identities,
    overlap_ids,
)

DECLARATION = {
    "reason": "Atlas serves the catalog and has no declaration write path.",
    "steps": [
        "Declare the source in experiments/post_training/task_curation/datasets/<family>.py and "
        "register it in all_sources() in experiments/post_training/task_curation/sources.py.",
        "Commit the declaration to main.",
        "Run `uv run python -m experiments.post_training.atlas_v2.cli spec-sync --on-main "
        '--dsn "$ATLAS_DSN"`; it registers the source as Pending.',
    ],
    "docs_url": (
        "https://github.com/marin-community/marin/blob/main/experiments/post_training/"
        "task_curation/datasets/README.md#adding-a-dataset"
    ),
}


class CandidatePriorityUpdate(BaseModel):
    """One user-selected candidate priority; null clears the override."""

    priority: CandidatePriority | None = None


def current_load(connection: Connection) -> dict[str, Any] | None:
    """Return the newest seeded candidate snapshot, if one exists."""
    row = (
        connection.execute(
            text(
                f"SELECT load_id, atlas_load_id, atlas_main_commit, summary, created_at "
                f"FROM {LOADS_TABLE} ORDER BY load_seq DESC LIMIT 1"
            )
        )
        .mappings()
        .one_or_none()
    )
    return dict(row) if row is not None else None


def _json_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    return {}


def live_atlas_identities(connection: Connection) -> tuple[AtlasIdentity, ...]:
    """Collect identities for every source currently tracked by Atlas in any status."""
    records: list[dict[str, object]] = []
    source_rows = connection.execute(
        text(
            "SELECT s.id, s.declaration FROM atlas_sources s "
            "JOIN atlas_current c USING (load_id) WHERE c.name = 'latest'"
        )
    ).mappings()
    for row in source_rows:
        decl = _json_mapping(row["declaration"])
        record: dict[str, object] = {"id": str(row["id"])}
        for key in ("display_name", "name", "dataset_id", "upstream_name", "upstream_dataset"):
            value = decl.get(key)
            if isinstance(value, str) and value:
                record[key] = value
        url = decl.get("upstream_url") or decl.get("url")
        if isinstance(url, str) and url:
            record["url"] = url
        records.append(record)

    registry_rows = connection.execute(text("SELECT source_id, upstream_json FROM atlas_v2_source_registry")).mappings()
    for row in registry_rows:
        upstream = _json_mapping(row["upstream_json"])
        record = {"id": str(row["source_id"])}
        for key in ("dataset_id", "upstream_name", "upstream_dataset"):
            value = upstream.get(key)
            if isinstance(value, str) and value:
                record[key] = value
        url = upstream.get("url") or upstream.get("repo")
        if isinstance(url, str) and url:
            record["url"] = url
        records.append(record)

    return atlas_identities(records)


def load_candidates(connection: Connection, load_id: str) -> list[dict[str, Any]]:
    """Read one snapshot's candidates in name order, excluding any source now in Atlas."""
    identities = live_atlas_identities(connection)
    rows = connection.execute(
        text(
            f"SELECT c.candidate_id, c.name, c.source_key, c.origin_url, c.proposed_use, c.rationale, "
            f"c.provenance, CASE WHEN p.candidate_id IS NOT NULL THEN p.priority ELSE c.priority END AS priority "
            f"FROM {CANDIDATES_TABLE} c "
            f"LEFT JOIN {PRIORITIES_TABLE} p ON p.candidate_id = c.candidate_id "
            f"WHERE c.seed_load_id = :load_id ORDER BY lower(c.name), c.candidate_id"
        ),
        {"load_id": load_id},
    ).mappings()
    candidates = []
    for row in rows:
        if identities and overlap_ids(row["name"], row["source_key"], row["origin_url"], identities):
            continue
        proposed_use = ProposedUse(row["proposed_use"]).value
        priority = CandidatePriority(row["priority"]).value if row["priority"] is not None else None
        candidates.append(
            {
                "candidate_id": row["candidate_id"],
                "name": row["name"],
                "source_key": row["source_key"],
                "origin_url": row["origin_url"],
                "proposed_use": proposed_use,
                "priority": priority,
                "rationale": row["rationale"],
                "provenance": json.loads(row["provenance"]),
            }
        )
    return candidates


def register_candidate_routes(api: FastAPI, engine: Engine) -> None:
    """Register the untracked-candidate view route."""

    @api.get("/untracked-candidates")
    def untracked_candidates() -> dict[str, Any]:
        with engine.connect() as connection:
            load = current_load(connection)
            if load is None:
                return {
                    "load": None,
                    "candidates": [],
                    "inputs": [],
                    "skipped_rows": [],
                    "declaration": DECLARATION,
                }
            candidates = load_candidates(connection, str(load["load_id"]))
        summary = load["summary"]
        return {
            "load": {
                "load_id": load["load_id"],
                "atlas_load_id": load["atlas_load_id"],
                "atlas_main_commit": load["atlas_main_commit"],
                "created_at": load["created_at"],
            },
            "candidates": candidates,
            "inputs": summary.get("inputs", []),
            "skipped_rows": summary.get("skipped_rows", []),
            "declaration": DECLARATION,
        }

    @api.patch("/untracked-candidates/{candidate_id}/priority")
    def update_candidate_priority(candidate_id: str, request: CandidatePriorityUpdate) -> dict[str, Any]:
        with engine.begin() as connection:
            load = current_load(connection)
            if load is None:
                raise HTTPException(404, "No untracked-candidate snapshot has been seeded")
            row = (
                connection.execute(
                    text(
                        f"SELECT name, source_key, origin_url FROM {CANDIDATES_TABLE} "
                        "WHERE candidate_id = :candidate_id AND seed_load_id = :load_id"
                    ),
                    {"candidate_id": candidate_id, "load_id": load["load_id"]},
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise HTTPException(404, "Candidate is not in the current snapshot")
            identities = live_atlas_identities(connection)
            if identities and overlap_ids(row["name"], row["source_key"], row["origin_url"], identities):
                raise HTTPException(404, "Candidate is already tracked in Atlas")
            priority = request.priority.value if request.priority is not None else None
            connection.execute(
                text(
                    f"INSERT INTO {PRIORITIES_TABLE} (candidate_id, priority) "
                    "VALUES (:candidate_id, :priority) "
                    "ON CONFLICT (candidate_id) DO UPDATE "
                    "SET priority = EXCLUDED.priority, updated_at = now()"
                ),
                {"candidate_id": candidate_id, "priority": priority},
            )
        return {"candidate_id": candidate_id, "priority": priority}
