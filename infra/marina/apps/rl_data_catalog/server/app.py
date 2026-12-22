# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the explicitly loaded curation catalog from Postgres."""

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from finestore.rl.curation import DAYTONA_SAFE_SNAPSHOT_LIMIT
from marina.applets import AppletServices
from sqlalchemy import text
from sqlalchemy.engine import Connection

from .collapse import apply_collapse_schema, collapse_counts, collapse_groups
from .curriculum import register_curriculum_routes, source_coverage
from .dedup import (
    DEDUP_STATUS_FIELDS,
    apply_dedup_schema,
    dedup_source_counts,
    dedup_status_fields,
)
from .schema import SCHEMA_SQL


def migrate(connection: Connection) -> None:
    for statement in SCHEMA_SQL.split(";"):
        if statement.strip():
            connection.execute(text(statement))
    apply_dedup_schema(connection)
    apply_collapse_schema(connection)
    connection.execute(text("DROP TABLE IF EXISTS curation_catalog"))
    connection.execute(
        text(
            """
        CREATE TABLE IF NOT EXISTS catalog_reviews (
            id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
            collection JSONB NOT NULL, updated_at TIMESTAMPTZ NOT NULL
        )
    """
        )
    )
    connection.execute(
        text(
            """
        CREATE TABLE IF NOT EXISTS review_artifacts (
            review_id TEXT NOT NULL, path TEXT NOT NULL, content TEXT NOT NULL,
            sha256 TEXT NOT NULL, PRIMARY KEY (review_id, path)
        )
    """
        )
    )


def loaded_catalog(connection: Connection) -> dict[str, Any]:
    row = (
        connection.execute(
            text(
                """
        SELECT l.* FROM atlas_current c JOIN atlas_loads l USING (load_id)
        WHERE c.name = 'latest'
    """
            )
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise HTTPException(503, "Load a curation catalog before opening Atlas")
    return dict(row)


def source_record(connection: Connection, source_id: str) -> dict[str, Any]:
    row = (
        connection.execute(
            text(
                """
        SELECT s.* FROM atlas_sources s JOIN atlas_current c USING (load_id)
        WHERE c.name = 'latest' AND s.id = :source_id
    """
            ),
            {"source_id": source_id},
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise HTTPException(404, "Source not found")
    return dict(row)


def cohort_summaries(connection: Connection, load_id: str, pipeline_key: str) -> dict[str, Any]:
    return dict(
        connection.execute(
            text(
                """
            SELECT cohort, (to_jsonb(s) - 'load_id' - 'pipeline_key' - 'cohort') ||
                jsonb_build_object('examples', (
                    SELECT COALESCE(jsonb_agg(to_jsonb(example)), '[]'::jsonb) FROM (
                        SELECT task_id, verdict, explanation, evidence_ids FROM atlas_items i
                        WHERE i.load_id = s.load_id AND i.pipeline_key = s.pipeline_key
                            AND i.cohort = s.cohort AND i.verdict <> 'good'
                        ORDER BY task_id LIMIT 5
                    ) example
                )) AS summary
        FROM atlas_cohort_summary s WHERE load_id = :load_id AND pipeline_key = :pipeline_key
    """
            ),
            {"load_id": load_id, "pipeline_key": pipeline_key},
        )
        .tuples()
        .all()
    )


def is_folded(groups: dict[str, dict[str, Any]], source_id: str) -> bool:
    """True when the source is a non-canonical member of a duplicate group."""
    group = groups.get(source_id)
    return group is not None and group["canonical_source_id"] != source_id


def create_api(services: AppletServices) -> FastAPI:
    api = FastAPI()
    engine = services.engine()
    register_curriculum_routes(api, engine)

    @api.get("/sources")
    def sources() -> dict[str, Any]:
        with engine.connect() as connection:
            metadata = loaded_catalog(connection)
            coverage = source_coverage(connection)
            dedup_counts = dedup_source_counts(connection, metadata["load_id"])
            groups = collapse_groups(connection)
            folded = collapse_counts(connection)
            rows = connection.execute(
                text(
                    """
                SELECT s.*, a.scope, a.model, summary.cohorts,
                    -- The published row's measured task count: the measurement a COMPLETE
                    -- attempt took at this row's pin. Rows published before the measured
                    -- count carry null, and the interface reports them as not measured.
                    s.measured_task_count AS task_count
                FROM atlas_sources s
                LEFT JOIN atlas_assessments a
                    ON a.load_id = s.load_id AND a.pipeline_key = s.assessment_key
                LEFT JOIN (
                    SELECT load_id, pipeline_key,
                        jsonb_object_agg(cohort, to_jsonb(v) - 'load_id' - 'pipeline_key' - 'cohort') AS cohorts
                    FROM atlas_cohort_summary v WHERE v.load_id = :load_id GROUP BY load_id, pipeline_key
                ) summary ON summary.load_id = s.load_id AND summary.pipeline_key = s.assessment_key
                WHERE s.load_id = :load_id ORDER BY s.id
            """
                ),
                {"load_id": metadata["load_id"]},
            ).mappings()
            inventory = []
            for row in rows:
                counts = dedup_counts.get(row["id"])
                inventory.append(
                    {
                        **row["declaration"],
                        "task_count": row["task_count"],
                        "unique_task_count": counts.unique_task_count if counts is not None else None,
                        "duplicate_task_count": counts.duplicate_task_count if counts is not None else None,
                        # A folded source keeps its own row for provenance and names the parent that covers it.
                        "duplicate_group": groups.get(row["id"]),
                        "curation": row["curation"],
                        "coverage": coverage.get(row["id"]),
                        "assessment": {
                            "status": "complete" if row["assessment_key"] else row["latest_attempt_status"],
                            "pipeline_key": row["assessment_key"],
                            "latest_attempt_key": row["latest_attempt_key"],
                            "latest_attempt_status": row["latest_attempt_status"],
                            "reason": row["reason"],
                            "scope": row["scope"],
                            "model": row["model"],
                            **(row["cohorts"] or {}),
                        },
                    }
                )
        return {
            "sources": inventory,
            # A folded source is not counted as its own top-level row; its parent covers it.
            "counts": {
                "sources": len(inventory),
                "available": sum(
                    1
                    for source in inventory
                    if source.get("status") == "Available" and not is_folded(groups, source["id"])
                ),
                **folded,
            },
            "snapshot_id": metadata["snapshot_id"],
            "created_at": metadata["created_at"],
            "synced_at": metadata["loaded_at"],
            "daytona_snapshot_limit": DAYTONA_SAFE_SNAPSHOT_LIMIT,
        }

    @api.get("/status")
    def status() -> dict[str, Any]:
        with engine.connect() as connection:
            metadata = loaded_catalog(connection)
            dedup = dedup_status_fields(connection, metadata["load_id"])
            counts = collapse_counts(connection)
        return {
            "load_id": metadata["load_id"],
            "snapshot_id": metadata["snapshot_id"],
            "created_at": metadata["created_at"],
            "synced_at": metadata["loaded_at"],
            # A load synced before cross-source dedup has no totals; report them as unknown.
            **(dedup.to_json() if dedup is not None else dict.fromkeys(DEDUP_STATUS_FIELDS)),
            "collapsed_sources": counts["collapsed"],
            "duplicate_groups": counts["groups"],
        }

    @api.get("/assessment")
    def assessment(source_id: str) -> dict[str, Any]:
        with engine.connect() as connection:
            source = source_record(connection, source_id)
            if source["assessment_key"] is None:
                raise HTTPException(404, source["reason"] or "Assessment unavailable")
            parameters = {"load_id": source["load_id"], "pipeline_key": source["assessment_key"]}
            row = (
                connection.execute(
                    text(
                        """
                SELECT pipeline_key, source_id, scope, model, rubric, curation, curation_uri, traces
                FROM atlas_assessments WHERE load_id = :load_id AND pipeline_key = :pipeline_key
            """
                    ),
                    parameters,
                )
                .mappings()
                .one()
            )
            summaries = cohort_summaries(connection, **parameters)
            samples = [
                dict(item)
                for item in connection.execute(
                    text(
                        """
                SELECT task_id, cohort, verdict, status, exclusion_reason
                FROM atlas_items WHERE load_id = :load_id AND pipeline_key = :pipeline_key
                ORDER BY cohort, task_id
            """
                    ),
                    parameters,
                ).mappings()
            ]
        return {
            "source": source["declaration"]["display_name"],
            "report": {
                **row,
                "assessment": summaries,
                "evidence": {"samples": samples},
            },
        }

    @api.get("/evidence")
    def evidence(source_id: str, task_id: str) -> dict[str, Any]:
        with engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        """
                SELECT i.task_id, i.cohort, i.verdict, i.status, i.explanation, i.evidence_ids,
                    i.omissions, i.exclusion_reason, p.packet
                FROM atlas_sources s JOIN atlas_current c USING (load_id)
                JOIN atlas_items i ON i.load_id = s.load_id AND i.pipeline_key = s.assessment_key
                JOIN atlas_packets p ON p.load_id = i.load_id
                    AND p.pipeline_key = i.pipeline_key AND p.task_id = i.task_id
                WHERE c.name = 'latest' AND s.id = :source_id AND i.task_id = :task_id
            """
                    ),
                    {"source_id": source_id, "task_id": task_id},
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise HTTPException(404, "Task is outside this assessment sample")
        return {
            "judgment": {
                key: row[key] for key in ("task_id", "cohort", "verdict", "status", "explanation", "evidence_ids")
            },
            "packet": json.loads(row["packet"]),
            "omissions": row["omissions"],
            "exclusion_reason": row["exclusion_reason"],
        }

    @api.get("/archive")
    def archive() -> dict[str, Any]:
        with engine.connect() as connection:
            rows = list(
                connection.execute(
                    text(
                        """
                SELECT id, source_id, updated_at, jsonb_array_length(collection->'reviews') AS review_count
                FROM catalog_reviews ORDER BY source_id, updated_at
            """
                    )
                ).mappings()
            )
        return {"reviews": [dict(row) for row in rows]}

    @api.get("/archive/reviews/{review_id}")
    def archived_review(review_id: str) -> dict[str, Any]:
        with engine.connect() as connection:
            record = (
                connection.execute(
                    text("SELECT id, source_id, collection, updated_at FROM catalog_reviews WHERE id = :id"),
                    {"id": review_id},
                )
                .mappings()
                .one_or_none()
            )
            files = list(
                connection.execute(
                    text("SELECT path, sha256 FROM review_artifacts WHERE review_id = :id ORDER BY path"),
                    {"id": review_id},
                ).mappings()
            )
        if record is None:
            raise HTTPException(404, "Archived review not found")
        return {
            "id": record["id"],
            "source_id": record["source_id"],
            "collection": record["collection"],
            "updated_at": record["updated_at"],
            "artifacts": [dict(row) for row in files],
        }

    @api.get("/archive/reviews/{review_id}/artifacts/{path:path}")
    def archived_artifact(review_id: str, path: str) -> Response:
        with engine.connect() as connection:
            record = (
                connection.execute(
                    text("SELECT content, sha256 FROM review_artifacts WHERE review_id = :id AND path = :path"),
                    {"id": review_id, "path": path},
                )
                .mappings()
                .one_or_none()
            )
        if record is None:
            raise HTTPException(404, "Archived artifact not found")
        return Response(record["content"], media_type="text/plain", headers={"ETag": record["sha256"]})

    return api
