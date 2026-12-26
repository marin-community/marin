# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the explicitly loaded curation catalog from Postgres."""

import json
from datetime import datetime
from enum import StrEnum
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from marina.applets import AppletServices
from shellbox.requirements import MachineRequirements
from sqlalchemy import text
from sqlalchemy.engine import Connection
from taskcompendium.source_fingerprints import DuplicateReview

from ..migrate import apply_migrations  # noqa: TID252
from ._finestore_compat.curation import DAYTONA_SAFE_SNAPSHOT_LIMIT, Confidence, Defect, ReferenceStatus, Verdict
from ._finestore_compat.status_taxonomy import taxonomy_tables
from .admission_projection import available_filtration
from .atlas_v2_bridge import (
    active_v2_load,
    apply_atlas_v2_schema,
    duplicate_group_counts,
    overlay_v2_source_statuses,
    overlay_v2_sources_payload,
    overlay_v2_taxonomy,
    v2_assessment_response,
    v2_source_response,
    v2_status_counts,
)
from .audit import register_audit_routes
from .candidates import register_candidate_routes
from .cohort_summaries import COHORT_SUMMARY_VERSION, materialize_cohort_summaries
from .contamination import contamination
from .content_access import (
    backend_metadata,
    content_is_withheld,
    content_marker,
    current_source_declaration,
    fingerprint_metadata,
    withheld_declaration_projection,
)
from .contract_selection import contract_registry_key
from .curriculum import register_curriculum_routes, source_coverage
from .daytona import daytona
from .dedup import SourceDedupCounts, dedup_source_counts, dedup_status_fields
from .derived_contract import contract_projection, contract_records
from .difficulty import difficulty_records, difficulty_summary, table_difficulty
from .difficulty_coverage import difficulty_coverage
from .duplicate_folding import (
    SourceStanding,
    canonical_duplicate_group,
    canonical_duplicate_review,
    fold_groups,
    partial_overlap_notes,
)
from .evidence_content import unpack_content
from .identity_measurements import IDENTITY_REVIEWS_SQL, IDENTITY_SURVEY_SQL
from .inventory_state import CachedInventory, inventory_input_key
from .licensing import license_projection, license_registry_key
from .lifecycle import LIFECYCLE_SELECT, lifecycle_projection, served_lifecycle_row
from .methods import variant_projection
from .quality import intended_use, issue_rate, quality_display, result, review_coverage
from .quality_evidence import full_review_records, quality_explanation
from .restrictions import (
    PRIVATE_TEXT_MARKER,
    declaration_restriction,
    redact_advisories,
    redact_mapping,
    restriction_projection,
    restriction_registry_key,
)
from .review_content import task_request_evidence
from .reviews import register_review_routes
from .rollouts import register_rollout_routes
from .sealed_difficulty import sealed_difficulty_records, sealed_difficulty_summary
from .source_areas import materialize_source_areas
from .source_counts import SourceCountEvidence
from .source_identity import canonical_source_id, original_source_id
from .typed_status import require_typed_served_declaration

MAX_PAGE_ITEMS = 500
DEFAULT_PAGE_ITEMS = 100
COHORT_FILTERS = ("admitted", "excluded")
STATUS_FILTERS = ("reviewed", "unavailable")
DEFECT_FILTERS = tuple(defect.value for defect in Defect)
CONFIDENCE_FILTERS = (*tuple(confidence.value for confidence in Confidence), "unrecorded")
REFERENCE_FILTERS = (*tuple(reference.value for reference in ReferenceStatus), "unrecorded")
VERDICT_FILTERS = tuple(verdict.value for verdict in Verdict)
REQUIREMENT_VALUES = tuple(MachineRequirements.model_fields)
"""The typed machine demands a backend survey records, one blocker reason each."""


class SourceProjection(StrEnum):
    COMPLETE = "complete"
    TABLE = "table"


TABLE_SOURCE_FIELDS = frozenset(
    {
        "id",
        "display_name",
        "origin",
        "build_path",
        "status",
        "replacement_source_id",
        "notes",
        "family",
        "tags",
        "dataset_id",
        "dataset_revision",
        "current_release",
        "url",
        "pipeline",
        "grader_type",
        "grader_type_counts",
        "oracle_validation",
        "oracle_filtration",
        "within_source_dedup",
        "lexical_contamination",
        "grading_environment",
        "actor_census_input",
        "consumer_runtime_commit",
        "consumer_requirements",
        "consumer_receipt",
        "consumer_decision",
        "consumer_findings",
        "daytona",
        "curation",
        "task_count",
        "quality",
        "quality_review_status",
        "quality_explanation",
        "review_scope",
        "review_coverage",
        "filtration",
        "review_completeness",
        "result_provisional",
        "contamination_status",
        "result",
        "issue_rate",
        "updated_at",
        "coverage",
        "difficulty",
        "intended_use",
        "method_tags",
        "data_restriction",
        "backend_capabilities",
        "partial_overlaps",
        "duplicate_group",
        "assessment",
    }
)


def table_source_record(source: dict[str, Any]) -> dict[str, Any]:
    """Exclude stored-only evidence and retain source display values."""
    row = {
        key: table_difficulty(value) if key == "difficulty" else value
        for key, value in source.items()
        if key in TABLE_SOURCE_FIELDS or key.startswith("daytona_")
    }
    if row.get("backend_capabilities") is not None:
        row["backend_capabilities"] = {
            key: value
            for key, value in row["backend_capabilities"].items()
            if key in {"basis", "reason", "task_count", "backends"}
        }
    if row.get("assessment") is not None:
        row["assessment"] = {"status": row["assessment"]["status"]}
    if row.get("within_source_dedup") is not None:
        row["within_source_dedup"] = {
            key: value
            for key, value in row["within_source_dedup"].items()
            if key in {"raw_count", "unique_count", "within_source_duplicates", "drop_manifest_uri"}
        }
    return row


LEGACY_HISTORY_SQL = """
SELECT l.load_id, l.created_at,
    COUNT(lifecycle.id) FILTER (WHERE lifecycle.status='Available') AS available_sources,
    COUNT(lifecycle.id) FILTER (WHERE lifecycle.status='Pending') AS pending_sources,
    COUNT(lifecycle.id) FILTER (WHERE lifecycle.status='Excluded') AS excluded_sources,
    COUNT(lifecycle.id) FILTER (WHERE lifecycle.status='Deprecated') AS deprecated_sources,
    COALESCE(SUM(CAST(s.declaration->'within_source_dedup'->>'unique_count' AS BIGINT))
        FILTER (WHERE lifecycle.status='Available'), 0) AS total_tasks
FROM atlas_loads l
LEFT JOIN atlas_source_lifecycle lifecycle ON lifecycle.load_id=l.load_id
LEFT JOIN atlas_sources s ON s.load_id=l.load_id AND s.id=lifecycle.id
GROUP BY l.load_id,l.created_at
ORDER BY l.created_at,l.load_id
"""
"""Retained legacy loads with their frozen status counts and admitted tasks."""

V2_HISTORY_SQL = """
SELECT load_id, created_at, available_sources, pending_sources, excluded_sources,
    deprecated_sources, total_tasks
FROM atlas_v2_loads ORDER BY created_at, load_id
"""
"""Atlas v2 freezes every load's totals, so the history is a plain read."""

LEGACY_REVISIONS_SQL = """
SELECT revisions, COUNT(*) AS sources FROM (
    SELECT id, COUNT(DISTINCT load_id) AS revisions FROM atlas_sources GROUP BY id
) per_source GROUP BY revisions ORDER BY revisions
"""
"""How many retained legacy loads carried each source, as a source histogram."""

V2_REVISIONS_SQL = """
SELECT revisions, COUNT(*) AS sources FROM (
    SELECT source_id, COUNT(DISTINCT load_id) AS revisions
    FROM atlas_v2_load_sources GROUP BY source_id
) per_source GROUP BY revisions ORDER BY revisions
"""
"""How many retained Atlas v2 loads carried each source, as a source histogram."""


def catalog_revision_row(row: dict[str, Any]) -> dict[str, int]:
    """One histogram bar: retained loads that carried a source, and how many do."""
    return {"revisions": int(row["revisions"] or 0), "sources": int(row["sources"] or 0)}


def catalog_history_row(row: dict[str, Any]) -> dict[str, Any]:
    """One load's totals in the served shape; legacy loads store a real timestamp."""
    created_at = row["created_at"]
    return {
        "load_id": str(row["load_id"]),
        "created_at": created_at.isoformat() if isinstance(created_at, datetime) else str(created_at),
        "available_sources": int(row["available_sources"] or 0),
        "pending_sources": int(row["pending_sources"] or 0),
        "excluded_sources": int(row["excluded_sources"] or 0),
        "deprecated_sources": int(row["deprecated_sources"] or 0),
        "total_tasks": int(row["total_tasks"] or 0),
    }


def migrate(connection: Connection) -> None:
    apply_migrations(connection)
    apply_atlas_v2_schema(connection)

    def rows(sql: str, parameters: dict[str, Any]) -> list[dict[str, Any]]:
        result = connection.execute(text(sql), parameters)
        return [dict(row) for row in result.mappings()] if result.returns_rows else []

    selected = connection.execute(text("SELECT load_id FROM atlas_current WHERE name='latest'")).scalar_one_or_none()
    if selected is not None:
        materialize_cohort_summaries(rows, selected)
    curriculum = connection.execute(
        text("SELECT load_id FROM curriculum_current WHERE name='latest'")
    ).scalar_one_or_none()
    if curriculum is not None:
        materialize_source_areas(rows, curriculum)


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


def effective_synced_at(load: dict[str, Any]) -> Any:
    """The load's honest last-update time for the served page.

    A resumed load re-cuts its snapshot and the upsert refreshes created_at, but
    loaded_at keeps the INSERT-time default from the first registration (the resume
    upsert never touches it), so loaded_at alone can predate created_at and render a
    stale page DATE. The served synced_at is therefore the later of the two.
    """
    created_at = load.get("created_at")
    loaded_at = load.get("loaded_at")
    if created_at is None:
        return loaded_at
    if loaded_at is None:
        return created_at
    return max(created_at, loaded_at)


def duplicate_projection(
    connection: Connection, load_id: str, sources: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, str | float]]]]:
    """Recompute folds from the selected load's measured reviews and current display counts."""
    reviews = [
        DuplicateReview.model_validate(canonical_duplicate_review(row))
        for row in connection.execute(
            text(
                "SELECT review FROM ("
                + IDENTITY_REVIEWS_SQL
                + ") selected ORDER BY review->'similarity'->>'left',review->'similarity'->>'right'"
            ),
            {"load_id": load_id},
        ).scalars()
    ]
    standings = {
        canonical_source_id(row["id"]): SourceStanding(
            task_count=row["declaration"]["within_source_dedup"]["unique_count"],
            quality=quality_display(row["declaration"], row["curation"], row["assessment_key"]).quality,
        )
        for row in sources
        if row["declaration"].get("within_source_dedup") is not None
    }
    reviews = [row for row in reviews if row.similarity.left in standings and row.similarity.right in standings]
    groups = fold_groups(reviews, standings)
    return (
        {member.source_id: group.model_dump(mode="json") for group in groups for member in group.members},
        partial_overlap_notes(reviews, groups),
    )


def loaded_duplicate_projection(
    connection: Connection, load_id: str
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, str | float]]]]:
    rows = connection.execute(
        text("SELECT id, declaration, curation, assessment_key FROM atlas_sources WHERE load_id = :load_id"),
        {"load_id": load_id},
    ).mappings()
    return duplicate_projection(connection, load_id, [dict(row) for row in rows])


def canonical_source_record(row: dict[str, Any]) -> dict[str, Any]:
    """Project retained catalog metadata without rewriting its evidence or keys."""
    result = {**row, "id": canonical_source_id(row["id"])}
    result["declaration"] = {**row["declaration"], "id": canonical_source_id(row["declaration"]["id"])}
    if row.get("backend_capabilities") is not None:
        result["backend_capabilities"] = {
            **row["backend_capabilities"],
            "source_id": canonical_source_id(row["backend_capabilities"]["source_id"]),
        }
    if row.get("duplicate_group") is not None:
        result["duplicate_group"] = canonical_duplicate_group(row["duplicate_group"])
    result.update(variant_projection(result["declaration"], row.get("method_variants")))
    return result


def selected_count_evidence(connection: Connection, load_id: str) -> dict[str, SourceCountEvidence]:
    rows = connection.execute(
        text("SELECT id,record FROM atlas_source_count_evidence WHERE load_id=:load_id"), {"load_id": load_id}
    ).mappings()
    return {row["id"]: SourceCountEvidence.model_validate(row["record"]) for row in rows}


def source_record(connection: Connection, source_id: str) -> dict[str, Any]:
    row = (
        connection.execute(
            text(
                """
        SELECT s.* FROM atlas_sources s JOIN atlas_current c USING (load_id)
        WHERE c.name = 'latest' AND s.id IN (:source_id, :original_source_id)
    """
            ),
            {"source_id": canonical_source_id(source_id), "original_source_id": original_source_id(source_id)},
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise HTTPException(404, "Source not found")
    result = canonical_source_record(dict(row))
    lifecycle = connection.execute(
        text(
            "SELECT record || jsonb_build_object('status',status,'stage',stage) "
            "FROM atlas_source_lifecycle WHERE load_id=:load AND id=:source"
        ),
        {"load": result["load_id"], "source": result["id"]},
    ).scalar_one()
    result["declaration"] = lifecycle_projection(result["declaration"], lifecycle)
    review_panel = (
        connection.execute(
            text("SELECT pipeline_key,receipt FROM atlas_review_current WHERE load_id=:load AND source_id=:source"),
            {"load": result["load_id"], "source": result["id"]},
        )
        .mappings()
        .one_or_none()
    )
    if review_panel is not None:
        result["assessment_key"] = review_panel["pipeline_key"]
        result["review_input"] = review_panel["receipt"]
    result["declaration"] = contract_projection(
        result["declaration"], contract_records(connection).get(result["id"], [])
    )
    return result


def redact_cohort_summaries(summaries: dict[str, Any], withheld: bool) -> dict[str, Any]:
    """Redact the reviewer explanations inside each cohort's example list for a private source."""
    if not withheld:
        return summaries
    return {
        cohort: {**summary, "examples": [redact_mapping(example) for example in summary.get("examples") or []]}
        for cohort, summary in summaries.items()
    }


def cohort_summaries(connection: Connection, load_id: str, pipeline_key: str) -> dict[str, Any]:
    return dict(
        connection.execute(
            text(
                """
            SELECT cohort, s.summary ||
                jsonb_build_object('examples', (
                    SELECT COALESCE(jsonb_agg(to_jsonb(example)), '[]'::jsonb) FROM (
                        SELECT task_id, verdict, explanation, evidence_ids FROM atlas_items i
                        WHERE i.load_id = s.load_id AND i.pipeline_key = s.pipeline_key
                            AND i.cohort = s.cohort AND i.verdict <> 'good'
                        ORDER BY task_id LIMIT 5
                    ) example
                )) AS summary
        FROM atlas_cohort_summaries s
        WHERE load_id = :load_id AND pipeline_key = :pipeline_key AND version = :version
    """
            ),
            {"load_id": load_id, "pipeline_key": pipeline_key, "version": COHORT_SUMMARY_VERSION},
        )
        .tuples()
        .all()
    )


def whole_population_counts(summaries: dict[str, Any]) -> dict[str, Any]:
    """Aggregate the SQL cohort view's counts over every cohort of the assessment."""
    verdicts = {verdict: 0 for verdict in VERDICT_FILTERS}
    confidences = {confidence: 0 for confidence in CONFIDENCE_FILTERS}
    defects = {defect: 0 for defect in DEFECT_FILTERS}
    totals = {"item_count": 0, "population": 0, "reviewed": 0}
    for data in summaries.values():
        for key, counts in (
            ("verdict_counts", verdicts),
            ("confidence_counts", confidences),
            ("defect_counts", defects),
        ):
            for name, count in (data.get(key) or {}).items():
                counts[name] = counts.get(name, 0) + count
        # Every stored row carries a verdict, so the verdict counts sum to the row count.
        totals["item_count"] += sum((data.get("verdict_counts") or {}).values())
        totals["population"] += data.get("population") or 0
        totals["reviewed"] += data.get("reviewed") or 0
    return {**totals, "verdict_counts": verdicts, "confidence_counts": confidences, "defect_counts": defects}


def assessment_item_filters(
    cohort: str | None,
    verdict: str | None,
    confidence: str | None,
    reference: str | None,
    status: str | None,
    defect: str | None,
    search: str | None,
) -> tuple[str, dict[str, Any]]:
    """Build the item WHERE clause from validated browse filters; unknown values fail."""
    clauses = []
    parameters: dict[str, Any] = {}
    if cohort is not None:
        if cohort not in COHORT_FILTERS:
            raise HTTPException(422, f"cohort must be one of {COHORT_FILTERS}")
        clauses.append("i.cohort = :cohort")
        parameters["cohort"] = cohort
    if verdict is not None:
        if verdict not in VERDICT_FILTERS:
            raise HTTPException(422, f"verdict must be one of {VERDICT_FILTERS}")
        clauses.append("i.verdict = :verdict")
        parameters["verdict"] = verdict
    if status is not None:
        if status not in STATUS_FILTERS:
            raise HTTPException(422, f"status must be one of {STATUS_FILTERS}")
        clauses.append("i.status = :status")
        parameters["status"] = status
    if confidence is not None:
        if confidence not in CONFIDENCE_FILTERS:
            raise HTTPException(422, f"confidence must be one of {CONFIDENCE_FILTERS}")
        if confidence == "unrecorded":
            clauses.append("i.confidence IS NULL")
        else:
            clauses.append("i.confidence = :confidence")
            parameters["confidence"] = confidence
    if reference is not None:
        if reference not in REFERENCE_FILTERS:
            raise HTTPException(422, f"reference must be one of {REFERENCE_FILTERS}")
        if reference == "unrecorded":
            clauses.append("i.reference_status IS NULL")
        else:
            clauses.append("i.reference_status = :reference")
            parameters["reference"] = reference
    if defect is not None:
        defects = [value.strip() for value in defect.split(",") if value.strip()]
        if not defects or any(value not in DEFECT_FILTERS for value in defects):
            raise HTTPException(422, f"defect must be a comma-separated list of {DEFECT_FILTERS}")
        clauses.append("i.defects ?| :defects")
        parameters["defects"] = defects
    if search is not None:
        if not search.strip():
            raise HTTPException(422, "search must not be empty")
        clauses.append("(i.task_id ILIKE :search OR i.explanation ILIKE :search)")
        parameters["search"] = f"%{search.strip()}%"
    return (f" AND {' AND '.join(clauses)}" if clauses else ""), parameters


def _with_dedup_counts(payload: dict[str, Any], counts: dict[str, SourceDedupCounts]) -> dict[str, Any]:
    """Add each source's unique and duplicate task counts, reporting an unsnapshotted source as unknown."""

    def served(source: dict[str, Any]) -> dict[str, Any]:
        row = counts.get(str(source.get("id")))
        return {
            **source,
            "unique_task_count": row.unique_task_count if row is not None else None,
            "duplicate_task_count": row.duplicate_task_count if row is not None else None,
        }

    return {**payload, "sources": [served(source) for source in payload.get("sources") or []]}


def create_api(services: AppletServices) -> FastAPI:
    api = FastAPI()
    engine = services.engine()
    inventory_responses: dict[SourceProjection, CachedInventory] = {}
    register_curriculum_routes(api, engine)
    register_audit_routes(api, engine)
    register_review_routes(api, engine)
    register_rollout_routes(api, engine)
    register_candidate_routes(api, engine)

    def inventory_cache_key(connection: Connection, load_id: str) -> str:
        """Cache identity includes SQL row versions and the embedded projection policies."""
        return (
            f"{inventory_input_key(connection, load_id)}|{restriction_registry_key()}"
            f"|{license_registry_key()}|{contract_registry_key()}"
        )

    @api.get("/source-labels")
    def source_labels() -> dict[str, Any]:
        with engine.connect() as connection:
            metadata = loaded_catalog(connection)
            rows = connection.execute(
                text(
                    "SELECT id,declaration->>'display_name' AS display_name, "
                    "declaration->>'origin' AS origin,declaration->>'build_path' AS build_path "
                    "FROM atlas_sources WHERE load_id=:load_id ORDER BY id"
                ),
                {"load_id": metadata["load_id"]},
            ).mappings()
            labels = [{**row, "id": canonical_source_id(row["id"])} for row in rows]
        return {"sources": labels, "snapshot_id": metadata["snapshot_id"]}

    @api.get("/taxonomy")
    def taxonomy() -> dict[str, Any]:
        """Serve the canonical status, stage, reason and Use/Method/Format tables.

        Every page renders its status, stage, reason and column labels and
        explanations from these tables; the frontend defines no label of its
        own. The production backend and backend-blocker tables render the
        Backend Evidence page from the same canonical source. The typed-demand
        vocabulary is the machine contract's own field set, so the blocker
        table covers exactly the demands a survey can record.
        """
        tables = taxonomy_tables(requirement_values=REQUIREMENT_VALUES)
        with engine.connect() as connection:
            if active_v2_load(connection) is not None:
                tables = overlay_v2_taxonomy(connection, tables)
        return tables

    @api.get("/source-statuses")
    def source_statuses() -> dict[str, Any]:
        """Read every lifecycle row and all status counts from the same DB query."""
        with engine.connect() as connection:
            metadata = loaded_catalog(connection)
            inventory = connection.execute(text(LIFECYCLE_SELECT), {"load_id": metadata["load_id"]}).mappings().one()
            records = []
            for row in inventory["sources"]:
                record = served_lifecycle_row(row)
                if record["content_withheld"] or content_is_withheld(record):
                    projected = withheld_declaration_projection(record)
                    record = {
                        **record,
                        **{key: projected[key] for key in ("notes", "exclusion_claims", "pending_claims")},
                    }
                records.append(record)
            v2_load = active_v2_load(connection)
            counts_out = inventory["counts"]
            if v2_load is not None:
                records = overlay_v2_source_statuses(connection, v2_load, records)
                counts_out = v2_status_counts(v2_load)
        return {
            "sources": records,
            "counts": counts_out,
            "snapshot_id": metadata["snapshot_id"],
            "synced_at": effective_synced_at(metadata),
        }

    @api.get("/sources")
    def sources(projection: SourceProjection = SourceProjection.COMPLETE) -> dict[str, Any]:
        with engine.connect() as connection:
            v2_load = active_v2_load(connection)
            metadata = loaded_catalog(connection)
            input_key = inventory_cache_key(connection, metadata["load_id"])
            cached = inventory_responses.get(projection) if v2_load is None else None
            if cached is not None and cached.input_key == input_key:
                return cached.payload
            lifecycle = connection.execute(text(LIFECYCLE_SELECT), {"load_id": metadata["load_id"]}).mappings().one()
            lifecycle_rows = {row["id"]: served_lifecycle_row(row) for row in lifecycle["sources"]}
            counts = selected_count_evidence(connection, metadata["load_id"])
            measurements = difficulty_records(connection)
            sealed_measurements = sealed_difficulty_records(connection, metadata["load_id"])
            contracts = contract_records(connection)
            full_reviews = full_review_records(connection)
            rows = [
                dict(row)
                for row in connection.execute(
                    text(
                        """
                SELECT s.id, s.declaration, s.assessment_key, s.latest_attempt_key,
                    s.latest_attempt_status, s.reason, s.curation, s.review_completeness, s.method_variants,
                    CASE WHEN s.source_fingerprint IS NULL THEN NULL ELSE jsonb_build_object(
                        'version', s.source_fingerprint->'version',
                        'seed', s.source_fingerprint->'seed',
                        'task_count', s.source_fingerprint->'task_count',
                        'within_source_duplicates', s.source_fingerprint->'within_source_duplicates',
                        'sample_sha256', s.source_fingerprint->'sample_sha256',
                        'lineage', s.source_fingerprint->'lineage'
                    ) END AS source_fingerprint,
                    a.scope, a.model, b.capabilities AS backend_capabilities,
                    (s.declaration->'within_source_dedup'->>'unique_count')::bigint AS task_count
                FROM atlas_sources s
                LEFT JOIN atlas_backend_sources b ON b.load_id = s.load_id AND b.source_id = s.id
                LEFT JOIN atlas_assessments a
                    ON a.load_id = s.load_id AND a.pipeline_key = s.assessment_key
                WHERE s.load_id = :load_id ORDER BY s.id
            """
                    ),
                    {"load_id": metadata["load_id"]},
                ).mappings()
            ]
            coverage = source_coverage(connection, {canonical_source_id(row["id"]): row["declaration"] for row in rows})
            cohorts: dict[str, Any] = {}
            for summary in connection.execute(
                text(
                    "SELECT pipeline_key,cohort,summary FROM atlas_cohort_summaries "
                    "WHERE load_id=:load_id AND version=:version"
                ),
                {"load_id": metadata["load_id"], "version": COHORT_SUMMARY_VERSION},
            ).mappings():
                cohorts.setdefault(summary["pipeline_key"], {})[summary["cohort"]] = summary["summary"]
            for retained_row in rows:
                retained_row["cohorts"] = cohorts.get(retained_row["assessment_key"])
            groups, overlaps = duplicate_projection(connection, metadata["load_id"], [dict(row) for row in rows])
            inventory = []
            for retained_row in rows:
                row = canonical_source_record(dict(retained_row))
                decision = lifecycle_rows[row["id"]]
                row["declaration"] = lifecycle_projection(row["declaration"], decision)
                withheld = content_is_withheld(row["declaration"])
                restriction = declaration_restriction(row["declaration"])
                row["declaration"] = license_projection(
                    contract_projection(row["declaration"], contracts.get(row["id"], []))
                )
                served_declaration = (
                    withheld_declaration_projection(row["declaration"]) if withheld else row["declaration"]
                )
                served_declaration = require_typed_served_declaration(
                    {**served_declaration, "method_tags": row["method_tags"]}
                )
                display = quality_display(row["declaration"], row["curation"], row["assessment_key"])
                inventory.append(
                    {
                        **served_declaration,
                        "method_tags": row["method_tags"],
                        "method_variants": row["method_variants"],
                        "data_restriction": restriction.value,
                        "task_count": row["task_count"],
                        "curation": None if withheld else row["curation"],
                        "quality": display.quality,
                        "quality_review_status": display.review_status,
                        "quality_explanation": quality_explanation(
                            row["declaration"], display.quality, full_reviews.get(row["id"], [])
                        ),
                        "review_scope": display.quality.value,
                        "review_coverage": review_coverage(row["declaration"], row["review_completeness"]),
                        "filtration": available_filtration(row["declaration"], counts.get(row["id"])),
                        "review_completeness": row["review_completeness"],
                        "result_provisional": (row["review_completeness"] or {}).get("provisional"),
                        "contamination_status": contamination(row["declaration"]),
                        "result": result(row["declaration"], (row["cohorts"] or {}).get("admitted")),
                        "issue_rate": issue_rate(row["declaration"], (row["cohorts"] or {}).get("admitted")),
                        "updated_at": effective_synced_at(metadata),
                        "daytona": daytona(row["declaration"], DAYTONA_SAFE_SNAPSHOT_LIMIT),
                        "coverage": coverage.get(row["id"]),
                        "difficulty": (
                            table_difficulty(
                                sealed_difficulty_summary(
                                    difficulty_summary(row["declaration"], measurements.get(row["id"], [])),
                                    row["declaration"],
                                    sealed_measurements.get(row["id"]),
                                )
                            )
                            if projection == SourceProjection.TABLE
                            else sealed_difficulty_summary(
                                difficulty_summary(row["declaration"], measurements.get(row["id"], [])),
                                row["declaration"],
                                sealed_measurements.get(row["id"]),
                            )
                        ),
                        "intended_use": intended_use(row["declaration"]),
                        "backend_capabilities": (
                            backend_metadata(row["backend_capabilities"]) if withheld else row["backend_capabilities"]
                        ),
                        "partial_overlaps": overlaps.get(row["id"], []),
                        "source_fingerprint": (
                            fingerprint_metadata(row["source_fingerprint"]) if withheld else row["source_fingerprint"]
                        ),
                        "duplicate_group": groups.get(row["id"]),
                        "assessment": {
                            "status": "complete" if row["assessment_key"] else row["latest_attempt_status"],
                            "pipeline_key": row["assessment_key"],
                            "latest_attempt_key": row["latest_attempt_key"],
                            "latest_attempt_status": row["latest_attempt_status"],
                            "reason": PRIVATE_TEXT_MARKER if withheld else row["reason"],
                            "scope": row["scope"],
                            "model": row["model"],
                            **redact_cohort_summaries(row["cohorts"] or {}, withheld),
                        },
                    }
                )
            final_key = inventory_cache_key(connection, metadata["load_id"])
            payload = {
                "sources": (
                    [table_source_record(row) for row in inventory]
                    if projection == SourceProjection.TABLE
                    else inventory
                ),
                "snapshot_id": metadata["snapshot_id"],
                "created_at": metadata["created_at"],
                "synced_at": effective_synced_at(metadata),
                "daytona_snapshot_limit": DAYTONA_SAFE_SNAPSHOT_LIMIT,
                "counts": lifecycle["counts"],
            }
            if v2_load is not None:
                served = overlay_v2_sources_payload(connection, v2_load, payload, lifecycle_rows=lifecycle_rows)
                return _with_dedup_counts(served, dedup_source_counts(connection, str(v2_load["load_id"])))
        # A concurrent input change must not leave a cached mixture of versions.
        # Store at most one payload per projection; HTTP headers are never cached.
        if final_key == input_key:
            inventory_responses[projection] = CachedInventory(input_key, payload)
        return payload

    @api.get("/catalog-history")
    def catalog_history() -> dict[str, Any]:
        """Per-load catalog totals and per-source revision counts behind the dashboard.

        An Atlas v2 load records its own totals when it freezes; a legacy
        catalog reports the same shape from its retained loads and the
        lifecycle rows each load froze. Each retained load is one revision of
        the source list on main, so the revision histogram counts how many
        retained loads carried each source.
        """
        with engine.connect() as connection:
            if active_v2_load(connection) is not None:
                history_sql, revisions_sql, basis = V2_HISTORY_SQL, V2_REVISIONS_SQL, "atlas_v2_loads"
            else:
                history_sql, revisions_sql, basis = LEGACY_HISTORY_SQL, LEGACY_REVISIONS_SQL, "atlas_loads"
            loads = [dict(row) for row in connection.execute(text(history_sql)).mappings()]
            revisions = [dict(row) for row in connection.execute(text(revisions_sql)).mappings()]
        return {
            "basis": basis,
            "loads": [catalog_history_row(row) for row in loads],
            "revision_counts": [catalog_revision_row(row) for row in revisions],
        }

    @api.get("/backends")
    def backends() -> dict[str, Any]:
        with engine.connect() as connection:
            metadata = loaded_catalog(connection)
            row = (
                connection.execute(
                    text("SELECT survey_id, survey FROM atlas_backend_surveys WHERE load_id = :load_id"),
                    {"load_id": metadata["load_id"]},
                )
                .mappings()
                .first()
            )
            if row is None:
                raise HTTPException(503, "Selected catalog has no backend survey")
            cells = (
                connection.execute(
                    text("SELECT cell FROM atlas_backend_cells WHERE load_id = :load_id ORDER BY backend, requirement"),
                    {"load_id": metadata["load_id"]},
                )
                .scalars()
                .all()
            )
            return {"survey_id": row["survey_id"], **row["survey"], "matrix": cells}

    @api.get("/difficulty-coverage")
    def difficulty_coverage_view() -> dict[str, Any]:
        """The published Difficulty coverage for the selected load, computed at rebuild."""
        with engine.connect() as connection:
            metadata = loaded_catalog(connection)
            row = (
                connection.execute(
                    text("SELECT coverage FROM atlas_difficulty_coverage WHERE load_id = :load_id"),
                    {"load_id": metadata["load_id"]},
                )
                .mappings()
                .first()
            )
            if row is not None:
                return {"load_id": metadata["load_id"], "snapshot_id": metadata["snapshot_id"], **row["coverage"]}
            # A load that predates the coverage step still serves a freshly computed document.
            declarations = {
                canonical_source_id(row["id"]): row["declaration"]
                for row in connection.execute(
                    text("SELECT id, declaration FROM atlas_sources WHERE load_id = :load_id"),
                    {"load_id": metadata["load_id"]},
                ).mappings()
            }
            document = difficulty_coverage(declarations, difficulty_records(connection))
            return {
                "load_id": metadata["load_id"],
                "snapshot_id": metadata["snapshot_id"],
                **document.model_dump(mode="json"),
            }

    @api.get("/source-fingerprint")
    def source_fingerprint(source_id: str) -> dict[str, Any]:
        with engine.connect() as connection:
            source = source_record(connection, source_id)
            return {
                "source_id": canonical_source_id(source_id),
                "fingerprint": (
                    fingerprint_metadata(source["source_fingerprint"])
                    if content_is_withheld(source["declaration"])
                    else source["source_fingerprint"]
                ),
            }

    @api.get("/source-duplicates")
    def source_duplicates() -> dict[str, Any]:
        with engine.connect() as connection:
            metadata = loaded_catalog(connection)
            parameters = {"load_id": metadata["load_id"]}
            survey = connection.execute(text(IDENTITY_SURVEY_SQL), parameters).mappings().first()
            if survey is None:
                raise HTTPException(503, "Selected catalog has no source identity survey")
            reviews = (
                connection.execute(
                    text(
                        "SELECT review FROM ("
                        + IDENTITY_REVIEWS_SQL
                        + ") selected ORDER BY review->'similarity'->>'left',review->'similarity'->>'right'"
                    ),
                    parameters,
                )
                .scalars()
                .all()
            )
            projected, overlaps = loaded_duplicate_projection(connection, metadata["load_id"])
            groups = {group["group_id"]: group for group in projected.values()}
            return {
                "survey_id": survey["survey_id"],
                **survey["metadata"],
                "reviews": [canonical_duplicate_review(row) for row in reviews],
                "groups": list(groups.values()),
                "stored_groups": [
                    canonical_duplicate_group(row)
                    for row in connection.execute(
                        text(
                            "SELECT DISTINCT duplicate_group FROM atlas_sources WHERE load_id = :load_id "
                            "AND duplicate_group IS NOT NULL"
                        ),
                        parameters,
                    ).scalars()
                ],
                "partial_overlaps": overlaps,
            }

    @api.get("/assessment")
    def assessment(
        source_id: str,
        cohort: str | None = None,
        verdict: str | None = None,
        confidence: str | None = None,
        reference: str | None = None,
        status: str | None = None,
        defect: str | None = None,
        search: str | None = None,
        limit: int = DEFAULT_PAGE_ITEMS,
        offset: int = 0,
    ) -> dict[str, Any]:
        if limit < 1 or limit > MAX_PAGE_ITEMS:
            raise HTTPException(422, f"limit must be between 1 and {MAX_PAGE_ITEMS}")
        if offset < 0:
            raise HTTPException(422, "offset must not be negative")
        with engine.connect() as connection:
            v2_load = active_v2_load(connection)
            if v2_load is not None:
                v2_assessment = v2_assessment_response(
                    connection,
                    v2_load,
                    source_id,
                    limit=limit,
                    offset=offset,
                    verdict=verdict,
                    search=search,
                )
                if v2_assessment is not None:
                    return v2_assessment
            source = source_record(connection, source_id)
            withheld = content_is_withheld(source["declaration"])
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
            summaries = redact_cohort_summaries(cohort_summaries(connection, **parameters), withheld)
            filter_sql, filter_parameters = assessment_item_filters(
                cohort, verdict, confidence, reference, status, defect, search
            )
            item_parameters = {**parameters, **filter_parameters, "limit": limit, "offset": offset}
            items = [
                dict(item)
                for item in connection.execute(
                    text(
                        f"""
                SELECT i.task_id, i.cohort, i.verdict, i.status, i.confidence, i.reference_status, i.defects,
                    i.explanation, i.provenance, i.replaced_task_sha256,
                    i.repair_advisories, i.exclusion_reason,r.reviewer
                FROM atlas_items i LEFT JOIN atlas_raw_reviews r
                    ON r.load_id=i.load_id AND r.pipeline_key=i.pipeline_key AND r.task_id=i.task_id
                WHERE i.load_id = :load_id AND i.pipeline_key = :pipeline_key{filter_sql}
                ORDER BY i.cohort, i.task_id
                LIMIT :limit OFFSET :offset
            """
                    ),
                    item_parameters,
                ).mappings()
            ]
            if withheld:
                items = [
                    {
                        **redact_mapping(item, fields=frozenset({"explanation", "provenance", "exclusion_reason"})),
                        "repair_advisories": redact_advisories(item["repair_advisories"]),
                    }
                    for item in items
                ]
            (filtered_total,) = connection.execute(
                text(
                    f"""
                SELECT COUNT(*) FROM atlas_items i
                WHERE i.load_id = :load_id AND i.pipeline_key = :pipeline_key{filter_sql}
            """
                ),
                item_parameters,
            ).one()
        declaration = source["declaration"]
        display = quality_display(source["declaration"], source["curation"], source["assessment_key"])
        finalization = declaration.get("quality_result_finalization")
        report = {**row, "source_id": canonical_source_id(row["source_id"])}
        if withheld:
            # Rollout traces are task attempts for this source and the rubric is
            # reviewer prompt text: a PRIVATE_ALWAYS source serves neither.
            report.pop("traces", None)
            report["rubric"] = PRIVATE_TEXT_MARKER
            report["curation"] = None
        return {
            "source": declaration["display_name"],
            "scope": display.quality.value,
            "review_completeness": source["review_completeness"],
            "review_input": source.get("review_input"),
            "result": result(declaration, summaries.get("admitted")),
            "issue_rate": issue_rate(declaration, summaries.get("admitted")),
            "waiver": declaration.get("quality_result_waiver"),
            "finalization": finalization,
            "report": {
                **report,
                "assessment": summaries,
                "counts": whole_population_counts(summaries),
                "evidence": {
                    "items": items,
                    "total": filtered_total,
                    "limit": limit,
                    "offset": offset,
                },
            },
        }

    @api.get("/evidence")
    def evidence(source_id: str, task_id: str) -> dict[str, Any]:
        with engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        """
                SELECT i.task_id, i.cohort, i.verdict, i.status, i.confidence, i.reference_status,
                    i.defects, i.provenance, i.replaced_task_sha256, i.repair_advisories,
                    i.explanation, i.evidence_ids,
                    i.omissions, i.exclusion_reason, p.packet, s.declaration AS source_declaration,
                    r.record AS raw_review,b.batch_key AS review_batch,
                    i.load_id AS review_load,i.pipeline_key AS review_key
                FROM atlas_sources s JOIN atlas_current c USING (load_id)
                LEFT JOIN atlas_review_current q ON q.load_id=s.load_id AND q.source_id=s.id
                JOIN atlas_items i ON i.load_id = s.load_id
                    AND i.pipeline_key = COALESCE(q.pipeline_key,s.assessment_key)
                LEFT JOIN atlas_packets p ON p.load_id = i.load_id
                    AND p.pipeline_key = i.pipeline_key AND p.task_id = i.task_id
                LEFT JOIN atlas_raw_reviews r ON r.load_id=i.load_id
                    AND r.pipeline_key=i.pipeline_key AND r.task_id=i.task_id
                LEFT JOIN atlas_review_batch_tasks b ON b.load_id=i.load_id
                    AND b.pipeline_key=i.pipeline_key AND b.task_id=i.task_id
                WHERE c.name = 'latest' AND s.id IN (:source_id, :original_source_id) AND i.task_id = :task_id
            """
                    ),
                    {
                        "source_id": canonical_source_id(source_id),
                        "original_source_id": original_source_id(source_id),
                        "task_id": task_id,
                    },
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise HTTPException(404, "Task is outside this assessment sample")
        withheld = content_is_withheld(row["source_declaration"])
        packet = (
            content_marker(row["source_declaration"])
            if withheld
            else (json.loads(row["packet"]) if row["packet"] is not None else None)
        )
        judgment = {
            key: row[key]
            for key in (
                "task_id",
                "cohort",
                "verdict",
                "status",
                "confidence",
                "reference_status",
                "defects",
                "provenance",
                "replaced_task_sha256",
                "repair_advisories",
                "explanation",
                "evidence_ids",
            )
        }
        if withheld:
            judgment = {
                **redact_mapping(judgment, fields=frozenset({"explanation", "provenance"})),
                "repair_advisories": redact_advisories(judgment["repair_advisories"]),
            }
        raw_review = (
            content_marker(row["source_declaration"])
            if withheld
            else (unpack_content(row["raw_review"]) if row["raw_review"] is not None else None)
        )
        if not withheld and raw_review is not None and row["review_batch"] is not None:
            with engine.connect() as connection:
                shared = connection.execute(
                    text(
                        "SELECT record FROM atlas_review_batches WHERE load_id=:load "
                        "AND pipeline_key=:key AND batch_key=:batch"
                    ),
                    {"load": row["review_load"], "key": row["review_key"], "batch": row["review_batch"]},
                ).scalar_one_or_none()
            if shared is None:
                raise HTTPException(503, "Original reviewer batch evidence is unavailable")
            if "payload_chunks" in shared:
                payload = []
                with engine.connect() as connection:
                    for index in range(shared["payload_chunks"]):
                        part = connection.execute(
                            text(
                                "SELECT payload FROM atlas_review_batch_chunks WHERE load_id=:load "
                                "AND pipeline_key=:key AND batch_key=:batch AND chunk_index=:chunk"
                            ),
                            {
                                "load": row["review_load"],
                                "key": row["review_key"],
                                "batch": row["review_batch"],
                                "chunk": index,
                            },
                        ).scalar_one_or_none()
                        if part is None:
                            raise HTTPException(503, "Original reviewer batch chunk is unavailable")
                        payload.append(part)
                shared = {**shared, "payload": "".join(payload)}
            raw_review = {
                **raw_review,
                **task_request_evidence(unpack_content(shared)).get(task_id, {"input": [], "output": []}),
            }
        return {
            "judgment": judgment,
            "packet": packet,
            "raw_review": raw_review,
            "omissions": [] if withheld else row["omissions"],
            "exclusion_reason": PRIVATE_TEXT_MARKER if withheld and row["exclusion_reason"] else row["exclusion_reason"],
        }

    @api.get("/source")
    def source_evidence(source_id: str) -> dict[str, Any]:
        """Every quality-evidence pointer the catalog holds for one source."""
        with engine.connect() as connection:
            try:
                source = source_record(connection, source_id)
            except HTTPException as exc:
                if exc.status_code == 404:
                    v2_load = active_v2_load(connection)
                    if v2_load is not None:
                        v2_source = v2_source_response(connection, v2_load, source_id)
                        if v2_source is not None:
                            return v2_source
                raise
            counts = selected_count_evidence(connection, source["load_id"])
            withheld = content_is_withheld(source["declaration"])
            assessment = None
            summaries: dict[str, Any] = {}
            if source["assessment_key"] is not None:
                parameters = {"load_id": source["load_id"], "pipeline_key": source["assessment_key"]}
                assessment = dict(
                    connection.execute(
                        text(
                            """
                    SELECT pipeline_key, scope, model, rubric, curation_uri, traces,
                        (SELECT COUNT(*) FROM atlas_items i WHERE i.load_id = a.load_id
                            AND i.pipeline_key = a.pipeline_key) AS sample_items
                    FROM atlas_assessments a WHERE load_id = :load_id AND pipeline_key = :pipeline_key
                """
                        ),
                        parameters,
                    )
                    .mappings()
                    .one()
                )
                summaries = redact_cohort_summaries(cohort_summaries(connection, **parameters), withheld)
                if withheld:
                    assessment.pop("traces", None)
                    assessment["rubric"] = PRIVATE_TEXT_MARKER
            reviews = [
                dict(row)
                for row in connection.execute(
                    text(
                        """
                SELECT id, updated_at, jsonb_array_length(collection->'reviews') AS review_count
                FROM catalog_reviews WHERE source_id IN (:source_id, :original_source_id) ORDER BY updated_at
            """
                    ),
                    {"source_id": canonical_source_id(source_id), "original_source_id": original_source_id(source_id)},
                ).mappings()
            ]
            capabilities = connection.execute(
                text(
                    """
                    SELECT capabilities FROM atlas_backend_sources WHERE load_id=:load_id
                        AND source_id IN (:source_id, :original_source_id)
                    """
                ),
                {
                    "load_id": source["load_id"],
                    "source_id": canonical_source_id(source_id),
                    "original_source_id": original_source_id(source_id),
                },
            ).scalar_one_or_none()
            full_reviews = full_review_records(connection, canonical_source_id(source_id))
            groups, overlaps = loaded_duplicate_projection(connection, source["load_id"])
            load = loaded_catalog(connection)
            coverage = source_coverage(connection, {canonical_source_id(source_id): source["declaration"]}).get(
                canonical_source_id(source_id)
            )
            difficulty = sealed_difficulty_summary(
                difficulty_summary(
                    source["declaration"],
                    difficulty_records(connection, source_id).get(canonical_source_id(source_id), []),
                ),
                source["declaration"],
                sealed_difficulty_records(connection, source["load_id"]).get(canonical_source_id(source_id)),
            )
        explanation = quality_explanation(
            source["declaration"],
            quality_display(source["declaration"], source["curation"], source["assessment_key"]).quality,
            full_reviews.get(canonical_source_id(source_id), []),
        )
        declaration = license_projection(source["declaration"])
        declaration = restriction_projection(declaration)
        if withheld:
            declaration = withheld_declaration_projection(declaration)
        review = summaries.get("admitted")
        display = quality_display(source["declaration"], source["curation"], source["assessment_key"])
        return {
            "declaration": declaration,
            "coverage": coverage,
            "difficulty": difficulty,
            "intended_use": intended_use(declaration),
            "method_tags": source["method_tags"],
            "method_variants": source["method_variants"],
            "contamination_status": contamination(declaration),
            "filtration": available_filtration(source["declaration"], counts.get(declaration["id"])),
            "curation": None if withheld else source["curation"],
            "diagnostics": [] if withheld else source["diagnostics"],
            "backend_capabilities": backend_metadata(capabilities) if withheld else capabilities,
            "duplicate_group": groups.get(declaration["id"]),
            "partial_overlaps": overlaps.get(declaration["id"], []),
            "latest_attempt": {
                "key": source["latest_attempt_key"],
                "status": source["latest_attempt_status"],
                "reason": PRIVATE_TEXT_MARKER if withheld else source["reason"],
            },
            "assessment": assessment,
            "cohorts": summaries,
            "archived_reviews": reviews,
            "quality": display.quality,
            "quality_review_status": display.review_status,
            "quality_explanation": explanation,
            "review_scope": display.quality.value,
            "review_coverage": review_coverage(declaration, source["review_completeness"]),
            "review_completeness": source["review_completeness"],
            "result_provisional": (source["review_completeness"] or {}).get("provisional"),
            "result": result(declaration, review),
            "issue_rate": issue_rate(declaration, review),
            "daytona": daytona(declaration, DAYTONA_SAFE_SNAPSHOT_LIMIT),
            "daytona_snapshot_limit": DAYTONA_SAFE_SNAPSHOT_LIMIT,
            "updated_at": effective_synced_at(load),
            "catalog": {"root": load["catalog_root"], "snapshot_id": load["snapshot_id"]},
        }

    @api.get("/archive")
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
        return {"reviews": [{**row, "source_id": canonical_source_id(row["source_id"])} for row in rows]}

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
            declaration = current_source_declaration(connection, record["source_id"])
        withheld = content_is_withheld(declaration)
        return {
            "id": record["id"],
            "source_id": canonical_source_id(record["source_id"]),
            "data_restriction": declaration_restriction(declaration).value,
            "collection": content_marker(declaration) if withheld else record["collection"],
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
            owner = connection.execute(
                text("SELECT source_id FROM catalog_reviews WHERE id = :id"), {"id": review_id}
            ).scalar_one_or_none()
            if record is None:
                raise HTTPException(404, "Archived artifact not found")
            declaration = current_source_declaration(connection, owner or "")
            if content_is_withheld(declaration):
                return Response(
                    content_marker(declaration)["marker"],
                    media_type="text/plain",
                    headers={
                        "ETag": record["sha256"],
                        "X-Data-Restriction": declaration_restriction(declaration).value,
                        "X-Content-Withheld": "true",
                    },
                )
        return Response(record["content"], media_type="text/plain", headers={"ETag": record["sha256"]})

    @api.get("/load-meta")
    def load_meta() -> dict[str, Any]:
        with engine.connect() as connection:
            v2_load = active_v2_load(connection)
            if v2_load is not None:
                return {
                    "load_id": v2_load["load_id"],
                    "previous_load_id": v2_load["previous_load_id"],
                    "main_commit_sha": v2_load["main_commit_sha"],
                    "available_sources": v2_load["available_sources"],
                    "drifted_sources": v2_load["drifted_sources"],
                    "pending_sources": v2_load["pending_sources"],
                    "excluded_sources": v2_load["excluded_sources"],
                    "deprecated_sources": v2_load["deprecated_sources"],
                    "total_tasks": v2_load["total_tasks"],
                    "created_at": v2_load["created_at"],
                    "is_live": True,
                }
            metadata = loaded_catalog(connection)
            return {
                "load_id": metadata["load_id"],
                "snapshot_id": metadata["snapshot_id"],
                "created_at": metadata["created_at"],
                "loaded_at": metadata["loaded_at"],
                "is_live": True,
            }

    @api.get("/status")
    def status() -> dict[str, Any]:
        with engine.connect() as connection:
            v2_load = active_v2_load(connection)
            if v2_load is None:
                raise HTTPException(404, "Atlas v2 status unavailable (legacy catalog active)")
            raw_actions = v2_load["open_action_items_json"]
            actions = json.loads(raw_actions) if isinstance(raw_actions, str) else list(raw_actions or [])
            dedup = dedup_status_fields(connection, str(v2_load["load_id"]))
            return {
                "load_id": v2_load["load_id"],
                "status_counts": v2_status_counts(v2_load),
                # A load with a dedup snapshot reports its unique task count as the total and
                # keeps the raw count beside it; a load without one reports the raw count.
                **(
                    dedup.to_json()
                    if dedup is not None
                    else {
                        "total_tasks": v2_load["total_tasks"],
                        "raw_total_tasks": v2_load["total_tasks"],
                        "duplicate_tasks_exact": None,
                        "duplicate_tasks_subset": None,
                        "dedup_map_uri": None,
                    }
                ),
                **duplicate_group_counts(connection),
                "open_action_list": actions,
            }

    return api
