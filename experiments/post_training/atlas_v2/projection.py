# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Immutable read-model projection from an Atlas v2 load_id to rl_data_catalog API payloads."""

from collections import Counter
from dataclasses import asdict
from typing import Any

from finestore.rl.curation import DAYTONA_SAFE_SNAPSHOT_LIMIT
from finestore.rl.status_taxonomy import USABLE_SOURCE_STATUSES

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import GraderType, LoadSourceRecord, SourceStatus, require_declaration
from experiments.post_training.atlas_v2.runner import group_action_items


def _drift_payload(rec: LoadSourceRecord) -> dict[str, Any] | None:
    """Typed drift metadata for /api/source-statuses: enums, digests, and commit only."""
    if rec.status != SourceStatus.DRIFTED or rec.source_drift is None:
        return None
    return rec.source_drift.to_dict()


def project_api_load_meta(db: AtlasDb, load_id: str) -> dict[str, Any]:
    """Project /api/load-meta purely from the immutable atlas_v2_loads row."""
    meta = db.get_load_metadata(load_id)
    if meta is None:
        raise KeyError(f"Unknown load_id: {load_id}")
    current = db.get_atlas_current()
    return {
        "load_id": meta.load_id,
        "main_commit_sha": meta.main_commit_sha,
        "run_id": str(meta.run_id),
        "available_sources": meta.available_sources,
        "drifted_sources": meta.drifted_sources,
        "pending_sources": meta.pending_sources,
        "excluded_sources": meta.excluded_sources,
        "deprecated_sources": meta.deprecated_sources,
        "total_tasks": meta.total_tasks,
        "created_at": meta.created_at.isoformat(),
        "is_live": current is not None and current.load_id == load_id,
    }


GRADER_TYPE_UI_MAP: dict[str, str] = {
    GraderType.RULE_BASED.value: "script",
    GraderType.UNIT_TEST.value: GraderType.UNIT_TEST.value,
    GraderType.LLM_JUDGE.value: GraderType.LLM_JUDGE.value,
    GraderType.NO_GRADER.value: GraderType.NO_GRADER.value,
    "mixed": "mixed",
}


def project_api_sources(db: AtlasDb, load_id: str) -> dict[str, Any]:
    """Project /api/sources purely from immutable atlas_v2_load_sources rows (never live receipts)."""
    meta = db.get_load_metadata(load_id)
    load_sources = db.list_load_sources(load_id)
    children_by_parent: dict[str, list[dict[str, Any]]] = {}
    for rec in load_sources:
        if rec.parent_source_id is not None and rec.duplicate_group_id is not None:
            children_by_parent.setdefault(rec.parent_source_id, []).append(
                {
                    "source_id": rec.source_id,
                    "group_id": rec.duplicate_group_id,
                    "overlap_fraction": rec.overlap_fraction,
                    "relation": rec.relation,
                }
            )

    sources_payload: list[dict[str, Any]] = []
    for rec in load_sources:
        task_count = rec.final_task_count or 0
        intended_use, tags = require_declaration(
            source_id=rec.source_id,
            status=rec.status,
            intended_use=rec.intended_use,
            declared_tags=rec.declared_tags,
        )
        mapped_grader = GRADER_TYPE_UI_MAP.get(rec.grader_type) if rec.grader_type is not None else None
        has_frozen_assessment = (
            rec.qc_result is not None
            and rec.qc_issue_rate is not None
            and rec.qc_panel_uri is not None
            and rec.qc_panel_sha256 is not None
        )
        assessment_payload: dict[str, Any] = (
            {
                "status": "complete",
                "panel_uri": rec.qc_panel_uri,
                "panel_sha256": rec.qc_panel_sha256,
                "admitted": {
                    "grade": rec.qc_result,
                    "issue_rate": rec.qc_issue_rate,
                },
            }
            if has_frozen_assessment
            else {"status": "pending"}
        )
        entry: dict[str, Any] = {
            "id": rec.source_id,
            "status": rec.status.value,
            "intended_use": intended_use,
            "tags": tags,
            "is_benchmark": "benchmark" in tags,
            "exclusion_reason": rec.exclusion_reason,
            "replacement_source_id": rec.replacement_source_id,
            "final_tasks_uri": rec.final_tasks_uri,
            "final_tasks_sha256": rec.final_tasks_sha256,
            "task_count": task_count,
            "grader_type": mapped_grader,
            "shared_vs_separate_grader": rec.shared_vs_separate_grader,
            "filtration": {
                "population_count": task_count,
                "admitted_count": task_count if rec.status in USABLE_SOURCE_STATUSES else 0,
                "excluded_count": task_count if rec.status == SourceStatus.EXCLUDED else 0,
            },
            # Never advertise a completed assessment or GOOD/0.0 result without a served /api/assessment payload.
            "result": rec.qc_result if has_frozen_assessment else None,
            "issue_rate": rec.qc_issue_rate if has_frozen_assessment else None,
            "assessment": assessment_payload,
            "duplicate_group": rec.duplicate_group_id,
            "parent_source_id": rec.parent_source_id,
            "folded_children": sorted(children_by_parent.get(rec.source_id, []), key=lambda c: str(c["source_id"])),
        }
        if rec.grading_environment is not None:
            entry["grading_environment"] = rec.grading_environment
        sources_payload.append(entry)

    created_iso = meta.created_at.isoformat() if meta is not None else None
    return {
        "load_id": load_id,
        "snapshot_id": load_id,
        "created_at": created_iso,
        "synced_at": created_iso,
        "daytona_snapshot_limit": DAYTONA_SAFE_SNAPSHOT_LIMIT,
        "count": len(sources_payload),
        "sources": sources_payload,
    }


def project_api_status(db: AtlasDb, load_id: str) -> dict[str, Any]:
    """Project /api/status purely from the immutable load snapshot (including frozen action items)."""
    meta = db.get_load_metadata(load_id)
    if meta is None:
        raise KeyError(f"Unknown load_id: {load_id}")

    load_sources = db.list_load_sources(load_id)
    excl_counts: Counter[str] = Counter()
    for rec in load_sources:
        if rec.status == SourceStatus.EXCLUDED:
            excl_counts[rec.exclusion_reason or "<none>"] += 1

    grouped_actions = group_action_items(meta.open_action_items)
    return {
        "load_id": load_id,
        "status_counts": {
            "Available": meta.available_sources,
            "Drifted": meta.drifted_sources,
            "Pending": meta.pending_sources,
            "Excluded": meta.excluded_sources,
            "Deprecated": meta.deprecated_sources,
        },
        "total_tasks": meta.total_tasks,
        "excluded_by_reason": dict(sorted(excl_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "open_action_list": [asdict(item) for item in grouped_actions],
    }


def project_api_source_statuses(db: AtlasDb, load_id: str) -> dict[str, Any]:
    """Project /api/source-statuses (per-source status listing backing status.html)."""
    meta = db.get_load_metadata(load_id)
    if meta is None:
        raise KeyError(f"Unknown load_id: {load_id}")
    load_sources = db.list_load_sources(load_id)
    rows = [
        {
            "source_id": rec.source_id,
            "id": rec.source_id,
            "status": rec.status.value,
            "exclusion_reason": rec.exclusion_reason,
            "replacement_source_id": rec.replacement_source_id,
            "drift": _drift_payload(rec),
        }
        for rec in load_sources
    ]
    return {
        "load_id": load_id,
        "count": len(rows),
        "sources": rows,
    }


def project_api_assessment(db: AtlasDb, load_id: str, source_id: str) -> dict[str, Any]:
    """Project /api/assessment?source_id=<id> purely from the frozen load's QC metadata."""
    meta = db.get_load_metadata(load_id)
    if meta is None:
        raise KeyError(f"Unknown load_id: {load_id}")
    rec = next((r for r in db.list_load_sources(load_id) if r.source_id == source_id), None)
    if (
        rec is None
        or rec.qc_result is None
        or rec.qc_issue_rate is None
        or rec.qc_panel_uri is None
        or rec.qc_panel_sha256 is None
    ):
        raise KeyError(f"No assessment available for source {source_id!r} in load {load_id!r}")
    return {
        "load_id": load_id,
        "source": rec.source_id,
        "source_id": rec.source_id,
        "result": rec.qc_result,
        "issue_rate": rec.qc_issue_rate,
        "panel_uri": rec.qc_panel_uri,
        "panel_sha256": rec.qc_panel_sha256,
        "report": {
            "scope": "admitted",
            "verdict": rec.qc_result,
            "issue_rate": rec.qc_issue_rate,
            "panel_uri": rec.qc_panel_uri,
            "panel_sha256": rec.qc_panel_sha256,
        },
    }
