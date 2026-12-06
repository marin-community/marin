# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Immutable read-model projection from an Atlas v2 load_id to rl_data_catalog API payloads."""

from collections import Counter
from dataclasses import asdict
from typing import Any

from finestore.rl.curation import DAYTONA_SAFE_SNAPSHOT_LIMIT

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import GraderType, InfraActionItem, SourceStatus, StageName
from experiments.post_training.atlas_v2.runner import group_action_items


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
_VALID_SHARED_VS_SEPARATE: frozenset[str] = frozenset({"separate", "shared", "none"})


def _resolve_grader_metadata(db: AtlasDb, source_id: str) -> tuple[str, str]:
    dedup = db.get_valid_receipt(source_id, StageName.DEDUP)
    grader_type = GRADER_TYPE_UI_MAP[GraderType.RULE_BASED.value]
    shared_vs_separate = "shared"
    if dedup is not None:
        raw_grader = dedup.output_ref.get("grader_type")
        if isinstance(raw_grader, str) and raw_grader in GRADER_TYPE_UI_MAP:
            grader_type = GRADER_TYPE_UI_MAP[raw_grader]
        raw_shared = dedup.output_ref.get("shared_vs_separate_grader")
        if isinstance(raw_shared, str) and raw_shared in _VALID_SHARED_VS_SEPARATE:
            shared_vs_separate = raw_shared
    return grader_type, shared_vs_separate


def project_api_sources(db: AtlasDb, load_id: str) -> dict[str, Any]:
    """Project /api/sources purely from immutable atlas_v2_load_sources rows."""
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
        grader_type, shared_vs_separate = _resolve_grader_metadata(db, rec.source_id)
        task_count = rec.final_task_count or 0
        sources_payload.append(
            {
                "id": rec.source_id,
                "status": rec.status.value,
                "exclusion_reason": rec.exclusion_reason,
                "replacement_source_id": rec.replacement_source_id,
                "final_tasks_uri": rec.final_tasks_uri,
                "final_tasks_sha256": rec.final_tasks_sha256,
                "task_count": task_count,
                "grader_type": grader_type,
                "grading_environment": {
                    "shared_vs_separate_grader": shared_vs_separate,
                    "required_counts": {
                        shared_vs_separate: max(task_count, 1) if rec.status == SourceStatus.AVAILABLE else task_count
                    },
                    "status_counts": {
                        rec.status.value: max(task_count, 1) if rec.status == SourceStatus.AVAILABLE else task_count
                    },
                },
                "filtration": {
                    "population_count": task_count,
                    "admitted_count": task_count if rec.status == SourceStatus.AVAILABLE else 0,
                    "excluded_count": task_count if rec.status == SourceStatus.EXCLUDED else 0,
                },
                "duplicate_group": rec.duplicate_group_id,
                "parent_source_id": rec.parent_source_id,
                "folded_children": sorted(children_by_parent.get(rec.source_id, []), key=lambda c: str(c["source_id"])),
            }
        )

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

    frozen_items = [
        InfraActionItem(
            signature=str(item["signature"]),
            diagnosis=str(item["diagnosis"]),
            affected_task_count=int(item["affected_task_count"]),
            source_id=str(item["source_id"]),
            stage=str(item["stage"]),
            evidence_uri=str(item["evidence_uri"]),
            evidence_sha256=str(item["evidence_sha256"]),
        )
        for item in meta.open_action_items
    ]
    grouped_actions = group_action_items(frozen_items)
    return {
        "load_id": load_id,
        "status_counts": {
            "Available": meta.available_sources,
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
        }
        for rec in load_sources
    ]
    return {
        "load_id": load_id,
        "count": len(rows),
        "sources": rows,
    }
