# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-model projection from an immutable Atlas v2 load_id to rl_data_catalog API payloads."""

from collections import Counter
from dataclasses import asdict
from typing import Any

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import SourceStatus
from experiments.post_training.atlas_v2.runner import group_action_items


def project_api_load_meta(db: AtlasDb, load_id: str) -> dict[str, Any]:
    """Project /api/load-meta for an immutable load_id."""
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


def project_api_sources(db: AtlasDb, load_id: str) -> dict[str, Any]:
    """Project /api/sources with duplicate_group pulldown nesting and Deprecated replacement pointers."""
    load_sources = db.list_load_sources(load_id)
    reg_by_id = {r.source_id: r for r in db.list_registry_rows()}
    dup_members = db.list_duplicate_groups()

    dup_by_source = {m.source_id: m for m in dup_members}
    children_by_parent: dict[str, list[dict[str, Any]]] = {}
    for m in dup_members:
        if m.parent_source_id is not None:
            children_by_parent.setdefault(m.parent_source_id, []).append(
                {
                    "source_id": m.source_id,
                    "group_id": m.group_id,
                    "overlap_fraction": m.overlap_fraction,
                    "relation": m.relation,
                }
            )

    sources_payload: list[dict[str, Any]] = []
    for rec in load_sources:
        reg = reg_by_id.get(rec.source_id)
        dup = dup_by_source.get(rec.source_id)
        sources_payload.append(
            {
                "id": rec.source_id,
                "status": rec.status.value,
                "exclusion_reason": reg.exclusion_reason if reg is not None else None,
                "replacement_source_id": reg.replacement_source_id if reg is not None else None,
                "final_tasks_uri": rec.final_tasks_uri,
                "final_tasks_sha256": rec.final_tasks_sha256,
                "task_count": rec.final_task_count or 0,
                "duplicate_group": dup.group_id if dup is not None else None,
                "parent_source_id": dup.parent_source_id if dup is not None else None,
                "folded_children": sorted(
                    children_by_parent.get(rec.source_id, []),
                    key=lambda c: str(c["source_id"]),
                ),
            }
        )

    return {
        "load_id": load_id,
        "count": len(sources_payload),
        "sources": sources_payload,
    }


def project_api_status(db: AtlasDb, load_id: str) -> dict[str, Any]:
    """Project /api/status with lifecycle counts, exclusion breakdown, and open Infra Action List."""
    meta = db.get_load_metadata(load_id)
    if meta is None:
        raise KeyError(f"Unknown load_id: {load_id}")

    load_sources = db.list_load_sources(load_id)
    reg_by_id = {r.source_id: r for r in db.list_registry_rows()}
    excl_counts: Counter[str] = Counter()
    for rec in load_sources:
        if rec.status == SourceStatus.EXCLUDED:
            reg = reg_by_id.get(rec.source_id)
            excl_counts[reg.exclusion_reason or "<none>" if reg is not None else "<none>"] += 1

    grouped_actions = group_action_items(db.list_all_open_action_items())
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
