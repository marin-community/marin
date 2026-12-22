# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read catalog lifecycle and all counts in one DB snapshot."""

import logging
from collections import Counter
from typing import Any

from pydantic import ValidationError

from ._finestore_compat.lifecycle import LifecycleRow
from ._finestore_compat.status_taxonomy import DataRestriction, PendingStage, SourceStatus

LOGGER = logging.getLogger(__name__)

_LIFECYCLE_SERVE_KEYS = (
    "id",
    "display_name",
    "status",
    "stage",
    "owner",
    "exclusion_claims",
    "pending_claims",
    "consumer_findings",
    "intended_use",
    "data_restriction",
    "content_withheld",
    "method_tags",
    "replacement_source_id",
    "notes",
)


def served_lifecycle_row(row: dict[str, Any]) -> dict[str, Any]:
    """Validate one served lifecycle row without 500ing on pre-migration evidence or extra fields.

    Strict ``LifecycleRow`` validation enforces write/load invariants. At serve time,
    pre-migration rows (for example legacy ``evidence.kind == 'note'`` claims from an
    older catalog load) or forward-compatible extra fields must log drift instead of
    taking down ``/sources`` and ``/source-statuses``.
    """
    try:
        return LifecycleRow.model_validate(row).model_dump(mode="json")
    except ValidationError as error:
        source_id = row.get("id")
        if not isinstance(source_id, str) or not source_id:
            raise
        status = SourceStatus(row.get("status")).value
        raw_stage = row.get("stage")
        stage = PendingStage(raw_stage).value if raw_stage is not None else None
        raw_restriction = row.get("data_restriction")
        restriction = (
            DataRestriction(raw_restriction).value if raw_restriction is not None else DataRestriction.OPEN.value
        )
        LOGGER.warning("served lifecycle row %s fell back from strict validation: %s", source_id, error)
        normalized: dict[str, Any] = {
            "id": source_id,
            "display_name": row.get("display_name") or source_id,
            "status": status,
            "stage": stage,
            "owner": row.get("owner"),
            "exclusion_claims": list(row.get("exclusion_claims") or ()),
            "pending_claims": list(row.get("pending_claims") or ()),
            "consumer_findings": list(row.get("consumer_findings") or ()),
            "intended_use": row.get("intended_use"),
            "data_restriction": restriction,
            "content_withheld": bool(row.get("content_withheld", False)),
            "method_tags": list(row.get("method_tags") or ()),
            "replacement_source_id": row.get("replacement_source_id"),
            "notes": row.get("notes") or "",
        }
        return {key: normalized[key] for key in _LIFECYCLE_SERVE_KEYS}


LIFECYCLE_SELECT = """
SELECT COALESCE(jsonb_agg(l.record || jsonb_build_object('id',l.id,'status',l.status,'stage',l.stage,
    'data_restriction', CASE
        WHEN l.record->>'data_restriction'='private_always' THEN 'private_always'
        WHEN s.declaration ? 'data_restriction' AND s.declaration->>'data_restriction' IS DISTINCT FROM 'open'
            THEN 'private_always'
        ELSE COALESCE(l.record->>'data_restriction','open') END
    ) ORDER BY l.id),'[]'::jsonb) AS sources,
jsonb_build_object(
    'Available',COUNT(*) FILTER (WHERE l.status='Available'),
    'Drifted',COUNT(*) FILTER (WHERE l.status='Drifted'),
    'Pending',COUNT(*) FILTER (WHERE l.status='Pending'),
    'Excluded',COUNT(*) FILTER (WHERE l.status='Excluded'),
    'Deprecated',COUNT(*) FILTER (WHERE l.status='Deprecated'),
    'Removed',COUNT(*) FILTER (WHERE l.status='Removed')
) AS counts
FROM atlas_source_lifecycle l LEFT JOIN atlas_sources s ON s.load_id=l.load_id AND s.id=l.id
WHERE l.load_id=:load_id
"""


def lifecycle_projection(declaration: dict, row: dict) -> dict:
    """Apply only DB-owned lifecycle fields to an evidence declaration."""
    projected = {
        **declaration,
        **{key: row.get(key) for key in ("status", "stage", "exclusion_claims", "replacement_source_id")},
    }
    if row.get("data_restriction") == "private_always":
        projected["data_restriction"] = "private_always"
    if row.get("pending_claims"):
        projected["pending_claims"] = row["pending_claims"]
    else:
        projected.pop("pending_claims", None)
    return projected


def require_lifecycle_counts(document: dict) -> dict[str, int]:
    """Refuse API counts that differ from its authoritative row inventory."""
    observed = Counter(row["status"] for row in document["sources"])
    expected = {status.value: observed[status.value] for status in SourceStatus}
    counts = document.get("counts")
    if counts != expected or any(type(value) is not int for value in counts.values()):
        raise ValueError(f"Lifecycle count mismatch: rows={expected}, counts={counts}")
    return expected
