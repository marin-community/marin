# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read catalog lifecycle and all counts in one DB snapshot."""

from collections import Counter

from finestore.rl.status_taxonomy import SourceStatus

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
    'Pending',COUNT(*) FILTER (WHERE l.status='Pending'),
    'Excluded',COUNT(*) FILTER (WHERE l.status='Excluded'),
    'Deprecated',COUNT(*) FILTER (WHERE l.status='Deprecated')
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
