# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed manual exclusion claims for sources excluded by policy rather than admission state.

Bare ``excluded`` tags and migrated ``deprecated`` tags carry a ruling the
admission checks cannot derive. This registry records that ruling as an
``ExclusionReason`` member with typed evidence. Every source that is Excluded
because of a tag must appear here or carry an admission-derived claim; sources
outside this registry get their reasons from the admission checks alone.

The claims live in the checked-in ``exclusion_claims.json`` document —
claims are data, not code — so the landing's retirement workflow can retire a
superseded row without touching this module. The notes remain the fuller
record on the declaration; the claim keeps the deciding sentence.
"""

import json
from functools import cache
from pathlib import Path

from finestore.rl.status_taxonomy import ExclusionBinding, ExclusionClaim, ExclusionReason
from pydantic import ValidationError

from experiments.post_training.task_curation.registry import RegistryReference

CLAIMS_DOCUMENT_RELPATH = Path("experiments/post_training/task_curation/datasets/exclusion_claims.json")
"""The claims document's repo-relative path, shared with the landing's
retirement workflow so the reader and the retirer cannot drift."""
CLAIMS_DOCUMENT = Path(__file__).resolve().parents[3] / CLAIMS_DOCUMENT_RELPATH


def receipt_anchor(reference: RegistryReference) -> str:
    """The first 32 hex of a registry reference's digest: the receipt anchor
    workflow-automated decisions record instead of a ruling message id."""
    return reference.sha256[:32]


def parse_claim_row(source_id: str, rows: list[dict[str, object]]) -> tuple[ExclusionClaim, ...]:
    """Parse one claims-document row, failing closed on malformed or empty rows."""
    try:
        parsed = tuple(ExclusionClaim.model_validate(row) for row in rows)
    except ValidationError as error:
        raise ValueError(f"exclusion claims row for {source_id} is malformed: {error}") from error
    if not parsed:
        raise ValueError(f"exclusion claims row for {source_id} is empty")
    return parsed


@cache
def _claims_document() -> dict[str, tuple[ExclusionClaim, ...]]:
    """The checked-in manual exclusion claims; a malformed row fails closed."""
    document = json.loads(CLAIMS_DOCUMENT.read_text())
    return {source_id: parse_claim_row(source_id, rows) for source_id, rows in sorted(document["claims"].items())}


def manual_exclusion_claims(source_id: str) -> tuple[ExclusionClaim, ...]:
    """Return the recorded manual exclusion claims for a source, empty when none."""
    return _claims_document().get(source_id, ())


def refresh_claims_document() -> None:
    """Drop the cached claims after a workflow rewrite (the landing's retirement)."""
    _claims_document.cache_clear()


NEEDS_RULING_SOURCES: frozenset[str] = frozenset()
"""Sources whose legacy exclusion reason stays unknown while they wait for readmission.

The user ruled (2026-11-16) that the tagged sources join the readmission list as
P1s and stay visibly Excluded until an ingest agent's admission procedure
clears every check; only then does the bare tag (and this entry) go away.
Empty since 2026-11-17: codeforces and competitive-coding both cleared the
procedure and readmitted.
"""


def preserves_measured_population(source_id: str) -> bool:
    """Keep lineage only for explicitly marked execution and license exclusions.

    Unmarked exclusions retain their metadata-only binding behavior.
    """
    claims = manual_exclusion_claims(source_id)
    return bool(claims) and all(
        claim.reason
        in {
            ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
            ExclusionReason.DELIVERY_CONTRACT_MISSING,
            ExclusionReason.LICENSE_BAN,
        }
        and claim.binding is ExclusionBinding.PRESERVE_MEASURED_POPULATION
        for claim in claims
    )
