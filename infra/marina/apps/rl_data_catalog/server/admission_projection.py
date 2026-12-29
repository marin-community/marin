# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed Available counts and filtration, shared by load, build and serving."""

from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, Field, ValidationError

from ._finestore_compat.curation import NoOracleStaticRetentionEvidence
from ._finestore_compat.status_taxonomy import (
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
    PendingClaim,
    PendingReason,
    PendingStage,
)
from .filtration import filtration
from .source_counts import SourceCountEvidence


class AdmittedFiltration(StrEnum):
    NO_ORACLE = "static_retained"
    COMPLETE = "complete"
    CARRIED = "carried"


class AvailableAdmission(BaseModel):
    examples: Annotated[int, Field(strict=True, ge=0)]
    filtration: AdmittedFiltration


def admission_pending_claims(projection: dict[str, Any]) -> tuple[PendingClaim, ...]:
    """Turn invalid admission projections into typed preparation work.

    An invalid projection has no receipt to cite — that is exactly why the
    row is Pending — so each claim names the artifact the completing stage
    would write, keeping the evidence checkable.
    """
    try:
        AvailableAdmission(examples=projection.get("example_count"), filtration=projection.get("state"))
    except ValidationError as error:
        reasons = {
            PendingReason.EXAMPLES_UNMEASURED if row["loc"][0] == "examples" else PendingReason.FILTRATION_INCOMPLETE
            for row in error.errors()
        }
        expected = {
            PendingReason.EXAMPLES_UNMEASURED: "count-evidence",
            PendingReason.FILTRATION_INCOMPLETE: "admission-receipt",
        }
        return tuple(
            PendingClaim(
                reason=reason,
                evidence=ExclusionEvidence(
                    kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
                    message=(
                        f"Admission projection examples={projection.get('example_count')!r}, "
                        f"filtration={projection.get('state')!r}"
                    ),
                    expected=expected[reason],
                ),
            )
            for reason in sorted(reasons)
        )
    return ()


def guard_available(declaration: dict[str, Any], projection: dict[str, Any]) -> dict[str, Any]:
    """Demote invalid Available declarations to Pending at the load boundary."""
    if declaration.get("status") != "Available":
        return declaration
    if projection.get("state") == "static_blocked":
        if "static_retention_receipt" in projection:
            retained = NoOracleStaticRetentionEvidence.model_validate(projection["static_retention_receipt"])
            population = retained.retained_count
            if retained.static_retained_count or retained.oracle_retained_count:
                raise ValueError("Static-zero exclusion requires a complete typed static audit")
            audit = retained.oracle_filter
        else:
            counts = SourceCountEvidence.model_validate(projection["count_evidence"])
            population = counts.input.measured_tasks
            if counts.static_blocked_tasks != population or counts.static_audit is None:
                raise ValueError("Static-zero exclusion requires a complete typed static audit")
            audit = counts.static_audit
        reason = ExclusionReason.STATIC_RETENTION_ZERO if population else ExclusionReason.RETAINED_POPULATION_EMPTY
        claim = ExclusionClaim(
            reason=reason,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.RECEIPT,
                message="Every task carries a verified typed static blocker; no no-oracle tasks remain",
                uri=audit.uri,
                sha256=audit.sha256,
            ),
        )
        return {
            **declaration,
            "status": "Excluded",
            "stage": None,
            "exclusion_claims": [*(declaration.get("exclusion_claims") or []), claim.model_dump(mode="json")],
            "pending_claims": [],
        }
    claims = admission_pending_claims(projection)
    if not claims:
        return declaration
    stage = PendingStage.MEASUREMENTS_PENDING
    return {
        **declaration,
        "status": "Pending",
        "stage": stage.value,
        "pending_claims": [claim.model_dump(mode="json") for claim in claims],
    }


def available_filtration(declaration: dict[str, Any], counts: SourceCountEvidence | None) -> dict[str, Any]:
    """Refuse serving an Available row with an invalid Examples or Filtration value."""
    projection = filtration(declaration, counts)
    if declaration["status"] == "Available":
        AvailableAdmission(examples=projection["example_count"], filtration=projection["state"])
    return projection
