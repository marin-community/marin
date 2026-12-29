# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project the Datakit SFT decision registry into Atlas source inventory rows.

A Datakit SFT source is admitted by its registration receipt, not by a TaskSpec
curation attempt. Its Atlas row therefore carries no assessment or cohort
summaries: the receipt stands as the row's independent QC beside an unassessed
sampled grade, so no RL quality invariant reads a missing TaskSpec assessment
as a failure. Excluded candidates carry a typed claim with its evidence and
never an assessment.
"""

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from finestore.rl.curation import (
    AssessmentStatus,
    DaytonaSafety,
    DeconReceiptStatus,
    IndependentQC,
    SourceDeclaration,
    SourceOrigin,
    SourceUse,
    Verdict,
    daytona_verdict,
    source_identifier,
    source_title,
)
from finestore.rl.status_taxonomy import REASON_EXPLANATIONS, ExclusionReason, SourceStatus
from finestore.sft import DatasetVariantInput
from marin.datakit.sft_sources import (
    ExcludedSftSource,
    SftRegistration,
    all_sft_registrations,
    excluded_sft_sources,
    registered_source_pin,
)
from pydantic import BaseModel, ConfigDict, Field

FILER_HOST = "https://filer.marina.oa.dev"
"""Marina storage browser; a Filer link opens a pinned receipt from the source details."""

SFT_FAMILY = "sft"
SFT_TYPE = "SFT"
SFT_KIND = "Dataset"
ADMITTED_REASON = "Admission rests on the Datakit SFT registration receipt; no TaskSpec curation applies"
EXCLUDED_REASON = "Excluded by the Datakit SFT source review; each exclusion claim records its evidence"


class AtlasRecord(BaseModel):
    """A fixed-schema payload the Atlas API serves beside a source declaration."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class SftExclusionClaim(AtlasRecord):
    """One typed exclusion claim with its finding and pinned evidence."""

    reason: ExclusionReason
    label: str
    detail: str
    evidence_url: str


class SftSourceDeclaration(SourceDeclaration):
    """A source declaration carrying the Datakit SFT decision it publishes."""

    intended_use: SourceUse
    sft_registration: SftRegistration | None = None
    exclusion_claims: list[SftExclusionClaim] = Field(default_factory=list)


class SftReceiptFacts(BaseModel):
    """The pinned receipt fields the registry restates, read back for reconciliation."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    input: DatasetVariantInput
    chat_rows: int
    training_rows: int
    training_tokens: int
    status: DeconReceiptStatus


def filer_url(uri: str) -> str:
    """Return the storage-browser link that opens one storage URI."""
    return f"{FILER_HOST}/#{quote(uri, safe='')}"


def exclusion_claim(excluded: ExcludedSftSource) -> SftExclusionClaim:
    """Project an excluded candidate into its typed claim."""
    return SftExclusionClaim(
        reason=excluded.exclusion_reason,
        label=REASON_EXPLANATIONS[excluded.exclusion_reason].label,
        detail=excluded.detail,
        evidence_url=excluded.evidence_url,
    )


def require_receipt_facts(registrations: Mapping[str, SftRegistration], read: Callable[[str], bytes]) -> None:
    """Refuse a registry whose recorded pin, counts or status differ from its receipt."""
    for name, registration in registrations.items():
        facts = SftReceiptFacts.model_validate_json(read(registration.receipt_uri))
        if (facts.input.repository, facts.input.revision) != registered_source_pin(name):
            raise ValueError(f"SFT registration receipt covers another source pin: {name}")
        recorded = (facts.chat_rows, facts.training_rows, facts.training_tokens, facts.status)
        declared = (
            registration.chat_rows,
            registration.training_rows,
            registration.training_tokens,
            registration.status,
        )
        if recorded != declared:
            raise ValueError(f"SFT registration differs from its receipt: {name}")


@dataclass(frozen=True)
class AtlasSftSource:
    """One Atlas source-inventory row projected from a Datakit SFT decision."""

    id: str
    declaration: SftSourceDeclaration
    measured_task_count: int | None
    reason: str

    def row(self) -> dict[str, Any]:
        """Return this row's ``atlas_sources`` insert payload."""
        return {
            "id": self.id,
            "declaration": self.declaration.model_dump(mode="json"),
            "assessment_key": None,
            "latest_attempt_key": None,
            "latest_attempt_status": AssessmentStatus.SKIPPED.value,
            "reason": self.reason,
            "curation": None,
            "measured_task_count": self.measured_task_count,
            "diagnostics": [],
        }


def admitted_sft_source(registration: SftRegistration) -> AtlasSftSource:
    """Project a registered SFT source as an Available training source."""
    source_id = source_identifier(SourceOrigin.DATAKIT, registration.hf_repo, None, None)
    declaration = SftSourceDeclaration(
        id=source_id,
        name=registration.registry_source,
        display_name=source_title(registration.hf_repo, None, None),
        origin=SourceOrigin.DATAKIT.value,
        family=SFT_FAMILY,
        tags=[SFT_FAMILY, SourceUse.TRAIN.value],
        notes=(
            f"Datakit SFT source {registration.registry_source} at {registration.revision} under "
            f"{registration.license}. The receipt measures {registration.chat_rows:,} chat rows and "
            f"{registration.training_rows:,} training rows with {registration.training_tokens:,} training tokens."
        ),
        dataset_id=registration.hf_repo,
        dataset_revision=registration.revision,
        url=registration.dataset_url,
        type=SFT_TYPE,
        turns="",
        is_benchmark=False,
        kind=SFT_KIND,
        status=SourceStatus.AVAILABLE.value,
        pipeline=None,
        independent_qc=IndependentQC(
            verdict=Verdict.GOOD,
            method="Datakit SFT registration receipt",
            reviewed=registration.chat_rows,
            admitted=registration.training_rows,
            evidence_url=filer_url(registration.receipt_uri),
        ),
        daytona_safety=daytona_verdict(snapshot_count=None, execution_failures=None, agentic=False),
        intended_use=SourceUse.TRAIN,
        sft_registration=registration,
    )
    return AtlasSftSource(
        id=source_id,
        declaration=declaration,
        # The registered training population is this source's measured count at its pin.
        measured_task_count=registration.training_rows,
        reason=ADMITTED_REASON,
    )


def excluded_sft_source(excluded: ExcludedSftSource) -> AtlasSftSource:
    """Project an excluded SFT candidate as an Excluded source with its typed claim."""
    source_id = source_identifier(SourceOrigin.DATAKIT, excluded.hf_repo, None, None)
    declaration = SftSourceDeclaration(
        id=source_id,
        name=excluded.name,
        display_name=source_title(excluded.hf_repo, None, None),
        origin=SourceOrigin.DATAKIT.value,
        family=SFT_FAMILY,
        tags=[SFT_FAMILY, "excluded"],
        notes=excluded.detail,
        dataset_id=excluded.hf_repo,
        dataset_revision=excluded.revision,
        url=excluded.evidence_url,
        type=SFT_TYPE,
        turns="",
        is_benchmark=False,
        kind=SFT_KIND,
        status=SourceStatus.EXCLUDED.value,
        pipeline=None,
        daytona_safety=DaytonaSafety.NOT_APPLICABLE,
        intended_use=excluded.intended_use,
        exclusion_claims=[exclusion_claim(excluded)],
    )
    return AtlasSftSource(
        id=source_id,
        declaration=declaration,
        measured_task_count=None,
        reason=EXCLUDED_REASON,
    )


def datakit_sft_inventory() -> list[AtlasSftSource]:
    """Return the admitted and excluded Datakit SFT rows for one Atlas load."""
    rows = [admitted_sft_source(registration) for _, registration in sorted(all_sft_registrations().items())]
    rows.extend(excluded_sft_source(excluded) for _, excluded in sorted(excluded_sft_sources().items()))
    if len({row.id for row in rows}) != len(rows):
        raise ValueError("Datakit SFT inventory rows must have unique source IDs")
    return rows


def sft_inventory_digest(rows: list[AtlasSftSource]) -> str:
    """Return the digest that identifies one SFT inventory within an Atlas load."""
    payload = json.dumps([row.row() for row in rows], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
