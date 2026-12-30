# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project the Datakit SFT decision registry into Atlas source inventory rows.

A Datakit SFT source is admitted by its registration receipt, not by a TaskSpec
curation attempt. Its Atlas row therefore carries no assessment or cohort
summaries: the receipt stands as the row's independent QC beside an unassessed
sampled grade, so no RL quality invariant reads a missing TaskSpec assessment
as a failure. The receipt supplies the training population, its mixing summary
and the decontamination status, so Atlas never restates them. Excluded sources
carry a typed claim with its evidence and never an assessment. A source the
registry declares but the decision registry has not registered yet publishes as
Pending at the intake stage, so every SFT source on ``main`` is visible.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any
from urllib.parse import quote

from finestore.rl.curation import (
    AssessmentStatus,
    DaytonaSafety,
    IndependentQC,
    SourceDeclaration,
    SourceOrigin,
    SourceUse,
    Verdict,
    daytona_verdict,
    pinned_dataset_url,
    source_identifier,
    source_title,
)
from finestore.rl.status_taxonomy import (
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
    PendingStage,
    SourceStatus,
)
from finestore.sft import SftPreparationReceipt
from marin.datakit.sft_license import (
    SftLicenseDecision,
    SftLicenseReview,
    sft_license_reviews,
    unresolved_teacher_license,
)
from marin.datakit.sft_qc import require_published_sft_qc
from marin.datakit.sft_sources import (
    SFT_TEACHER_MODELS,
    DatakitChatSource,
    ExcludedSftSource,
    SftRegistration,
    all_sft_registrations,
    all_sft_sources,
    excluded_sft_sources,
    first_party_sft_repair,
    per_item_license_repair,
    primary_source_pin,
    registered_source_pin,
)
from pydantic import Field

FILER_HOST = "https://filer.marina.oa.dev"
"""Marina storage browser; a Filer link opens a pinned receipt from the source details."""

SFT_FAMILY = "sft"
SFT_TYPE = "SFT"
SFT_KIND = "Dataset"
ADMITTED_REASON = "Admission rests on the Datakit SFT registration receipt; no TaskSpec curation applies"
EXCLUDED_REASON = "Excluded by the Datakit SFT source review; each exclusion claim records its evidence"
PENDING_REASON = (
    "Declared in the Datakit SFT registry with no registration receipt yet; the in-region pipeline has not "
    "measured or qualified it, so it is neither selectable nor excluded"
)
RECEIPT_METHOD = "Datakit SFT registration receipt"


def independent_sft_qc(receipt: SftPreparationReceipt, registration: SftRegistration) -> IndependentQC:
    """The row's Independent QC: the pinned receipt, or the content review it carries.

    A receipt without a model review stands as its own admission evidence. One that
    carries a review reports that review's verdict and reviewed panel instead, so a
    row never claims a verdict the review did not reach; the review is advisory and
    never changes the row's status.
    """
    evidence_url = filer_url(registration.receipt_uri)
    qc = receipt.qc
    if qc is None:
        return IndependentQC(
            verdict=Verdict.GOOD,
            method=RECEIPT_METHOD,
            reviewed=receipt.chat_rows,
            admitted=receipt.training_rows,
            evidence_url=evidence_url,
        )
    return IndependentQC(
        verdict=qc.verdict,
        method=f"{RECEIPT_METHOD} content QC by {qc.judge_model} ({qc.judge_spec_id[:12]})",
        reviewed=qc.reviewed,
        evidence_url=evidence_url,
    )


class SftSourceDeclaration(SourceDeclaration):
    """A source declaration carrying the Datakit SFT decision it publishes."""

    intended_use: SourceUse
    sft_license: str | None = None
    sft_registration: SftPreparationReceipt | None = None
    sft_license_review: SftLicenseReview | None = None
    exclusion_claims: list[ExclusionClaim] = Field(default_factory=list)


def filer_url(uri: str) -> str:
    """Return the storage-browser link that opens one storage URI."""
    return f"{FILER_HOST}/#{quote(uri, safe='')}"


def claim_row(reason: ExclusionReason, detail: str, evidence_url: str) -> ExclusionClaim:
    """Project one exclusion claim with its finding and the pinned page the finding was made on."""
    return ExclusionClaim(
        reason=reason,
        evidence=ExclusionEvidence(
            kind=ExclusionEvidenceKind.CHECK_OUTPUT,
            message=detail,
            uri=evidence_url,
        ),
    )


def review_claim_row(claim: ExclusionClaim) -> ExclusionClaim:
    """Keep a license review's claim, which always records the location it was made on."""
    if claim.evidence.uri is None:
        raise ValueError("A published exclusion claim records its evidence location")
    return claim


def read_sft_receipts(
    registrations: Mapping[str, SftRegistration], read: Callable[[str], bytes]
) -> dict[str, SftPreparationReceipt]:
    """Read every registration receipt and require it to cover its registered source.

    A receipt that carries a content-QC record must carry a complete one, so Atlas
    never serves a review that skips its findings or cites an undefined reviewer.
    """
    receipts = {}
    for name, registration in registrations.items():
        receipt = SftPreparationReceipt.model_validate_json(read(registration.receipt_uri))
        if receipt.registry_source != name:
            raise ValueError(f"SFT registration receipt names another source: {name}")
        if (receipt.input.repository, receipt.input.revision) != registered_source_pin(name):
            raise ValueError(f"SFT registration receipt covers another dataset pin: {name}")
        require_published_sft_qc(receipt, source_id=name)
        receipts[name] = receipt
    return receipts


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


def sft_declaration(
    *,
    registry_source: str,
    repository: str | None,
    revision: str | None,
    status: SourceStatus,
    tags: list[str],
    notes: str,
    intended_use: SourceUse,
    daytona_safety: DaytonaSafety,
    dataset: str | None = None,
    subset: str | None = None,
    stage: PendingStage | None = None,
    claims: list[ExclusionClaim] | None = None,
    independent_qc: IndependentQC | None = None,
    sft_license: str | None = None,
    receipt: SftPreparationReceipt | None = None,
    review: SftLicenseReview | None = None,
) -> SftSourceDeclaration:
    """Build the declaration every Datakit SFT row publishes, whatever its status.

    The identity path is the dataset the row is keyed by. A source whose pipeline
    reads one repository publishes under that repository; a source that reads none
    or several names the registry source itself, because the registry never
    declared one pin for it.
    """
    identity = dataset if dataset is not None else (registry_source if repository is None else repository)
    source_id = source_identifier(SourceOrigin.DATAKIT, identity, subset, None)
    return SftSourceDeclaration(
        id=source_id,
        name=registry_source,
        display_name=source_title(identity, subset, None),
        origin=SourceOrigin.DATAKIT.value,
        subset=subset,
        family=SFT_FAMILY,
        tags=tags,
        notes=notes,
        dataset_id=repository,
        dataset_revision=revision,
        url=None if repository is None else pinned_dataset_url(repository, revision),
        type=SFT_TYPE,
        turns="",
        is_benchmark=False,
        kind=SFT_KIND,
        status=status.value,
        stage=stage,
        pipeline=None,
        independent_qc=independent_qc,
        daytona_safety=daytona_safety,
        intended_use=intended_use,
        sft_license=sft_license,
        sft_registration=receipt,
        sft_license_review=review,
        exclusion_claims=[] if claims is None else claims,
    )


def admitted_sft_source(
    registration: SftRegistration, receipt: SftPreparationReceipt, review: SftLicenseReview
) -> AtlasSftSource:
    """Project a registered SFT source whose license review admits it as an Available training source."""
    identity = sft_source_identity(registration.registry_source)
    declaration = sft_declaration(
        registry_source=registration.registry_source,
        dataset=identity.dataset,
        subset=identity.subset,
        repository=identity.repository,
        revision=identity.revision,
        status=SourceStatus.AVAILABLE,
        tags=[SFT_FAMILY, SourceUse.TRAIN.value],
        notes=(
            f"Datakit SFT source {registration.registry_source} at {registration.revision} "
            f"under {registration.license}. The receipt measures {receipt.chat_rows:,} chat rows and "
            f"{receipt.training_rows:,} training rows with {receipt.training_tokens:,} training tokens."
        ),
        intended_use=SourceUse.TRAIN,
        daytona_safety=daytona_verdict(snapshot_count=None, execution_failures=None, agentic=False),
        independent_qc=independent_sft_qc(receipt, registration),
        sft_license=registration.license,
        receipt=receipt,
        review=review,
    )
    return AtlasSftSource(
        id=declaration.id,
        declaration=declaration,
        # The registered training population is this source's measured count at its pin.
        measured_task_count=receipt.training_rows,
        reason=ADMITTED_REASON,
    )


def _excluded_source(
    *,
    registry_source: str,
    repository: str,
    revision: str | None,
    notes: str,
    claims: list[ExclusionClaim],
    intended_use: SourceUse,
    dataset: str | None = None,
    subset: str | None = None,
    sft_license: str | None = None,
    review: SftLicenseReview | None = None,
) -> AtlasSftSource:
    """Project one excluded SFT source with its typed claims and pinned evidence."""
    declaration = sft_declaration(
        registry_source=registry_source,
        dataset=dataset,
        subset=subset,
        repository=repository,
        revision=revision,
        status=SourceStatus.EXCLUDED,
        tags=[SFT_FAMILY, "excluded"],
        notes=notes,
        intended_use=intended_use,
        daytona_safety=DaytonaSafety.NOT_APPLICABLE,
        claims=claims,
        sft_license=sft_license,
        review=review,
    )
    return AtlasSftSource(
        id=declaration.id,
        declaration=declaration,
        measured_task_count=None,
        reason=EXCLUDED_REASON,
    )


def excluded_sft_source(excluded: ExcludedSftSource) -> AtlasSftSource:
    """Project an excluded SFT candidate as an Excluded source with its typed claim.

    An excluded candidate that the registry also declares takes that source's own
    identity, so several partitions of one repository stay distinct sources; a
    candidate outside the registry is keyed by its own repository.
    """
    identity = sft_source_identity(excluded.name) if excluded.name in all_sft_sources() else None
    return _excluded_source(
        registry_source=excluded.name,
        dataset=None if identity is None else identity.dataset,
        subset=None if identity is None else identity.subset,
        repository=excluded.hf_repo,
        revision=excluded.revision,
        notes=excluded.detail,
        claims=[claim_row(excluded.exclusion_reason, excluded.detail, excluded.evidence_url)],
        intended_use=excluded.intended_use,
    )


def _single_pin(registry_source: str) -> tuple[str, str] | None:
    """The repository a source's own download reads first, when it reads one."""
    return primary_source_pin(registry_source)


@cache
def _shared_sft_repositories() -> frozenset[str]:
    """Repositories more than one declared SFT source reads, whose rows therefore need a subset."""
    counts = Counter(pin[0] for pin in (_single_pin(name) for name in all_sft_sources()) if pin is not None)
    return frozenset(repository for repository, sources in counts.items() if sources > 1)


@dataclass(frozen=True)
class SftSourceIdentity:
    """Where a declared SFT source publishes: its identity path and, when it has one, its pinned repository."""

    dataset: str
    repository: str | None
    subset: str | None
    revision: str | None


def sft_source_identity(registry_source: str) -> SftSourceIdentity:
    """Return the identity a declared SFT source publishes under.

    The registered rows keep the identity they were admitted with. A source still
    awaiting registration takes its repository as the identity path and, when that
    repository holds several declared sources, the registry source's own partition
    as the subset. A source whose pipeline reads no single repository names the
    registry source itself and publishes no dataset pin.
    """
    pin = _single_pin(registry_source)
    if pin is None:
        return SftSourceIdentity(dataset=registry_source, repository=None, subset=None, revision=None)
    repository, revision = pin
    shared = repository in _shared_sft_repositories()
    subset = (registry_source.partition("/")[2] or None) if shared else None
    return SftSourceIdentity(dataset=repository, repository=repository, subset=subset, revision=revision)


def pending_sft_source(source: DatakitChatSource, review: SftLicenseReview) -> AtlasSftSource:
    """Project a declared SFT source with no registration receipt as a Pending intake row.

    The registry declares the source and its rough mixture weight, but nothing has
    measured or qualified it, so the row states the intake stage rather than a
    population, a grade or an exclusion it has not earned. A first-party export whose
    own card states no license states the card repair it waits on.
    """
    identity = sft_source_identity(source.name)
    first_party = first_party_sft_repair(source.name)
    repair = first_party if first_party is not None else per_item_license_repair(source.name)
    repair_tag = None if repair is None else ("openmdw-repair" if first_party is not None else "per-item-license-repair")
    intake_notes = (
        f"Datakit SFT source {source.name} is declared in the SFT registry at roughly "
        f"{source.rough_token_count_b:.3f}B tokens. No registration receipt covers it yet, so no "
        "population, mixing summary, PII scan, curriculum panel or content review is recorded."
    )
    declaration = sft_declaration(
        registry_source=source.name,
        dataset=identity.dataset,
        repository=identity.repository,
        subset=identity.subset,
        revision=identity.revision,
        status=SourceStatus.PENDING,
        stage=PendingStage.INTAKE_QUEUED,
        tags=[SFT_FAMILY, SourceUse.TRAIN.value, "pending", *([] if repair_tag is None else [repair_tag])],
        notes=intake_notes if repair is None else f"{intake_notes} {repair}",
        intended_use=SourceUse.TRAIN,
        daytona_safety=DaytonaSafety.NOT_APPLICABLE,
        review=review,
    )
    return AtlasSftSource(
        id=declaration.id,
        declaration=declaration,
        measured_task_count=None,
        reason=PENDING_REASON,
    )


def license_blocked_sft_source(registration: SftRegistration, decision: SftLicenseDecision) -> AtlasSftSource:
    """Project a registered SFT source its license review excludes, with every claim it raised."""
    return _excluded_source(
        registry_source=registration.registry_source,
        repository=registration.hf_repo,
        revision=registration.revision,
        notes=" ".join(claim.evidence.message for claim in decision.claims),
        claims=[review_claim_row(claim) for claim in decision.claims],
        intended_use=SourceUse.TRAIN,
        sft_license=registration.license,
        review=decision.review,
    )


def datakit_sft_inventory(receipts: Mapping[str, SftPreparationReceipt]) -> list[AtlasSftSource]:
    """Return every Datakit SFT row for one Atlas load.

    A registered source publishes a population-bearing row, and its license review decides
    whether that row is Available or carries the claims that block it. The candidates the
    source review excluded publish the claims that review recorded. Every other source the
    registry declares publishes as Pending at the intake stage, so no declared SFT source
    stays invisible.
    """
    registrations = all_sft_registrations()
    if set(receipts) != set(registrations):
        raise ValueError("Datakit SFT receipts must cover every registered source")
    decisions = sft_license_reviews(SFT_TEACHER_MODELS, unresolved_teacher_license)
    rows = [
        (
            admitted_sft_source(registration, receipts[name], decisions[name].review)
            if decisions[name].admitted
            else license_blocked_sft_source(registration, decisions[name])
        )
        for name, registration in sorted(registrations.items())
    ]
    excluded = excluded_sft_sources()
    rows.extend(excluded_sft_source(candidate) for _, candidate in sorted(excluded.items()))
    rows.extend(
        pending_sft_source(source, decisions[name].review)
        for name, source in sorted(all_sft_sources().items())
        if name not in registrations and name not in excluded
    )
    if len({row.id for row in rows}) != len(rows):
        raise ValueError("Datakit SFT inventory rows must have unique source IDs")
    return rows


def sft_inventory_digest(rows: list[AtlasSftSource]) -> str:
    """Return the digest that identifies one SFT inventory within an Atlas load."""
    payload = json.dumps([row.row() for row in rows], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
