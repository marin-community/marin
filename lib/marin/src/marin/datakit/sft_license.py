# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dataset-license and inherited teacher-license review of the Datakit SFT sources.

Atlas admits an SFT source only when its pinned dataset license establishes training
rights, and a source whose rows are model output also inherits its generating model's
output terms: a teacher whose license is unclear or non-permissive excludes the source
at the dataset level, because doubt about a teacher bans the source. The dataset check
uses the canonical ``finestore.rl.licenses`` verdict, so SFT follows the same license
policy as every other Atlas source instead of declaring its own.

Every source in ``all_sft_sources()`` is reviewed, not only the registered ones, so
discovery and licensing read one registry. A source the decision registry has not
registered yet is left unassessed rather than excluded: no card license or population
was established for it, so there is nothing to review yet.

The teacher check is a registry boundary. ``finestore.rl.model_licenses`` owns per-model
licenses and answers one model at a time, so the caller binds its ``use`` and passes that
lookup in; nothing here restates a model's license.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.licenses import LicenseCheckVerdict, LicenseVerdict, license_verdict
from finestore.rl.status_taxonomy import ExclusionClaim, ExclusionEvidence, ExclusionEvidenceKind, ExclusionReason
from pydantic import BaseModel, ConfigDict, Field, model_validator

from marin.datakit.sft_sources import SftRegistration, all_sft_registrations, all_sft_sources

MODEL_LICENSE_REGISTRY_ISSUE = "https://github.com/marin-community/marin/issues/13949"
"""The model-license registry whose per-model records answer the teacher check."""


class TeacherLicenseCheck(Protocol):
    """What a model-license registry reports for one generating model.

    ``finestore.rl.model_licenses.check_model_license`` returns a record with these
    fields; bind its ``use`` (``ModelUse.SFT_TRACES``) before passing it here.
    """

    @property
    def verdict(self) -> LicenseCheckVerdict: ...

    @property
    def quote(self) -> str: ...

    @property
    def evidence_url(self) -> str: ...


TeacherLicenseLookup = Callable[[str], TeacherLicenseCheck]


class SftLicenseDisposition(StrEnum):
    """What the review decided about one SFT source."""

    ADMIT = "admit"
    EXCLUDE = "exclude"
    UNASSESSED = "unassessed"


class TeacherLicenseFinding(BaseModel):
    """One generating model's license verdict, as its registry reported it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    verdict: LicenseCheckVerdict
    quote: str = Field(min_length=1)
    evidence_url: str = Field(min_length=1)


class SftLicenseReview(BaseModel):
    """What the license review found for one SFT source, published beside its claims."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    registry_source: str = Field(min_length=1)
    declared_license: str | None
    disposition: SftLicenseDisposition
    dataset_verdict: LicenseVerdict | None
    teacher_findings: tuple[TeacherLicenseFinding, ...] = ()

    @model_validator(mode="after")
    def _assessed_sources_record_their_verdict(self) -> "SftLicenseReview":
        if self.disposition is SftLicenseDisposition.UNASSESSED:
            if self.declared_license is not None or self.dataset_verdict is not None:
                raise ValueError("An unassessed source has no card license or verdict")
            return self
        if self.declared_license is None or self.dataset_verdict is None:
            raise ValueError("An assessed source records the card license and its verdict")
        return self


@dataclass(frozen=True)
class SftLicenseDecision:
    """A source's license review with the claims that block its admission.

    The claims stay outside the review so a published row carries each claim once: the
    review states the decision and its findings, and the row's exclusion claims state why.
    """

    review: SftLicenseReview
    claims: tuple[ExclusionClaim, ...] = ()

    def __post_init__(self) -> None:
        if self.review.disposition is SftLicenseDisposition.EXCLUDE and not self.claims:
            raise ValueError("An excluded source records the claims that block it")
        if self.review.disposition is not SftLicenseDisposition.EXCLUDE and self.claims:
            raise ValueError("Only an excluded source carries claims against its admission")

    @property
    def admitted(self) -> bool:
        return self.review.disposition is SftLicenseDisposition.ADMIT

    @classmethod
    def unassessed(cls, registry_source: str) -> "SftLicenseDecision":
        """The decision for a known source the decision registry has not registered."""
        return cls(
            review=SftLicenseReview(
                registry_source=registry_source,
                declared_license=None,
                disposition=SftLicenseDisposition.UNASSESSED,
                dataset_verdict=None,
            )
        )


def _claim(reason: ExclusionReason, message: str, evidence_url: str) -> ExclusionClaim:
    """One claim citing its evidence: a ruling issue stays an issue link, everything else a check output."""
    kind = (
        ExclusionEvidenceKind.ISSUE_LINK
        if evidence_url.startswith("https://github.com/")
        else (ExclusionEvidenceKind.CHECK_OUTPUT)
    )
    return ExclusionClaim(
        reason=reason,
        evidence=ExclusionEvidence(kind=kind, message=message, uri=evidence_url),
    )


def _dataset_claim(declared_license: str, verdict: LicenseVerdict, evidence_url: str) -> ExclusionClaim | None:
    """The claim a card license raises; only the policy's allowed verdict permits training."""
    if verdict is LicenseVerdict.ALLOWED:
        return None
    if verdict is LicenseVerdict.REJECTED:
        # A terminal ban has no repair lane, so the claim cites the pinned card the
        # ruling was read from; that page cannot change under its pinned URL.
        return _claim(
            ExclusionReason.LICENSE_BAN,
            f"The pinned card declares {declared_license}, which the license policy rejects for training.",
            evidence_url,
        )
    return _claim(
        ExclusionReason.LICENSE_NOT_ESTABLISHED,
        f"The pinned card declares {declared_license}, which the license policy leaves unestablished.",
        evidence_url,
    )


def _teacher_claim(finding: TeacherLicenseFinding) -> ExclusionClaim | None:
    """The claim a generating model's license raises; doubt about a teacher bans the source."""
    if finding.verdict is LicenseCheckVerdict.PASS:
        return None
    reason = (
        ExclusionReason.LICENSE_BAN
        if finding.verdict is LicenseCheckVerdict.FAIL
        else (ExclusionReason.LICENSE_NOT_ESTABLISHED)
    )
    return _claim(
        reason,
        f"The generating model {finding.model_id} reports {finding.verdict.value}: {finding.quote}",
        finding.evidence_url,
    )


def review_sft_license(
    registration: SftRegistration, *, teacher_models: tuple[str, ...], teacher_licenses: TeacherLicenseLookup
) -> SftLicenseDecision:
    """Review one registered source's card license and the licenses of its generating models."""
    evidence_url = huggingface_dataset_url(registration.hf_repo, registration.revision)
    verdict = license_verdict((registration.license,))
    findings = tuple(
        TeacherLicenseFinding(
            model_id=model_id,
            verdict=check.verdict,
            quote=check.quote,
            evidence_url=check.evidence_url,
        )
        for model_id in teacher_models
        for check in (teacher_licenses(model_id),)
    )
    claims = tuple(
        claim
        for claim in (
            _dataset_claim(registration.license, verdict, evidence_url),
            *(_teacher_claim(finding) for finding in findings),
        )
        if claim is not None
    )
    return SftLicenseDecision(
        review=SftLicenseReview(
            registry_source=registration.registry_source,
            declared_license=registration.license,
            disposition=SftLicenseDisposition.EXCLUDE if claims else SftLicenseDisposition.ADMIT,
            dataset_verdict=verdict,
            teacher_findings=findings,
        ),
        claims=claims,
    )


def sft_license_reviews(
    teacher_models: Mapping[str, tuple[str, ...]], teacher_licenses: TeacherLicenseLookup
) -> dict[str, SftLicenseDecision]:
    """Review every known SFT source, leaving the ones the registry has not registered unassessed."""
    registrations = all_sft_registrations()
    return {
        name: (
            SftLicenseDecision.unassessed(name)
            if name not in registrations
            else review_sft_license(
                registrations[name],
                teacher_models=teacher_models.get(name, ()),
                teacher_licenses=teacher_licenses,
            )
        )
        for name in all_sft_sources()
    }


class UnresolvedTeacherLicense(BaseModel):
    """The verdict for a generating model no model-license registry records.

    No registry is merged into this tree yet, so a declared teacher stays unresolved and
    doubt excludes the source. Binding ``check_model_license`` replaces this.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    verdict: LicenseCheckVerdict = LicenseCheckVerdict.ESCALATE
    quote: str = "No pinned model-license record establishes this generating model's output terms"
    evidence_url: str = MODEL_LICENSE_REGISTRY_ISSUE


def unresolved_teacher_license(model_id: str) -> TeacherLicenseCheck:
    """Report every generating model as unresolved until a model-license registry answers."""
    return UnresolvedTeacherLicense(model_id=model_id)
