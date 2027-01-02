# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior contracts for the SFT source license review: card terms and inherited teacher terms."""

import dataclasses

import pytest
from finestore.rl.curation import pinned_dataset_url
from finestore.rl.licenses import LicenseCheckVerdict
from finestore.rl.status_taxonomy import ExclusionReason
from marin.datakit.sft_license import (
    SftLicenseDecision,
    SftLicenseDisposition,
    SftLicenseReview,
    review_sft_license,
    sft_license_reviews,
    unresolved_teacher_license,
)
from marin.datakit.sft_sources import SFT_TEACHER_MODELS, SftRegistration, all_sft_registrations, all_sft_sources
from pydantic import ValidationError

LICENSED_SOURCE = "matlab-questions-answers"


def registration(**updates) -> SftRegistration:
    """One registered source, with the fields a review reads overridden."""
    return dataclasses.replace(all_sft_registrations()[LICENSED_SOURCE], **updates)


@dataclasses.dataclass(frozen=True)
class RecordedTeacher:
    """A generating model's license as a model-license registry reports it."""

    verdict: LicenseCheckVerdict
    quote: str = "The output terms permit training other models"
    evidence_url: str = "https://huggingface.co/example/teacher/raw/main/LICENSE"


@pytest.mark.parametrize(
    ("card_license", "disposition", "reason"),
    [
        ("Apache-2.0", SftLicenseDisposition.ADMIT, None),
        ("cc-by-4.0", SftLicenseDisposition.ADMIT, None),
        ("other", SftLicenseDisposition.EXCLUDE, ExclusionReason.LICENSE_NOT_ESTABLISHED),
        ("unknown", SftLicenseDisposition.EXCLUDE, ExclusionReason.LICENSE_NOT_ESTABLISHED),
        ("cc-by-nc-4.0", SftLicenseDisposition.EXCLUDE, ExclusionReason.LICENSE_BAN),
    ],
)
def test_the_pinned_card_license_decides_admission(card_license, disposition, reason):
    """An unestablished or non-permissive card license excludes the source at its pin."""
    source = registration(license=card_license)
    decision = review_sft_license(source, teacher_models=(), teacher_licenses=unresolved_teacher_license)
    assert decision.review.disposition is disposition
    assert decision.admitted is (disposition is SftLicenseDisposition.ADMIT)
    assert [claim.reason for claim in decision.claims] == ([reason] if reason else [])
    for claim in decision.claims:
        assert claim.evidence.uri == pinned_dataset_url(source.hf_repo, source.revision)
        assert card_license in claim.evidence.message


def test_an_unresolved_teacher_excludes_the_source():
    """Doubt about a trace-generating teacher bans the source, even under a permissive card."""
    decision = review_sft_license(
        registration(license="Apache-2.0"),
        teacher_models=("unregistered-teacher",),
        teacher_licenses=unresolved_teacher_license,
    )
    assert decision.review.disposition is SftLicenseDisposition.EXCLUDE
    assert [finding.verdict for finding in decision.review.teacher_findings] == [LicenseCheckVerdict.ESCALATE]
    assert [claim.reason for claim in decision.claims] == [ExclusionReason.LICENSE_NOT_ESTABLISHED]
    assert "unregistered-teacher" in decision.claims[0].evidence.message
    assert decision.claims[0].evidence.uri == decision.review.teacher_findings[0].evidence_url


def test_a_permissive_teacher_leaves_the_source_admissible():
    decision = review_sft_license(
        registration(license="Apache-2.0"),
        teacher_models=("permissive-teacher",),
        teacher_licenses=lambda model_id: RecordedTeacher(LicenseCheckVerdict.PASS),
    )
    assert decision.admitted
    assert decision.claims == ()
    assert [finding.model_id for finding in decision.review.teacher_findings] == ["permissive-teacher"]


@pytest.mark.parametrize(
    ("verdict", "reason"),
    [
        (LicenseCheckVerdict.ESCALATE, ExclusionReason.LICENSE_NOT_ESTABLISHED),
        (LicenseCheckVerdict.FAIL, ExclusionReason.LICENSE_BAN),
    ],
)
def test_one_unclear_teacher_bans_the_source_beside_a_permissive_one(verdict, reason):
    """Every generating model is checked, and the worst recorded verdict decides the source."""
    teachers = {"clear-teacher": RecordedTeacher(LicenseCheckVerdict.PASS), "mixed-teacher": RecordedTeacher(verdict)}
    decision = review_sft_license(
        registration(license="Apache-2.0"),
        teacher_models=tuple(teachers),
        teacher_licenses=lambda model_id: teachers[model_id],
    )
    assert decision.review.disposition is SftLicenseDisposition.EXCLUDE
    assert [claim.reason for claim in decision.claims] == [reason]
    assert "mixed-teacher" in decision.claims[0].evidence.message


def test_the_review_covers_every_known_sft_source_and_assesses_every_registered_one():
    """Discovery and licensing read one registry: all sources are reviewed, only registered ones decided."""
    decisions = sft_license_reviews(SFT_TEACHER_MODELS, unresolved_teacher_license)
    assert set(decisions) == set(all_sft_sources())
    assessed = {
        name
        for name, decision in decisions.items()
        if decision.review.disposition is not SftLicenseDisposition.UNASSESSED
    }
    assert assessed == set(all_sft_registrations())
    assert all(decisions[name].admitted for name in all_sft_registrations())
    for name, decision in decisions.items():
        if name not in assessed:
            assert decision.claims == () and decision.review.dataset_verdict is None and not decision.admitted


def test_a_decision_excludes_a_source_only_with_the_claim_that_blocks_it():
    """A blocked source carries its claim and nothing admits it without that claim."""
    decision = review_sft_license(
        registration(license="other"), teacher_models=(), teacher_licenses=unresolved_teacher_license
    )
    assert not decision.admitted and decision.claims
    with pytest.raises(ValueError, match="excluded source records the claims that block it"):
        SftLicenseDecision(review=decision.review)
    with pytest.raises(ValueError, match="Only an excluded source carries claims"):
        SftLicenseDecision(review=SftLicenseDecision.unassessed("unregistered").review, claims=decision.claims)
    unassessed = SftLicenseDecision.unassessed("unregistered").review
    with pytest.raises(ValidationError, match="unassessed source has no card license"):
        SftLicenseReview.model_validate({**unassessed.model_dump(mode="json"), "declared_license": "MIT"})
