# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed policy facts; lifecycle transitions use their own command."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, Field

from finestore.atlas.types import Record
from finestore.rl.curation import SourceUse
from finestore.rl.status_taxonomy import DataRestriction

ReasonText = Annotated[str, Field(pattern=r".*\S.*")]
EvidenceDestination = Literal["private_hf", "incompatible", "unresolved"]


class LicenseDecision(Record):
    kind: Literal["license"]
    intended_use: SourceUse
    permission: Literal["approved", "banned", "unresolved"]
    resolver_definition_id: UUID


class PrivacyDecision(Record):
    kind: Literal["privacy"]
    restriction: DataRestriction
    evidence_destination: EvidenceDestination
    applies_to_history: bool


class WaiverDecision(Record):
    kind: Literal["waiver"]
    waived_requirement: ReasonText
    intended_use: SourceUse | None
    effective_at: AwareDatetime
    expires_at: AwareDatetime | None
    expires_on_release_id: UUID | None


class InclusionObligation(Record):
    kind: Literal["inclusion_obligation"]
    release_id: UUID | None
    release_policy_id: UUID | None


class FrozenVersionAuthorization(Record):
    kind: Literal["frozen_version_authorization"]
    source_version_id: UUID
    release_id: UUID
    expires_at: AwareDatetime


class RepairOutcome(Record):
    kind: Literal["repair_outcome"]
    original_version_id: UUID
    repaired_version_id: UUID
    work_item_id: UUID


class CorrectionDecision(Record):
    kind: Literal["correction"]
    corrected_decision_id: UUID


SourceDecisionPayload = Annotated[
    LicenseDecision
    | PrivacyDecision
    | WaiverDecision
    | InclusionObligation
    | FrozenVersionAuthorization
    | RepairOutcome
    | CorrectionDecision,
    Field(discriminator="kind"),
]


class DecisionCitation(Record):
    measurement_id: UUID
    role: ReasonText


class DecisionEvidence(Record):
    evidence_id: UUID
    role: ReasonText


class SourceDecision(Record):
    kind: Literal["source_decision"]
    id: UUID
    source_id: UUID
    source_version_id: UUID | None
    supersedes_id: UUID | None
    reason_code: ReasonText
    reason_text: ReasonText
    citations: tuple[DecisionCitation, ...]
    evidence: tuple[DecisionEvidence, ...]
    payload: SourceDecisionPayload


class DefinitionRetirement(Record):
    kind: Literal["definition_retirement"]
    definition_id: UUID
    reason_code: ReasonText
    reason_text: ReasonText


class ClaimApplication(Record):
    kind: Literal["claim_application"]
    claim_id: UUID
    source_version_id: UUID
    inherited_from_version_id: UUID | None


DecisionFact = Annotated[SourceDecision | DefinitionRetirement | ClaimApplication, Field(discriminator="kind")]
