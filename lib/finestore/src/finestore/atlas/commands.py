# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed write contracts. Transaction handlers are implemented after foundation review."""

from typing import ClassVar, Literal, Protocol
from uuid import UUID

from pydantic import Field

from finestore.atlas.decisions import DecisionFact, ReasonText
from finestore.atlas.dispatch import DispatchPlan
from finestore.atlas.evidence import EvidenceCandidate
from finestore.atlas.inputs import PopulationInput, SourceCandidate, SourceVersionInput, StageInput
from finestore.atlas.measurements import MeasurementCandidate
from finestore.atlas.types import (
    AdmissionState,
    CodeIdentity,
    CommandContext,
    CommandReceipt,
    ExpectedHead,
    Lease,
    Record,
    Sha256,
    VerifiedObject,
    Workflow,
)
from finestore.rl.curation import SourceUse
from finestore.rl.status_taxonomy import ExclusionReason


class StartWork(Record):
    command_name: ClassVar[str] = "start_work"
    context: CommandContext
    execution_id: UUID
    work_item_id: UUID
    workflow: Workflow
    source_id: UUID | None
    source_version_id: UUID | None
    intended_use: SourceUse | None
    candidate: SourceCandidate | None
    stage: StageInput
    dispatch: DispatchPlan
    expected_registration: ExpectedHead | None
    expected_lifecycle: ExpectedHead | None
    lease_duration: float = Field(gt=0)
    retry_budget: int = Field(ge=0)
    cost_budget_microunits: int = Field(ge=0)
    idempotency_key: str = Field(pattern=r".*\S.*")


class WorkStarted(Record):
    receipt: CommandReceipt
    execution_id: UUID
    run_id: UUID
    lease: Lease


class RegisterOutput(Record):
    command_name: ClassVar[str] = "register_output"
    context: CommandContext
    lease: Lease
    run_id: UUID
    stage_key: str = Field(min_length=1)
    role: str = Field(min_length=1)
    object: VerifiedObject
    group_artifact_id: UUID | None
    source_version: SourceVersionInput | None
    population: PopulationInput | None


class OutputRegistered(Record):
    receipt: CommandReceipt
    artifact_id: UUID
    registration_id: UUID


class StageOutput(Record):
    role: str = Field(min_length=1)
    registration_id: UUID


class StageEvidence(Record):
    role: str = Field(min_length=1)
    kind: Literal["evidence", "measurement"]
    id: UUID


class FinishStage(Record):
    command_name: ClassVar[str] = "finish_stage"
    context: CommandContext
    lease: Lease
    run: ExpectedHead
    stage_generation: int = Field(ge=1)
    supersedes_completion_id: UUID | None
    reuse_key: Sha256
    code: CodeIdentity
    outputs: tuple[StageOutput, ...]
    evidence: tuple[StageEvidence, ...]
    evidence_candidates: tuple[EvidenceCandidate, ...]
    completion_intent_id: UUID


class StageFinished(Record):
    receipt: CommandReceipt
    run_id: UUID
    artifact_ids: tuple[UUID, ...]


class RecordMeasurement(Record):
    command_name: ClassVar[str] = "record_measurement"
    context: CommandContext
    lease: Lease
    run_id: UUID
    result: MeasurementCandidate
    evidence_ids: tuple[UUID, ...]
    evidence_candidates: tuple[EvidenceCandidate, ...]
    expected_selection: ExpectedHead | None


class MeasurementRecorded(Record):
    receipt: CommandReceipt
    measurement_id: UUID
    selected: bool
    selection_reason: str


class OpenedClaim(Record):
    decision_id: UUID
    exclusion_reason: ExclusionReason
    repairable: bool
    reason_code: ReasonText
    reason_text: ReasonText
    evidence_measurement_ids: tuple[UUID, ...]


class ClaimClearance(Record):
    claim_id: UUID
    reason_code: ReasonText
    reason_text: ReasonText
    decision_id: UUID
    evidence_measurement_ids: tuple[UUID, ...] = Field(min_length=1)


class TransitionSource(Record):
    command_name: ClassVar[str] = "transition_source"
    context: CommandContext
    lease: Lease
    run_id: UUID
    evidence_candidates: tuple[EvidenceCandidate, ...]
    source_id: UUID
    source_version_id: UUID | None
    lifecycle: ExpectedHead
    selection: ExpectedHead | None
    target: AdmissionState
    decision_id: UUID
    admitted_population_id: UUID | None
    reason_code: ReasonText
    reason_text: ReasonText
    opened_claims: tuple[OpenedClaim, ...]
    cleared_claims: tuple[ClaimClearance, ...]
    evidence_measurement_ids: tuple[UUID, ...]


class SourceTransitioned(Record):
    receipt: CommandReceipt
    source_version_id: UUID | None
    lifecycle_revision: int
    selection_revision: int | None


class RecordDecision(Record):
    command_name: ClassVar[str] = "record_decision"
    context: CommandContext
    lease: Lease
    run_id: UUID
    evidence_candidates: tuple[EvidenceCandidate, ...]
    fact: DecisionFact


class DecisionRecorded(Record):
    receipt: CommandReceipt
    kind: Literal["decision", "definition_retirement", "claim_application"]
    fact_id: UUID
    source_version_id: UUID | None


class SealRelease(Record):
    command_name: ClassVar[str] = "seal_release"
    context: CommandContext
    lease: Lease
    release: ExpectedHead
    plan_definition_id: UUID
    plan_sha256: Sha256
    expected_authority_revision: int = Field(ge=0)
    code: CodeIdentity
    prepare_id: UUID
    backup_intent_id: UUID


class ReleaseSealed(Record):
    receipt: CommandReceipt
    release_id: UUID
    revision: int
    membership_sha256: Sha256


class PublishRelease(Record):
    command_name: ClassVar[str] = "publish_release"
    context: CommandContext
    lease: Lease
    release: ExpectedHead
    membership_sha256: Sha256
    expected_authority_revision: int = Field(ge=0)
    prepare_id: UUID
    backup_intent_id: UUID
    code: CodeIdentity


class ReleasePublished(Record):
    receipt: CommandReceipt
    release_id: UUID
    revision: int


type Command = (
    StartWork
    | RegisterOutput
    | FinishStage
    | RecordMeasurement
    | TransitionSource
    | RecordDecision
    | SealRelease
    | PublishRelease
)


class AtlasCommands(Protocol):
    """Versioned idempotent commands, scoped to an authenticated caller.

    Seal and publish are durable operations: prepare, backup, scratch validation,
    then an atomic finalize that rechecks live authority. Their command result is
    committed only at finalize; retries first reconcile persisted operation state.
    Other commands commit in one database transaction. Every command first
    reconciles open dispatch intents by scheduler correlation identity.

    Retrying an identical request ID returns the committed result. Reusing an ID
    with different bytes fails. Evidence and lease attestations supplied by a
    caller are checked against stored records, never trusted as authorization.
    """

    def start_work(self, command: StartWork) -> WorkStarted: ...

    def register_output(self, command: RegisterOutput) -> OutputRegistered:
        """Stage a verified candidate; it is not a published output yet."""
        ...

    def finish_stage(self, command: FinishStage) -> StageFinished:
        """Commit candidate outputs and completion together under the current fence."""
        ...

    def record_measurement(self, command: RecordMeasurement) -> MeasurementRecorded: ...

    def transition_source(self, command: TransitionSource) -> SourceTransitioned:
        """Clear proved claims and change lifecycle; promote selection only if requested."""
        ...

    def record_decision(self, command: RecordDecision) -> DecisionRecorded: ...

    def seal_release(self, command: SealRelease) -> ReleaseSealed: ...

    def publish_release(self, command: PublishRelease) -> ReleasePublished: ...
