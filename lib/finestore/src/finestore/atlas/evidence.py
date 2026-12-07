# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decision evidence stays in PostgreSQL; only raw transcripts reference payloads."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field

from finestore.atlas.decisions import EvidenceDestination
from finestore.atlas.types import Record, Sha256
from finestore.rl.curation import Confidence, JudgmentStatus, ReferenceStatus, Verdict
from finestore.rl.status_taxonomy import DataRestriction


class EvidenceImport(Record):
    source_uri: str
    source_sha256: Sha256
    imported_by_run_id: UUID


class CensusCount(Record):
    dimension: str
    value: str
    count: int


class DedupTask(Record):
    ordinal: int
    retained_ordinal: int
    task_id: str
    retained_task_id: str
    match_sha256: Sha256


class OverlapMatch(Record):
    left_task_id: str
    right_task_id: str
    match_kind: str
    score: float


class OracleObservation(Record):
    task_id: str
    control: Literal["oracle", "noop"]
    outcome: Literal["pass", "fail", "infra", "unavailable", "inapplicable"]
    reward: float | None
    reason_code: str
    explanation: str
    transcript_artifact_id: UUID | None


class LexicalSummary(Record):
    corpus: str
    assessed_count: int
    matched_count: int
    retained_count: int
    threshold: float


class LexicalMatch(Record):
    task_id: str
    corpus: str
    evaluation_task_id: str
    score: float
    excluded: bool


class QualityIssue(Record):
    issue_code: str
    explanation: str


class QualityObservation(Record):
    task_id: str
    verdict: Verdict
    response_status: Literal["returned", "dropped", "timeout", "rejected", "unavailable"]
    status: JudgmentStatus
    confidence: Confidence | None
    reference_status: ReferenceStatus | None
    conclusive: bool
    explanation: str
    response_sha256: Sha256 | None
    input_tokens: int | None
    output_tokens: int | None
    issues: tuple[QualityIssue, ...]


class DifficultyScore(Record):
    task_id: str
    solver_definition_id: UUID
    trial: int
    outcome: Literal["scored", "infra", "unavailable", "failed"]
    score: float | None
    solved: bool | None
    explanation: str
    transcript_artifact_id: UUID | None


class CurriculumMatch(Record):
    task_id: str
    taxonomy_node: str
    score: float


class BackendProbe(Record):
    probe: str
    outcome: Literal["pass", "fail", "infra", "unavailable"]
    observed: str
    expected: str


class DriftObservation(Record):
    component: str
    baseline_sha256: Sha256
    observed_sha256: Sha256 | None
    reason_code: str
    explanation: str


class ReceiptOutput(Record):
    role: str
    artifact_id: UUID


class ReceiptEvidence(Record):
    kind: Literal["receipt"]
    contract_id: UUID
    stage_key: str
    input_sha256: Sha256
    output_sha256: Sha256
    producer_revision: str
    verified: bool
    outputs: tuple[ReceiptOutput, ...]


class LicenseEvidence(Record):
    kind: Literal["license"]
    source_id: UUID
    license_identifier: str
    license_text: str
    license_sha256: Sha256
    upstream_uri: str
    upstream_revision: str | None
    permission: Literal["approved", "banned", "unresolved"]
    explanation: str


class PrivacyEvidence(Record):
    kind: Literal["privacy"]
    source_id: UUID
    restriction: DataRestriction
    evidence_destination: EvidenceDestination
    restriction_basis: str
    upstream_uri: str | None
    applies_to_history: bool


class ExclusionEvidence(Record):
    kind: Literal["exclusion"]
    source_id: UUID
    source_version_id: UUID | None
    reason_code: str
    claim_text: str
    observed_behavior: str
    expected_behavior: str


EvidencePayload = Annotated[
    ReceiptEvidence | LicenseEvidence | PrivacyEvidence | ExclusionEvidence,
    Field(discriminator="kind"),
]


class EvidenceCandidate(Record):
    id: UUID
    import_provenance: EvidenceImport | None
    payload: EvidencePayload
