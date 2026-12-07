# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed measurement payloads; observations are typed database rows."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from finestore.atlas.evidence import (
    BackendProbe,
    CensusCount,
    CurriculumMatch,
    DedupTask,
    DifficultyScore,
    DriftObservation,
    EvidenceImport,
    LexicalMatch,
    LexicalSummary,
    OracleObservation,
    OverlapMatch,
    QualityObservation,
)
from finestore.atlas.types import Outcome, Record
from finestore.rl.curation import Verdict


class Census(Record):
    kind: Literal["census"]
    population_id: UUID
    assessed_count: int | None
    counts: tuple[CensusCount, ...]


class Dedup(Record):
    kind: Literal["dedup"]
    input_population_id: UUID
    retained_population_id: UUID | None
    drops: tuple[DedupTask, ...]


class Overlap(Record):
    kind: Literal["overlap"]
    left_population_id: UUID
    right_population_id: UUID
    sample_count: int | None
    match_count: int | None
    matches: tuple[OverlapMatch, ...]


class OracleControlCount(Record):
    control: Literal["oracle", "noop"]
    checked_count: int
    expected_count: int
    infra_count: int
    unavailable_count: int
    inapplicable_count: int


class OracleControl(Record):
    kind: Literal["oracle_control"]
    population_id: UUID
    grader_definition_id: UUID
    controls: tuple[OracleControlCount, ...]
    observations: tuple[OracleObservation, ...]


class Contamination(Record):
    kind: Literal["contamination"]
    input_population_id: UUID
    retained_population_id: UUID | None
    summaries: tuple[LexicalSummary, ...]
    matches: tuple[LexicalMatch, ...]
    evaluation_corpus_artifact_id: UUID


class QualityReview(Record):
    kind: Literal["qc"]
    population_id: UUID
    reviewer_definition_id: UUID
    rubric_definition_id: UUID
    qualification_measurement_id: UUID | None
    scope: Literal["canary", "QUICK", "SAMPLE", "FULL"]
    attempted_count: int | None
    returned_count: int | None
    conclusive_count: int | None
    quality_result: Verdict | None
    qualification_passed: bool | None
    observations: tuple[QualityObservation, ...]


class Difficulty(Record):
    kind: Literal["difficulty"]
    population_id: UUID
    solver_definition_id: UUID
    judge_definition_id: UUID | None
    grader_definition_id: UUID
    attempted_count: int | None
    scored_count: int | None
    solved_count: int | None
    trials_artifact_id: UUID | None
    scores: tuple[DifficultyScore, ...]


class Curriculum(Record):
    kind: Literal["curriculum"]
    population_id: UUID
    taxonomy_definition_id: UUID
    embedding_definition_id: UUID
    matches: tuple[CurriculumMatch, ...]


class BackendQualification(Record):
    kind: Literal["backend_qualification"]
    population_id: UUID
    backend_definition_id: UUID
    role: Literal["agent", "oracle", "verifier"]
    support: Literal["supported", "unsupported", "unassessed", "inapplicable"]
    probes: tuple[BackendProbe, ...]


class DriftCheck(Record):
    kind: Literal["drift_check"]
    source_version_id: UUID
    baseline_measurement_id: UUID
    observed_definition_id: UUID
    changed: bool | None
    observations: tuple[DriftObservation, ...]


MeasurementPayload = Annotated[
    Census
    | Dedup
    | Overlap
    | OracleControl
    | Contamination
    | QualityReview
    | Difficulty
    | Curriculum
    | BackendQualification
    | DriftCheck,
    Field(discriminator="kind"),
]


class MeasurementCandidate(Record):
    id: UUID
    protocol_definition_id: UUID
    outcome: Outcome
    reason_code: str | None
    verified: bool
    verification_event_id: UUID | None
    import_provenance: EvidenceImport | None
    supersedes_id: UUID | None
    payload: MeasurementPayload

    @model_validator(mode="after")
    def reason_for_missing_measurement(self) -> "MeasurementCandidate":
        if self.outcome is not Outcome.MEASURED and not self.reason_code:
            raise ValueError("non-measured outcomes require a reason")
        return self
