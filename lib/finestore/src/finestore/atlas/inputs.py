# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Immutable source, population and stage input descriptions."""

from typing import Literal
from uuid import UUID

from pydantic import Field

from finestore.atlas.types import CodeIdentity, Record, Sha256
from finestore.rl.curation import SourceUse


class SourceCandidate(Record):
    id: UUID
    canonical_id: str = Field(min_length=1)
    display_name: str
    upstream_url: str
    publisher: str | None


class DefinitionBinding(Record):
    role: Literal["converter", "grader", "environment_image", "output_contract"]
    definition_id: UUID


class SourceFileInput(Record):
    path: str
    sha256: Sha256
    bytes: int = Field(ge=0)
    payload_artifact_id: UUID | None


class SourceVersionInput(Record):
    id: UUID
    source_id: UUID
    intended_use: SourceUse
    upstream_repository: str
    full_revision: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    identity_sha256: Sha256
    files_manifest_sha256: Sha256
    files: tuple[SourceFileInput, ...]
    derived_from_version_id: UUID | None
    definitions: tuple[DefinitionBinding, ...]


class TaskIndexInput(Record):
    task_id: Sha256
    identity_definition_id: UUID
    task_version: Sha256
    payload_artifact_id: UUID
    payload_row: int = Field(ge=0)
    task_type: str | None
    grader_definition_id: UUID | None


class TaskOccurrenceInput(Record):
    ordinal: int = Field(ge=0)
    task_id: Sha256
    upstream_task_id: str
    source_row: str | None
    task_version: Sha256
    payload_artifact_id: UUID
    payload_row: int = Field(ge=0)


class PopulationInput(Record):
    id: UUID
    source_version_id: UUID
    role: Literal[
        "raw",
        "converted",
        "normalized",
        "unique",
        "retained",
        "admitted",
        "sample_panel",
        "full_review",
        "difficulty_cohort",
    ]
    task_count: int = Field(ge=0)
    tasks: tuple[TaskIndexInput, ...]
    occurrences: tuple[TaskOccurrenceInput, ...]
    membership_digest: Sha256
    membership_artifact_id: UUID
    parent_population_id: UUID | None
    selection_definition_id: UUID | None


class RunBinding(Record):
    role: str = Field(min_length=1)
    kind: Literal["source_version", "population", "artifact", "definition", "measurement", "evidence"]
    id: UUID
    digest: Sha256


class StageInput(Record):
    run_id: UUID
    stage_key: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    code: CodeIdentity
    reuse_key: Sha256
    output_contract_id: UUID
    bindings: tuple[RunBinding, ...]
