# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact task and public-text identity when a ruling removes passing rows."""

import hashlib
import json
from collections.abc import Callable
from typing import Literal

from finestore.rl.curation import ActorCensusInput, ContentEvidenceReference, RuledTaskExclusion
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.registry import RegistryReference
from infra.marina.apps.rl_data_catalog.server.source_counts import SourceCountEvidence

MAX_SUBSET_EVIDENCE_BYTES = 64 * 1024 * 1024


class RetainedTaskIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    serialized_task_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    task_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    public_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RuledSubsetProof(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-ruled-byte-preserving-subset-v1"] = "atlas-ruled-byte-preserving-subset-v1"
    source_id: str
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    execution_job: str
    parent_receipt: RegistryReference
    parent_qualification: ContentEvidenceReference
    original_input: ActorCensusInput
    current_input: ActorCensusInput
    original_tasks: ContentEvidenceReference
    current_tasks: ContentEvidenceReference
    original: tuple[RetainedTaskIdentity, ...]
    retained: tuple[RetainedTaskIdentity, ...]
    exclusions: tuple[RuledTaskExclusion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def exact_subset(self):
        original = {task.task_id: task for task in self.original}
        retained = {task.task_id: task for task in self.retained}
        excluded = {entry.task_id for entry in self.exclusions}
        if any(entry.reason != "environment-build-failed" for entry in self.exclusions):
            raise ValueError("This subset path only implements ruled environment-build-failed exclusions")
        if len(original) != len(self.original) or len(retained) != len(self.retained):
            raise ValueError("A ruled subset repeats a task identity")
        if len(excluded) != len(self.exclusions) or not excluded.issubset(original):
            raise ValueError("A ruled subset must remove distinct known tasks")
        if set(retained) != original.keys() - excluded or any(original[key] != task for key, task in retained.items()):
            raise ValueError("A ruled subset changed a retained task, runtime or public text")
        if (len(original), len(retained)) != (
            self.original_input.measured_tasks,
            self.current_input.measured_tasks,
        ):
            raise ValueError("A ruled subset does not conserve its two census populations")
        if self.current_input.dataset_id == self.original_input.dataset_id and (
            self.current_input.dataset_revision == self.original_input.dataset_revision
        ):
            raise ValueError("A ruled subset requires a new selected dataset pin")
        if (self.current_input.converter_revision, self.current_input.converter_version) != (
            self.original_input.converter_revision,
            self.original_input.converter_version,
        ):
            raise ValueError("A byte-preserving subset cannot assert a new converter qualification")
        return self


class RuledSubsetBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    parent_receipt: RegistryReference
    parent_qualification: ContentEvidenceReference
    proof: ContentEvidenceReference
    counts: ContentEvidenceReference
    count_evidence: SourceCountEvidence


def evidence_document(reference: ContentEvidenceReference) -> dict:
    """Verify a bounded receipt document before decoding it."""
    with StoragePath(reference.uri).open("rb") as stream:
        raw = stream.read(MAX_SUBSET_EVIDENCE_BYTES + 1)
    if len(raw) > MAX_SUBSET_EVIDENCE_BYTES:
        raise ValueError("Ruled subset evidence exceeds its bounded metadata read")
    if hashlib.sha256(raw).hexdigest() != reference.sha256:
        raise ValueError(f"Ruled subset evidence bytes changed: {reference.uri}")
    return json.loads(raw)


def verified_subset(
    binding: RuledSubsetBinding,
    *,
    source_id: str,
    current_input: ActorCensusInput,
    current_tasks: ContentEvidenceReference,
    reader: Callable[[ContentEvidenceReference], dict] = evidence_document,
) -> RuledSubsetProof:
    """Require the exact source, current payload and immutable parent references."""
    proof = RuledSubsetProof.model_validate(reader(binding.proof))
    if (
        proof.source_id != source_id
        or proof.current_input != current_input
        or proof.current_tasks != current_tasks
        or proof.parent_receipt != binding.parent_receipt
        or proof.parent_qualification != binding.parent_qualification
    ):
        raise ValueError("Ruled subset proof belongs to another source, input, payload or parent")
    return proof
