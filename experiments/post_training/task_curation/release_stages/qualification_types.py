# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CURRENT executable identity bound to its immutable qualification evidence."""

from typing import Literal

from finestore.rl.curation import ActorCensusInput
from pydantic import BaseModel, ConfigDict, Field

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.runtime_closure import RuntimeClosureDelta


class FrozenDigestReplay(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-original-plan-order-digests-v1"] = "atlas-original-plan-order-digests-v1"
    plan: ArtifactRef
    source_id: str
    old_definition_sha256: str
    current_definition_sha256: str


class PhysicalEmitScope(BaseModel):
    """Script identity through the unconditional emit-task return, for physical pairs only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-physical-emit-task-scope-v1"] = "atlas-physical-emit-task-scope-v1"
    qualified_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    current_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExecutedPhysicalProof(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    comparison: ArtifactRef
    probe: ArtifactRef
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    code: ArtifactRef
    execution_job: str = Field(min_length=1)
    task_ids: tuple[str, ...] = Field(min_length=1)
    scripts_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    current_scripts_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    emit_scope: PhysicalEmitScope | None = None

    @property
    def unchanged(self) -> bool:
        return self.scripts_sha256 == self.current_scripts_sha256 or (
            self.emit_scope is not None and self.emit_scope.qualified_sha256 == self.emit_scope.current_sha256
        )


class QualificationFreshness(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-executable-freshness-v1"] = "atlas-executable-freshness-v1"
    qualification_index: ArtifactRef
    qualification_catalog: ArtifactRef | None = None
    comparison: ArtifactRef
    current_input: ActorCensusInput
    qualified_revision: str
    current_revision: str
    qualified_executable_sha256: str
    current_executable_sha256: str
    frozen_digest_replay: FrozenDigestReplay | None = None
    physical_proofs: tuple[ExecutedPhysicalProof, ...] = ()
    runtime_dependencies: RuntimeClosureDelta | None = None

    @property
    def authority(self) -> ArtifactRef:
        return self.qualification_catalog or self.qualification_index

    @property
    def unchanged(self) -> bool:
        return (
            self.qualified_executable_sha256 == self.current_executable_sha256
            and all(proof.unchanged for proof in self.physical_proofs)
            and (self.runtime_dependencies is None or self.runtime_dependencies.unchanged)
        )
