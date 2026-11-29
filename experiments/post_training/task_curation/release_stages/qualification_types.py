# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CURRENT executable identity bound to its immutable qualification evidence."""

from typing import Literal

from finestore.rl.curation import ActorCensusInput
from pydantic import BaseModel, ConfigDict

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef


class FrozenDigestReplay(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-original-plan-order-digests-v1"] = "atlas-original-plan-order-digests-v1"
    plan: ArtifactRef
    source_id: str
    old_definition_sha256: str
    current_definition_sha256: str


class QualificationFreshness(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-executable-freshness-v1"] = "atlas-executable-freshness-v1"
    qualification_index: ArtifactRef
    comparison: ArtifactRef
    current_input: ActorCensusInput
    qualified_revision: str
    current_revision: str
    qualified_executable_sha256: str
    current_executable_sha256: str
    frozen_digest_replay: FrozenDigestReplay | None = None

    @property
    def unchanged(self) -> bool:
        return self.qualified_executable_sha256 == self.current_executable_sha256
