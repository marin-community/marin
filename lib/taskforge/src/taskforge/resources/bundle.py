# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resources supplied to each pipeline stage."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from shellbox.context import ShellboxContext
from verifyit.modes.grade_judge import ScoreRetryFormat

from taskforge.resources.clock import Clock
from taskforge.resources.env import EnvFactory
from taskforge.resources.grading import GradingResource
from taskforge.resources.ids import Ids
from taskforge.resources.inference import InferenceClient
from taskforge.resources.rollouts import RolloutResource
from taskforge.resources.verifier import RoundVerifier
from taskforge.resources.web import WebClient


@dataclass(frozen=True, slots=True)
class Resources:
    envs: EnvFactory
    inference: InferenceClient
    rollouts: RolloutResource
    grading: GradingResource
    clock: Clock
    ids: Ids
    machines: ShellboxContext
    web: WebClient
    role_inference: Mapping[str, InferenceClient] = field(default_factory=dict)

    verifiers: RoundVerifier | None = None
    judge_score_retry_format: ScoreRetryFormat = ScoreRetryFormat.TEXT

    async def close_round(self) -> None:
        if self.verifiers is not None:
            await self.verifiers.close()

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_inference", MappingProxyType(dict(self.role_inference)))

    def inference_for(self, role: str) -> InferenceClient:
        return self.role_inference.get(role, self.inference)
