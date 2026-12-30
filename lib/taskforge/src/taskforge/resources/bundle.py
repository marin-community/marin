# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resources supplied to each pipeline stage."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from shellbox.context import ShellboxContext

from taskforge.resources.clock import Clock
from taskforge.resources.env import EnvFactory
from taskforge.resources.grading import GradingResource
from taskforge.resources.ids import Ids
from taskforge.resources.inference import InferenceClient
from taskforge.resources.rollouts import RolloutResource
from taskforge.resources.sandbox.pool import EnvMachinePool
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
    env_pool: EnvMachinePool | None = None

    async def close_round(self) -> None:
        if self.verifiers is not None:
            await self.verifiers.close()

    async def close(self) -> None:
        try:
            if self.verifiers is not None:
                await self.verifiers.shutdown()
        finally:
            if self.env_pool is not None:
                await self.env_pool.close()

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_inference", MappingProxyType(dict(self.role_inference)))

    def inference_for(self, role: str) -> InferenceClient:
        return self.role_inference.get(role, self.inference)
