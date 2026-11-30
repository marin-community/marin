# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared resource bundle and wall-clock effect."""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from shellbox.machine import MachineFactory

from taskforge.effects.events import Event, Fingerprint, ReplayPolicy
from taskforge.resources.decision_model import DecisionModel
from taskforge.resources.env import EnvFactory
from taskforge.resources.grading import GradingResource
from taskforge.resources.inference import InferenceClient
from taskforge.resources.rollouts import RolloutResource
from taskforge.resources.verifier import RoundVerifier
from taskforge.resources.web import WebClient


@dataclass(frozen=True, slots=True)
class Now(Event[float]):
    """Recorded wall-clock read keyed by call site."""

    kind = "clock.now"
    key: str


@dataclass(frozen=True, slots=True)
class Clock:
    source: Callable[[], float] = time.time

    def fingerprint(self) -> Fingerprint:
        return Fingerprint("clock", "wall-time-v1", ReplayPolicy.CACHE)


async def now(_event: Now, resource: Clock) -> float:
    return resource.source()


@dataclass(frozen=True, slots=True)
class Resources:
    """All external resources supplied to pipeline stages."""

    envs: EnvFactory
    inference: InferenceClient
    rollouts: RolloutResource
    grading: GradingResource
    clock: Clock
    factories: Mapping[str, MachineFactory]
    web: WebClient
    role_inference: Mapping[str, InferenceClient] = field(default_factory=dict)
    verifiers: RoundVerifier | None = None
    decision_model: DecisionModel | None = None

    async def close_round(self) -> None:
        if self.verifiers is not None:
            await self.verifiers.close()

    def inference_for(self, role: str) -> InferenceClient:
        return self.role_inference.get(role, self.inference)
