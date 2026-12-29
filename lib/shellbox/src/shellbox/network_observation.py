# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attempt-scoped evidence for a sandbox's measured network state."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from enum import StrEnum

from rigging import telemetry
from rigging.telemetry.serialization import EventBody


class NetworkState(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class NetworkObservation:
    requested: NetworkState
    observed: NetworkState
    runner_id: str
    sandbox_id: str
    phase: str


_current_attempt: ContextVar[tuple[str, list[NetworkObservation]] | None] = ContextVar(
    "sandbox_network_observation", default=None
)


@contextmanager
def capture_network_observations(attempt_id: str) -> Iterator[list[NetworkObservation]]:
    """Collect observations from the environment and verifier for one attempt."""
    observations: list[NetworkObservation] = []
    token = _current_attempt.set((attempt_id, observations))
    try:
        yield observations
    finally:
        _current_attempt.reset(token)


def record_network_observation(observation: NetworkObservation) -> None:
    """Retain a measurement even if an attempt is interrupted before packing."""
    scope = _current_attempt.get()
    event = asdict(observation)
    if scope is not None:
        attempt_id, observations = scope
        observations.append(observation)
        event["attempt_id"] = attempt_id
    telemetry.event("sandbox_network_observed", EventBody(event))
