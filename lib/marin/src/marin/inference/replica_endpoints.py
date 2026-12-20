# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-replica serving endpoints and rollout-side endpoint distribution.

A single brokered endpoint saturates long before the model does: in the OpenEnv
Phase 2 bring-up, about 900 rollout clients against one broker left individual
replicas at 0-3 running sequences. Starting one brokered service per replica and
distributing clients across those endpoints restored 16/16 running sequences per
replica and ~15k output tokens/s.

The helpers here are model-agnostic: they name the per-replica endpoints, size
the rollout worker pool from the decode slots, and round-robin clients over the
resolved URLs.

Decode slots are ``replicas * max_num_seqs``. Episodes spend time in tool and
environment execution between model turns, so the client pool must be
oversubscribed relative to the slots; a factor of four to six keeps the slots
busy for agentic rollouts.
"""

import dataclasses
from collections.abc import Sequence


def decode_slots(replicas: int, max_num_seqs: int) -> int:
    """Total concurrent decode slots across independent replicas."""
    if replicas < 1:
        raise ValueError("replicas must be positive")
    if max_num_seqs < 1:
        raise ValueError("max_num_seqs must be positive")
    return replicas * max_num_seqs


def recommended_workers(replicas: int, max_num_seqs: int, oversubscription: float = 5.0) -> int:
    """Rollout worker count that keeps every decode slot busy.

    ``oversubscription`` is workers per decode slot. Agentic episodes alternate
    model turns with tool execution, so values below about four leave slots idle.
    """
    if oversubscription <= 0:
        raise ValueError("oversubscription must be positive")
    return max(1, round(decode_slots(replicas, max_num_seqs) * oversubscription))


@dataclasses.dataclass(frozen=True)
class ReplicaEndpointPlan:
    """Endpoint names for a model served as independent replicas."""

    base_endpoint: str
    replicas: int

    def __post_init__(self) -> None:
        if self.replicas < 1:
            raise ValueError("replicas must be positive")
        if not self.base_endpoint.startswith("/"):
            raise ValueError("base_endpoint must start with '/'")

    def endpoint_name(self, index: int) -> str:
        if not 0 <= index < self.replicas:
            raise IndexError(f"replica index {index} outside 0..{self.replicas - 1}")
        return f"{self.base_endpoint}-r{index}"

    @property
    def endpoint_names(self) -> tuple[str, ...]:
        return tuple(self.endpoint_name(index) for index in range(self.replicas))


def replica_service_configs(service, replicas: int):
    """Split one multi-instance service config into per-replica 1-instance configs.

    Each config keeps the model, engine, placement, and broker settings but gets
    a distinct endpoint and one instance, so each replica owns its broker and
    admits a few dozen clients instead of the whole rollout pool.
    """

    plan = ReplicaEndpointPlan(service.endpoint_name, replicas)
    return tuple(
        dataclasses.replace(service, instances=1, endpoint_name=plan.endpoint_name(index)) for index in range(replicas)
    )


@dataclasses.dataclass(frozen=True)
class RoundRobinEndpoints:
    """Assign rollout workers to replica endpoints by index."""

    base_urls: Sequence[str]

    def __post_init__(self) -> None:
        if not self.base_urls:
            raise ValueError("at least one base URL is required")
        object.__setattr__(self, "base_urls", tuple(self.base_urls))
        for url in self.base_urls:
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"invalid endpoint URL {url!r}")

    def url_for(self, worker_index: int) -> str:
        if worker_index < 0:
            raise ValueError("worker_index must be non-negative")
        return self.base_urls[worker_index % len(self.base_urls)]

    def urls_for(self, worker_count: int) -> tuple[str, ...]:
        if worker_count < 1:
            raise ValueError("worker_count must be positive")
        return tuple(self.url_for(index) for index in range(worker_count))
