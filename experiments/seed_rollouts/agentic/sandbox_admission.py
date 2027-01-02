# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Price bounded groups of canonical rollout keys using their Daytona requests."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import accumulate

from marin.rollouts.shard_queue import QueueEntry
from marin.rollouts.shards import ShardRow, daytona_episode_defaults, read_seed_rows, seed_task_spec
from shellbox.backends.daytona.snapshot import snapshot_resources
from taskcompendium.models import TaskSpec


@dataclass(frozen=True)
class SandboxBudget:
    cpu: float = 0
    memory_gib: float = 0
    disk_gib: float = 0

    def __add__(self, other: "SandboxBudget") -> "SandboxBudget":
        return SandboxBudget(self.cpu + other.cpu, self.memory_gib + other.memory_gib, self.disk_gib + other.disk_gib)

    def __sub__(self, other: "SandboxBudget") -> "SandboxBudget":
        return SandboxBudget(self.cpu - other.cpu, self.memory_gib - other.memory_gib, self.disk_gib - other.disk_gib)

    def __mul__(self, count: int) -> "SandboxBudget":
        return SandboxBudget(self.cpu * count, self.memory_gib * count, self.disk_gib * count)

    def nonnegative(self) -> "SandboxBudget":
        return SandboxBudget(max(0, self.cpu), max(0, self.memory_gib), max(0, self.disk_gib))

    def fits(self, available: "SandboxBudget") -> bool:
        return (
            self.cpu <= available.cpu and self.memory_gib <= available.memory_gib and self.disk_gib <= available.disk_gib
        )


@dataclass(frozen=True)
class SizedShardWindow:
    shard_ids: tuple[str, ...]
    by_concurrency: tuple[SandboxBudget, ...]

    def budget(self, width: int) -> SandboxBudget:
        return self.by_concurrency[min(width, len(self.by_concurrency) - 1)]

    def slots(self, available: SandboxBudget, width: int) -> int:
        return max((count for count in range(1, width + 1) if self.budget(count).fits(available)), default=0)


def concurrency_budgets(costs: Iterable[SandboxBudget], width: int) -> tuple[SandboxBudget, ...]:
    """Bound any concurrent subset while keeping each key's declared resource cost."""
    costs = tuple(costs)
    cpus = accumulate(sorted((cost.cpu for cost in costs), reverse=True)[:width])
    memory = accumulate(sorted((cost.memory_gib for cost in costs), reverse=True)[:width])
    disk = accumulate(sorted((cost.disk_gib for cost in costs), reverse=True)[:width])
    return (SandboxBudget(), *(SandboxBudget(*values) for values in zip(cpus, memory, disk, strict=True)))


def task_budget(task: TaskSpec, source: str, defaults: SandboxBudget) -> SandboxBudget:
    """Use the same episode defaults, TaskSpec overrides and rounding as the Daytona start."""
    inputs = daytona_episode_defaults(task, source)
    environment = task.environment_requirements
    resources = snapshot_resources(
        cpus=environment.cpus or inputs.cpus or int(defaults.cpu),
        memory_mb=environment.memory_mb or inputs.memory_mb or int(defaults.memory_gib * 1024),
        storage_mb=environment.storage_mb or inputs.storage_mb or int(defaults.disk_gib * 1024),
        gpus=0,
    )
    assert resources.cpu is not None and resources.memory is not None and resources.disk is not None
    return SandboxBudget(resources.cpu, resources.memory, resources.disk)


def cache_task_budgets(
    shards: Sequence[ShardRow], defaults: SandboxBudget, cache: dict[tuple[str, str], SandboxBudget]
) -> None:
    """Load and price each missing TaskSpec once per pool."""
    missing = defaultdict(set)
    for shard in shards:
        missing[shard.pool].update(key for key in shard.task_keys if (shard.pool, key) not in cache)
    raw = {pool: read_seed_rows(pool, keys) for pool, keys in missing.items() if keys}
    for shard in shards:
        for index, key in enumerate(shard.task_keys):
            cache_key = (shard.pool, key)
            if cache_key not in cache:
                task = seed_task_spec(raw[shard.pool][key], shard=shard, source_row=f"{shard.shard_id}:{index}")
                cache[cache_key] = task_budget(task, shard.source, defaults)


def price_window(
    entries: Sequence[QueueEntry], width: int, defaults: SandboxBudget, cache: dict[tuple[str, str], SandboxBudget]
) -> SizedShardWindow:
    """Price a fixed set of uniquely identified canonical shards, reading each pool once."""
    shards = [ShardRow.model_validate(entry.row) for entry in entries]
    cache_task_budgets(shards, defaults, cache)
    costs = [cache[shard.pool, key] for shard in shards for key in shard.task_keys]
    return SizedShardWindow(tuple(entry.shard_id for entry in entries), concurrency_budgets(costs, width))
