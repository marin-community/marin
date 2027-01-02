# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from marin.rollouts.shards import SWE_REBENCH_SOURCE
from shellbox.backends.daytona.connection import Account
from shellbox.backends.daytona.usage import SandboxProfile
from taskcompendium.models import EnvironmentRequirements, TaskSpec

from experiments.seed_rollouts.agentic.sandbox_admission import (
    SandboxBudget,
    SizedShardWindow,
    concurrency_budgets,
    task_budget,
)
from experiments.seed_rollouts.autobalance.feeder import DaytonaCapacity, pending_resource_demand, resource_headroom


def test_mixed_declared_starts_fit_remaining_resources_without_rounding_to_standard_slots():
    plan = SizedShardWindow(
        ("shard",), concurrency_budgets([SandboxBudget(1, 2, 2), SandboxBudget(4, 7, 10), SandboxBudget(1, 2, 2)], 3)
    )

    assert plan.slots(SandboxBudget(5, 9, 12), 3) == 2
    assert plan.budget(2) == SandboxBudget(5, 9, 12)
    assert plan.slots(SandboxBudget(5, 8, 12), 3) == 1
    assert plan.slots(SandboxBudget(6, 11, 14), 3) == 3


def test_longer_priced_window_charges_only_the_concurrent_starts():
    cost = SandboxBudget(1, 2, 2)
    window = SizedShardWindow(tuple(f"shard-{i}" for i in range(16)), concurrency_budgets([cost] * 64, 8))

    assert window.budget(8) == SandboxBudget(8, 16, 16)
    assert window.slots(SandboxBudget(6, 12, 12), 8) == 6


def test_rl_uses_actual_cpu_and_credits_the_same_claimants_billed_resources():
    data = {"used": 0, "remaining": 100, "quota": 100, "available": 100}
    capacity = DaytonaCapacity(
        headroom=500,
        counts={"total": 2, "compute_charged": 2, "disk_charged": 2},
        charged={"existing": SandboxProfile(2992, 8, 10), "priced": SandboxProfile(1, 2, 2)},
        resources={
            "cpu": {"used": 4794, "remaining": 1206, "quota": 6000, "available": 1206},
            "memory_gib": data,
            "disk_gib": data,
        },
        charged_sandboxes={"existing": 1, "priced": 1},
    )
    pending = pending_resource_demand({"priced": 3}, {"priced": SandboxBudget(5, 9, 12)}, capacity)
    remaining = resource_headroom(Account.RL, capacity) - pending

    assert pending == SandboxBudget(4, 7, 10)
    assert SandboxBudget(2, 4, 4).fits(remaining)
    assert not SandboxBudget(3, 6, 6).fits(remaining)


def test_pricing_respects_declared_dimensions_and_swe_rebench_fallback():
    profile = SandboxBudget(4, 8, 10)
    declared = TaskSpec.model_construct(
        environment_requirements=EnvironmentRequirements(cpus=2, memory_mb=2300, storage_mb=2100)
    )
    unsized = declared.model_copy(update={"environment_requirements": EnvironmentRequirements()})
    partial = declared.model_copy(update={"environment_requirements": EnvironmentRequirements(cpus=2)})

    assert task_budget(declared, SWE_REBENCH_SOURCE, profile) == SandboxBudget(2, 3, 3)
    assert task_budget(unsized, "ordinary source", profile) == SandboxBudget(1, 2, 2)
    assert task_budget(unsized, SWE_REBENCH_SOURCE, profile) == SandboxBudget(1, 4, 2)
    assert task_budget(partial, SWE_REBENCH_SOURCE, profile) == SandboxBudget(2, 8, 10)
