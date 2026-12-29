# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from iris.cluster.types import JobName
from iris.resources.state import JobState, TaskState
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.daytona.usage import SandboxProfile

from experiments.seed_rollouts.autobalance.feeder import DaytonaCapacity, r13_drain_requested, rl_headroom


@pytest.mark.parametrize(
    ("raw_headroom", "free_cpu", "rollout_cpu", "additional"),
    [(1000, 4954, 0, 750), (800, 4300, 2976, 6), (400, 1319, 1200, 29), (9, 5500, 0, 9), (100, 900, 0, 0)],
)
def test_rl_inventory_enforces_project_cap_and_training_reserve(raw_headroom, free_cpu, rollout_cpu, additional):
    charged = {"claimant": SandboxProfile(rollout_cpu, 8, 10)} if rollout_cpu else {}
    capacity = DaytonaCapacity(
        headroom=raw_headroom,
        counts={"total": 0, "compute_charged": 0, "disk_charged": 0},
        charged=charged,
        resources={"cpu": {"remaining": free_cpu, "quota": 6000, "used": 6000 - free_cpu, "available": free_cpu}},
    )
    assert rl_headroom(capacity) == additional


def test_r13_hold_follows_running_training_and_persists_through_preemption(tmp_path):
    training = SimpleNamespace(
        job_id=JobName.from_string("/benfeuer/sft2-rl-mochi-r13-test"),
        resources=SimpleNamespace(device=object()),
        state=JobState.PENDING,
        task_state_counts={},
    )
    client = SimpleNamespace(list_jobs=lambda **_: [training])
    empty_peer = SimpleNamespace(list_jobs=lambda **_: [])
    shared = StoragePath(str(tmp_path))
    assert not r13_drain_requested(client, shared, "cw-rno2a", dry_run=False)

    training.state = JobState.RUNNING
    training.task_state_counts = {TaskState.RUNNING: 1}
    assert r13_drain_requested(client, shared, "cw-rno2a", dry_run=False)
    assert r13_drain_requested(empty_peer, shared, "cw-us-west-01a", dry_run=False)

    training.state = JobState.PENDING
    training.task_state_counts = {}
    assert r13_drain_requested(client, shared, "cw-rno2a", dry_run=False)
    training.state = JobState.SUCCEEDED
    assert not r13_drain_requested(client, shared, "cw-rno2a", dry_run=False)
    assert not r13_drain_requested(empty_peer, shared, "cw-us-west-01a", dry_run=False)
