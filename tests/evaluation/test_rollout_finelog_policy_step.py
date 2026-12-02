# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rollout-log scopes stamp each attempt's phase, policy step and group placement."""

import pytest
from marin.rollouts.finelog import RolloutLog
from rolloutengine.finelog_observer import RolloutScope


class _FakeLog:
    pass


@pytest.fixture
def log() -> RolloutLog:
    scope = RolloutScope(run_id="run-1", run_attempt_id="attempt-9", phase="train", policy_step=5)
    return RolloutLog(_FakeLog(), scope, content_fraction=0.5)


def test_observer_scope_carries_group_placement_and_policy_step(log):
    observer = log.observer(group_id="task-3", repetition_index=2, retry_index=1, policy_step=17)
    assert observer._scope == RolloutScope(
        run_id="run-1",
        run_attempt_id="attempt-9",
        phase="train",
        policy_step=17,
        group_id="task-3",
        repetition_index=2,
        retry_index=1,
    )


def test_observer_without_a_policy_step_keeps_the_log_scope(log):
    observer = log.observer(group_id="task-3", repetition_index=0, retry_index=0)
    assert observer._scope.policy_step == 5
