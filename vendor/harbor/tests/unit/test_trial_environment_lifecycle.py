# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that a trial sizes its sandbox lifecycle from its own clocks."""

from types import SimpleNamespace

import pytest

from harbor.models.environment_type import EnvironmentType
from harbor.trial.trial import Trial


class LifecycleTrial(Trial):
    def __init__(self, *, agent_timeout: float | None, attempt_timeout: float | None) -> None:
        self.config = SimpleNamespace(
            environment=SimpleNamespace(type=EnvironmentType.DAYTONA, kwargs={}),
            trial_attempt_timeout_sec=attempt_timeout,
        )
        self._agent_setup_timeout_sec = 0.0
        self._agent_timeout_sec = agent_timeout
        self._verifier_timeout_sec = 60.0
        self._environment_build_timeout_sec = 60.0

    async def _run(self) -> None:
        return None

    async def _recover_outputs(self) -> None:
        return None


@pytest.mark.unit
def test_unset_agent_clock_sizes_the_lifecycle_from_the_attempt_deadline() -> None:
    lifecycle = LifecycleTrial(agent_timeout=None, attempt_timeout=10800)._environment_lifecycle()["lifecycle"]

    assert lifecycle.ttl_minutes * 60 > 10800
    assert lifecycle.auto_stop_interval * 60 > 10800


@pytest.mark.unit
def test_declared_trial_clocks_size_the_lifecycle() -> None:
    lifecycle = LifecycleTrial(agent_timeout=3600, attempt_timeout=None)._environment_lifecycle()["lifecycle"]

    assert lifecycle.ttl_minutes * 60 > 3720
    assert lifecycle.auto_stop_interval * 60 > 3720
