# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from iris.client import IrisClient
from iris.resources.state import JobState

from experiments.post_training.task_curation.atlas_recovery import desktop
from experiments.post_training.task_curation.tests.atlas_recovery_preparation_boundary import (
    PriorBuildReader,
    controller_endpoint,
)


@pytest.fixture
def provider(monkeypatch):
    reader = PriorBuildReader()
    monkeypatch.setattr(desktop, "connect_controller", controller_endpoint)
    monkeypatch.setattr(IrisClient, "remote", lambda *args, **kwargs: reader)
    return reader


def test_terminal_native_window_bounds_unknown_usage_without_settling_it(provider):
    bound = desktop.prior_build_window()
    assert bound.cpu_milliseconds_bound == 60_000
    assert bound.metering_state == "unavailable"
    assert bound.attempt_uid == provider.attempt.attempt_uid


@pytest.mark.parametrize("failure", ["wrong_attempt", "not_terminal", "missing_timestamp", "started_workload"])
def test_history_capture_refuses_unproven_prior_allocation(provider, failure):
    if failure == "wrong_attempt":
        provider.attempt.attempt_uid = "another-attempt"
    elif failure == "not_terminal":
        provider.status.state = JobState.RUNNING
    elif failure == "missing_timestamp":
        provider.status.finished_at = None
    else:
        provider.attempt.started_at = provider.status.submitted_at
    with pytest.raises(ValueError):
        desktop.prior_build_window()


def test_completed_build_capture_charges_both_native_attempts(provider):
    completed = desktop.completed_build_metering()
    assert completed.allocated_cpu_milliseconds == 3000
    assert completed.root.allocated_cpu_milliseconds == 1000
    assert completed.build.allocated_cpu_milliseconds == 2000


@pytest.mark.parametrize("failure", ["unknown_child", "wrong_attempt", "missing_finish"])
def test_completed_build_capture_refuses_unproven_or_unaccounted_usage(provider, failure):
    name, description = next(iter(provider.completed.items()))
    if failure == "unknown_child":
        provider.completed[name + "/extra"] = description
    elif failure == "wrong_attempt":
        description.status.attempts[0].attempt_uid = "unexpected-attempt"
    else:
        description.status.attempts[0].finished_at = None
    with pytest.raises(ValueError):
        desktop.completed_build_metering()
