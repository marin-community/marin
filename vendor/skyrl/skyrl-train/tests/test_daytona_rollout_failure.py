# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A Daytona provisioning failure becomes a failed rollout with safe diagnostics."""

from daytona.v2 import LimitExceededError
from rigging.task_errors import RetryDisposition
from rolloutengine.models import GradedRolloutInterrupted, Rollout, RolloutOperation
from taskcompendium.grading_result import GradeResult, Outcome

from shellbox.machine import MachineUnavailable
from skyrl_train.rollouts.machines import MachineOperation, TaskMachineError
from skyrl_train.rollouts.task_worker import _failed_rollout
from tests.cpu.task_specs import lowered_task, text_task


def test_a_full_daytona_limit_fails_the_rollout_as_transient_with_its_provider_diagnostics() -> None:
    # Shellbox raises a provisioning failure as MachineUnavailable, with the SDK error as its cause.
    unavailable = MachineUnavailable("Daytona cannot create a sandbox")
    unavailable.__cause__ = LimitExceededError(
        "concurrent sandbox limit reached", status_code=429, code="LIMIT_EXCEEDED", retry_after_seconds=30
    )
    machine_error = TaskMachineError("create failed", MachineOperation.CREATE)
    machine_error.__cause__ = unavailable
    interruption = GradedRolloutInterrupted(
        Rollout(rollout_id="rollout", conversations=(), stop_reason="error"),
        RolloutOperation.START,
        GradeResult(Outcome.UNAVAILABLE, None),
    )
    interruption.__cause__ = machine_error

    failure = _failed_rollout(interruption, lowered_task(text_task())).failure

    assert (failure.exception_type, failure.cause_type) == ("TaskMachineError", "MachineUnavailable")
    assert (failure.provider_status_code, failure.retry_disposition) == (429, RetryDisposition.TRANSIENT)
    assert failure.diagnostics["provider_error_code"] == "LIMIT_EXCEEDED"
    assert failure.diagnostics["provider_retry_after_seconds"] == 30
