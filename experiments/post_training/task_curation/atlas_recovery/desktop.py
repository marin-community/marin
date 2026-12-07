# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read native desktop authority without submitting or changing any Iris job."""

from contextlib import contextmanager
from datetime import UTC, datetime

from iris.cli.connect import connect_controller
from iris.client import IrisClient
from iris.client.client import get_iris_ctx
from iris.cluster.types import JobName
from iris.resources.state import JobState, TaskState

from experiments.post_training.task_curation.atlas_recovery.history import RecoveryHistory, read_recovery_history
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    CLUSTER,
    COMPLETED_BUILD_CHILD,
    COMPLETED_BUILD_ROOT,
    PRIOR_BUILD_ATTEMPT_UID,
    PRIOR_BUILD_ROOT,
    check_completed_build,
)
from experiments.post_training.task_curation.atlas_recovery.metering import (
    CompletedBuild,
    PriorBuildWindow,
    read_metering,
)


@contextmanager
def controller():
    if get_iris_ctx() is not None:
        raise ValueError("the empty-parent bootstrap cannot run inside an existing Iris context")
    with connect_controller(cluster_name=CLUSTER) as endpoint:
        if endpoint.config is None or endpoint.config.name != CLUSTER or endpoint.credentials is None:
            raise ValueError("bootstrap requires the authenticated direct 02a controller")
        yield endpoint


def prior_build_window() -> PriorBuildWindow:
    """Capture the approved failed attempt's native window before any new build I/O."""
    job_name = JobName.from_wire(PRIOR_BUILD_ROOT)
    with controller() as endpoint:
        with IrisClient.remote(endpoint.url, workspace=None, credentials=endpoint.credentials) as client:
            status = client.job_status(job_name)
            tasks = client.list_tasks(job_name)
    if (
        status.job_id != job_name
        or status.state != JobState.FAILED
        or status.resources.cpu_millicores != 1000
        or status.submitted_at is None
        or status.finished_at is None
        or len(tasks) != 1
        or tasks[0].task_id != job_name.task(0)
        or tasks[0].state != TaskState.FAILED
        or len(tasks[0].attempts) != 1
    ):
        raise ValueError("the prior build lacks a matching terminal native allocation window")
    attempt = tasks[0].attempts[0]
    if (
        attempt.attempt_uid != PRIOR_BUILD_ATTEMPT_UID
        or attempt.state != TaskState.FAILED
        or attempt.started_at is not None
        or attempt.finished_at is None
        or attempt.finished_at.epoch_seconds() > status.finished_at.epoch_seconds()
        or not attempt.terminal_reason.startswith("Init:Error stage-workdir:")
    ):
        raise ValueError("the prior native attempt differs from the approved pre-start failure")
    return PriorBuildWindow(
        job_name=PRIOR_BUILD_ROOT,
        attempt_uid=attempt.attempt_uid,
        submitted_at=datetime.fromtimestamp(status.submitted_at.epoch_seconds(), UTC),
        terminal_at=datetime.fromtimestamp(status.finished_at.epoch_seconds(), UTC),
        observed_at=datetime.now(UTC),
        cpu_millicores=status.resources.cpu_millicores,
        terminal_reason=attempt.terminal_reason,
        metering_state="unavailable",
    )


def completed_build_metering() -> CompletedBuild:
    """Read the exact two failed R2 jobs, refusing missing or additional allocations."""
    with controller() as endpoint:
        with IrisClient.remote(endpoint.url, workspace=None, credentials=endpoint.credentials) as client:
            statuses = client.list_jobs(prefix=COMPLETED_BUILD_ROOT)
            if {str(job.job_id) for job in statuses} != {COMPLETED_BUILD_ROOT, COMPLETED_BUILD_CHILD} or any(
                job.state != JobState.FAILED for job in statuses
            ):
                raise ValueError("the prior R2 build lacks its exact terminal root and single build child")
            result = CompletedBuild(
                root=read_metering(client, job_name=COMPLETED_BUILD_ROOT, cpu_millicores=1000),
                build=read_metering(client, job_name=COMPLETED_BUILD_CHILD, cpu_millicores=2000),
            )
    check_completed_build(result)
    return result


def capture_recovery_history() -> RecoveryHistory:
    """Read terminal recovery allocations from the maintained native client."""
    with controller() as endpoint:
        with IrisClient.remote(endpoint.url, workspace=None, credentials=endpoint.credentials) as client:
            return read_recovery_history(client)
