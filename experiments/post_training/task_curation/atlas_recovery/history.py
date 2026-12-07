# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact native identities and accounting for image builds and failed recovery roots."""

from datetime import UTC, datetime

from finestore.atlas.types import Record
from iris.client import IrisClient
from iris.cluster.types import JobName
from iris.resources.state import JobState
from pydantic import AwareDatetime, model_validator

from experiments.post_training.task_curation.atlas_recovery.metering import JobMetering, read_metering
from experiments.post_training.task_curation.atlas_recovery.runtime_identity import PREFIX

RUNTIME_ROOT = f"{PREFIX}-runtime-build-r3"
RUNTIME_BUILD = f"{RUNTIME_ROOT}/taskforge-image-build-be05f3edd3f2"
RUNTIME_PUSH = f"{RUNTIME_ROOT}/taskforge-image-push-be05f3edd3f2"
RUNTIME_IDENTITIES = (
    (RUNTIME_ROOT, ("0385582e05f0f937",), 1000),
    (RUNTIME_BUILD, ("6ed8030bcd037619",), 2000),
    (RUNTIME_PUSH, ("ba6aaa6654d680d2",), 2000),
)
FAILED_IDENTITIES = (
    (f"{PREFIX}-pg", ("a342f3f46647cf5c",), 2000),
    (f"{PREFIX}-control", ("8251905a60661fac", "361a1cf9b699d8da"), 2000),
)

METERED_FAILURE_IDENTITIES = (
    (f"{PREFIX}-pg-r2", ("51cb6936f946da57",), 2000),
    (f"{PREFIX}-control-r2", ("d22873bd87d589e4", "d8e8a9a79692a125"), 2000),
)


def check_attempts(metering: JobMetering, identity: tuple[str, tuple[str, ...], int]) -> None:
    name, uids, cpu = identity
    if (
        metering.job_name != name
        or tuple(a.attempt_uid for a in metering.attempts) != uids
        or metering.allocated_cpu_milliseconds is None
        or any(
            a.job_name != name
            or a.task_name != name + "/0"
            or a.cpu_millicores != cpu
            or a.finished_at is None
            or not a.started_at <= a.finished_at <= a.observed_at
            for a in metering.attempts
        )
    ):
        raise ValueError("historical allocation differs from its exact native job and attempt identities")


class FailedRootWindow(Record):
    metering: JobMetering
    submitted_at: AwareDatetime
    terminal_at: AwareDatetime
    observed_at: AwareDatetime

    @model_validator(mode="after")
    def check_window(self) -> "FailedRootWindow":
        if not self.submitted_at <= self.terminal_at <= self.observed_at or any(
            a.finished_at is None or not self.submitted_at <= a.started_at <= a.finished_at <= self.terminal_at
            for a in self.metering.attempts
        ):
            raise ValueError("failed root native window must contain every retained attempt")
        return self

    @property
    def cpu_milliseconds_bound(self) -> int:
        elapsed = self.terminal_at - self.submitted_at
        microseconds = (elapsed.days * 86400 + elapsed.seconds) * 1_000_000 + elapsed.microseconds
        return (2000 * microseconds + 999_999) // 1_000_000


class RecoveryHistory(Record):
    runtime: tuple[JobMetering, JobMetering, JobMetering]
    failed_roots: tuple[FailedRootWindow, FailedRootWindow]
    metered_failures: tuple[JobMetering, JobMetering]

    @model_validator(mode="after")
    def check_identities(self) -> "RecoveryHistory":
        for observation, identity in zip(self.runtime, RUNTIME_IDENTITIES, strict=True):
            check_attempts(observation, identity)
        for window, identity in zip(self.failed_roots, FAILED_IDENTITIES, strict=True):
            check_attempts(window.metering, identity)
        for observation, identity in zip(self.metered_failures, METERED_FAILURE_IDENTITIES, strict=True):
            check_attempts(observation, identity)
        return self

    @property
    def metered_failure_cpu_milliseconds(self) -> int:
        total = 0
        for item in self.metered_failures:
            value = item.allocated_cpu_milliseconds
            assert value is not None
            total += value
        return total

    @property
    def cpu_milliseconds(self) -> int:
        return (
            sum(item.allocated_cpu_milliseconds for item in self.runtime)
            + sum(item.cpu_milliseconds_bound for item in self.failed_roots)
            + self.metered_failure_cpu_milliseconds
        )


def read_recovery_history(client: IrisClient) -> RecoveryHistory:
    expected_runtime = {identity[0] for identity in RUNTIME_IDENTITIES}
    if {str(j.job_id) for j in client.list_jobs(prefix=RUNTIME_ROOT)} != expected_runtime:
        raise ValueError("runtime history contains unexpected or missing jobs")
    for name, _, _ in (*FAILED_IDENTITIES, *METERED_FAILURE_IDENTITIES):
        subject = JobName.from_wire(name)
        family = {j.job_id for j in client.list_jobs(prefix=name) if subject.is_ancestor_of(j.job_id)}
        if family != {subject}:
            raise ValueError("failed pre-harness roots must have no children or replacement allocations")
    runtime = []
    for name, _, cpu in RUNTIME_IDENTITIES:
        status = client.job_status(JobName.from_wire(name))
        if str(status.job_id) != name or status.state != JobState.SUCCEEDED:
            raise ValueError("R3 runtime preparation must be independently terminal and successful")
        runtime.append(read_metering(client, job_name=name, cpu_millicores=cpu))
    failed = []
    for name, _, cpu in FAILED_IDENTITIES:
        status = client.job_status(JobName.from_wire(name))
        description = client.describe_task(JobName.from_wire(name).task(0))
        if (
            str(status.job_id) != name
            or status.state != JobState.FAILED
            or status.resources.cpu_millicores != cpu
            or status.submitted_at is None
            or status.finished_at is None
            or any(a.exit_code != 127 for a in description.status.attempts)
        ):
            raise ValueError("failed recovery history must identify the native pre-harness interpreter failures")
        failed.append(
            FailedRootWindow(
                metering=read_metering(client, job_name=name, cpu_millicores=cpu),
                submitted_at=datetime.fromtimestamp(status.submitted_at.epoch_seconds(), UTC),
                terminal_at=datetime.fromtimestamp(status.finished_at.epoch_seconds(), UTC),
                observed_at=datetime.now(UTC),
            )
        )
    metered = []
    for name, _, cpu in METERED_FAILURE_IDENTITIES:
        status = client.job_status(JobName.from_wire(name))
        description = client.describe_task(JobName.from_wire(name).task(0))
        if (
            str(status.job_id) != name
            or status.state != JobState.FAILED
            or status.resources.cpu_millicores != cpu
            or any(a.exit_code != 1 for a in description.status.attempts)
        ):
            raise ValueError("metered recovery failures differ from the approved R2 roots")
        metered.append(read_metering(client, job_name=name, cpu_millicores=cpu))
    return RecoveryHistory(runtime=tuple(runtime), failed_roots=tuple(failed), metered_failures=tuple(metered))
