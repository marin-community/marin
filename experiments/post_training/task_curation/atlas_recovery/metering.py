# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Observed allocated CPU time from native Iris attempt identities and lifetimes."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from finestore.atlas.types import Record
from iris.client import IrisClient
from iris.client.workload import TaskDescription
from iris.cluster.types import JobName
from iris.resources.state import TERMINAL_TASK_STATES
from pydantic import AwareDatetime, Field, model_validator


class MeteringState(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class PriorBuildWindow(Record):
    """A terminal native job window bounds allocation; it is not metered usage."""

    job_name: str
    attempt_uid: str = Field(min_length=1)
    submitted_at: AwareDatetime
    terminal_at: AwareDatetime
    observed_at: AwareDatetime
    cpu_millicores: int = Field(gt=0)
    terminal_reason: str = Field(min_length=1)
    metering_state: Literal["unavailable"]

    @model_validator(mode="after")
    def check_window(self) -> "PriorBuildWindow":
        if not self.submitted_at <= self.terminal_at <= self.observed_at:
            raise ValueError("the prior native terminal window is inconsistent")
        return self

    @property
    def cpu_milliseconds_bound(self) -> int:
        elapsed = self.terminal_at - self.submitted_at
        microseconds = (elapsed.days * 86400 + elapsed.seconds) * 1_000_000 + elapsed.microseconds
        return (self.cpu_millicores * microseconds + 999_999) // 1_000_000


class AllocatedAttempt(Record):
    job_name: str
    task_name: str
    attempt_uid: str
    cpu_millicores: int
    started_at: AwareDatetime
    finished_at: AwareDatetime | None
    observed_at: AwareDatetime


class JobMetering(Record):
    job_name: str
    state: MeteringState
    attempts: tuple[AllocatedAttempt, ...]

    @property
    def allocated_cpu_milliseconds(self) -> int | None:
        """Return complete observed allocation time; unfinished usage stays unknown."""
        if self.state != MeteringState.COMPLETE:
            return None
        total = 0
        for attempt in self.attempts:
            if attempt.finished_at is None:
                raise ValueError("complete metering contains an unfinished attempt")
            elapsed = attempt.finished_at - attempt.started_at
            microseconds = (elapsed.days * 86400 + elapsed.seconds) * 1_000_000 + elapsed.microseconds
            total += (attempt.cpu_millicores * microseconds + 999_999) // 1_000_000
        return total


class CompletedBuild(Record):
    root: JobMetering
    build: JobMetering

    @model_validator(mode="after")
    def check_complete(self) -> "CompletedBuild":
        if any(item.allocated_cpu_milliseconds is None for item in (self.root, self.build)):
            raise ValueError("both failed build jobs require complete native allocation observations")
        return self

    @property
    def allocated_cpu_milliseconds(self) -> int:
        total = 0
        for item in (self.root, self.build):
            value = item.allocated_cpu_milliseconds
            if value is None:
                raise ValueError("incomplete native allocation cannot settle a failed build")
            total += value
        return total


class RuntimeAllocation(Record):
    """Complete native allocation for one successful image root and its children."""

    root: JobMetering
    build: JobMetering
    push: JobMetering

    @model_validator(mode="after")
    def check_complete(self) -> "RuntimeAllocation":
        parent = JobName.from_wire(self.root.job_name)
        if (
            parent.is_task
            or not self.build.job_name.startswith(self.root.job_name + "/taskforge-image-build-")
            or not self.push.job_name.startswith(self.root.job_name + "/taskforge-image-push-")
        ):
            raise ValueError("runtime allocation must identify the maintained publisher's job kinds")
        if self.build.job_name == self.push.job_name or any(
            (JobName.from_wire(item.job_name).is_task or JobName.from_wire(item.job_name).parent != parent)
            for item in (self.build, self.push)
        ):
            raise ValueError("runtime allocation must identify two distinct children of its root")
        for item, cpu in ((self.root, 1000), (self.build, 2000), (self.push, 2000)):
            if item.allocated_cpu_milliseconds is None or len(item.attempts) != 1:
                raise ValueError("the zero-retry image jobs require complete single-attempt allocation")
            attempt = item.attempts[0]
            if (
                attempt.job_name != item.job_name
                or attempt.task_name != item.job_name + "/0"
                or attempt.cpu_millicores != cpu
                or not attempt.attempt_uid
                or attempt.finished_at is None
                or not attempt.started_at <= attempt.finished_at <= attempt.observed_at
            ):
                raise ValueError("runtime allocation differs from its native subject or resources")
        return self

    @property
    def allocated_cpu_milliseconds(self) -> int:
        total = 0
        for item in (self.root, self.build, self.push):
            value = item.allocated_cpu_milliseconds
            assert value is not None
            total += value
        return total


def observed_metering(
    description: TaskDescription,
    *,
    job_name: str,
    cpu_millicores: int,
    observed_at: datetime,
) -> JobMetering:
    expected = JobName.from_wire(job_name).task(0)
    if description.status.task_id != expected or description.resources.cpu_millicores != cpu_millicores:
        raise ValueError("Iris metering subject or resource allocation differs from the approved descriptor")
    attempts = []
    missing = False
    for attempt in description.status.attempts:
        if not attempt.attempt_uid or attempt.started_at is None:
            missing = True
            continue
        started_at = datetime.fromtimestamp(attempt.started_at.epoch_seconds(), UTC)
        finished_at = (
            datetime.fromtimestamp(attempt.finished_at.epoch_seconds(), UTC) if attempt.finished_at is not None else None
        )
        if started_at > observed_at or (finished_at is not None and not started_at <= finished_at <= observed_at):
            raise ValueError("Iris attempt timestamps are inconsistent; no metering is fabricated")
        attempts.append(
            AllocatedAttempt(
                job_name=job_name,
                task_name=str(expected),
                attempt_uid=attempt.attempt_uid,
                cpu_millicores=cpu_millicores,
                started_at=started_at,
                finished_at=finished_at,
                observed_at=observed_at,
            )
        )
    if not attempts:
        state = MeteringState.UNAVAILABLE
    elif missing or description.status.state not in TERMINAL_TASK_STATES or any(x.finished_at is None for x in attempts):
        state = MeteringState.PARTIAL
    else:
        state = MeteringState.COMPLETE
    return JobMetering(job_name=job_name, state=state, attempts=tuple(attempts))


def read_metering(client: IrisClient, *, job_name: str, cpu_millicores: int) -> JobMetering:
    description = client.describe_task(JobName.from_wire(job_name).task(0))
    return observed_metering(
        description,
        job_name=job_name,
        cpu_millicores=cpu_millicores,
        observed_at=datetime.now(UTC),
    )
