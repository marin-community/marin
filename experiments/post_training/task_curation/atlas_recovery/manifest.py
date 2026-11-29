# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explicit identities and resource bounds for the scratch Atlas recovery gate."""

from enum import StrEnum
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from finestore.atlas.types import CodeIdentity, Record, Sha256
from pydantic import AwareDatetime, Field, model_validator

from experiments.post_training.task_curation.atlas_recovery.metering import PriorBuildWindow

CLUSTER = "cw-us-east-02a"
REGION = "US-EAST-02A"
PREFIX = "/benfeuer/atlas-db-recovery-dba5aaeb0d-r1"
BUILD_ROOT = f"{PREFIX}-runtime-build-r2"
PRIOR_BUILD_ROOT = f"{PREFIX}-runtime-build"
PRIOR_BUILD_ATTEMPT_UID = "4f5bc052f7be907c"
CPU_HOUR_MILLISECONDS = 3_600_000
CPU_BUDGET_MILLISECONDS = 6 * CPU_HOUR_MILLISECONDS
PREPARATION_CPU_MILLISECONDS = 7_500_000
ABSOLUTE_TIMEOUT = 45 * 60
MAX_CPU_MILLICORES = 6000
MAX_MEMORY_BYTES = 10 * 1024**3
MAX_WORKLOADS = 5
MAX_CONCURRENT_WORKLOADS = 2


class Case(StrEnum):
    INTENT_COMMITTED = "intent-committed"
    ACCEPTED_UNRECORDED = "accepted-unrecorded"
    REGISTRATION_REPLAY = "registration-replay"
    DUPLICATE_COMPLETION = "duplicate-completion"
    APPLICATION_FAILURE = "application-failure"
    BUDGET_REFUSAL = "budget-refusal"


class JobKind(StrEnum):
    POSTGRES = "postgres"
    CONTROL = "control"
    WORKLOAD = "workload"
    REFUSED = "refused"


class GateJob(Record):
    name: str
    kind: JobKind
    case: Case | None
    cpu_millicores: int
    memory_bytes: int
    disk_bytes: int
    timeout: int
    failure_retries: int
    maximum_runtime: int

    @property
    def reserved_cpu_milliseconds(self) -> int:
        return self.cpu_millicores * self.maximum_runtime


class Workspace(Record):
    uri: str
    object_version: str = Field(min_length=1)
    sha256: Sha256
    bytes: int = Field(gt=0, le=25 * 1024**2)


class RuntimeBuildBinding(Record):
    uri: str = Field(pattern=r"^s3://marin-us-east-02a/atlas-db-recovery/")
    object_version: str = Field(min_length=1)
    sha256: Sha256


class GateManifest(Record):
    contract_version: Literal[2]
    id: UUID
    code: CodeIdentity
    runtime_image: str = Field(pattern=r"^[^@\s]+@sha256:[0-9a-f]{64}$")
    workspace: Workspace
    runtime_build: RuntimeBuildBinding
    prior_build: PriorBuildWindow
    payload_root: str
    database_name: Literal["atlas_recovery_r1"]
    started_at: AwareDatetime
    deadline: AwareDatetime
    cluster: Literal["cw-us-east-02a"]
    region: Literal["US-EAST-02A"]

    @model_validator(mode="after")
    def check_scope(self) -> "GateManifest":
        if not self.code.clean:
            raise ValueError("gate code must be a clean reviewed revision")
        if (
            self.prior_build.job_name != PRIOR_BUILD_ROOT
            or self.prior_build.attempt_uid != PRIOR_BUILD_ATTEMPT_UID
            or self.prior_build.cpu_millicores != 1000
        ):
            raise ValueError("the prior bound does not identify the approved failed build attempt")
        if not 0 < (self.deadline - self.started_at).total_seconds() <= ABSOLUTE_TIMEOUT:
            raise ValueError("the absolute deadline must bound every retry to 45 minutes")
        root = "s3://marin-us-east-02a/atlas-db-recovery/"
        if any(not uri.startswith(root) for uri in (self.payload_root, self.workspace.uri, self.runtime_build.uri)):
            raise ValueError("gate payloads and code must stay in the dedicated regional prefix")
        if self.workspace.uri.rsplit("/", 1)[-1] != self.workspace.sha256:
            raise ValueError("workspace bytes must have a digest-addressed URI")
        if planned_cpu_milliseconds(self.prior_build) > CPU_BUDGET_MILLISECONDS:
            raise ValueError("prior native allocation bounds and this gate exceed the CPU-hour cap")
        return self


def intent_id(case: Case) -> UUID:
    return uuid5(NAMESPACE_URL, f"{PREFIX}:{case.value}")


def jobs() -> tuple[GateJob, ...]:
    """Return the exact names and maxima approved in recovery proposal R1."""
    infrastructure = (
        GateJob(
            name=f"{PREFIX}-pg",
            kind=JobKind.POSTGRES,
            case=None,
            cpu_millicores=2000,
            memory_bytes=4 * 1024**3,
            disk_bytes=10 * 1024**3,
            timeout=ABSOLUTE_TIMEOUT,
            failure_retries=0,
            maximum_runtime=ABSOLUTE_TIMEOUT,
        ),
        GateJob(
            name=f"{PREFIX}-control",
            kind=JobKind.CONTROL,
            case=None,
            cpu_millicores=2000,
            memory_bytes=4 * 1024**3,
            disk_bytes=4 * 1024**3,
            timeout=40 * 60,
            failure_retries=1,
            maximum_runtime=ABSOLUTE_TIMEOUT,
        ),
    )
    workloads = tuple(
        GateJob(
            name=f"{PREFIX}-control/atlas-{intent_id(case).hex}",
            kind=JobKind.REFUSED if case == Case.BUDGET_REFUSAL else JobKind.WORKLOAD,
            case=case,
            cpu_millicores=1000,
            memory_bytes=1024**3,
            disk_bytes=2 * 1024**3,
            timeout=300,
            failure_retries=int(case == Case.APPLICATION_FAILURE),
            maximum_runtime=0 if case == Case.BUDGET_REFUSAL else 300 * (1 + int(case == Case.APPLICATION_FAILURE)),
        )
        for case in Case
    )
    return (*infrastructure, *workloads)


def planned_cpu_milliseconds(prior_build: PriorBuildWindow) -> int:
    """Include the failed native window in the complete experiment reservation."""
    return (
        PREPARATION_CPU_MILLISECONDS
        + prior_build.cpu_milliseconds_bound
        + sum(job.reserved_cpu_milliseconds for job in jobs())
    )
