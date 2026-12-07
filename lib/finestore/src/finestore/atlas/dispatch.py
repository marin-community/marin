# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact recoverable dispatch descriptions; secret values never enter the ledger."""

from hashlib import sha256
from typing import Literal
from uuid import UUID

from pydantic import Field
from rigging.telemetry.serialization import json_bytes

from finestore.atlas.types import Record


class DispatchResources(Record):
    cpu_millicores: int = Field(gt=0)
    memory_bytes: int = Field(gt=0)
    disk_bytes: int = Field(ge=0)
    gpu_count: int = Field(ge=0)
    gpu_kind: str | None
    region: str = Field(pattern=r".*\S.*")
    container_profile: str = Field(pattern=r".*\S.*")
    network_mode: Literal["enabled", "disabled", "cluster"]


class DispatchRetries(Record):
    failure_retries: int = Field(ge=0)
    preemption_retries: int = Field(ge=0)
    max_task_failures: int = Field(ge=0)
    timeout_seconds: int = Field(gt=0)
    scheduling_timeout_seconds: int = Field(gt=0)


class SecretReference(Record):
    environment_name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    provider: Literal["environment", "gcp_secret_manager", "iris"]
    reference: str = Field(pattern=r".*\S.*")


class DispatchPlan(Record):
    contract_version: Literal[1]
    intent_id: UUID
    target_cluster: str = Field(pattern=r".*\S.*")
    scheduler_job_name: str = Field(pattern=r"^/[^/\s]+(?:/[^/\s]+)+$")
    entrypoint_definition_id: UUID
    workspace_artifact_id: UUID
    environment_definition_id: UUID | None
    argv: tuple[str, ...] = Field(min_length=1)
    resources: DispatchResources
    retries: DispatchRetries
    secrets: tuple[SecretReference, ...]
    maximum_cost_microunits: int = Field(ge=0)


def dispatch_plan_sha256(plan: DispatchPlan) -> str:
    return sha256(json_bytes(plan.model_dump(mode="json"))).hexdigest()
