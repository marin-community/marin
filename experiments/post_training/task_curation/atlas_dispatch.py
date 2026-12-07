# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare immutable native Iris requests before the durable submission marker."""

import re
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

from finestore.atlas.dispatch import DispatchPlan, SecretReference, dispatch_plan_sha256
from finestore.atlas.dispatch_store import load_dispatch_contract
from finestore.atlas.execution_store import ExecutionConflict
from iris.client.client import get_iris_ctx
from iris.cluster.client.bundle import create_workspace_zip
from iris.cluster.client.job_info import get_job_info
from iris.cluster.client.remote_client import LAUNCH_JOB_TIMEOUT_FLOOR_MS
from iris.cluster.constraints import region_constraint
from iris.cluster.runtime.entrypoint import build_runtime_entrypoint
from iris.cluster.runtime.env import with_slice_topology_env
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobName, ResourceSpec
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync
from iris.time_proto import duration_to_proto
from iris.version import client_revision_date
from rigging.secrets import SecretBehavior, require_secret, resolve_secret_spec
from rigging.timing import Duration
from sqlalchemy import Engine, text

EGRESS_BY_NETWORK_MODE = {
    "disabled": job_pb2.EGRESS_POLICY_NONE,
    "enabled": job_pb2.EGRESS_POLICY_INTERNET,
    "cluster": job_pb2.EGRESS_POLICY_CLUSTER,
}


def secret_values(references: tuple[SecretReference, ...]) -> dict[str, str]:
    """Resolve values only at the scheduler boundary; never persist or log them."""
    values = {}
    for reference in references:
        if reference.provider == "iris":
            value = require_secret(reference.reference)
        else:
            locator = (
                f"env:{reference.reference}"
                if reference.provider == "environment"
                else f"gcp-secret://{reference.reference}"
            )
            value = resolve_secret_spec(locator).value
        values[reference.environment_name] = value
    return values


@dataclass(frozen=True)
class PreparedIrisDispatch:
    client: ControllerServiceClientSync = field(repr=False)
    request_bytes: bytes = field(repr=False)
    expected_job_name: str
    timeout_ms: int

    def submit(self) -> None:
        request = controller_pb2.Controller.LaunchJobRequest.FromString(self.request_bytes)
        response = self.client.launch_job(request, timeout_ms=self.timeout_ms)
        if response.job_id != self.expected_job_name:
            raise ExecutionConflict("submitted Iris identity differs from the persisted descriptor")


def launch_request(
    plan: DispatchPlan, workspace: Path, image: str, secrets: dict[str, str]
) -> controller_pb2.Controller.LaunchJobRequest:
    """Use Iris's native runtime/environment/bundle builders, with no ambient inheritance."""
    resources = ResourceSpec(
        cpu=plan.resources.cpu_millicores / 1000, memory=plan.resources.memory_bytes, disk=plan.resources.disk_bytes
    ).to_proto()
    environment = with_slice_topology_env(
        EnvironmentSpec(setup_scripts=[], secrets=secrets, secret_behavior=SecretBehavior.ISOLATE).to_proto(),
        resources,
        1,
    )
    request = controller_pb2.Controller.LaunchJobRequest(
        name=plan.scheduler_job_name,
        entrypoint=build_runtime_entrypoint(Entrypoint.from_command(*plan.argv), environment),
        resources=resources,
        environment=environment,
        replicas=1,
        constraints=[region_constraint([plan.resources.region]).to_proto()],
        max_retries_failure=plan.retries.failure_retries,
        max_retries_preemption=plan.retries.preemption_retries,
        max_task_failures=plan.retries.max_task_failures,
        existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
        preemption_policy=job_pb2.JOB_PREEMPTION_POLICY_UNSPECIFIED,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
        task_image=image,
        container_profile=job_pb2.CONTAINER_PROFILE_DEFAULT,
        egress_policy=EGRESS_BY_NETWORK_MODE[plan.resources.network_mode],
        client_revision_date=client_revision_date(),
        bundle_blob=create_workspace_zip(workspace),
    )
    request.scheduling_timeout.CopyFrom(
        duration_to_proto(Duration.from_seconds(plan.retries.scheduling_timeout_seconds))
    )
    request.timeout.CopyFrom(duration_to_proto(Duration.from_seconds(plan.retries.timeout_seconds)))
    return request


@dataclass(frozen=True)
class IrisCpuSubmitter:
    engine: Engine
    clients: Callable[[str], AbstractContextManager[ControllerServiceClientSync]]
    workspaces: Callable[[UUID], AbstractContextManager[Path]]
    rpc_timeout_ms: int

    @contextmanager
    def prepare(self, plan: DispatchPlan) -> Iterator[PreparedIrisDispatch]:
        with self.engine.connect() as connection:
            stored = load_dispatch_contract(connection, plan.intent_id)
        if dispatch_plan_sha256(stored) != dispatch_plan_sha256(plan):
            raise ExecutionConflict("Iris submission requires the committed plan")
        expected = JobName.from_wire(plan.scheduler_job_name)
        context = get_iris_ctx()
        parent = context.job_id if context is not None else None
        if (None if expected.is_root else expected.parent) != parent:
            raise ExecutionConflict("dispatch parent namespace differs from its persisted job name")
        job_info = get_job_info() if parent is not None else None
        if job_info is not None and (job_info.env or job_info.constraints):
            raise ExecutionConflict("dispatch descriptor does not authorize ambient parent environment or constraints")
        if plan.resources.gpu_count != 0 or plan.resources.container_profile != "default":
            raise ExecutionConflict("this acceptance binding supports non-elevated CPU roots only")
        if plan.environment_definition_id is None:
            raise ExecutionConflict("dispatch requires a pinned runtime image definition")
        with self.engine.connect() as connection:
            image = connection.execute(
                text("SELECT image_digest FROM atlas_ledger.environment_image_definition " "WHERE definition_id=:id"),
                {"id": str(plan.environment_definition_id)},
            ).scalar_one()
        if re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image) is None:
            raise ExecutionConflict("runtime image must be digest-pinned")
        secrets = secret_values(plan.secrets)
        with self.workspaces(plan.workspace_artifact_id) as workspace:
            request = launch_request(plan, workspace, image, secrets)
            encoded = request.SerializeToString(deterministic=True)
            with self.clients(plan.target_cluster) as client:
                yield PreparedIrisDispatch(
                    client, encoded, plan.scheduler_job_name, max(self.rpc_timeout_ms, LAUNCH_JOB_TIMEOUT_FLOOR_MS)
                )
