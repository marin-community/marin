# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explicit CPU dispatch binding; no command or import automatically submits jobs."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from finestore.atlas.dispatch import DispatchPlan, SecretReference, dispatch_plan_sha256
from finestore.atlas.dispatch_store import load_dispatch_contract
from finestore.atlas.execution_store import ExecutionConflict
from iris.client import IrisClient
from iris.client.client import get_iris_ctx
from iris.cluster.constraints import region_constraint
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobName, ResourceSpec
from iris.rpc import job_pb2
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
class IrisCpuSubmitter:
    engine: Engine
    clients: Callable[[str, Path], AbstractContextManager[IrisClient]]
    workspaces: Callable[[UUID], AbstractContextManager[Path]]

    def submit(self, plan: DispatchPlan) -> None:
        """Translate a committed descriptor without inheriting ambient setup or secrets."""
        with self.engine.connect() as connection:
            stored = load_dispatch_contract(connection, plan.intent_id)
            attempted = connection.execute(
                text("SELECT 1 FROM atlas_ledger.dispatch_attempt WHERE intent_id=:id"), {"id": str(plan.intent_id)}
            ).first()
        if dispatch_plan_sha256(stored) != dispatch_plan_sha256(plan) or attempted is None:
            raise ExecutionConflict("Iris submission requires the committed plan and prior dispatch marker")
        expected = JobName.from_wire(plan.scheduler_job_name)
        context = get_iris_ctx()
        parent = context.job_id if context is not None else None
        if (None if expected.is_root else expected.parent) != parent:
            raise ExecutionConflict("dispatch parent namespace differs from its persisted job name")
        if plan.resources.gpu_count != 0 or plan.resources.container_profile != "default":
            raise ExecutionConflict("this acceptance binding supports non-elevated CPU roots only")
        if plan.environment_definition_id is None:
            raise ExecutionConflict("dispatch requires a pinned runtime image definition")
        with self.engine.connect() as connection:
            image = connection.execute(
                text("SELECT image_digest FROM atlas_ledger.environment_image_definition WHERE definition_id=:id"),
                {"id": str(plan.environment_definition_id)},
            ).scalar_one()
        if "@sha256:" not in image:
            raise ExecutionConflict("runtime image must be digest-pinned")
        environment = EnvironmentSpec(
            setup_scripts=[], secrets=secret_values(plan.secrets), secret_behavior=SecretBehavior.ISOLATE
        )
        with self.workspaces(plan.workspace_artifact_id) as workspace:
            with self.clients(plan.target_cluster, workspace) as client:
                job = client.submit(
                    entrypoint=Entrypoint.from_command(*plan.argv),
                    name=expected.name,
                    resources=ResourceSpec(
                        cpu=plan.resources.cpu_millicores / 1000,
                        memory=plan.resources.memory_bytes,
                        disk=plan.resources.disk_bytes,
                    ),
                    environment=environment,
                    user=expected.user,
                    constraints=[region_constraint([plan.resources.region])],
                    scheduling_timeout=Duration.from_seconds(plan.retries.scheduling_timeout_seconds),
                    timeout=Duration.from_seconds(plan.retries.timeout_seconds),
                    max_retries_failure=plan.retries.failure_retries,
                    max_retries_preemption=plan.retries.preemption_retries,
                    max_task_failures=plan.retries.max_task_failures,
                    existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
                    task_image=image,
                    container_profile=job_pb2.CONTAINER_PROFILE_DEFAULT,
                    egress_policy=EGRESS_BY_NETWORK_MODE[plan.resources.network_mode],
                )
        if str(job.job_id) != plan.scheduler_job_name:
            raise ExecutionConflict("submitted Iris identity differs from the persisted descriptor")
