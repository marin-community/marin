# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the two explicitly named root requests without ambient parent inheritance."""

from datetime import datetime
from hashlib import sha256

from iris.client.client import get_iris_ctx
from iris.cluster.runtime.entrypoint import build_runtime_entrypoint
from iris.cluster.types import Entrypoint, ResourceSpec
from iris.rpc import controller_pb2, job_pb2
from iris.time_proto import duration_to_proto
from iris.version import client_revision_date
from rigging.timing import Duration

from experiments.post_training.task_curation.atlas_recovery.control import manifest_sha256
from experiments.post_training.task_curation.atlas_recovery.manifest import GateJob, GateManifest, JobKind, jobs
from experiments.post_training.task_curation.atlas_recovery.runtime_identity import RUNTIME_PYTHON


def bootstrap_request(
    manifest: GateManifest,
    job: GateJob,
    *,
    manifest_uri: str,
    workspace_bytes: bytes,
    secrets: dict[str, str],
    now: datetime,
) -> controller_pb2.Controller.LaunchJobRequest:
    """Build a root request; the launcher must use the manifest's direct 02a controller.

    Runtime identity, task tokens and secret-file mounting remain Iris-owned.
    No existing Iris context is removed or rewritten to permit root submission.
    """
    if get_iris_ctx() is not None:
        raise ValueError("bootstrap roots cannot be submitted from an existing Iris job")
    if job not in jobs() or job.kind not in (JobKind.POSTGRES, JobKind.CONTROL):
        raise ValueError("only the two registered infrastructure roots use bootstrap")
    if (
        sha256(workspace_bytes).hexdigest() != manifest.workspace.sha256
        or len(workspace_bytes) != manifest.workspace.bytes
    ):
        raise ValueError("bootstrap workspace differs from the frozen artifact")
    remaining = int((manifest.deadline - now).total_seconds())
    if remaining <= 0 or now < manifest.started_at:
        raise ValueError("the absolute gate deadline is expired or has not started")
    # EnvironmentConfig is explicit: EnvironmentSpec's defaults would become
    # inherited parent env and correctly fail the audited child adapter's gate.
    environment = job_pb2.EnvironmentConfig(secrets=secrets)
    entrypoint = Entrypoint.from_command(
        RUNTIME_PYTHON,
        "-m",
        "experiments.post_training.task_curation.atlas_recovery",
        job.kind.value,
        "--manifest",
        manifest_uri,
        "--sha256",
        manifest_sha256(manifest),
    )
    request = controller_pb2.Controller.LaunchJobRequest(
        name=job.name,
        entrypoint=build_runtime_entrypoint(entrypoint, environment),
        environment=environment,
        resources=ResourceSpec(
            cpu=job.cpu_millicores / 1000,
            memory=job.memory_bytes,
            disk=job.disk_bytes,
        ).to_proto(),
        ports=["postgres"] if job.kind == JobKind.POSTGRES else [],
        replicas=1,
        existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
        max_retries_failure=job.failure_retries,
        max_retries_preemption=0,
        max_task_failures=job.failure_retries,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
        task_image=manifest.runtime_image,
        container_profile=job_pb2.CONTAINER_PROFILE_DEFAULT,
        egress_policy=job_pb2.EGRESS_POLICY_CLUSTER,
        client_revision_date=client_revision_date(),
        bundle_blob=workspace_bytes,
    )
    request.timeout.CopyFrom(duration_to_proto(Duration.from_seconds(min(job.timeout, remaining))))
    request.scheduling_timeout.CopyFrom(duration_to_proto(Duration.from_seconds(min(120, remaining))))
    return request
