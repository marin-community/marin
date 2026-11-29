# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explicit desktop preparation/submission; every live root requires prior exact-job approval."""

import argparse
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from finestore.atlas.types import CodeIdentity
from iris.cli.connect import connect_controller
from iris.client import IrisClient
from iris.client.client import get_iris_ctx
from iris.cluster.runtime.entrypoint import build_runtime_entrypoint
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobName, ResourceSpec
from iris.resources.state import JobState
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync
from iris.time_proto import duration_to_proto
from iris.version import client_revision_date
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import SecretBehavior, require_secret, resolve_secret_spec
from rigging.telemetry.serialization import json_bytes
from rigging.timing import Duration
from taskforge.sandbox.image_builder import REGISTRY_CREDENTIAL_ENV, REGISTRY_CREDENTIAL_SOURCE

from experiments.post_training.task_curation.atlas_recovery.bootstrap import bootstrap_request
from experiments.post_training.task_curation.atlas_recovery.credentials import generate_credentials
from experiments.post_training.task_curation.atlas_recovery.image_build import BUILD_ROOT
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    ABSOLUTE_TIMEOUT,
    CLUSTER,
    GateManifest,
    JobKind,
    RuntimeBuildBinding,
    jobs,
)
from experiments.post_training.task_curation.atlas_recovery.preparation import (
    BUILD_IMAGE,
    BuildPlan,
    prepare_build,
    prepare_gate,
    read_small,
    reviewed_code,
    runtime_receipt_binding,
)
from experiments.post_training.task_curation.atlas_recovery.runtime_contract import ImageBuildSpec, RuntimePublished
from experiments.post_training.task_curation.atlas_recovery.sealed_objects import read_versioned


@contextmanager
def controller():
    if get_iris_ctx() is not None:
        raise ValueError("the empty-parent bootstrap cannot run inside an existing Iris context")
    with connect_controller(cluster_name=CLUSTER) as endpoint:
        if endpoint.config is None or endpoint.config.name != CLUSTER or endpoint.credentials is None:
            raise ValueError("bootstrap requires the authenticated direct 02a controller")
        yield endpoint


def _same_code(repository: Path, expected: CodeIdentity) -> None:
    if reviewed_code(repository) != expected:
        raise ValueError("the current clean landed code differs from the executable freeze")


def _workspace(plan: BuildPlan) -> bytes:
    from_ref = RuntimeBuildBinding(
        uri=plan.workspace.uri, object_version=plan.workspace.object_version, sha256=plan.workspace.sha256
    )
    # Workspaces have their own 25 MiB bound, unlike small evidence records.
    value = read_versioned(from_ref.uri, maximum_bytes=25 * 1024**2, expected_version=from_ref.object_version)
    if value is None or value.version != from_ref.object_version or len(value.data) != plan.workspace.bytes:
        raise ValueError("the reviewed bootstrap workspace is missing or changed")
    if sha256(value.data).hexdigest() != from_ref.sha256:
        raise ValueError("the reviewed bootstrap workspace digest differs")
    return value.data


def build_request(
    plan: BuildPlan,
    spec: ImageBuildSpec,
    bundle: bytes,
    secrets: dict[str, str],
) -> controller_pb2.Controller.LaunchJobRequest:
    if get_iris_ctx() is not None:
        raise ValueError("the named image-build root requires an empty native parent")
    remaining = int((spec.deadline - datetime.now(UTC)).total_seconds())
    if remaining <= 0 or remaining > ABSOLUTE_TIMEOUT:
        raise ValueError("runtime build deadline must fit the approved 45-minute bound")
    setup = [
        "uv sync --frozen --no-dev --package marin-taskforge",
        "uv sync --frozen --no-dev --inexact --package marin-finestore --extra postgres",
    ]
    environment = EnvironmentSpec(
        setup_scripts=setup, secrets=secrets, secret_behavior=SecretBehavior.ISOLATE
    ).to_proto()
    request = controller_pb2.Controller.LaunchJobRequest(
        name=BUILD_ROOT,
        entrypoint=build_runtime_entrypoint(
            Entrypoint.from_command(
                "python",
                "-m",
                "experiments.post_training.task_curation.atlas_recovery.image_build",
                "--spec",
                plan.spec.uri,
                "--sha256",
                plan.spec.sha256,
            ),
            environment,
        ),
        environment=environment,
        resources=ResourceSpec(cpu=1, memory=2 * 1024**3, disk=4 * 1024**3).to_proto(),
        replicas=1,
        existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        task_image=BUILD_IMAGE,
        container_profile=job_pb2.CONTAINER_PROFILE_DEFAULT,
        egress_policy=job_pb2.EGRESS_POLICY_INTERNET,
        client_revision_date=client_revision_date(),
        bundle_blob=bundle,
    )
    request.timeout.CopyFrom(duration_to_proto(Duration.from_seconds(remaining)))
    request.scheduling_timeout.CopyFrom(duration_to_proto(Duration.from_seconds(min(120, remaining))))
    return request


def _launch_once(
    client: ControllerServiceClientSync,
    request: controller_pb2.Controller.LaunchJobRequest,
    receipt: Path,
) -> None:
    # This is a foreground experiment bootstrap, not an alternative execution
    # authority. Retain ambiguous attempts and never auto-retry the launch RPC.
    with receipt.open("xb") as output:
        output.write(
            json_bytes(
                {"job_name": request.name, "attempted_at": datetime.now(UTC).isoformat(), "marker_to_rpc": "unpassed"}
            )
        )
    result = client.launch_job(request, timeout_ms=180_000)
    if result.job_id != request.name:
        raise ValueError("native launch response differs from its exact registered job identity")
    receipt.with_suffix(".accepted.json").write_bytes(json_bytes({"job_name": result.job_id}))


def image_build_secrets() -> dict[str, str]:
    """Resolve the publisher's pinned secret reference only at the native boundary."""
    values = {name: require_secret(name) for name in ("CW_KEY_ID", "CW_KEY_SECRET")}
    values[REGISTRY_CREDENTIAL_ENV] = resolve_secret_spec(REGISTRY_CREDENTIAL_SOURCE).value
    return values


def submit_build(plan: BuildPlan, repository: Path, receipt: Path) -> None:
    _same_code(repository, plan.code)
    spec = ImageBuildSpec.model_validate_json(read_small(plan.spec).data)
    if spec.code != plan.code or spec.deadline != plan.deadline or spec.receipt_uri != plan.receipt_uri:
        raise ValueError("build plan differs from its sealed executable spec")
    secrets = image_build_secrets()
    request = build_request(plan, spec, _workspace(plan), secrets)
    with (
        controller() as endpoint,
        ControllerServiceClientSync(
            address=endpoint.url,
            interceptors=endpoint.credentials.interceptors(),
        ) as client,
    ):
        _launch_once(client, request, receipt)


def submit_gate(ref: RuntimeBuildBinding, plan: BuildPlan, repository: Path, directory: Path) -> None:
    _same_code(repository, plan.code)
    manifest = GateManifest.model_validate_json(read_small(ref).data)
    if manifest.code != plan.code or manifest.workspace != plan.workspace:
        raise ValueError("the gate differs from its reviewed code/workspace freeze")
    runtime = RuntimePublished.model_validate_json(read_small(manifest.runtime_build).data)
    bundle = _workspace(plan)
    credentials = generate_credentials(now=datetime.now(UTC), deadline=manifest.deadline)
    storage = {name: require_secret(name) for name in ("CW_KEY_ID", "CW_KEY_SECRET")}
    requests = []
    for job in jobs():
        if job.kind not in (JobKind.POSTGRES, JobKind.CONTROL):
            continue
        secrets = credentials.postgres_secrets() if job.kind == JobKind.POSTGRES else credentials.control_secrets()
        requests.append(
            bootstrap_request(
                manifest,
                job,
                manifest_uri=ref.uri,
                workspace_bytes=bundle,
                secrets={**storage, **secrets},
                now=datetime.now(UTC),
            )
        )
    directory.mkdir(parents=True, exist_ok=False)
    with controller() as endpoint:
        with IrisClient.remote(endpoint.url, workspace=None, credentials=endpoint.credentials) as reader:
            for name in (BUILD_ROOT, runtime.build_job_id, runtime.push_job_id):
                status = reader.job_status(JobName.from_wire(name))
                if str(status.job_id) != name or status.state != JobState.SUCCEEDED:
                    raise ValueError("runtime preparation must be independently terminal before gate allocation")
        with ControllerServiceClientSync(
            address=endpoint.url, interceptors=endpoint.credentials.interceptors()
        ) as client:
            for request in requests:
                _launch_once(
                    client, request, directory / ("postgres.attempt.json" if request.ports else "control.attempt.json")
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verb", choices=("prepare-build", "submit-build", "prepare-gate", "submit-gate"))
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-plan", type=Path)
    parser.add_argument("--evidence-ref", type=Path)
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.verb == "prepare-build":
        prepare_build(args.repository.resolve(), args.output)
        return
    if args.build_plan is None:
        parser.error("this verb requires --build-plan")
    plan = BuildPlan.model_validate_json(args.build_plan.read_bytes())
    if args.verb == "submit-build":
        submit_build(plan, args.repository.resolve(), args.output)
        return
    if args.evidence_ref is None and args.verb == "submit-gate":
        parser.error("submit-gate requires --evidence-ref")
    ref = (
        RuntimeBuildBinding.model_validate_json(args.evidence_ref.read_bytes())
        if args.evidence_ref is not None
        else runtime_receipt_binding(plan)
    )
    if args.verb == "prepare-gate":
        _same_code(args.repository.resolve(), plan.code)
        prepare_gate(plan, ref, args.output)
    else:
        submit_gate(ref, plan, args.repository.resolve(), args.output)


if __name__ == "__main__":
    main()
