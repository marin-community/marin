# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for pod manifest building: naming, env vars, volumes, constraints, init containers."""

import json
import os
import subprocess
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

import pytest
from iris.cluster.backends.k8s.output_contract import output_policy_from_environment
from iris.cluster.backends.k8s.tasks import (
    K8sTaskProvider,
    PodConfig,
)
from iris.cluster.config import EgressAllowlistConfig, TaskOutputPolicy
from iris.cluster.constraints import Constraint, ConstraintOp
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.controller.task_state import RunningTaskEntry
from iris.cluster.egress import parse_egress_rules
from iris.cluster.platforms.k8s.constants import EGRESS_LABEL, RDMA_RESOURCE, SECRET_FILE_MODE, SECRET_GROUP
from iris.cluster.platforms.k8s.coreweave_topology import (
    COSCHEDULE_NVLINK_DOMAIN,
    CW_LABEL_NVLINK_DOMAIN,
    NVL72_GPUS_PER_NODE,
    RACK_SIZE,
    SCHEDULABLE_RACK_NODES,
    KueueTopologyBinding,
    TopologyMode,
)
from iris.cluster.platforms.k8s.fake import InMemoryK8sService
from iris.cluster.platforms.k8s.types import K8sResource, parse_k8s_quantity
from iris.cluster.runtime.env import STANDARD_MOUNTS
from iris.cluster.runtime.types import MountKind
from iris.cluster.types import JobName
from iris.rpc import job_pb2
from iris.testing.k8s import (
    add_eq_constraint,
    common_env_from_req,
    k8s_backend_descriptor,
    make_batch,
    make_pod,
    make_run_req,
    pod_config,
)

INFRASTRUCTURE_FAILURE_REASONS = ("DeadlineExceeded", "Evicted", "Preempting")
KUEUE_POD_GROUP_NAME = "kueue.x-k8s.io/pod-group-name"
KUEUE_POD_GROUP_POD_INDEX = "kueue.x-k8s.io/pod-group-pod-index"
KUEUE_POD_GROUP_TOTAL = "kueue.x-k8s.io/pod-group-total-count"
KUEUE_PREFERRED_TOPOLOGY = "kueue.x-k8s.io/podset-preferred-topology"
KUEUE_PRIORITY_CLASS = "kueue.x-k8s.io/priority-class"
KUEUE_QUEUE_NAME = "kueue.x-k8s.io/queue-name"
KUEUE_REQUIRED_TOPOLOGY = "kueue.x-k8s.io/podset-required-topology"
KUEUE_SLICE_REQUIRED_TOPOLOGY = "kueue.x-k8s.io/podset-slice-required-topology"
KUEUE_SLICE_SIZE = "kueue.x-k8s.io/podset-slice-size"
LABEL_JOB_ID = "iris.job_id"
LABEL_TASK_HASH = "iris.task_hash"
LABEL_TASK_ID = "iris.task_id"

# These are Kubernetes wire keys, not Iris implementation symbols. Keep the
# established test names while sourcing them from the external manifest contract.
_INFRASTRUCTURE_FAILURE_REASONS = INFRASTRUCTURE_FAILURE_REASONS
_KUEUE_POD_GROUP_NAME = KUEUE_POD_GROUP_NAME
_KUEUE_POD_GROUP_POD_INDEX = KUEUE_POD_GROUP_POD_INDEX
_KUEUE_POD_GROUP_TOTAL = KUEUE_POD_GROUP_TOTAL
_KUEUE_PREFERRED_TOPOLOGY = KUEUE_PREFERRED_TOPOLOGY
_KUEUE_PRIORITY_CLASS = KUEUE_PRIORITY_CLASS
_KUEUE_QUEUE_NAME = KUEUE_QUEUE_NAME
_KUEUE_REQUIRED_TOPOLOGY = KUEUE_REQUIRED_TOPOLOGY
_KUEUE_SLICE_REQUIRED_TOPOLOGY = KUEUE_SLICE_REQUIRED_TOPOLOGY
_KUEUE_SLICE_SIZE = KUEUE_SLICE_SIZE
_LABEL_JOB_ID = LABEL_JOB_ID
_LABEL_TASK_HASH = LABEL_TASK_HASH


def _dispatch(
    request: job_pb2.RunTaskRequest,
    config: PodConfig,
    *,
    regions: tuple[str, ...] = ("US-WEST-04A",),
    k8s: InMemoryK8sService | None = None,
) -> tuple[list[TaskUpdate], dict[K8sResource, list[dict]]]:
    """Dispatch one request through the provider and snapshot its K8s effects."""
    if k8s is None:
        k8s = InMemoryK8sService(namespace=config.namespace)
    provider = K8sTaskProvider(
        descriptor=k8s_backend_descriptor(advertised_attributes={"region": set(regions)}),
        kubectl=k8s,
        pods=config,
        cluster_scan_interval=0.0,
    )
    try:
        updates = provider.sync(make_batch(tasks_to_run=[request]))
        resources = {
            resource: deepcopy(k8s.list_json(resource))
            for resource in (
                K8sResource.PODS,
                K8sResource.CONFIGMAPS,
                K8sResource.PDBS,
                K8sResource.CILIUM_NETWORK_POLICIES,
                K8sResource.SECRETS,
            )
        }
    finally:
        provider.close()
    return updates, resources


def _build_pod_manifest(request: job_pb2.RunTaskRequest, config: PodConfig) -> dict:
    updates, resources = _dispatch(request, config)
    if updates:
        raise ValueError(updates[0].error)
    pods = resources[K8sResource.PODS]
    assert len(pods) == 1
    return pods[0]


def _rejected_dispatch(request: job_pb2.RunTaskRequest, config: PodConfig) -> TaskUpdate:
    updates, resources = _dispatch(request, config)
    assert resources[K8sResource.PODS] == []
    assert len(updates) == 1
    assert updates[0].new_state == job_pb2.TASK_STATE_FAILED
    return updates[0]


def _pod_name(task_id: JobName, attempt_id: int, attempt_uid: str = "") -> str:
    request = make_run_req(task_id.to_wire(), attempt_id=attempt_id, attempt_uid=attempt_uid)
    return _build_pod_manifest(request, pod_config())["metadata"]["name"]


def _task_hash(task_id: str) -> str:
    if not task_id.startswith("/"):
        task_id = f"/{task_id}/0"
    manifest = _build_pod_manifest(make_run_req(task_id), pod_config())
    return manifest["metadata"]["labels"][LABEL_TASK_HASH]


def _sanitize_label_value(value: str) -> str:
    manifest = _build_pod_manifest(make_run_req(f"/{value}/0"), pod_config())
    return manifest["metadata"]["labels"][LABEL_JOB_ID]


def _task_update_from_pod(
    entry: RunningTaskEntry,
    pod: dict,
    workload: dict | None = None,
) -> TaskUpdate:
    """Observe a K8s pod through the provider's public reconciliation boundary."""
    k8s = InMemoryK8sService(namespace="iris")
    provider = K8sTaskProvider(
        descriptor=k8s_backend_descriptor(), kubectl=k8s, pods=pod_config(), cluster_scan_interval=0.0
    )
    try:
        request = make_run_req(
            entry.task_id.to_wire(),
            attempt_id=entry.attempt_id,
            attempt_uid=entry.attempt_uid,
        )
        provider.sync(make_batch(tasks_to_run=[request]))
        applied = k8s.list_json(K8sResource.PODS)[0]
        observed = deepcopy(pod)
        observed["kind"] = "Pod"
        observed["metadata"] = {**applied["metadata"], **observed.get("metadata", {})}
        observed["metadata"]["name"] = applied["metadata"]["name"]
        k8s.seed_resource(K8sResource.PODS, applied["metadata"]["name"], observed)
        if workload is not None:
            name = workload.get("metadata", {}).get("name", "workload")
            k8s.seed_resource(K8sResource.WORKLOADS, name, deepcopy(workload))
        updates = provider.sync(make_batch(running_tasks=[entry]))
        assert len(updates) == 1
        return updates[0]
    finally:
        provider.close()


def _pod_failure_state(pod: dict) -> int:
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    return _task_update_from_pod(entry, pod).new_state


def _constraints_to_node_selector(constraints: Sequence[job_pb2.Constraint]) -> dict[str, str]:
    request = make_run_req("/job/0")
    request.constraints.extend(constraints)
    return _build_pod_manifest(request, pod_config())["spec"].get("nodeSelector", {})


def _job_id_from_task(task_id: JobName) -> str:
    manifest = _build_pod_manifest(make_run_req(task_id.to_wire()), pod_config())
    return manifest["metadata"]["labels"][LABEL_JOB_ID]


def _build_volumes_and_mounts(cache_dir: str, has_accelerator: bool) -> tuple[list[dict], list[dict]]:
    request = make_run_req("/job/0")
    if has_accelerator:
        request.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="A100", count=1))
    manifest = _build_pod_manifest(request, pod_config(cache_dir=cache_dir))
    return manifest["spec"]["volumes"], manifest["spec"]["containers"][0]["volumeMounts"]


def _security_context(profile: int, has_tpu: bool) -> dict:
    request = make_run_req("/job/0")
    request.container_profile = profile
    if has_tpu:
        request.resources.device.tpu.CopyFrom(job_pb2.TpuDevice(variant="v4", count=4))
    return _build_pod_manifest(request, pod_config())["spec"]["containers"][0]["securityContext"]


def _build_task_script(request: job_pb2.RunTaskRequest) -> str:
    return _build_pod_manifest(request, pod_config())["spec"]["containers"][0]["command"][2]


def test_task_output_policy_adds_uploader_and_dedicated_volume() -> None:
    request = make_run_req("/user/job/0", attempt_uid="0123456789abcdef")
    request.environment.secrets.update({"CW_KEY_ID": "user-key", "CW_KEY_SECRET": "user-secret"})
    manifest = _build_pod_manifest(
        request,
        pod_config(logship_image="iris-controller", task_outputs=TaskOutputPolicy()),
    )

    uploader = next(container for container in manifest["spec"]["containers"] if container["name"] == "output-uploader")
    mounts = {mount["name"]: mount["mountPath"] for mount in uploader["volumeMounts"]}
    env = {entry["name"]: entry["value"] for entry in uploader["env"]}
    assert mounts == {
        "task-outputs": "/iris/outputs",
        "output-control": "/iris/output-control",
        "job-storage-secrets": "/run/rigging/storage-secrets",
    }
    assert env["IRIS_ATTEMPT_UID"] == "0123456789abcdef"
    assert env["IRIS_TASK_OUTPUT_TTL_DAYS"] == "7"
    assert output_policy_from_environment(env) == TaskOutputPolicy()
    task = next(container for container in manifest["spec"]["containers"] if container["name"] == "task")
    task_env = {entry["name"]: entry.get("value") for entry in task["env"]}
    for container_env in (env, task_env):
        assert container_env["AWS_SHARED_CREDENTIALS_FILE"].endswith("/.aws-credentials")
        assert not {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "CW_KEY_ID", "CW_KEY_SECRET"} & container_env.keys()


def test_succeeded_pod_reports_uploader_archive() -> None:
    entry = RunningTaskEntry(task_id=JobName.from_wire("/user/job/0"), attempt_id=0, attempt_uid="uid")
    pod = make_pod("ignored", "Succeeded", exit_code=0)
    pod["status"]["containerStatuses"] = [
        {"name": "task", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}},
        {
            "name": "output-uploader",
            "state": {
                "terminated": {
                    "exitCode": 0,
                    "message": json.dumps(
                        {
                            "state": "TASK_OUTPUT_ARCHIVE_STATE_UPLOADED",
                            "uri": "s3://bucket/tmp/ttl=7d/outputs.tar.zst",
                            "size_bytes": "42",
                            "retention": "TASK_OUTPUT_ARCHIVE_RETENTION_TTL",
                            "ttl_days": 7,
                        }
                    ),
                }
            },
        },
    ]

    update = _task_update_from_pod(entry, pod)

    assert update.new_state == job_pb2.TASK_STATE_SUCCEEDED
    assert update.output_archive.uri == "s3://bucket/tmp/ttl=7d/outputs.tar.zst"
    assert update.output_archive.size_bytes == 42


def test_terminated_uploader_without_result_reports_failure() -> None:
    entry = RunningTaskEntry(task_id=JobName.from_wire("/user/job/0"), attempt_id=0, attempt_uid="uid")
    pod = make_pod("ignored", "Failed", exit_code=0)
    pod["status"]["containerStatuses"] = [
        {"name": "task", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}},
        {"name": "output-uploader", "state": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}}},
    ]

    update = _task_update_from_pod(entry, pod)

    assert update.new_state == job_pb2.TASK_STATE_SUCCEEDED
    assert update.output_archive.state == job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_STATE_FAILED
    assert "OOMKilled (exit code 137)" in update.output_archive.error


@dataclass(frozen=True)
class _InitContainerSpec:
    containers: list[dict]
    workdir_volumes: list[dict]
    configmap_name: str | None


def _build_init_container_spec(
    request: job_pb2.RunTaskRequest,
    _pod_name_hint: str,
    default_image: str,
    controller_address: str | None,
) -> _InitContainerSpec:
    manifest = _build_pod_manifest(
        request,
        pod_config(default_image=default_image, controller_address=controller_address),
    )
    workdir_volumes = [volume for volume in manifest["spec"]["volumes"] if volume["name"] == "workdir-files"]
    configmap_name = workdir_volumes[0]["configMap"]["name"] if workdir_volumes else None
    stage_workdir = [
        container for container in manifest["spec"].get("initContainers", []) if container["name"] == "stage-workdir"
    ]
    return _InitContainerSpec(stage_workdir, workdir_volumes, configmap_name)


def _is_coordinator_task(request: job_pb2.RunTaskRequest) -> bool:
    _updates, resources = _dispatch(request, pod_config())
    return bool(resources[K8sResource.PDBS])


def _pod_group_name(task_id: JobName, attempt_id: int) -> str:
    request = make_run_req(
        task_id.to_wire(),
        attempt_id=attempt_id,
        num_tasks=2,
        coscheduling_group_by="leafgroup",
    )
    manifest = _build_pod_manifest(request, pod_config())
    return manifest["metadata"]["labels"][KUEUE_POD_GROUP_NAME]


# ---------------------------------------------------------------------------
# Pod naming
# ---------------------------------------------------------------------------


def test_pod_name_sanitizes_slashes():
    name = _pod_name(JobName.from_wire("/smoke-job/0"), 1)
    assert "/" not in name
    assert name.startswith("iris-")
    assert name.islower()


def test_pod_name_length_limit():
    long_task = "/a" * 50
    name = _pod_name(JobName.from_wire(long_task), 0)
    assert len(name) <= 63


def test_pod_name_deterministic():
    task = JobName.from_wire("/test-job/42")
    assert _pod_name(task, 0) == _pod_name(task, 0)
    assert _pod_name(task, 0) != _pod_name(task, 1)


def test_pod_name_preserves_attempt_suffix_with_long_task_id():
    long_task = JobName.from_wire("/a" * 40)
    name_0 = _pod_name(long_task, 0)
    name_1 = _pod_name(long_task, 1)
    name_999 = _pod_name(long_task, 999)
    assert len(name_0) <= 63
    assert len(name_1) <= 63
    assert len(name_999) <= 63
    assert name_0 != name_1, "different attempts must produce different pod names"
    assert name_0.endswith("-0")
    assert name_1.endswith("-1")
    assert name_999.endswith("-999")


def test_pod_annotation_preserves_full_task_id_for_node_metrics():
    task_id = "/power/" + "long-coordinator-name-" * 8 + "/workers/0"
    manifest = _build_pod_manifest(make_run_req(task_id), pod_config())

    assert manifest["metadata"]["annotations"][LABEL_TASK_ID] == task_id


def test_pod_name_different_tasks_never_collide():
    task_a = JobName.from_wire("/a" * 40 + "-suffix-1")
    task_b = JobName.from_wire("/a" * 40 + "-suffix-2")
    assert _pod_name(task_a, 1) != _pod_name(
        task_b, 1
    ), "sibling tasks with the same long prefix must have different pod names"


# ---------------------------------------------------------------------------
# Pod manifest building
# ---------------------------------------------------------------------------


def test_build_pod_manifest_fields():
    req = make_run_req("/test-job/0", attempt_id=2)
    manifest = _build_pod_manifest(req, pod_config())

    assert manifest["kind"] == "Pod"
    assert manifest["metadata"]["namespace"] == "iris"
    assert manifest["spec"]["restartPolicy"] == "Never"

    container = manifest["spec"]["containers"][0]
    assert container["image"] == "myrepo/iris:latest"
    assert container["command"][0] == "bash"
    assert container["command"][1] == "-lc"
    assert "exec python train.py" in container["command"][2]

    # CPU is requested only (no limit) so containers can burst onto idle node
    # CPU; memory is both requested and limited (overshoot is fatal).
    assert container["resources"]["requests"]["cpu"] == "1000m"
    assert "cpu" not in container["resources"].get("limits", {})
    assert container["resources"]["limits"]["memory"] == str(4 * 1024**3)
    assert container["resources"]["requests"]["memory"] == str(4 * 1024**3)


def test_build_pod_manifest_defaults_image_when_no_override():
    req = make_run_req("/test-job/0")
    manifest = _build_pod_manifest(req, pod_config(default_image="myrepo/iris:latest"))
    assert manifest["spec"]["containers"][0]["image"] == "myrepo/iris:latest"


def test_build_pod_manifest_honors_task_image_override():
    """RunTaskRequest.task_image overrides the task container image. The init
    container keeps default_image (see _build_init_container_spec) since it runs
    iris's own bundle_fetch tooling."""
    req = make_run_req("/test-job/0")
    req.task_image = "myrepo/custom:v9"
    manifest = _build_pod_manifest(req, pod_config(default_image="myrepo/iris:latest"))
    assert manifest["spec"]["containers"][0]["image"] == "myrepo/custom:v9"


def test_build_pod_manifest_env_vars():
    req = make_run_req("/test-job/0")
    req.environment.env_vars["MY_VAR"] = "hello"
    manifest = _build_pod_manifest(req, pod_config())
    env_names = {e["name"] for e in manifest["spec"]["containers"][0]["env"]}
    assert "MY_VAR" in env_names
    assert "IRIS_JOB_ID" in env_names
    assert "IRIS_TASK_ID" in env_names
    assert "IRIS_NUM_TASKS" in env_names
    assert "IRIS_BIND_HOST" in env_names
    assert "IRIS_WORKDIR" in env_names
    assert "IRIS_ADVERTISE_HOST" in env_names


@pytest.mark.parametrize(("grace_ms", "pod_grace"), [(60001, 66), (600000, 605)])
def test_pod_termination_grace_uses_typed_budget_and_overrides_user_env(grace_ms, pod_grace):
    req = make_run_req("/test-job/0")
    req.termination_grace.milliseconds = grace_ms
    req.environment.env_vars["IRIS_TERMINATION_GRACE_MS"] = "999999"
    manifest = _build_pod_manifest(req, pod_config())
    assert manifest["spec"]["terminationGracePeriodSeconds"] == pod_grace
    env = {entry["name"]: entry.get("value") for entry in manifest["spec"]["containers"][0]["env"]}
    assert env["IRIS_TERMINATION_GRACE_MS"] == str(grace_ms)
    assert "IRIS_TERMINATION_GRACE_MS" not in json.loads(env["IRIS_JOB_ENV"])


def test_build_pod_manifest_secret_is_required_and_read_only():
    req = make_run_req("/test-job/0")
    req.environment.secrets["custom"] = "secret-value"
    manifest = _build_pod_manifest(req, pod_config())
    container = manifest["spec"]["containers"][0]
    assert "envFrom" not in container
    assert {"name": "job-secrets", "mountPath": "/run/rigging/secrets", "readOnly": True} in container["volumeMounts"]
    volume = next(v for v in manifest["spec"]["volumes"] if v["name"] == "job-secrets")
    assert volume["secret"]["secretName"].endswith("-secrets")
    assert volume["secret"]["defaultMode"] == 0o440


def test_build_pod_manifest_no_env_secret_omits_envfrom():
    req = make_run_req("/test-job/0")
    manifest = _build_pod_manifest(req, pod_config())
    assert "envFrom" not in manifest["spec"]["containers"][0]


def test_build_pod_manifest_task_container_falls_back_to_logs_on_error():
    """The task container captures its tail log output into terminated.message
    on a non-zero exit, instead of leaving operators with a bare "Error" reason
    and no clue what actually happened."""
    req = make_run_req("/test-job/0")
    manifest = _build_pod_manifest(req, pod_config())
    container = manifest["spec"]["containers"][0]
    assert container["terminationMessagePolicy"] == "FallbackToLogsOnError"


def test_build_pod_manifest_gpu():
    req = make_run_req("/test-job/0")
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="A100", count=4))
    manifest = _build_pod_manifest(req, pod_config())
    limits = manifest["spec"]["containers"][0]["resources"]["limits"]
    assert limits["nvidia.com/gpu"] == "4"
    assert "rdma/ib" not in limits


def test_build_pod_manifest_gpu_host_network_requests_rdma():
    req = make_run_req("/test-job/0")
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="A100", count=4))
    manifest = _build_pod_manifest(req, pod_config(host_network=True))
    limits = manifest["spec"]["containers"][0]["resources"]["limits"]
    assert limits["nvidia.com/gpu"] == "4"
    assert limits["rdma/ib"] == "4"


def test_build_pod_manifest_runtime_label():
    req = make_run_req("/test-job/0")
    manifest = _build_pod_manifest(req, pod_config())
    assert manifest["metadata"]["labels"]["iris.runtime"] == "iris-kubernetes"


def test_build_pod_manifest_task_hash_label():
    req = make_run_req("/test-job/0")
    manifest = _build_pod_manifest(req, pod_config())
    labels = manifest["metadata"]["labels"]
    assert labels[_LABEL_TASK_HASH] == _task_hash("/test-job/0")
    assert len(labels[_LABEL_TASK_HASH]) <= 63
    assert labels[_LABEL_TASK_HASH].isalnum()


def test_pod_name_embeds_attempt_uid():
    """The uid is part of the pod name, so two incarnations of the same
    (task, attempt) get distinct names and never collide on create. An empty uid
    keeps the pre-uid name for back-compat."""
    task = JobName.from_wire("/test-job/0")
    with_old = _pod_name(task, 0, "olduid0000000000")
    with_new = _pod_name(task, 0, "newuid1111111111")
    assert with_old != with_new
    assert with_old.endswith("-olduid0000000000")
    assert _pod_name(task, 0, "") == _pod_name(task, 0)


def test_build_pod_manifest_pod_name_carries_uid():
    manifest = _build_pod_manifest(make_run_req("/test-job/0", attempt_uid="abcd1234abcd1234"), pod_config())
    assert manifest["metadata"]["name"] == _pod_name(JobName.from_wire("/test-job/0"), 0, "abcd1234abcd1234")


def test_task_hash_distinct_for_sanitization_collisions():
    base = "a" * 63
    id_a = base + "X"
    id_b = base + "Y"
    assert _sanitize_label_value(id_a) == _sanitize_label_value(id_b), "precondition: same sanitized value"
    assert _task_hash(id_a) != _task_hash(id_b), "hashes must be distinct"


# ---------------------------------------------------------------------------
# Phase -> state mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phase,expected_state",
    [
        ("Pending", job_pb2.TASK_STATE_BUILDING),
        ("Running", job_pb2.TASK_STATE_RUNNING),
        ("Succeeded", job_pb2.TASK_STATE_SUCCEEDED),
        ("Failed", job_pb2.TASK_STATE_FAILED),
    ],
)
def test_task_update_from_pod_phases(phase, expected_state):
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    pod = make_pod("iris-job-0-0", phase, exit_code=1 if phase == "Failed" else None)
    update = _task_update_from_pod(entry, pod)
    assert update.new_state == expected_state


def test_task_update_failed_has_exit_code():
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    pod = make_pod("iris-job-0-0", "Failed", exit_code=42, reason="Error")
    update = _task_update_from_pod(entry, pod)
    assert update.exit_code == 42
    assert update.new_state == job_pb2.TASK_STATE_FAILED


@pytest.mark.parametrize("reason", sorted(_INFRASTRUCTURE_FAILURE_REASONS))
def test_task_update_infrastructure_failure_is_worker_failed(reason):
    """Evicted, Preempting, etc. should be WORKER_FAILED, not FAILED."""
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    pod = make_pod("iris-job-0-0", "Failed", exit_code=137, reason=reason)
    update = _task_update_from_pod(entry, pod)
    assert update.new_state == job_pb2.TASK_STATE_WORKER_FAILED
    assert update.exit_code == 137


def test_task_update_oom_killed_is_application_failure():
    """OOMKilled is a misconfiguration, not infrastructure — should be FAILED."""
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    pod = make_pod("iris-job-0-0", "Failed", exit_code=137, reason="OOMKilled", message="process output")
    update = _task_update_from_pod(entry, pod)
    assert update.new_state == job_pb2.TASK_STATE_FAILED
    assert update.error == update.terminal_reason
    assert update.error == "OOMKilled: process output"
    assert update.exit_code == 137


def test_task_update_application_error_is_failed():
    """Non-zero exit with reason 'Error' is an application failure, not infrastructure."""
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    pod = make_pod("iris-job-0-0", "Failed", exit_code=1, reason="Error")
    update = _task_update_from_pod(entry, pod)
    assert update.new_state == job_pb2.TASK_STATE_FAILED
    assert update.exit_code == 1


def test_task_update_error_prefers_termination_message_over_bare_reason():
    """With terminationMessagePolicy: FallbackToLogsOnError, the kubelet fills in
    ``message`` with the container's tail log output on a non-zero exit. This is
    the real payoff of that manifest field: _extract_error already prefers a
    non-empty message over the generic "Error" reason, so the actual crash
    (traceback, fatal-error banner, ...) reaches the task/job error instead."""
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    message = "RuntimeError: CUDA error: an illegal memory access was encountered\n" * 20
    pod = make_pod(
        "iris-job-0-0",
        "Failed",
        exit_code=1,
        reason="Error",
        message=message,
    )
    update = _task_update_from_pod(entry, pod)
    assert update.error == message
    assert update.terminal_reason is not None
    assert len(update.terminal_reason) == 500
    assert update.error.startswith(update.terminal_reason)


def test_pod_level_eviction_reason_is_worker_failed():
    pod: dict = {
        "metadata": {"name": "test"},
        "status": {"phase": "Failed", "reason": "Evicted", "containerStatuses": []},
    }
    assert _pod_failure_state(pod) == job_pb2.TASK_STATE_WORKER_FAILED


def _add_condition(pod: dict, type_: str, status: str, reason: str = "") -> dict:
    pod["status"].setdefault("conditions", []).append({"type": type_, "status": status, "reason": reason})
    return pod


@pytest.mark.parametrize("reason", ["PreemptionByScheduler", "TerminationByKubelet", "EvictionByEvictionAPI"])
def test_task_update_disruption_target_is_preempted(reason):
    """A preemption SIGKILLed after grace surfaces as reason='Error' exit 137 — not in
    the reason whitelist — but the control plane's DisruptionTarget condition marks it
    as a disruption, so it must be PREEMPTED (preemption budget), not FAILED."""
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    pod = make_pod("iris-job-0-0", "Failed", exit_code=137, reason="Error")
    _add_condition(pod, "DisruptionTarget", "True", reason)
    update = _task_update_from_pod(entry, pod)
    assert update.new_state == job_pb2.TASK_STATE_PREEMPTED
    assert update.exit_code == 137


def test_task_update_kueue_termination_target_is_preempted():
    """Kueue preemption uses TerminationTarget rather than Kubernetes'
    DisruptionTarget; preserve that authoritative cause instead of charging a
    SIGKILL-shaped exit as an application failure."""
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    pod = make_pod("iris-job-0-0", "Failed", exit_code=137, reason="Error")
    message = "Preempted to accommodate an interactive workload due to ClusterQueue prioritization"
    _add_condition(pod, "TerminationTarget", "True", "WorkloadEvictedDueToPreempted")
    pod["status"]["conditions"][-1]["message"] = message

    update = _task_update_from_pod(entry, pod)

    assert update.new_state == job_pb2.TASK_STATE_PREEMPTED
    assert update.exit_code == 137
    assert update.terminal_reason is not None
    assert "WorkloadEvictedDueToPreempted" in update.terminal_reason
    assert update.error == update.terminal_reason


def test_task_update_oom_killed_without_disruption_target_stays_application_failure():
    """A self-inflicted cgroup OOM carries no DisruptionTarget condition, so it stays a
    FAILED (misconfigured job) even though it also exits 137 — the condition, not the
    exit code, is what distinguishes preemption from OOM guilt."""
    entry = RunningTaskEntry(task_id=JobName.from_wire("/job/0"), attempt_id=0)
    pod = make_pod("iris-job-0-0", "Failed", exit_code=137, reason="OOMKilled")
    update = _task_update_from_pod(entry, pod)
    assert update.new_state == job_pb2.TASK_STATE_FAILED


def test_disruption_target_condition_status_false_is_not_infrastructure():
    """A DisruptionTarget condition with status != 'True' does not mark a disruption."""
    pod = make_pod("iris-job-0-0", "Failed", exit_code=1, reason="Error")
    _add_condition(pod, "DisruptionTarget", "False", "")
    assert _pod_failure_state(pod) == job_pb2.TASK_STATE_FAILED


# ---------------------------------------------------------------------------
# Node resource parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("2", 2),
        ("500m", 500),
        ("4Gi", 4 * 1024**3),
        ("1024Mi", 1024 * 1024**2),
        ("100Ki", 100 * 1024),
        ("2G", 2 * 10**9),
        ("0", 0),
        ("", 0),
    ],
)
def test_parse_k8s_quantity(value, expected):
    assert parse_k8s_quantity(value) == expected


def test_parse_k8s_quantity_decimal():
    """Decimal quantities like '1.5' are parsed correctly."""
    assert parse_k8s_quantity("1.5") == 1
    assert parse_k8s_quantity("0.5Gi") == 0.5 * 1024**3


# ---------------------------------------------------------------------------
# Constraint -> nodeSelector mapping
# ---------------------------------------------------------------------------


def test_constraints_to_node_selector_pool():
    req = make_run_req("/my-job/task-0", attempt_id=1)
    add_eq_constraint(req, "pool", "h100-8x")

    manifest = _build_pod_manifest(req, pod_config())
    assert manifest["spec"]["nodeSelector"] == {"iris.pool": "h100-8x"}


def test_nvlink_domain_exclusion_requires_node_affinity_with_pool_selector():
    request = make_run_req("/excluded-rack/0")
    add_eq_constraint(request, "pool", "gb200")
    # Real submit path: Constraint.create keeps the Kubernetes label spelling on
    # the wire, matching the uppercase `ds.coreweave.com/nvlink.domain` values
    # observed on cw-us-east-08a Nodes (DH1-<rack>-US-EAST-08A).
    request.constraints.append(
        Constraint.create(key=COSCHEDULE_NVLINK_DOMAIN, op=ConstraintOp.NE, value="DH1-136-US-EAST-08A").to_proto()
    )

    manifest = _build_pod_manifest(request, pod_config())

    assert manifest["spec"]["nodeSelector"] == {"iris.pool": "gb200"}
    required = manifest["spec"]["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    assert required == {
        "nodeSelectorTerms": [
            {
                "matchExpressions": [
                    {
                        "key": CW_LABEL_NVLINK_DOMAIN,
                        "operator": "NotIn",
                        "values": ["DH1-136-US-EAST-08A"],
                    }
                ]
            }
        ]
    }


def test_nvlink_domain_exclusion_keeps_the_task_off_the_excluded_rack_node():
    """The exclusion must place the pod on a healthy rack, never the excluded one.

    Node pools carry the real `ds.coreweave.com/nvlink.domain` spelling seen on
    cw-us-east-08a: excluding rack 136 must keep the pod off every DH1-136 node.
    """
    k8s = InMemoryK8sService(namespace="iris")
    k8s.add_node_pool("r136", labels={CW_LABEL_NVLINK_DOMAIN: "DH1-136-US-EAST-08A"})
    k8s.add_node_pool("r137", labels={CW_LABEL_NVLINK_DOMAIN: "DH1-137-US-EAST-08A"})
    request = make_run_req("/excluded-rack/0")
    request.constraints.append(
        Constraint.create(key=COSCHEDULE_NVLINK_DOMAIN, op=ConstraintOp.NE, value="DH1-136-US-EAST-08A").to_proto()
    )

    _, resources = _dispatch(request, pod_config(), regions=("US-EAST-08A",), k8s=k8s)

    pods = resources[K8sResource.PODS]
    assert len(pods) == 1
    assert pods[0]["spec"]["nodeName"] == "r137-0"


def test_region_constraint_does_not_become_node_selector():
    # Region dispatch is validated against the backend's advertised regions and is
    # never translated to a Node selector: no CoreWeave Node carries `iris.region`.
    req = make_run_req("/my-job/task-0")
    add_eq_constraint(req, "region", "US-WEST-04A")

    manifest = _build_pod_manifest(req, pod_config())
    assert "nodeSelector" not in manifest["spec"]


@pytest.mark.parametrize("regions", [("US-EAST-08A",), ()])
def test_region_mismatch_rejects_dispatch_before_creating_a_pod(regions):
    # Pins the dispatch path, not nodeSelector propagation: a required region the
    # backend cannot serve fails the task before any Pod is created. The empty
    # regions case mirrors a backend that advertises no regions.
    req = make_run_req("/my-job/task-0")
    add_eq_constraint(req, "region", "US-WEST-04A")
    updates, resources = _dispatch(req, pod_config(), regions=regions)
    assert resources[K8sResource.PODS] == []
    assert len(updates) == 1
    assert updates[0].new_state == job_pb2.TASK_STATE_FAILED


@pytest.mark.parametrize("op", [job_pb2.CONSTRAINT_OP_EQ, job_pb2.CONSTRAINT_OP_IN])
def test_region_constraint_matches_backend_without_using_kubernetes_region_labels(op):
    req = make_run_req("/my-job/task-0")
    c = req.constraints.add(key="region", op=op)
    if op == job_pb2.CONSTRAINT_OP_IN:
        c.values.add(string_value="us-east-02a")
        c.values.add(string_value="us-east-08a")
    else:
        c.value.string_value = "us-east-08a"
    updates, resources = _dispatch(req, pod_config(), regions=("US-EAST-08A",))
    assert updates == []
    pod = resources[K8sResource.PODS][0]
    assert "nodeSelector" not in pod["spec"]


@pytest.mark.parametrize("regions", [("US-EAST-08A",), (), ("US-EAST-02A", "US-EAST-08A")])
def test_task_environment_attests_only_the_backends_unambiguous_region(regions):
    req = make_run_req("/my-job/task-0")
    req.environment.env_vars["IRIS_WORKER_REGION"] = "forged-region"
    config = pod_config()
    config.task_env["IRIS_WORKER_REGION"] = "cluster-env-region"
    updates, resources = _dispatch(req, config, regions=regions)
    assert updates == []
    pod = resources[K8sResource.PODS][0]
    environment = {entry["name"]: entry.get("value") for entry in pod["spec"]["containers"][0]["env"]}
    if len(regions) == 1:
        assert environment["IRIS_WORKER_REGION"] == "US-EAST-08A"
    else:
        assert "IRIS_WORKER_REGION" not in environment


def test_preferred_region_mismatch_does_not_reject_dispatch():
    req = make_run_req("/my-job/task-0")
    add_eq_constraint(req, "region", "US-WEST-04A")
    req.constraints[0].mode = job_pb2.CONSTRAINT_MODE_PREFERRED
    updates, resources = _dispatch(req, pod_config(), regions=("US-EAST-08A",))
    assert updates == []
    pod = resources[K8sResource.PODS][0]
    assert "nodeSelector" not in pod["spec"]


def test_constraints_to_node_selector_multiple():
    req = make_run_req("/my-job/task-0", attempt_id=1)
    add_eq_constraint(req, "pool", "h100-8x")
    add_eq_constraint(req, "region", "US-WEST-04A")

    manifest = _build_pod_manifest(req, pod_config())
    assert manifest["spec"]["nodeSelector"] == {
        "iris.pool": "h100-8x",
    }


def test_constraints_unknown_key_ignored():
    req = make_run_req("/my-job/task-0")
    add_eq_constraint(req, "custom_key", "foo")

    manifest = _build_pod_manifest(req, pod_config())
    assert "nodeSelector" not in manifest["spec"]


def test_constraints_non_eq_op_rejects_dispatch():
    request = make_run_req("/job/0")
    constraint = request.constraints.add(key="pool", op=job_pb2.CONSTRAINT_OP_NE)
    constraint.value.string_value = "h100-8x"

    update = _rejected_dispatch(request, pod_config())
    assert "Unsupported constraint" in update.error
    assert "pool" in update.error
    assert "CONSTRAINT_OP_EQ" in update.error


def test_constraints_to_node_selector_function_directly():
    """Unit test the helper in isolation."""
    c = job_pb2.Constraint(key="pool", op=job_pb2.CONSTRAINT_OP_EQ)
    c.value.string_value = "a100-4x"
    assert _constraints_to_node_selector([c]) == {"iris.pool": "a100-4x"}


def test_constraints_to_node_selector_empty():
    assert _constraints_to_node_selector([]) == {}


# ---------------------------------------------------------------------------
# GPU tolerations
# ---------------------------------------------------------------------------


def test_build_pod_manifest_no_gpu_no_toleration():
    req = make_run_req("/my-job/task-0")

    manifest = _build_pod_manifest(req, pod_config())
    assert "tolerations" not in manifest["spec"]


def test_nvidia_gpu_toleration_added():
    """GPU pods tolerate both the NVIDIA GPU taint and CoreWeave interruptable capacity."""
    req = make_run_req("/my-job/task-0")
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="A100", count=4))

    manifest = _build_pod_manifest(req, pod_config())
    tolerations = manifest["spec"].get("tolerations", [])
    toleration_keys = {t.get("key") for t in tolerations}
    assert "nvidia.com/gpu" in toleration_keys
    assert "qos.coreweave.cloud/interruptable" in toleration_keys


def test_coreweave_constraints_end_to_end():
    """Constraints from a coreweave h100-8x scale group map to correct nodeSelector."""
    req = make_run_req("/my-job/task-0", attempt_id=1)
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="H100", count=8))
    add_eq_constraint(req, "pool", "h100-8x")
    add_eq_constraint(req, "region", "US-WEST-04A")

    manifest = _build_pod_manifest(req, pod_config(default_image="ghcr.io/marin-community/iris-task:latest"))
    spec = manifest["spec"]

    assert spec["nodeSelector"]["iris.pool"] == "h100-8x"
    assert "iris.region" not in spec["nodeSelector"]
    assert any(t.get("key") == "qos.coreweave.cloud/interruptable" for t in spec["tolerations"])


# ---------------------------------------------------------------------------
# No non-Kueue colocation: it's Kueue or nothing
# ---------------------------------------------------------------------------


def test_multi_task_non_coscheduled_job_has_no_affinity():
    """A plain multi-task job (no coscheduling) gets no podAffinity: there is no
    non-Kueue colocation fallback. Topology placement comes only via Kueue."""
    req = make_run_req("/my-job/task-0", attempt_id=1, num_tasks=4)
    manifest = _build_pod_manifest(req, pod_config(default_image="img:latest"))
    assert "affinity" not in manifest["spec"]


def test_job_id_label_on_pod():
    """Pod metadata includes iris.job_id label derived from the task's parent path."""
    req = make_run_req("/my-job/task-0", attempt_id=1)
    manifest = _build_pod_manifest(req, pod_config(default_image="img:latest"))
    job_id = manifest["metadata"]["labels"][_LABEL_JOB_ID]
    assert "my-job" in job_id
    assert "task-0" not in job_id


def test_job_id_from_task_strips_task_suffix():
    """_job_id_from_task extracts the parent path from a task wire ID."""
    task_id = JobName.from_wire("/my-job/task-0")
    job_id = _job_id_from_task(task_id)
    assert "task-0" not in job_id
    assert "my-job" in job_id


def test_job_id_shared_across_sibling_tasks():
    """Sibling tasks from the same job produce the same job_id label."""
    task_0 = JobName.from_wire("/training-run/task-0")
    task_1 = JobName.from_wire("/training-run/task-1")
    assert _job_id_from_task(task_0) == _job_id_from_task(task_1)


# ---------------------------------------------------------------------------
# Timeout -> activeDeadlineSeconds
# ---------------------------------------------------------------------------


def test_timeout_sets_active_deadline_seconds():
    req = make_run_req("/my-job/task-0")
    req.timeout.milliseconds = 3600_000  # 1 hour
    manifest = _build_pod_manifest(req, pod_config(default_image="img:latest"))
    assert manifest["spec"]["activeDeadlineSeconds"] == 3600


def test_timeout_rounds_down_to_at_least_one_second():
    req = make_run_req("/my-job/task-0")
    req.timeout.milliseconds = 500  # sub-second
    manifest = _build_pod_manifest(req, pod_config(default_image="img:latest"))
    assert manifest["spec"]["activeDeadlineSeconds"] == 1


def test_timeout_reserves_output_finalization_window():
    req = make_run_req("/my-job/task-0")
    req.timeout.milliseconds = 3600_000
    manifest = _build_pod_manifest(req, pod_config(task_outputs=TaskOutputPolicy()))
    assert manifest["spec"]["activeDeadlineSeconds"] == 3900


def test_no_timeout_no_deadline():
    req = make_run_req("/my-job/task-0")
    manifest = _build_pod_manifest(req, pod_config(default_image="img:latest"))
    assert "activeDeadlineSeconds" not in manifest["spec"]


def test_zero_timeout_no_deadline():
    req = make_run_req("/my-job/task-0")
    req.timeout.milliseconds = 0
    manifest = _build_pod_manifest(req, pod_config(default_image="img:latest"))
    assert "activeDeadlineSeconds" not in manifest["spec"]


# ---------------------------------------------------------------------------
# Volumes and mounts
# ---------------------------------------------------------------------------


def test_pod_manifest_volumes_and_mounts_are_consistent():
    """No dangling mounts and no orphaned volumes.

    A mount naming an undeclared volume is rejected by the API server outright.
    An orphan is quieter and worse: the volume exists but reaches no container,
    so whatever it backs silently falls through to the container layer.
    """
    req = make_run_req("/test-job/0", attempt_id=1)
    req.bundle_id = "bundle-abc"
    manifest = _build_pod_manifest(req, pod_config(controller_address="http://ctrl:8080"))
    spec = manifest["spec"]

    declared = {v["name"] for v in spec["volumes"]}
    mounted = {m["name"] for c in spec["containers"] + spec.get("initContainers", []) for m in c.get("volumeMounts", [])}

    assert mounted - declared == set(), "volumeMount names a volume the pod does not declare"
    assert declared - mounted == set(), "volume reaches no container"


def test_task_container_does_not_mount_the_log_shipper_host_path():
    """varlogpods stays the sidecar's.

    It is a hostPath onto the node's pod log directory; mounting it into the task
    would hand every task a read of every other pod's logs on that node.
    """
    manifest = _build_pod_manifest(make_run_req("/test-job/0"), pod_config())

    assert "varlogpods" in {v["name"] for v in manifest["spec"]["volumes"]}
    assert "varlogpods" not in {m["name"] for m in manifest["spec"]["containers"][0]["volumeMounts"]}


def test_cache_env_points_at_mounted_cache_volumes():
    """Every cache env var names a path the pod actually mounts.

    The pod spec carries these rather than the task image, so that a task
    bringing its own image writes to the shared cache volumes too.
    """
    manifest = _build_pod_manifest(make_run_req("/test-job/0"), pod_config())
    container = manifest["spec"]["containers"][0]

    env = {e["name"]: e.get("value") for e in container["env"]}
    host_backed = {v["name"] for v in manifest["spec"]["volumes"] if "hostPath" in v}
    cache_mounts = [m["mountPath"] for m in container["volumeMounts"] if m["name"] in host_backed]

    # Each var must resolve inside a node-persistent cache mount. A var pointing
    # anywhere else lands on the container layer and re-downloads every task.
    for var in ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "HF_HUB_CACHE", "CARGO_HOME", "CARGO_TARGET_DIR"):
        value = env[var]
        assert any(
            value == mount or value.startswith(f"{mount}/") for mount in cache_mounts
        ), f"{var}={value} is not under a cache mount ({cache_mounts}); it would land on the container layer"

    # HF_HOME carries the submitter's HF_TOKEN, so it must NOT be redirected onto
    # a node-shared cache directory that every other task on the node can read.
    assert "HF_HOME" not in env


@pytest.mark.parametrize("device", ["gpu", "tpu", None])
def test_shm_limit_matches_memory_request(device):
    req = make_run_req("/test-job/0")
    if device == "gpu":
        req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="A100", count=4))
    elif device == "tpu":
        req.resources.device.tpu.CopyFrom(job_pb2.TpuDevice(variant="v4", count=4))
    manifest = _build_pod_manifest(req, pod_config())

    dshm_volumes = [v for v in manifest["spec"]["volumes"] if v["name"] == "dshm"]
    assert len(dshm_volumes) == 1
    empty_dir = dshm_volumes[0]["emptyDir"]

    # Memory-backed: /dev/shm on disk would silently gut collective throughput.
    assert empty_dir["medium"] == "Memory"
    assert parse_k8s_quantity(empty_dir["sizeLimit"]) == req.resources.memory_bytes


@pytest.mark.parametrize("device", ["gpu", "tpu"])
def test_accelerator_shm_keeps_fallback_without_memory_request(device):
    req = make_run_req("/test-job/0")
    req.resources.memory_bytes = 0
    if device == "gpu":
        req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="A100", count=4))
    else:
        req.resources.device.tpu.CopyFrom(job_pb2.TpuDevice(variant="v4", count=4))

    manifest = _build_pod_manifest(req, pod_config())
    dshm_volume = next(volume for volume in manifest["spec"]["volumes"] if volume["name"] == "dshm")
    assert parse_k8s_quantity(dshm_volume["emptyDir"]["sizeLimit"]) == 100 * 1024**3


def test_tpu_adds_sys_resource_capability():
    """TPU pods get SYS_RESOURCE capability for memlock ulimits."""
    req = make_run_req("/test-job/0")
    req.resources.device.tpu.CopyFrom(job_pb2.TpuDevice(variant="v4", count=4))
    manifest = _build_pod_manifest(req, pod_config())

    caps = manifest["spec"]["containers"][0]["securityContext"]["capabilities"]["add"]
    assert "SYS_PTRACE" in caps
    assert "SYS_RESOURCE" in caps


def test_cache_mounts_are_host_backed_and_the_rest_are_not():
    """Only CACHE mounts get a hostPath, and they land under cache_dir.

    hostPath is what makes a cache outlive its pod; an emptyDir here would be
    deleted with the pod and re-downloaded by the next task.
    """
    volumes, _mounts = _build_volumes_and_mounts("/my-cache", has_accelerator=False)
    by_name = {v["name"]: v for v in volumes}

    for mount in STANDARD_MOUNTS:
        volume = by_name[mount.name]
        if mount.kind is MountKind.CACHE:
            assert volume["hostPath"]["path"].startswith("/my-cache/")
            assert volume["hostPath"]["type"] == "DirectoryOrCreate"
        else:
            assert "emptyDir" in volume

    # Distinct host dirs, or two caches would collide on the node.
    host_paths = [v["hostPath"]["path"] for v in volumes if "hostPath" in v]
    assert len(host_paths) == len(set(host_paths))


# ---------------------------------------------------------------------------
# SYS_PTRACE security context
# ---------------------------------------------------------------------------


def test_sys_ptrace_capability():
    """Container gets SYS_PTRACE capability for profiling."""
    req = make_run_req("/my-job/task-0")
    manifest = _build_pod_manifest(req, pod_config())
    container = manifest["spec"]["containers"][0]
    assert "SYS_PTRACE" in container["securityContext"]["capabilities"]["add"]


# ---------------------------------------------------------------------------
# Container security profiles
# ---------------------------------------------------------------------------


def test_default_profile_matches_baseline():
    """UNSPECIFIED resolves to DEFAULT: today's SYS_PTRACE-only context."""
    ctx = _security_context(job_pb2.CONTAINER_PROFILE_UNSPECIFIED, has_tpu=False)
    assert ctx == {"capabilities": {"add": ["SYS_PTRACE"]}}


def test_restricted_profile_drops_all_caps():
    ctx = _security_context(job_pb2.CONTAINER_PROFILE_RESTRICTED, has_tpu=False)
    assert ctx["capabilities"] == {"drop": ["ALL"], "add": []}
    assert ctx["allowPrivilegeEscalation"] is False
    assert ctx["seccompProfile"] == {"type": "RuntimeDefault"}
    assert "privileged" not in ctx


def test_restricted_profile_omits_tpu_cap():
    """RESTRICTED must not leak the SYS_RESOURCE device cap, even on TPU."""
    ctx = _security_context(job_pb2.CONTAINER_PROFILE_RESTRICTED, has_tpu=True)
    assert ctx["capabilities"] == {"drop": ["ALL"], "add": []}


def test_privileged_profile_sets_privileged():
    ctx = _security_context(job_pb2.CONTAINER_PROFILE_PRIVILEGED, has_tpu=False)
    assert ctx["privileged"] is True
    assert ctx["allowPrivilegeEscalation"] is True
    assert "SYS_PTRACE" in ctx["capabilities"]["add"]


def test_docker_access_rejected_on_k8s():
    """DOCKER_ACCESS has no host docker socket on k8s nodes; fail fast."""
    request = make_run_req("/job/0")
    request.container_profile = job_pb2.CONTAINER_PROFILE_DOCKER_ACCESS
    update = _rejected_dispatch(request, pod_config())
    assert "DOCKER_ACCESS is not supported" in update.error


def test_privileged_profile_applied_to_pod_manifest():
    """A PRIVILEGED RunTaskRequest produces a privileged container securityContext."""
    req = make_run_req("/my-job/task-0")
    req.container_profile = job_pb2.CONTAINER_PROFILE_PRIVILEGED
    manifest = _build_pod_manifest(req, pod_config())
    assert manifest["spec"]["containers"][0]["securityContext"]["privileged"] is True


def test_userns_pod_uses_user_namespace_without_host_network():
    """USERNS isolates the pod in a user namespace, drops hostNetwork, and keeps cluster resources."""
    req = make_run_req("/my-job/task-0")
    req.container_profile = job_pb2.CONTAINER_PROFILE_USERNS
    req.environment.env_vars["TASK_VAR"] = "1"
    config = pod_config(
        controller_address="http://ctrl:8080",
        task_env={"MARIN_PREFIX": "s3://bucket/prefix"},
        task_outputs=TaskOutputPolicy(),
        service_account="iris-task",
        host_network=True,
    )
    manifest = _build_pod_manifest(req, config)
    spec = manifest["spec"]
    task = spec["containers"][0]
    ctx = task["securityContext"]
    env = {e["name"]: e.get("value") for e in task["env"]}

    assert spec["hostUsers"] is False
    assert "hostNetwork" not in spec
    assert "dnsPolicy" not in spec
    assert "runtimeClassName" not in spec
    assert "privileged" not in ctx
    assert ctx["procMount"] == "Unmasked"
    assert ctx["allowPrivilegeEscalation"] is False
    assert ctx["seccompProfile"] == {"type": "Unconfined"}
    assert ctx["appArmorProfile"] == {"type": "Unconfined"}
    assert {"SYS_PTRACE", "SYS_ADMIN", "NET_ADMIN"} <= set(ctx["capabilities"]["add"])
    assert env["TASK_VAR"] == "1"
    assert env["MARIN_PREFIX"] == "s3://bucket/prefix"
    assert env["IRIS_CONTROLLER_ADDRESS"] == "http://ctrl:8080"
    assert spec["serviceAccountName"] == "iris-task"
    cache_mount = next(m for m in task["volumeMounts"] if m["mountPath"] == env["UV_CACHE_DIR"])
    assert any(v["name"] == cache_mount["name"] and "hostPath" in v for v in spec["volumes"])
    assert {c["name"] for c in spec["containers"]} == {"task", "output-uploader"}
    assert any(c["name"] == "log-shipper" for c in spec["initContainers"])


def test_legacy_gvisor_pod_preserves_runtime_and_cluster_resources():
    req = make_run_req("/my-job/task-0")
    req.container_profile = 5
    req.environment.env_vars["TASK_VAR"] = "1"
    req.environment.secrets.update({"CW_KEY_ID": "user-key", "CW_KEY_SECRET": "user-secret"})
    config = pod_config(
        controller_address="http://ctrl:8080",
        task_env={"MARIN_PREFIX": "s3://bucket/prefix"},
        task_outputs=TaskOutputPolicy(),
        service_account="iris-task",
        host_network=True,
    )
    manifest = _build_pod_manifest(req, config)
    spec = manifest["spec"]
    task = spec["containers"][0]
    env = {e["name"]: e.get("value") for e in task["env"]}

    assert spec["runtimeClassName"] == "gvisor"
    assert "privileged" not in task["securityContext"]
    assert env["TASK_VAR"] == "1"
    assert env["MARIN_PREFIX"] == "s3://bucket/prefix"
    assert env["IRIS_CONTROLLER_ADDRESS"] == "http://ctrl:8080"
    assert any(m["name"] == "job-secrets" and m["readOnly"] for m in task["volumeMounts"])
    uploader = next(c for c in spec["containers"] if c["name"] == "output-uploader")
    assert any(m["name"] == "job-storage-secrets" and m["readOnly"] for m in uploader["volumeMounts"])
    assert spec["serviceAccountName"] == "iris-task"
    assert "hostNetwork" not in spec
    assert "dnsPolicy" not in spec
    cache_mount = next(m for m in task["volumeMounts"] if m["mountPath"] == env["UV_CACHE_DIR"])
    assert any(v["name"] == cache_mount["name"] and "hostPath" in v for v in spec["volumes"])
    assert {c["name"] for c in spec["containers"]} == {"task", "output-uploader"}
    assert any(c["name"] == "log-shipper" for c in spec["initContainers"])


@pytest.mark.parametrize(
    "egress, label",
    [(job_pb2.EGRESS_POLICY_INTERNET, "internet"), (job_pb2.EGRESS_POLICY_NONE, "none")],
)
def test_sandbox_pod_carries_nothing_from_the_cluster(egress, label):
    """SANDBOX keeps the job's env and drops every cluster-held input.

    The pod carries the label the sandbox NetworkPolicy selects and has no
    sidecar, since a sidecar's network route would be the task's too.
    """
    req = make_run_req("/my-job/task-0")
    req.container_profile = job_pb2.CONTAINER_PROFILE_SANDBOX
    req.egress_policy = egress
    req.environment.env_vars["TASK_VAR"] = "1"
    config = pod_config(
        controller_address="http://ctrl:8080",
        task_env={"MARIN_PREFIX": "s3://bucket/prefix"},
        task_outputs=TaskOutputPolicy(),
        service_account="iris-task",
        host_network=True,
    )
    manifest = _build_pod_manifest(req, config)
    spec = manifest["spec"]
    task = spec["containers"][0]
    env = {e["name"]: e.get("value") for e in task["env"]}

    assert spec["runtimeClassName"] == "gvisor"
    assert "privileged" not in task["securityContext"]
    assert env["TASK_VAR"] == "1"
    assert "MARIN_PREFIX" not in env
    assert "IRIS_CONTROLLER_ADDRESS" not in env
    assert "envFrom" not in task
    assert not any("secret" in volume for volume in spec["volumes"])
    assert "serviceAccountName" not in spec
    assert spec["automountServiceAccountToken"] is False
    assert spec["enableServiceLinks"] is False
    assert "hostNetwork" not in spec
    assert not [v for v in spec["volumes"] if "hostPath" in v and v["name"] in {m.name for m in STANDARD_MOUNTS}]
    assert [c["name"] for c in spec["containers"]] == ["task"]
    assert spec["initContainers"] == []
    assert manifest["metadata"]["labels"][EGRESS_LABEL] == label


def _allowlist_request(
    num_tasks: int = 1, gpus: int = 0, rules: Sequence[str] = (), attempt_uid: str = "0123456789abcdef"
) -> job_pb2.RunTaskRequest:
    req = make_run_req("/my-job/task-0", num_tasks=num_tasks, attempt_uid=attempt_uid)
    req.egress_policy = job_pb2.EGRESS_POLICY_ALLOWLIST
    req.egress_allow.extend(parse_egress_rules(rules))
    if gpus:
        req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="H100", count=gpus))
    return req


def _allowlist_config() -> PodConfig:
    return pod_config(controller_address="http://ctrl:8080", host_network=True, egress_allowlist=EgressAllowlistConfig())


@pytest.mark.parametrize(("num_tasks", "gpus"), [pytest.param(1, 0, id="cpu"), pytest.param(1, 8, id="gpu")])
def test_allowlist_pod_leaves_the_host_network(num_tasks, gpus):
    """Pod policy cannot see a host-network pod."""
    updates, resources = _dispatch(_allowlist_request(num_tasks, gpus, rules=["api.openai.com"]), _allowlist_config())
    assert updates == []
    [manifest] = resources[K8sResource.PODS]
    spec = manifest["spec"]
    task = spec["containers"][0]
    env = {e["name"]: e.get("value") for e in task["env"]}

    assert not spec.get("hostNetwork", False)
    assert RDMA_RESOURCE not in task["resources"].get("limits", {})
    assert manifest["metadata"]["labels"][EGRESS_LABEL] == "allowlist"
    assert len(resources[K8sResource.CILIUM_NETWORK_POLICIES]) == 1
    # Unlike a sandbox, an allowlisted task stays a cluster citizen.
    assert env["IRIS_CONTROLLER_ADDRESS"] == "http://ctrl:8080"
    assert any(c["name"] == "log-shipper" for c in spec["initContainers"])


def test_allowlist_pod_runs_on_the_cluster_network_without_cilium():
    """Removing Cilium from the config rolls back the allowlist for every pod started afterwards."""
    config = pod_config(controller_address="http://ctrl:8080", host_network=True)
    _, resources = _dispatch(_allowlist_request(rules=["api.openai.com"]), config)
    [manifest] = resources[K8sResource.PODS]

    assert manifest["spec"]["hostNetwork"]
    assert EGRESS_LABEL not in manifest["metadata"]["labels"]
    assert resources[K8sResource.CILIUM_NETWORK_POLICIES] == []


def test_allowlist_job_rules_reach_only_their_own_attempt():
    updates, resources = _dispatch(
        _allowlist_request(rules=["api.openai.com:443", "*.example.com", "203.0.113.0/24"]), _allowlist_config()
    )
    # A resubmitted job reuses the task ID and attempt number while the earlier policy may still exist.
    _, resubmitted = _dispatch(_allowlist_request(attempt_uid="fedcba9876543210"), _allowlist_config())
    assert updates == []
    [pod] = resources[K8sResource.PODS]
    [other_pod] = resubmitted[K8sResource.PODS]
    [policy] = resources[K8sResource.CILIUM_NETWORK_POLICIES]
    [secret] = resources[K8sResource.SECRETS]
    spec = policy["spec"]
    selector = spec["endpointSelector"]["matchLabels"]
    by_destination = {
        next(iter(entry.values())): section.get("toPorts")
        for section in spec["egress"]
        for entry in [*section.get("toFQDNs", []), *section.get("toCIDRSet", [])]
    }
    dns_names = [
        next(iter(name.values()))
        for section in spec["egress"]
        for port in section.get("toPorts", [])
        for name in port.get("rules", {}).get("dns", [])
    ]

    # The policy selects this attempt's pod and no other, and is deleted with it.
    assert selector.items() <= pod["metadata"]["labels"].items()
    assert not selector.items() <= other_pod["metadata"]["labels"].items()
    [owner] = policy["metadata"]["ownerReferences"]
    assert (owner["kind"], owner["uid"]) == ("Pod", pod["metadata"]["uid"])
    # The job has no secrets, but the pod still mounts its Secret: the provider
    # writes it after the policy, so the containers start only once the policy exists.
    secret_volumes = {v["secret"]["secretName"] for v in pod["spec"]["volumes"] if "secret" in v}
    assert secret["metadata"]["name"] in secret_volumes
    assert secret["metadata"]["ownerReferences"] == policy["metadata"]["ownerReferences"]
    assert by_destination == {
        "api.openai.com": [{"ports": [{"port": "443", "protocol": "TCP"}]}],
        "*.example.com": None,
        "203.0.113.0/24": None,
    }
    # Cilium's DNS proxy refuses any name no policy lists, even one toFQDNs admits.
    assert set(dns_names) == {"api.openai.com", "*.example.com"}


def test_default_profile_off_the_cluster_network_keeps_cluster_env_but_no_cluster_route():
    """The egress policy sets the network for any profile; the profile alone decides the cluster env."""
    req = make_run_req("/my-job/task-0")
    req.container_profile = job_pb2.CONTAINER_PROFILE_DEFAULT
    req.egress_policy = job_pb2.EGRESS_POLICY_INTERNET
    config = pod_config(
        controller_address="http://ctrl:8080",
        task_env={"MARIN_PREFIX": "s3://bucket/prefix"},
        task_outputs=TaskOutputPolicy(),
        host_network=True,
    )
    manifest = _build_pod_manifest(req, config)
    spec = manifest["spec"]
    env = {e["name"]: e.get("value") for e in spec["containers"][0]["env"]}

    assert env["MARIN_PREFIX"] == "s3://bucket/prefix"
    assert "runtimeClassName" not in spec
    assert "hostNetwork" not in spec
    assert [c["name"] for c in spec["containers"]] == ["task"]
    assert spec["initContainers"] == []
    assert manifest["metadata"]["labels"][EGRESS_LABEL] == "internet"


@pytest.mark.parametrize(
    "profile, egress, expected_token",
    [
        (job_pb2.CONTAINER_PROFILE_DEFAULT, job_pb2.EGRESS_POLICY_UNSPECIFIED, "task-token"),
        (job_pb2.CONTAINER_PROFILE_SANDBOX, job_pb2.EGRESS_POLICY_INTERNET, None),
    ],
)
def test_task_token_reaches_every_pod_but_a_sandbox(profile, egress, expected_token):
    req = make_run_req("/my-job/task-0")
    req.container_profile = profile
    req.egress_policy = egress
    req.task_token = "task-token"

    task = _build_pod_manifest(req, pod_config())["spec"]["containers"][0]

    assert {e["name"]: e.get("value") for e in task["env"]}.get("IRIS_TASK_TOKEN") == expected_token


# ---------------------------------------------------------------------------
# Service account
# ---------------------------------------------------------------------------


def test_service_account_set():
    """serviceAccountName is set in spec when service_account is provided."""
    req = make_run_req("/my-job/task-0")
    manifest = _build_pod_manifest(req, pod_config(service_account="my-sa"))
    assert manifest["spec"]["serviceAccountName"] == "my-sa"


def test_service_account_omitted_when_empty():
    """serviceAccountName is absent from spec when service_account is empty."""
    req = make_run_req("/my-job/task-0")
    manifest = _build_pod_manifest(req, pod_config(service_account=""))
    assert "serviceAccountName" not in manifest["spec"]


# ---------------------------------------------------------------------------
# Host networking
# ---------------------------------------------------------------------------


def test_host_network_mode():
    """hostNetwork and dnsPolicy are set when host_network is enabled."""
    req = make_run_req("/my-job/task-0")
    manifest = _build_pod_manifest(req, pod_config(host_network=True))
    assert manifest["spec"]["hostNetwork"] is True
    assert manifest["spec"]["dnsPolicy"] == "ClusterFirstWithHostNet"


def test_host_network_omitted_when_disabled():
    """hostNetwork and dnsPolicy are absent when host_network is False."""
    req = make_run_req("/my-job/task-0")
    manifest = _build_pod_manifest(req, pod_config(host_network=False))
    assert "hostNetwork" not in manifest["spec"]
    assert "dnsPolicy" not in manifest["spec"]


# ---------------------------------------------------------------------------
# Iris env vars and task script
# ---------------------------------------------------------------------------


def test_iris_env_vars_injected():
    """Pod manifest includes IRIS_TASK_ID, IRIS_NUM_TASKS, and other system vars."""
    req = make_run_req("/test-job/0", attempt_uid="controller-attempt-abc123")
    req.num_tasks = 4
    req.bundle_id = "bundle-abc"
    manifest = _build_pod_manifest(req, pod_config(controller_address="http://ctrl:8080"))

    env_by_name = {e["name"]: e for e in manifest["spec"]["containers"][0]["env"]}
    assert env_by_name["IRIS_TASK_ID"]["value"] == "/test-job/0:0"
    assert env_by_name["IRIS_ATTEMPT_UID"]["value"] == "controller-attempt-abc123"
    assert env_by_name["IRIS_NUM_TASKS"]["value"] == "4"
    assert env_by_name["IRIS_BUNDLE_ID"]["value"] == "bundle-abc"
    assert env_by_name["IRIS_CONTROLLER_ADDRESS"]["value"] == "http://ctrl:8080"
    assert env_by_name["IRIS_CONTROLLER_URL"]["value"] == "http://ctrl:8080"
    # Tasks must listen on all interfaces: a peer or the controller reaching the
    # pod by IP cannot reach a loopback bind.
    assert env_by_name["IRIS_BIND_HOST"]["value"] == "0.0.0.0"


def test_advertise_host_uses_downward_api():
    """IRIS_ADVERTISE_HOST is populated via the k8s downward API (status.podIP)."""
    req = make_run_req("/test-job/0")
    manifest = _build_pod_manifest(req, pod_config())

    env_by_name = {e["name"]: e for e in manifest["spec"]["containers"][0]["env"]}
    adv = env_by_name["IRIS_ADVERTISE_HOST"]
    assert "valueFrom" in adv
    assert adv["valueFrom"]["fieldRef"]["fieldPath"] == "status.podIP"


def test_node_name_uses_downward_api():
    manifest = _build_pod_manifest(make_run_req("/test-job/0"), pod_config())

    env_by_name = {entry["name"]: entry for entry in manifest["spec"]["containers"][0]["env"]}
    assert env_by_name["IRIS_NODE_NAME"]["valueFrom"]["fieldRef"]["fieldPath"] == "spec.nodeName"


def test_device_env_vars_tpu():
    """TPU device resources inject JAX_PLATFORMS, PJRT_DEVICE, JAX_FORCE_TPU_INIT."""
    req = make_run_req("/test-job/0")
    req.resources.device.tpu.CopyFrom(job_pb2.TpuDevice(variant="v4-8", count=4))
    manifest = _build_pod_manifest(req, pod_config())

    env_by_name = {e["name"]: e.get("value") for e in manifest["spec"]["containers"][0]["env"]}
    assert env_by_name["JAX_PLATFORMS"] == "tpu,cpu"
    assert env_by_name["PJRT_DEVICE"] == "TPU"
    assert env_by_name["JAX_FORCE_TPU_INIT"] == "1"


def test_iris_env_overrides_user_env():
    """Iris system vars override user-supplied vars with the same key."""
    req = make_run_req("/test-job/0")
    req.environment.env_vars["IRIS_TASK_ID"] = "wrong-value"
    manifest = _build_pod_manifest(req, pod_config())

    env_by_name = {e["name"]: e.get("value") for e in manifest["spec"]["containers"][0]["env"]}
    assert env_by_name["IRIS_TASK_ID"] == "/test-job/0:0"


def test_task_script_runs_each_setup_command_before_exec():
    """Each setup command runs as its own step, before the run command."""
    req = make_run_req("/test-job/0")
    req.entrypoint.setup_commands.extend(["pip install foo", "export BAR=1"])
    script = _build_task_script(req)
    lines = script.split("\n")
    # render_setup_steps materializes each command to its own file and runs it.
    step_runs = [i for i, l in enumerate(lines) if l.startswith("bash /tmp/iris-setup-step-")]
    exec_idx = next(i for i, l in enumerate(lines) if l.startswith("exec "))
    assert len(step_runs) == 2
    assert max(step_runs) < exec_idx


def test_task_script_exec_run_command():
    """Run command is exec'd as the last line of the task script."""
    req = make_run_req("/test-job/0")
    script = _build_task_script(req)
    lines = script.split("\n")
    assert lines[-1] == "exec python train.py"


@pytest.mark.parametrize(
    ("allocation", "expected_mask"),
    [
        ("GPU-four,GPU-two", "2,4"),
        ("mounts", "2,4"),
        ("1,4", "2,4"),
        ("missing-mounts", None),
        ("GPU-four,GPU-unknown", None),
    ],
)
def test_privileged_gpu_task_uses_device_plugin_allocation(tmp_path, allocation, expected_mask):
    req = make_run_req("/test-job/0")
    req.container_profile = job_pb2.CONTAINER_PROFILE_PRIVILEGED
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="H100", count=2))
    req.environment.env_vars.update({"CUDA_VISIBLE_DEVICES": "0,1", "NVIDIA_VISIBLE_DEVICES": "all"})
    req.entrypoint.run_command.argv[:] = ["printenv", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"]
    task = _build_pod_manifest(req, pod_config())["spec"]["containers"][0]
    env = {entry["name"]: entry["value"] for entry in task["env"] if "value" in entry}
    assert "NVIDIA_VISIBLE_DEVICES" not in env

    # The node has five GPUs with NVML indices that differ from PCI order.
    nvidia_smi = tmp_path / "nvidia-smi"
    nvidia_smi.write_text(
        "#!/bin/sh\n"
        "cat <<'EOF'\n"
        "00000000:05:00.0, 1, GPU-four\n"
        "00000000:01:00.0, 0, GPU-zero\n"
        "00000000:02:00.0, 2, GPU-one\n"
        "00000000:03:00.0, 4, GPU-two\n"
        "00000000:04:00.0, 3, GPU-three\n"
        "EOF\n"
    )
    nvidia_smi.chmod(0o755)
    if allocation == "mounts":
        devices = tmp_path / "assigned-devices"
        devices.mkdir()
        (devices / "GPU-two").touch()
        (devices / "GPU-four").touch()
        (devices / "imex").mkdir()
        allocation = str(devices)
    elif allocation == "missing-mounts":
        allocation = str(tmp_path / "missing-devices")

    env.update(
        NVIDIA_VISIBLE_DEVICES=allocation,
        IRIS_WORKDIR=str(tmp_path),
        IRIS_VENV=str(tmp_path / "venv"),
        PATH=os.pathsep.join((str(tmp_path), os.defpath)),
    )
    result = subprocess.run(["bash", "-c", task["command"][2]], env=env, capture_output=True, text=True)
    if expected_mask is None:
        assert result.returncode != 0
        assert not result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [expected_mask, "PCI_BUS_ID"]


def test_build_common_iris_env_no_controller_address():
    """Controller address env vars are omitted when controller_address is None."""
    req = make_run_req("/test-job/0")
    env = common_env_from_req(req, controller_address=None)
    assert "IRIS_CONTROLLER_ADDRESS" not in env
    assert "IRIS_CONTROLLER_URL" not in env
    assert "IRIS_TASK_ID" in env


def test_build_common_iris_env_serializes_user_env_as_iris_job_env():
    """User env vars are serialized into IRIS_JOB_ENV for child job inheritance."""
    req = make_run_req("/test-job/0")
    env = common_env_from_req(req, controller_address=None)
    job_env = json.loads(env["IRIS_JOB_ENV"])
    assert job_env["IRIS_JOB_ID"] == "test-job"


def test_build_common_iris_env_includes_attempt_suffix_on_retry():
    """IRIS_TASK_ID includes :attempt_id suffix for retried tasks."""
    req = make_run_req("/test-job/0", attempt_id=3)
    env = common_env_from_req(req, controller_address=None)
    assert env["IRIS_TASK_ID"] == "/test-job/0:3"


def test_build_common_iris_env_includes_attempt_suffix_for_first_attempt():
    """IRIS_TASK_ID carries the :0 suffix on the first attempt, matching retries."""
    req = make_run_req("/test-job/0", attempt_id=0)
    env = common_env_from_req(req, controller_address=None)
    assert env["IRIS_TASK_ID"] == "/test-job/0:0"


# ---------------------------------------------------------------------------
# Init containers: bundle fetch and workdir files
# ---------------------------------------------------------------------------


def test_init_container_created_when_bundle_id_present():
    """Setting bundle_id + controller_address produces an init container."""
    req = make_run_req("/my-job/task-0")
    req.bundle_id = "bundle-abc"

    spec = _build_init_container_spec(
        req,
        "iris-my-job-task-0-abcd1234-0",
        "myrepo/iris:latest",
        "http://ctrl:8080",
    )

    assert len(spec.containers) == 1
    ic = spec.containers[0]
    assert ic["name"] == "stage-workdir"
    assert ic["image"] == "myrepo/iris:latest"
    env_by_name = {e["name"]: e["value"] for e in ic["env"]}
    assert env_by_name["IRIS_BUNDLE_ID"] == "bundle-abc"
    assert env_by_name["IRIS_CONTROLLER_URL"] == "http://ctrl:8080"
    assert spec.configmap_name is None
    assert spec.workdir_volumes == []


def test_init_container_records_its_log_tail_on_failure():
    """_init_container_failure reports the terminated message, which the default File
    policy never populates — so a stage-workdir crash surfaced with no cause at all."""
    req = make_run_req("/my-job/task-0")
    req.bundle_id = "bundle-abc"

    spec = _build_init_container_spec(
        req,
        "iris-my-job-task-0-abcd1234-0",
        "myrepo/iris:latest",
        "http://ctrl:8080",
    )

    assert spec.containers[0]["terminationMessagePolicy"] == "FallbackToLogsOnError"


def test_no_init_container_when_no_bundle_or_files():
    """No init containers when neither bundle_id nor workdir_files are set."""
    req = make_run_req("/my-job/task-0")
    req.bundle_id = ""

    spec = _build_init_container_spec(
        req,
        "iris-pod-name",
        "myrepo/iris:latest",
        "http://ctrl:8080",
    )

    assert spec.containers == []
    assert spec.workdir_volumes == []
    assert spec.configmap_name is None


def test_init_container_for_workdir_files():
    """Workdir files produce a ConfigMap volume and init container with IRIS_WORKDIR_FILES_SRC."""
    req = make_run_req("/my-job/task-0")
    req.entrypoint.workdir_files["config.yaml"] = b"key: value"
    req.entrypoint.workdir_files["sub/data.txt"] = b"hello"

    spec = _build_init_container_spec(
        req,
        "iris-pod-name",
        "myrepo/iris:latest",
        None,
    )

    assert len(spec.containers) == 1
    assert spec.configmap_name is not None
    assert spec.configmap_name.endswith("-wf")
    assert len(spec.workdir_volumes) == 1
    assert spec.workdir_volumes[0]["name"] == "workdir-files"
    assert spec.workdir_volumes[0]["configMap"]["name"] == spec.configmap_name

    ic = spec.containers[0]
    env_by_name = {e["name"]: e["value"] for e in ic["env"]}
    assert env_by_name["IRIS_WORKDIR_FILES_SRC"] == "/iris/staged-workdir-files"

    mount_by_name = {m["name"]: m for m in ic["volumeMounts"]}
    assert "workdir-files" in mount_by_name
    assert mount_by_name["workdir-files"]["readOnly"] is True


def test_init_container_bundle_and_workdir_files():
    """Both bundle and workdir files produce a single init container with all env vars."""
    req = make_run_req("/my-job/task-0")
    req.bundle_id = "bundle-xyz"
    req.entrypoint.workdir_files["run.sh"] = b"#!/bin/bash"

    spec = _build_init_container_spec(
        req,
        "iris-pod-name",
        "myrepo/iris:latest",
        "http://ctrl:8080",
    )

    assert len(spec.containers) == 1
    ic = spec.containers[0]
    env_by_name = {e["name"]: e["value"] for e in ic["env"]}
    assert "IRIS_BUNDLE_ID" in env_by_name
    assert "IRIS_WORKDIR_FILES_SRC" in env_by_name
    assert spec.configmap_name is not None
    assert len(spec.workdir_volumes) == 1


def test_init_container_for_workdir_file_refs():
    """Blob refs produce an init container with IRIS_WORKDIR_BLOB_REFS env var."""
    req = make_run_req("/my-job/task-0")
    req.entrypoint.workdir_file_refs["_callable.pkl"] = "abcd1234" * 8

    spec = _build_init_container_spec(
        req,
        "iris-pod-name",
        "myrepo/iris:latest",
        "http://ctrl:8080",
    )

    assert len(spec.containers) == 1
    ic = spec.containers[0]
    env_by_name = {e["name"]: e["value"] for e in ic["env"]}
    assert env_by_name["IRIS_CONTROLLER_URL"] == "http://ctrl:8080"
    assert "IRIS_WORKDIR_BLOB_REFS" in env_by_name

    refs = json.loads(env_by_name["IRIS_WORKDIR_BLOB_REFS"])
    assert refs == {"_callable.pkl": "abcd1234" * 8}
    assert spec.configmap_name is None


def test_no_init_container_for_blob_refs_without_controller():
    """Blob refs without controller_address are ignored (no way to fetch)."""
    req = make_run_req("/my-job/task-0")
    req.entrypoint.workdir_file_refs["_callable.pkl"] = "abcd1234" * 8

    spec = _build_init_container_spec(
        req,
        "iris-pod-name",
        "myrepo/iris:latest",
        None,
    )

    assert spec.containers == []
    assert spec.configmap_name is None


def test_init_container_workdir_files_and_blob_refs():
    """Both inline files and blob refs produce ConfigMap + blob ref env var."""
    req = make_run_req("/my-job/task-0")
    req.entrypoint.workdir_files["small.txt"] = b"tiny"
    req.entrypoint.workdir_file_refs["big.pkl"] = "deadbeef" * 8

    spec = _build_init_container_spec(
        req,
        "iris-pod-name",
        "myrepo/iris:latest",
        "http://ctrl:8080",
    )

    assert len(spec.containers) == 1
    ic = spec.containers[0]
    env_by_name = {e["name"]: e["value"] for e in ic["env"]}
    assert "IRIS_WORKDIR_FILES_SRC" in env_by_name
    assert "IRIS_WORKDIR_BLOB_REFS" in env_by_name
    assert spec.configmap_name is not None


# ---------------------------------------------------------------------------
# Coordinator detection and PDB manifest
# ---------------------------------------------------------------------------


def test_is_coordinator_single_task_no_accelerator():
    """Single-task CPU-only job is a coordinator."""
    req = make_run_req("/coord-job/0")
    req.num_tasks = 1
    assert _is_coordinator_task(req) is True


def test_is_coordinator_default_num_tasks():
    """Default num_tasks (0) is treated as coordinator."""
    req = make_run_req("/coord-job/0")
    assert _is_coordinator_task(req) is True


def test_is_not_coordinator_multi_task():
    """Multi-task jobs are not coordinators."""
    req = make_run_req("/worker-job/0")
    req.num_tasks = 4
    assert _is_coordinator_task(req) is False


def test_is_not_coordinator_with_gpu():
    """GPU jobs are not coordinators."""
    req = make_run_req("/gpu-job/0")
    req.num_tasks = 1
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="A100", count=4))
    assert _is_coordinator_task(req) is False


def test_build_pdb_manifest_selector_and_cleanup_labels():
    """PDB selector targets task hash; labels include task hash for label-based cleanup."""
    request = make_run_req("/coord-job/0", num_tasks=1)
    _updates, resources = _dispatch(request, pod_config())
    pdb = resources[K8sResource.PDBS][0]
    pod_hash = resources[K8sResource.PODS][0]["metadata"]["labels"][_LABEL_TASK_HASH]
    assert pdb["spec"]["selector"]["matchLabels"][_LABEL_TASK_HASH] == pod_hash
    assert pdb["metadata"]["labels"][_LABEL_TASK_HASH] == pod_hash


@pytest.mark.parametrize(
    "band, expected_availability",
    [
        (job_pb2.PRIORITY_BAND_SYSTEM, {"minAvailable": 1}),
        (job_pb2.PRIORITY_BAND_PRODUCTION, {"minAvailable": 1}),
        (job_pb2.PRIORITY_BAND_INTERACTIVE, {"maxUnavailable": 1}),
        (job_pb2.PRIORITY_BAND_BATCH, {"maxUnavailable": 1}),
        (job_pb2.PRIORITY_BAND_SCAVENGER, {"maxUnavailable": 1}),
    ],
)
def test_build_pdb_manifest_applies_band_availability_policy(band, expected_availability):
    request = make_run_req("/coord-job/0", num_tasks=1, priority=band)
    _updates, resources = _dispatch(request, pod_config())
    spec = resources[K8sResource.PDBS][0]["spec"]
    availability = {key: spec[key] for key in ("minAvailable", "maxUnavailable") if key in spec}
    assert availability == expected_availability


# ---------------------------------------------------------------------------
# Kueue gang admission (coscheduled jobs)
# ---------------------------------------------------------------------------


def _cosched_req(task_id: str, attempt_id: int = 0, num_tasks: int = 64, group_by: str = "leafgroup", priority=None):
    if priority is None:
        priority = job_pb2.PRIORITY_BAND_INHERIT
    return make_run_req(
        task_id,
        attempt_id=attempt_id,
        num_tasks=num_tasks,
        coscheduling_group_by=group_by,
        priority=priority,
    )


def test_kueue_labels_for_coscheduled_pod():
    """Coscheduled pod + configured LocalQueue gets the gang label/annotation set."""
    req = _cosched_req("/job/task/0", num_tasks=64, priority=job_pb2.PRIORITY_BAND_BATCH)
    manifest = _build_pod_manifest(req, pod_config(local_queue="iris-lq"))

    labels = manifest["metadata"]["labels"]
    annotations = manifest["metadata"]["annotations"]
    assert labels[_KUEUE_POD_GROUP_NAME] == _pod_group_name(JobName.from_wire("/job/task/0"), 0)
    assert labels[_KUEUE_QUEUE_NAME] == "iris-lq"
    assert annotations[_KUEUE_POD_GROUP_TOTAL] == "64"


def test_kueue_pod_group_pod_index_from_task_ordinal():
    """Each gang pod carries kueue.x-k8s.io/pod-group-pod-index = its task ordinal so Kueue
    TAS can rank-assign the podset; distinct siblings get distinct indices."""
    m0 = _build_pod_manifest(_cosched_req("/run/task/0", attempt_id=0), pod_config(local_queue="iris-lq"))
    m3 = _build_pod_manifest(_cosched_req("/run/task/3", attempt_id=0), pod_config(local_queue="iris-lq"))
    assert m0["metadata"]["labels"][_KUEUE_POD_GROUP_POD_INDEX] == "0"
    assert m3["metadata"]["labels"][_KUEUE_POD_GROUP_POD_INDEX] == "3"


@pytest.mark.parametrize(
    "device, expected_workload_priority_class",
    [(None, "iris-cpu-batch"), ("gpu", "iris-accelerator-batch")],
)
def test_kueue_priority_class_orders_cpu_below_standalone_accelerator(device, expected_workload_priority_class):
    req = make_run_req("/job/task/0", num_tasks=1, priority=job_pb2.PRIORITY_BAND_BATCH)
    if device == "gpu":
        req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="H100", count=8))

    manifest = _build_pod_manifest(req, pod_config(local_queue="iris-lq"))

    assert manifest["metadata"]["labels"][_KUEUE_PRIORITY_CLASS] == expected_workload_priority_class
    assert manifest["spec"]["priorityClassName"] == "iris-batch"


@pytest.mark.parametrize(
    "band, workload_class, pod_class",
    [
        (job_pb2.PRIORITY_BAND_SYSTEM, "iris-coscheduled-system", "iris-system"),
        (job_pb2.PRIORITY_BAND_BATCH, "iris-coscheduled-batch", "iris-batch"),
        (job_pb2.PRIORITY_BAND_SCAVENGER, "iris-coscheduled-scavenger", "iris-scavenger"),
    ],
)
def test_kueue_coscheduled_gang_uses_band_priority_classes(band, workload_class, pod_class):
    req = _cosched_req("/job/task/0", num_tasks=64, priority=band)
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="H100", count=8))

    manifest = _build_pod_manifest(req, pod_config(local_queue="iris-lq"))

    assert manifest["metadata"]["labels"][_KUEUE_PRIORITY_CLASS] == workload_class
    assert manifest["spec"]["priorityClassName"] == pod_class


def test_kueue_required_topology_for_nvlink_domain():
    """group_by=nvlink.domain -> required (hard) NVLink-domain topology."""
    manifest = _build_pod_manifest(
        _cosched_req("/job/task/0", num_tasks=8, group_by="nvlink.domain"), pod_config(local_queue="iris-lq")
    )
    annotations = manifest["metadata"]["annotations"]
    assert annotations[_KUEUE_REQUIRED_TOPOLOGY] == "ds.coreweave.com/nvlink.domain"
    assert _KUEUE_PREFERRED_TOPOLOGY not in annotations


@pytest.mark.parametrize("groups", [(8, 16), (16, 16, 16)])
def test_locality_groups_emit_one_gang_with_separate_ranked_pod_sets(groups):
    manifests = []
    for index in range(sum(groups)):
        request = _sliced_req(f"/job/task/{index}", num_tasks=sum(groups), group_by="nvlink.domain")
        request.coscheduling.group_sizes.extend(groups)
        manifests.append(_build_pod_manifest(request, pod_config()))

    assert len({pod["metadata"]["labels"][KUEUE_POD_GROUP_NAME] for pod in manifests}) == 1
    offset = 0
    role_hashes = set()
    for size in groups:
        members = manifests[offset : offset + size]
        hashes = {pod["metadata"]["annotations"]["kueue.x-k8s.io/role-hash"] for pod in members}
        assert len(hashes) == 1
        role_hashes.update(hashes)
        assert [int(pod["metadata"]["labels"][KUEUE_POD_GROUP_POD_INDEX]) for pod in members] == list(range(size))
        for index, pod in enumerate(members, start=offset):
            annotations = pod["metadata"]["annotations"]
            assert annotations[KUEUE_POD_GROUP_TOTAL] == str(sum(groups))
            assert annotations[KUEUE_REQUIRED_TOPOLOGY] == "ds.coreweave.com/nvlink.domain"
            assert annotations["iris.task_id"] == f"/job/task/{index}"
            assert KUEUE_SLICE_SIZE not in annotations
        offset += size
    assert len(role_hashes) == len(groups)


def test_kueue_required_nvlink_gang_rejects_above_schedulable_slice():
    """A hard nvlink.domain gang larger than a rack's guaranteed-schedulable slice can hang
    whenever the rack is short a node, so it must fail fast (the guard for a programmatic or
    stale client; the CLI routes 17+ NVL72 replicas to the sliced level, never to a hard gang
    this large)."""
    update = _rejected_dispatch(
        _cosched_req("/job/task/0", num_tasks=SCHEDULABLE_RACK_NODES + 1, group_by="nvlink.domain"),
        pod_config(local_queue="iris-lq"),
    )
    assert "guaranteed-schedulable rack slice" in update.error


def test_kueue_required_nvlink_gang_allows_schedulable_slice():
    """A hard nvlink.domain gang of exactly the guaranteed-schedulable rack slice
    (SCHEDULABLE_RACK_NODES nodes) is the largest hard single-domain gang and is valid."""
    manifest = _build_pod_manifest(
        _cosched_req("/job/task/0", num_tasks=SCHEDULABLE_RACK_NODES, group_by="nvlink.domain"),
        pod_config(local_queue="iris-lq"),
    )
    assert manifest["metadata"]["annotations"][_KUEUE_REQUIRED_TOPOLOGY] == "ds.coreweave.com/nvlink.domain"


def test_kueue_preferred_nvlink_gang_packs_multi_rack():
    """A multi-rack GB200 gang uses the SOFT nvlink.domain.preferred level: it binds the
    nvlink.domain label as a PREFERRED (not required) topology, so Kueue packs the replicas
    into as few whole NVLink domains as possible instead of demanding one (impossible) domain.
    It is admitted for a gang larger than one rack rather than rejected."""
    manifest = _build_pod_manifest(
        _cosched_req("/job/task/0", num_tasks=RACK_SIZE + 1, group_by="nvlink.domain.preferred"),
        pod_config(local_queue="iris-lq"),
    )
    annotations = manifest["metadata"]["annotations"]
    assert annotations[_KUEUE_PREFERRED_TOPOLOGY] == "ds.coreweave.com/nvlink.domain"
    assert _KUEUE_REQUIRED_TOPOLOGY not in annotations


def _sliced_req(
    task_id: str, num_tasks: int, *, gpu_count: int = NVL72_GPUS_PER_NODE, group_by: str = "nvlink.domain.sliced"
):
    """A coscheduled request on the sliced level with a GB200 GPU device (node-saturating by default)."""
    req = _cosched_req(task_id, num_tasks=num_tasks, group_by=group_by)
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="GB200", count=gpu_count))
    return req


@pytest.mark.parametrize("num_tasks,slice_size", [(24, 12), (32, 16), (48, 16), (20, 10), (64, 16)])
def test_kueue_sliced_nvlink_gang_stamps_balanced_slice_size(num_tasks, slice_size):
    """A multi-rack GB200 gang on the sliced level binds podset-slice-required-topology to
    nvlink.domain with a podset-slice-size that spreads it evenly over the fewest racks (24->12,
    32->16, 48->16), pairs a soft coarse leafgroup preference, and stamps the per-pod index that
    makes slice membership rank-contiguous. It carries neither the whole-podset required nor a
    preferred nvlink.domain request."""
    manifest = _build_pod_manifest(_sliced_req("/job/task/0", num_tasks=num_tasks), pod_config(local_queue="iris-lq"))
    annotations = manifest["metadata"]["annotations"]
    assert annotations[_KUEUE_SLICE_REQUIRED_TOPOLOGY] == "ds.coreweave.com/nvlink.domain"
    assert annotations[_KUEUE_SLICE_SIZE] == str(slice_size)
    assert annotations[_KUEUE_PREFERRED_TOPOLOGY] == "backend.coreweave.cloud/leafgroup"
    assert _KUEUE_REQUIRED_TOPOLOGY not in annotations
    assert manifest["metadata"]["labels"][_KUEUE_POD_GROUP_POD_INDEX] == "0"


def test_kueue_sliced_gang_rejects_uneven_split():
    """A sliced gang that cannot split into equal per-rack slices (17 over ceil(17/16)=2 racks)
    can't place as a balanced layout, so it is rejected at build time."""
    update = _rejected_dispatch(
        _sliced_req("/job/task/0", num_tasks=17),
        pod_config(local_queue="iris-lq"),
    )
    assert "do not divide evenly" in update.error


def test_kueue_sliced_gang_rejects_slice_too_small():
    """A gang whose balanced slices would each be <= half a rack (18 -> two 9-node slices) lets
    two slices share one rack, breaking one slice per rack, so it is rejected."""
    update = _rejected_dispatch(
        _sliced_req("/job/task/0", num_tasks=18),
        pod_config(local_queue="iris-lq"),
    )
    assert "must exceed half a rack" in update.error


def test_kueue_sliced_gang_requires_node_saturating_pods():
    """The one-slice-per-rack guarantee holds only if each pod fills a whole node; a sub-node
    GB200 pod would let two slices share a rack, so the sliced level rejects it."""
    update = _rejected_dispatch(
        _sliced_req("/job/task/0", num_tasks=32, gpu_count=1),
        pod_config(local_queue="iris-lq"),
    )
    assert "node-saturating" in update.error


def test_kueue_sliced_gang_without_coarse_preferred_omits_preferred_annotation():
    """A sliced binding whose coarse_preferred_label is unset stamps only the slice request, no
    whole-podset preferred topology."""
    manifest = _build_pod_manifest(
        _sliced_req("/job/task/0", num_tasks=32),
        pod_config(
            local_queue="iris-lq",
            kueue_topologies={
                "nvlink.domain.sliced": KueueTopologyBinding(
                    "ds.coreweave.com/nvlink.domain", TopologyMode.SLICE_REQUIRED
                )
            },
        ),
    )
    annotations = manifest["metadata"]["annotations"]
    assert annotations[_KUEUE_SLICE_REQUIRED_TOPOLOGY] == "ds.coreweave.com/nvlink.domain"
    assert annotations[_KUEUE_SLICE_SIZE] == "16"
    assert _KUEUE_PREFERRED_TOPOLOGY not in annotations


def test_kueue_preferred_topology_for_leafgroup():
    """group_by=leafgroup -> preferred (soft) leafgroup topology."""
    manifest = _build_pod_manifest(_cosched_req("/job/task/0", group_by="leafgroup"), pod_config(local_queue="iris-lq"))
    annotations = manifest["metadata"]["annotations"]
    assert annotations[_KUEUE_PREFERRED_TOPOLOGY] == "backend.coreweave.cloud/leafgroup"
    assert _KUEUE_REQUIRED_TOPOLOGY not in annotations


def test_kueue_unmapped_group_by_raises():
    """An unmapped group_by is a misconfiguration: fail fast rather than gang without a
    topology annotation. group_by must name a topology level the cluster provisioned."""
    update = _rejected_dispatch(
        _cosched_req("/job/task/0", group_by="rack"),
        pod_config(local_queue="iris-lq"),
    )
    assert "no topology mapping" in update.error


def test_kueue_siblings_share_pod_group_name():
    """All siblings of one gang (same job, same attempt) carry one pod-group-name."""
    m0 = _build_pod_manifest(_cosched_req("/run/task/0", attempt_id=0), pod_config(local_queue="iris-lq"))
    m1 = _build_pod_manifest(_cosched_req("/run/task/1", attempt_id=0), pod_config(local_queue="iris-lq"))
    assert m0["metadata"]["labels"][_KUEUE_POD_GROUP_NAME] == m1["metadata"]["labels"][_KUEUE_POD_GROUP_NAME]


def test_kueue_generation_bumps_pod_group_name():
    """A new attempt (gang requeue generation) produces a fresh pod-group-name."""
    m0 = _build_pod_manifest(_cosched_req("/run/task/0", attempt_id=0), pod_config(local_queue="iris-lq"))
    m1 = _build_pod_manifest(_cosched_req("/run/task/0", attempt_id=1), pod_config(local_queue="iris-lq"))
    assert m0["metadata"]["labels"][_KUEUE_POD_GROUP_NAME] != m1["metadata"]["labels"][_KUEUE_POD_GROUP_NAME]


def test_pod_group_name_is_valid_label_value():
    """The derived pod-group-name must fit the 63-char k8s label-value limit even for a
    long job path, since Kueue keys the Workload on this label."""
    name = _pod_group_name(JobName.from_wire("/some/long/job/task/0"), 7)
    assert len(name) <= 63


def test_kueue_gang_drops_active_deadline_seconds():
    """A gang omits activeDeadlineSeconds: k8s counts it from creation, so a gang waiting
    SchedulingGated for the autoscaler could burn the deadline before it runs."""
    req = _cosched_req("/job/task/0")
    req.timeout.milliseconds = 3600_000
    manifest = _build_pod_manifest(req, pod_config(local_queue="iris-lq"))
    assert "activeDeadlineSeconds" not in manifest["spec"]


def test_non_coscheduled_pod_keeps_active_deadline_seconds():
    """A non-coscheduled pod keeps activeDeadlineSeconds even though it routes through Kueue:
    single pods admit quickly, and on a K8s-only cluster this is their only timeout
    enforcement (the controller's execution-timeout scan runs only for worker-daemon backends)."""
    req = make_run_req("/job/task/0", num_tasks=4)
    req.timeout.milliseconds = 3600_000
    manifest = _build_pod_manifest(req, pod_config(local_queue="iris-lq"))
    assert manifest["spec"]["activeDeadlineSeconds"] == 3600


def test_kueue_gang_uses_topology_not_affinity():
    """A Kueue-gated gang carries podset topology and never a podAffinity block."""
    req = _cosched_req("/job/task/0", num_tasks=8, group_by="leafgroup")
    manifest = _build_pod_manifest(req, pod_config(local_queue="iris-lq"))
    assert "affinity" not in manifest["spec"]
    assert _KUEUE_PREFERRED_TOPOLOGY in manifest["metadata"]["annotations"]


def test_non_coscheduled_pod_routed_through_kueue_without_gang_metadata():
    """Every pod routes through Kueue when a LocalQueue is set: a non-coscheduled pod
    carries the queue-name label but none of the gang-only pod-group metadata."""
    manifest = _build_pod_manifest(make_run_req("/job/task/0", num_tasks=4), pod_config(local_queue="iris-lq"))
    labels = manifest["metadata"]["labels"]
    assert labels[_KUEUE_QUEUE_NAME] == "iris-lq"
    assert _KUEUE_POD_GROUP_NAME not in labels
    assert _KUEUE_POD_GROUP_POD_INDEX not in labels
    assert _KUEUE_POD_GROUP_TOTAL not in manifest["metadata"]["annotations"]


def test_single_pod_gpu_job_routed_through_kueue():
    """A single-pod GPU job (not coscheduled) routes through Kueue so its GPU capacity is
    accounted and preemptible: queue-name label and no gang pod-group metadata, but a soft
    finest-level topology request so the topology-aware cw-tas flavor will admit it (a GPU
    workload with no topology request is rejected by TAS)."""
    req = make_run_req("/gpu-job/task/0", num_tasks=1)
    req.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="H100", count=8))
    manifest = _build_pod_manifest(req, pod_config(local_queue="iris-lq"))
    labels = manifest["metadata"]["labels"]
    annotations = manifest["metadata"]["annotations"]
    assert labels[_KUEUE_QUEUE_NAME] == "iris-lq"
    assert _KUEUE_POD_GROUP_NAME not in labels
    assert annotations[_KUEUE_PREFERRED_TOPOLOGY] == "kubernetes.io/hostname"
    assert _KUEUE_POD_GROUP_TOTAL not in annotations


def test_single_pod_cpu_job_uses_unconstrained_topology():
    """CPU work uses TAS so Kueue can reclaim its accelerator-node capacity."""
    manifest = _build_pod_manifest(make_run_req("/cpu-job/task/0", num_tasks=1), pod_config(local_queue="iris-lq"))
    assert manifest["metadata"]["annotations"]["kueue.x-k8s.io/podset-unconstrained-topology"] == "true"
    assert "nodeSelector" not in manifest["spec"]


def test_kueue_topologies_override_config():
    """A configured topologies mapping overrides the CoreWeave defaults for a group_by."""
    manifest = _build_pod_manifest(
        _cosched_req("/job/task/0", group_by="leafgroup"),
        pod_config(
            local_queue="iris-lq",
            kueue_topologies={"leafgroup": KueueTopologyBinding("rack.example.com/pod", TopologyMode.REQUIRED)},
        ),
    )
    annotations = manifest["metadata"]["annotations"]
    assert annotations[_KUEUE_REQUIRED_TOPOLOGY] == "rack.example.com/pod"
    assert _KUEUE_PREFERRED_TOPOLOGY not in annotations


def test_pod_manifest_floors_an_unset_band_at_interactive():
    """An unset band takes the interactive class, not the cluster default.

    Dispatch always stamps a real band, so this is the floor for a request built outside
    that path — without it an unset field would leave the pod unranked against its peers.
    """
    req = make_run_req("/test-job/0", priority=job_pb2.PRIORITY_BAND_INHERIT)
    manifest = _build_pod_manifest(req, pod_config())
    assert manifest["spec"]["priorityClassName"] == "iris-interactive"


@pytest.mark.parametrize("disk_bytes", [512 * 1024**2, 2305 * 1024**2])
def test_sandbox_pod_enforces_exact_declared_disk_and_cpu(disk_bytes: int) -> None:
    req = make_run_req("/storage/0", cpu_mc=1500)
    req.resources.disk_bytes = disk_bytes
    req.container_profile = job_pb2.CONTAINER_PROFILE_SANDBOX
    req.egress_policy = job_pb2.EGRESS_POLICY_NONE
    _, objects = _dispatch(req, pod_config())
    pod = objects[K8sResource.PODS][0]
    resources = pod["spec"]["containers"][0]["resources"]
    assert parse_k8s_quantity(resources["limits"]["ephemeral-storage"]) == disk_bytes
    assert parse_k8s_quantity(resources["requests"]["ephemeral-storage"]) == disk_bytes
    assert resources["limits"]["cpu"] == "1500m"
    assert not any("hostPath" in volume for volume in pod["spec"].get("volumes", []))


@pytest.mark.parametrize(
    "message,expected_state,exit_code,disrupted,sandbox",
    [
        (
            "Pod ephemeral local storage usage exceeds the total limit of containers 2Gi.",
            job_pb2.TASK_STATE_FAILED,
            137,
            True,
            True,
        ),
        (
            "Pod ephemeral local storage usage exceeds the total limit of containers 2Gi.",
            job_pb2.TASK_STATE_FAILED,
            0,
            False,
            True,
        ),
        ('Container task exceeded its local ephemeral storage limit "2Gi".', job_pb2.TASK_STATE_FAILED, 137, True, True),
        (
            "The node was low on resource: ephemeral-storage. Threshold quantity: 100Gi, available: 5Gi.",
            job_pb2.TASK_STATE_PREEMPTED,
            137,
            True,
            True,
        ),
        (
            "Pod ephemeral local storage usage exceeds the total limit of containers 2Gi.",
            job_pb2.TASK_STATE_PREEMPTED,
            137,
            True,
            False,
        ),
    ],
)
def test_storage_eviction_classifies_task_limit_separately_from_node_pressure(
    message: str, expected_state: int, exit_code: int, disrupted: bool, sandbox: bool
) -> None:
    k8s = InMemoryK8sService(namespace="iris")
    provider = K8sTaskProvider(
        descriptor=k8s_backend_descriptor(), kubectl=k8s, pods=pod_config(), cluster_scan_interval=0.0
    )
    req = make_run_req("/storage/0", attempt_uid="disk-limit-test")
    if sandbox:
        req.container_profile = job_pb2.CONTAINER_PROFILE_SANDBOX
    req.resources.disk_bytes = 2 * 1024**3
    try:
        provider.sync(make_batch(tasks_to_run=[req]))
        pod = deepcopy(k8s.list_json(K8sResource.PODS)[0])
        pod["status"] = {
            "phase": "Failed",
            "reason": "Evicted",
            "message": message,
            "conditions": (
                [{"type": "DisruptionTarget", "status": "True", "reason": "TerminationByKubelet"}] if disrupted else []
            ),
            "containerStatuses": [{"name": "task", "state": {"terminated": {"exitCode": exit_code, "reason": "Error"}}}],
        }
        k8s.seed_resource(K8sResource.PODS, pod["metadata"]["name"], pod)
        updates = provider.sync(
            make_batch(
                running_tasks=[
                    RunningTaskEntry(
                        task_id=JobName.from_wire("/storage/0"), attempt_id=0, attempt_uid="disk-limit-test"
                    )
                ]
            )
        )
        assert len(updates) == 1
        update = updates[0]
        assert update.new_state == expected_state
        if expected_state == job_pb2.TASK_STATE_FAILED:
            assert update.error is not None
            assert update.error.startswith("RESOURCE_LIMIT_DISK:")
            assert update.terminal_reason == update.error
        else:
            assert update.terminal_reason is not None
            assert not update.terminal_reason.startswith("RESOURCE_LIMIT_DISK:")
    finally:
        provider.close()


@pytest.mark.parametrize("sandbox", [False, True])
def test_pod_without_declared_disk_has_no_storage_limit(sandbox: bool) -> None:
    req = make_run_req("/storage/0")
    if sandbox:
        req.container_profile = job_pb2.CONTAINER_PROFILE_SANDBOX
    manifest = _build_pod_manifest(req, pod_config())
    resources = manifest["spec"]["containers"][0]["resources"]
    assert "ephemeral-storage" not in resources.get("requests", {})
    assert "ephemeral-storage" not in resources.get("limits", {})


@pytest.mark.parametrize("disk_bytes,expected_quantity", [(512 * 1024**2, "1Gi"), (2305 * 1024**2, "2Gi")])
def test_ordinary_pod_preserves_legacy_storage_quantity(disk_bytes: int, expected_quantity: str) -> None:
    req = make_run_req("/storage/0")
    req.resources.disk_bytes = disk_bytes
    manifest = _build_pod_manifest(req, pod_config())
    resources = manifest["spec"]["containers"][0]["resources"]
    assert resources["requests"]["ephemeral-storage"] == expected_quantity
    assert resources["limits"]["ephemeral-storage"] == expected_quantity
    assert "cpu" not in resources.get("limits", {})


@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.parametrize("staged_workdir", ["none", "files", "refs", "bundle"])
def test_pod_workdir_mount_preserves_prepared_sandbox_image(sandbox: bool, staged_workdir: str) -> None:
    req = make_run_req("/prepared-image/0")
    if sandbox:
        req.container_profile = job_pb2.CONTAINER_PROFILE_SANDBOX
    if staged_workdir == "files":
        req.entrypoint.workdir_files["input.txt"] = b"explicit input"
    elif staged_workdir == "refs":
        req.entrypoint.workdir_file_refs["input.txt"] = "abcd1234" * 8
    elif staged_workdir == "bundle":
        req.bundle_id = "bundle-abc"
    manifest = _build_pod_manifest(req, pod_config(controller_address="http://ctrl:8080"))
    mounts = manifest["spec"]["containers"][0]["volumeMounts"]
    expects_workdir = not sandbox or staged_workdir != "none"
    assert any(mount["mountPath"] == "/app" for mount in mounts) is expects_workdir
    volumes = manifest["spec"]["volumes"]
    assert any(volume["name"] == "workdir" for volume in volumes) is expects_workdir


def test_openbao_secrets_mount_memory_emptydir_without_etcd_secret_or_jwt() -> None:
    req = make_run_req("/alice/openbao-job/0")
    req.task_token = "iris-task-jwt-token"
    req.environment.secret_refs.extend(
        [
            "secret/tasks/teams/research/wandb",
            "secret/tasks/users/alice@openathena.ai/hf",
        ]
    )

    updates, resources = _dispatch(
        req,
        pod_config(
            logship_image="ghcr.io/marin/iris-controller:test",
            controller_address="http://iris-controller:8080",
        ),
    )
    assert updates == []
    assert len(resources[K8sResource.PODS]) == 1
    pod = resources[K8sResource.PODS][0]
    spec = pod["spec"]

    volumes = {v["name"]: v for v in spec["volumes"]}
    assert volumes["job-secrets"]["emptyDir"]["medium"] == "Memory"
    assert "secret" not in volumes["job-secrets"]
    assert "openbao-jwt" not in volumes
    assert "job-inline-secrets" not in volumes
    assert spec["securityContext"] == {"fsGroup": SECRET_GROUP}

    init_by_name = {c["name"]: c for c in spec["initContainers"]}
    fetch = init_by_name["fetch-secrets"]
    assert fetch["image"] == "ghcr.io/marin/iris-controller:test"
    assert fetch["terminationMessagePolicy"] == "FallbackToLogsOnError"
    assert fetch["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
        "seccompProfile": {"type": "RuntimeDefault"},
    }
    assert fetch["command"] == [
        ".venv/bin/python",
        "-m",
        "iris.cluster.runtime.fetch_secrets",
        "--output-dir",
        "/run/rigging/secrets",
        "--file-mode",
        f"{SECRET_FILE_MODE:04o}",
    ]
    fetch_env = {e["name"]: e["value"] for e in fetch["env"]}
    assert fetch_env == {
        "IRIS_CONTROLLER_ADDRESS": "http://iris-controller:8080",
        "IRIS_TASK_TOKEN": "iris-task-jwt-token",
    }
    fetch_mounts = {m["name"]: m for m in fetch["volumeMounts"]}
    assert fetch_mounts == {"job-secrets": {"name": "job-secrets", "mountPath": "/run/rigging/secrets"}}

    # Main task container mounts ONLY /run/rigging/secrets (tmpfs) and exports all native AWS/HF vars.
    main_container = spec["containers"][0]
    main_mounts = {m["name"]: m for m in main_container["volumeMounts"]}
    assert main_mounts["job-secrets"] == {"name": "job-secrets", "mountPath": "/run/rigging/secrets", "readOnly": True}
    script = main_container["command"][2]
    assert "HF_TOKEN_PATH" in script
    assert "AWS_SHARED_CREDENTIALS_FILE" in script
    assert "AWS_CONFIG_FILE" in script

    # No legacy/broker secrets and no custom egress policy => zero K8s Secrets created in etcd.
    assert resources[K8sResource.SECRETS] == []


def test_openbao_secrets_merge_broker_secrets_without_exposing_secret_volume_to_main_container() -> None:
    req = make_run_req("/alice/openbao-with-broker/0")
    req.task_token = "iris-task-jwt-token"
    req.environment.secret_refs.append("secret/tasks/users/alice@openathena.ai/hf")
    req.environment.secrets["CW_KEY_ID"] = "cw-key"
    req.environment.secrets["CW_KEY_SECRET"] = "cw-secret"

    updates, resources = _dispatch(
        req,
        pod_config(
            logship_image="ghcr.io/marin/iris-controller:test",
            controller_address="http://iris-controller:8080",
        ),
    )
    assert updates == []
    spec = resources[K8sResource.PODS][0]["spec"]
    fetch = next(c for c in spec["initContainers"] if c["name"] == "fetch-secrets")
    assert "--merge-dir" in fetch["command"]
    assert fetch["command"][fetch["command"].index("--merge-dir") + 1] == "/run/rigging/inline-secrets"
    fetch_mounts = {m["name"]: m for m in fetch["volumeMounts"]}
    assert fetch_mounts["job-inline-secrets"] == {
        "name": "job-inline-secrets",
        "mountPath": "/run/rigging/inline-secrets",
        "readOnly": True,
    }
    main_mounts = {m["name"]: m for m in spec["containers"][0]["volumeMounts"]}
    assert "job-inline-secrets" not in main_mounts

    assert len(resources[K8sResource.SECRETS]) == 1
    assert "openbao-jwt" not in resources[K8sResource.SECRETS][0]["data"]
    assert "CW_KEY_ID" in resources[K8sResource.SECRETS][0]["data"]


@pytest.mark.parametrize(
    ("mutate_req", "controller_address", "expected_error"),
    [
        (lambda _req: None, "http://iris-controller:8080", "task_token"),
        (lambda req: setattr(req, "task_token", "tok"), None, "controller_address"),
        (
            lambda req: (
                setattr(req, "task_token", "tok"),
                setattr(req, "egress_policy", job_pb2.EGRESS_POLICY_NONE),
            ),
            "http://iris-controller:8080",
            "CLUSTER or ALLOWLIST",
        ),
        (
            lambda req: (
                setattr(req, "task_token", "tok"),
                setattr(req, "egress_policy", job_pb2.EGRESS_POLICY_INTERNET),
            ),
            "http://iris-controller:8080",
            "CLUSTER or ALLOWLIST",
        ),
        (
            lambda req: (
                setattr(req, "task_token", "tok"),
                setattr(req, "container_profile", job_pb2.CONTAINER_PROFILE_SANDBOX),
            ),
            "http://iris-controller:8080",
            "CLUSTER or ALLOWLIST",
        ),
    ],
)
def test_openbao_secrets_fail_closed_on_missing_prerequisites_or_isolated_egress(
    mutate_req,
    controller_address: str | None,
    expected_error: str,
) -> None:
    req = make_run_req("/alice/openbao-invalid/0")
    req.environment.secret_refs.append("secret/tasks/users/alice@openathena.ai/hf")
    mutate_req(req)

    updates, resources = _dispatch(
        req,
        pod_config(
            logship_image="ghcr.io/marin/iris-controller:test",
            controller_address=controller_address,
        ),
    )
    assert len(updates) == 1
    assert updates[0].new_state == job_pb2.TASK_STATE_FAILED
    assert expected_error in (updates[0].error or "")
    assert resources[K8sResource.PODS] == []
