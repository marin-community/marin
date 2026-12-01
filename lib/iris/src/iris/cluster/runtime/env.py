# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Runtime environment helpers for container runtimes.

Includes the shared env-var builder used by both the worker (Docker/process)
and Kubernetes paths, plus workdir file writing utilities.
"""

import json
import logging
import os
import posixpath
from collections.abc import Mapping, Sequence
from pathlib import Path

from google.protobuf import json_format
from rigging.timing import Duration

from iris.cluster.constraints import INHERITED_CONSTRAINT_KEYS
from iris.cluster.runtime.types import MountKind, MountSpec
from iris.cluster.setup_scripts import DEFAULT_UV_LINK_MODE, UV_LINK_MODE_ENV
from iris.cluster.tpu_topology import get_tpu_topology
from iris.preemption import TERMINATION_GRACE_ENV
from iris.rpc import job_pb2

logger = logging.getLogger(__name__)

IRIS_SLICE_COUNT = "IRIS_SLICE_COUNT"
IRIS_TASKS_PER_SLICE = "IRIS_TASKS_PER_SLICE"
IRIS_ATTEMPT_UID_ENV = "IRIS_ATTEMPT_UID"
# Bearer token the task's Iris client presents to the controller as the job's owner.
IRIS_TASK_TOKEN_ENV = "IRIS_TASK_TOKEN"
IRIS_NODE_NAME_ENV = "IRIS_NODE_NAME"
IRIS_NAMESPACE_ENV = "IRIS_NAMESPACE"
IRIS_WORKER_REGION_ENV = "IRIS_WORKER_REGION"
IRIS_OUTPUT_DIR_ENV = "IRIS_OUTPUT_DIR"
PORT_ENV_PREFIX = "IRIS_PORT_"
TASK_OUTPUT_FINALIZING_STATUS = "finalizing task outputs"

# Container paths shared across runtimes: the bundle unpacks into WORKDIR_PATH and
# the setup script populates the venv at VENV_PATH (which the run phase activates).
WORKDIR_PATH = "/app"
OUTPUT_PATH = "/iris/outputs"
VENV_PATH = f"{WORKDIR_PATH}/.venv"

# Download caches, bound to node-local storage that outlives the container
# (hostPath on K8s, cache_dir on Docker) so a wheel or a model is fetched once
# per node instead of once per task. Paths sit outside $HOME because a task may
# bring its own image: build_common_iris_env points each tool here explicitly, so
# nothing depends on that image's HOME.
UV_CACHE_PATH = "/uv/cache"
UV_CACHE_RECOVERY_SIGNAL_PREFIX = ".iris-recovery-"
HF_HUB_CACHE_PATH = "/hf/cache"
CARGO_HOME_PATH = "/cargo"
# Unclaimed node-local scratch, for anything that needs a real directory on the
# node rather than a bucket. Tasks pick their own subdirectory; nothing prunes
# it. `iris.jax.init` puts XLA's per-fusion autotune cache under
# `/cache/xla` because XLA opens that directory from C++ through `tsl::Env`,
# which has no object-store filesystem.
SCRATCH_CACHE_PATH = "/cache"

# The task container filesystem, as mounted by every runtime. Each runtime binds
# a CACHE entry to cache_host_dirname(path) under its own cache_dir, so one node
# directory backs a task whether it lands as a K8s pod or a Docker container.
#
# This list and the cache env in build_common_iris_env are one contract: the env
# names these exact paths, so both must be defined together. A cache whose env
# var and mount disagree still runs -- it just writes to the container's own
# writable layer and re-downloads on every task, with nothing to see in a log.
WORKDIR_MOUNT = MountSpec("workdir", WORKDIR_PATH, kind=MountKind.WORKDIR)
OUTPUT_MOUNT = MountSpec("task-outputs", OUTPUT_PATH, kind=MountKind.OUTPUT)

STANDARD_MOUNTS: tuple[MountSpec, ...] = (
    WORKDIR_MOUNT,
    OUTPUT_MOUNT,
    MountSpec("tmpfs", "/tmp", kind=MountKind.TMPFS),
    MountSpec("uv-cache", UV_CACHE_PATH, kind=MountKind.CACHE),
    MountSpec("hf-cache", HF_HUB_CACHE_PATH, kind=MountKind.CACHE),
    MountSpec("cargo", CARGO_HOME_PATH, kind=MountKind.CACHE),
    MountSpec("scratch-cache", SCRATCH_CACHE_PATH, kind=MountKind.CACHE),
)


def port_env_var(name: str) -> str:
    return f"{PORT_ENV_PREFIX}{name.upper()}"


def task_ports_from_env() -> dict[str, int]:
    """Read scheduler-assigned ports keyed by lowercase name."""
    return {
        key.removeprefix(PORT_ENV_PREFIX).lower(): int(value)
        for key, value in os.environ.items()
        if key.startswith(PORT_ENV_PREFIX)
    }


def cache_host_dirname(container_path: str) -> str:
    """Host directory name for a CACHE mount, relative to a runtime's cache_dir."""
    return container_path.strip("/").replace("/", "-")


# Heredoc delimiter for materializing a setup script to disk. Distinctive enough
# that a real setup script will not contain it as a standalone line.
_SETUP_STEP_DELIMITER = "__IRIS_SETUP_STEP__"
_UV_WRAPPER_DELIMITER = "__IRIS_UV_WRAPPER__"
_UV_WRAPPER_DIR = "/tmp/iris-uv-wrapper"
_UV_WRAPPER_PATH = f"{_UV_WRAPPER_DIR}/uv"

_UV_WRAPPER_SCRIPT = r"""#!/bin/bash
set -u
recovery_cache="$IRIS_WORKDIR/.uv-recovery-cache"
recovery_marker="$IRIS_WORKDIR/.iris-uv-cache-recovery"
shared_cache="${UV_CACHE_DIR:-}"

case "${1:-} ${2:-}" in
  "sync "*|"pip install") ;;
  *) exec "$IRIS_UV_EXECUTABLE" "$@" ;;
esac

if [ -f "$recovery_marker" ]; then
  exec env UV_CACHE_DIR="$recovery_cache" "$IRIS_UV_EXECUTABLE" "$@"
fi

if "$IRIS_UV_EXECUTABLE" "$@"; then
  exit 0
fi

printf '%s\n' "${UV_CACHE_DIR:-}" > "$recovery_marker"
echo 'uv install failed; retrying with task-local cache' >&2
retry_args=("$@")
reinstall=false
for arg in "$@"; do
  case "$arg" in
    --reinstall|--force-reinstall) reinstall=true; break ;;
  esac
done
if [ "$reinstall" = false ]; then
  retry_args+=(--reinstall)
fi
env UV_CACHE_DIR="$recovery_cache" "$IRIS_UV_EXECUTABLE" "${retry_args[@]}"
retry_status=$?
if [ "$retry_status" -eq 0 ] && [ -n "${IRIS_ATTEMPT_UID:-}" ]; then
  touch "$shared_cache/__UV_CACHE_RECOVERY_SIGNAL_PREFIX__${IRIS_ATTEMPT_UID}" || \
    echo 'uv cache recovery succeeded, but Iris could not record it' >&2
fi
exit "$retry_status"
"""


def render_setup_steps(scripts: Sequence[str]) -> list[str]:
    """Render bash lines that run each setup script as a separate step.

    Each script is written to its own file and run in a fresh ``bash`` with a
    banner, rather than concatenated, so a failure points at the exact step. The
    caller's ``set -e`` stops the sequence on the first non-zero step.
    """
    if not scripts:
        return []

    lines = [
        'export IRIS_UV_EXECUTABLE="$(command -v uv)"',
        f'mkdir -p "{_UV_WRAPPER_DIR}"',
        f"cat > {_UV_WRAPPER_PATH} <<'{_UV_WRAPPER_DELIMITER}'",
        _UV_WRAPPER_SCRIPT.replace("__UV_CACHE_RECOVERY_SIGNAL_PREFIX__", UV_CACHE_RECOVERY_SIGNAL_PREFIX).rstrip("\n"),
        _UV_WRAPPER_DELIMITER,
        f'chmod +x "{_UV_WRAPPER_PATH}"',
        f'export PATH="{_UV_WRAPPER_DIR}:$PATH"',
    ]
    total = len(scripts)
    for index, script in enumerate(scripts, start=1):
        step_file = f"/tmp/iris-setup-step-{index}.sh"
        lines.append(f"cat > {step_file} <<'{_SETUP_STEP_DELIMITER}'")
        lines.append(script.rstrip("\n"))
        lines.append(_SETUP_STEP_DELIMITER)
        lines.append(f'echo "[iris setup] step {index}/{total}"')
        lines.append(f"bash {step_file}")
    return lines


def normalize_workdir_relative_path(path: str) -> str:
    """Return a normalized relative path safe to write under a task workdir."""
    candidate = path.replace("\\", "/")
    if candidate.startswith("/"):
        raise ValueError(f"Invalid workdir file path (absolute paths are not allowed): {path}")
    normalized = posixpath.normpath(candidate)
    if normalized in {"", "."}:
        raise ValueError(f"Invalid workdir file path: {path}")
    if normalized.startswith("../") or normalized == "..":
        raise ValueError(f"Invalid workdir file path (path traversal): {path}")
    return normalized


def write_workdir_files(dest: Path, files: dict[str, bytes]) -> None:
    """Write workdir files under ``dest`` with path validation."""
    for name, data in files.items():
        normalized = normalize_workdir_relative_path(name)
        path = dest / normalized
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def slice_topology_env(resources: job_pb2.ResourceSpecProto | None, num_tasks: int) -> dict[str, str]:
    if num_tasks <= 1 or resources is None or not resources.HasField("device") or not resources.device.HasField("tpu"):
        return {}

    tpu = resources.device.tpu
    if not tpu.variant:
        return {}

    try:
        tasks_per_slice = get_tpu_topology(tpu.variant).vm_count
    except ValueError:
        return {}

    if tasks_per_slice <= 0:
        return {}
    if num_tasks % tasks_per_slice != 0:
        raise ValueError(
            f"TPU task count ({num_tasks}) must be divisible by TPU VM count ({tasks_per_slice}) "
            f"for variant {tpu.variant!r}"
        )

    num_slices = num_tasks // tasks_per_slice
    if num_slices <= 1:
        return {}

    return {IRIS_SLICE_COUNT: str(num_slices), IRIS_TASKS_PER_SLICE: str(tasks_per_slice)}


def with_slice_topology_env(
    environment: job_pb2.EnvironmentConfig,
    resources: job_pb2.ResourceSpecProto | None,
    num_tasks: int,
) -> job_pb2.EnvironmentConfig:
    """Return ``environment`` with Iris TPU slice topology vars derived from resources."""
    result = job_pb2.EnvironmentConfig()
    result.CopyFrom(environment)
    result.env_vars.pop(IRIS_SLICE_COUNT, None)
    result.env_vars.pop(IRIS_TASKS_PER_SLICE, None)
    result.env_vars.update(slice_topology_env(resources, num_tasks))
    return result


def build_common_iris_env(
    *,
    task_id: str,
    attempt_id: int,
    attempt_uid: str,
    num_tasks: int,
    bundle_id: str,
    controller_address: str | None,
    task_token: str | None,
    environment: job_pb2.EnvironmentConfig,
    constraints: Sequence[job_pb2.Constraint],
    ports: Sequence[str],
    resources: job_pb2.ResourceSpecProto | None,
    termination_grace: Duration,
) -> dict[str, str]:
    """Build the Iris system env vars shared by both worker and k8s paths.

    This is the single source of truth for env vars derived from a
    RunTaskRequest. Path-specific additions (IRIS_WORKER_ID, IRIS_ADVERTISE_HOST)
    are layered on by each caller.

    All arguments are keyword-only primitives extracted from the proto so that
    callers from both paths can supply them without importing the full request.
    """
    env: dict[str, str] = {}

    # Task identity in canonical TaskAttempt wire form, always carrying the
    # attempt suffix (/user/job/0:0 for the first attempt) so the id — and the
    # finelog log key derived from it — is identical across attempts and every
    # backend.
    wire_task_id = f"{task_id}:{attempt_id}"
    env["IRIS_TASK_ID"] = wire_task_id
    if attempt_uid:
        env[IRIS_ATTEMPT_UID_ENV] = attempt_uid
    env["IRIS_NUM_TASKS"] = str(num_tasks)
    env["IRIS_BUNDLE_ID"] = bundle_id
    env[TERMINATION_GRACE_ENV] = str(termination_grace.to_ms())

    # Controller connectivity
    if controller_address:
        env["IRIS_CONTROLLER_ADDRESS"] = controller_address
        env["IRIS_CONTROLLER_URL"] = controller_address
    if task_token:
        env[IRIS_TASK_TOKEN_ENV] = task_token

    # Standard paths and binaries
    env["IRIS_BIND_HOST"] = "0.0.0.0"
    env["IRIS_WORKDIR"] = WORKDIR_PATH
    env[IRIS_OUTPUT_DIR_ENV] = OUTPUT_PATH
    env["IRIS_PYTHON"] = "python"
    # Canonical venv the setup script populates and the run phase activates.
    # UV_PROJECT_ENVIRONMENT points uv (sync/pip install) at the same path so a
    # custom setup script does not have to depend on uv's cwd-relative default.
    env["IRIS_VENV"] = VENV_PATH
    env["UV_PROJECT_ENVIRONMENT"] = VENV_PATH
    # Point long-lived downloads at their STANDARD_MOUNTS caches. Set these
    # paths here so tasks that bring their own images use the same cache policy.
    # HF_HOME is left alone on purpose: it holds the submitter's HF_TOKEN, which
    # must not land on a node directory every other task can read. HF_HUB_CACHE
    # covers the part worth sharing -- the content-addressed model/dataset blobs.
    env["UV_CACHE_DIR"] = UV_CACHE_PATH
    # Kubernetes may clean the shared cache while tasks run, so its venvs own copies.
    env[UV_LINK_MODE_ENV] = DEFAULT_UV_LINK_MODE
    env["UV_PYTHON_INSTALL_DIR"] = f"{UV_CACHE_PATH}/python"
    env["HF_HUB_CACHE"] = HF_HUB_CACHE_PATH
    # CARGO_HOME moves the crate registry onto the mount; a rustup toolchain
    # installed elsewhere still resolves, since PATH finds the binary.
    env["CARGO_HOME"] = CARGO_HOME_PATH
    env["CARGO_TARGET_DIR"] = f"{CARGO_HOME_PATH}/target"

    # Propagate the resolved setup scripts so child jobs reproduce the parent's
    # environment. Always set (even when empty) so a child can tell a no-setup
    # parent (bring-your-own image) from a top-level submission with no parent.
    env["IRIS_JOB_SETUP_SCRIPTS"] = json.dumps(list(environment.setup_scripts))

    if environment.env_vars:
        env["IRIS_JOB_ENV"] = json.dumps(
            {key: value for key, value in environment.env_vars.items() if key != TERMINATION_GRACE_ENV}
        )

    # Only propagate region/zone constraints to children; device constraints
    # are re-derived from each child's own resource spec.
    inheritable = [c for c in constraints if c.key in INHERITED_CONSTRAINT_KEYS]
    if inheritable:
        env["IRIS_JOB_CONSTRAINTS"] = json.dumps(
            [json_format.MessageToDict(c, preserving_proto_field_name=True) for c in inheritable]
        )

    # Ports: k8s sets "0" (allocated at runtime), worker path overrides
    # with real allocated ports after calling this function.
    for port_name in ports:
        env[port_env_var(port_name)] = "0"

    # Device env vars (TPU/GPU platform selection)
    if resources is not None and resources.HasField("device"):
        dev = resources.device
        if dev.HasField("tpu"):
            env["JAX_PLATFORMS"] = "tpu,cpu"
            env["PJRT_DEVICE"] = "TPU"
            env["JAX_FORCE_TPU_INIT"] = "1"
            env.update(slice_topology_env(resources, num_tasks))

    # Expose the task's resource limits so user code can query them via
    # iris.env_resources.TaskResources.from_environment() without relying
    # solely on cgroup introspection.
    # We serialize the proto directly; the reader deserializes it back.
    # Zero-valued fields are omitted by proto3 JSON so env_resources falls
    # back to cgroups / host values for unspecified dimensions.
    if resources is not None:
        resource_json = json_format.MessageToJson(resources, preserving_proto_field_name=True)
        # proto3 JSON omits zero-valued fields, so an empty proto yields "{}".
        if resource_json != "{}":
            env["IRIS_TASK_RESOURCES"] = resource_json

    return env


def build_direct_task_env(
    run_req: job_pb2.RunTaskRequest,
    *,
    cluster_env: Mapping[str, str],
    controller_address: str | None,
    task_token: str | None,
    termination_grace: Duration,
) -> dict[str, str]:
    """Merge cluster defaults, job variables, and Iris system variables in precedence order."""
    iris_env = build_common_iris_env(
        task_id=run_req.task_id,
        attempt_id=run_req.attempt_id,
        attempt_uid=run_req.attempt_uid,
        num_tasks=run_req.num_tasks,
        bundle_id=run_req.bundle_id,
        controller_address=controller_address,
        task_token=task_token,
        environment=run_req.environment,
        constraints=run_req.constraints,
        ports=run_req.ports,
        resources=run_req.resources if run_req.HasField("resources") else None,
        termination_grace=termination_grace,
    )
    return {**cluster_env, **dict(run_req.environment.env_vars), **iris_env}
