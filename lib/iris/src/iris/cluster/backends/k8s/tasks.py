# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""K8sTaskProvider: executes tasks as Kubernetes Pods.

No worker daemon, no synthetic worker row. The controller talks directly to the
k8s API via kubectl, launching one Pod per task attempt.
"""

import base64
import hashlib
import json
import logging
import re
import shlex
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

from finelog.client.log_client import Table
from google.protobuf import json_format
from rigging.secrets import (
    AWS_CONFIG_FILE_ENV,
    AWS_CREDENTIAL_PROCESS_FILENAME,
    AWS_CREDENTIALS_FILENAME,
    AWS_SHARED_CREDENTIALS_FILE_ENV,
    SECRETS_DIR,
    SECRETS_DIR_ENV,
    has_coreweave_secret_pair,
    secret_file_environment,
    validate_secret_name,
)
from rigging.timing import Duration, Timestamp

from iris.cluster.backends.k8s.output_contract import (
    OUTPUT_CONTAINER_NAME,
    OUTPUT_CONTROL_PATH,
    OUTPUT_CONTROL_VOLUME_NAME,
    OUTPUT_RELEASE_PATH,
    output_uploader_environment,
)
from iris.cluster.bundle import WORKDIR_FILE_OFFLOAD_THRESHOLD
from iris.cluster.config import EgressAllowlistConfig, NodeHealthConfig, TaskOutputPolicy
from iris.cluster.constraints import AttributeValue, Constraint, evaluate_constraint
from iris.cluster.controller.backend import (
    AutoscaleRequest,
    AutoscaleResult,
    BackendDescriptor,
    BackendObservation,
    BackendObservationRequest,
    BackendRecoveryRequest,
    BackendRecoveryResult,
    DeviceCapacity,
    DirectReconcileRequest,
    EgressAllowlistMode,
    JobFeasibilityRequest,
    ProviderError,
    ReconcileObservation,
    ReconcileRequest,
    RemoveCapacityRequest,
    RemoveCapacityResult,
    ScheduleRequest,
    ScheduleResult,
    TaskTarget,
)
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.controller.task_state import RunningTaskEntry
from iris.cluster.node_agent.storage_health import reconcile_storage_health
from iris.cluster.platforms.k8s.constants import (
    COREWEAVE_INTERRUPTABLE_TOLERATION,
    DEFAULT_SANDBOX_RUNTIME_CLASS,
    DEFAULT_TASK_CACHE_DIR,
    EGRESS_LABEL,
    NVIDIA_GPU_RESOURCE,
    NVIDIA_GPU_TOLERATION,
    RDMA_RESOURCE,
    SECRET_FILE_MODE,
    SECRET_GROUP,
    STORAGE_CREDENTIALS_FILE,
    STORAGE_SECRETS_DIR,
)
from iris.cluster.platforms.k8s.coreweave_topology import (
    COSCHEDULE_LEAFGROUP,
    COSCHEDULE_NVLINK_DOMAIN,
    COSCHEDULE_NVLINK_DOMAIN_PREFERRED,
    COSCHEDULE_NVLINK_DOMAIN_SLICED,
    CW_LABEL_LEAFGROUP,
    CW_LABEL_NVLINK_DOMAIN,
    RACK_SIZE,
    SCHEDULABLE_RACK_NODES,
    KueueTopologyBinding,
    TopologyMode,
    gpu_gang_rack_slice_size,
)
from iris.cluster.platforms.k8s.egress_allowlist import task_policy_manifest
from iris.cluster.platforms.k8s.kueue_manifests import WorkloadPriorityKind, workload_priority_class_name
from iris.cluster.platforms.k8s.service import K8sService
from iris.cluster.platforms.k8s.types import (
    IRIS_ATTEMPT_ID_LABEL,
    IRIS_KUBERNETES_RUNTIME,
    IRIS_MANAGED_LABEL,
    IRIS_PRIORITY_CLASS_BATCH,
    IRIS_PRIORITY_CLASS_INTERACTIVE,
    IRIS_PRIORITY_CLASS_PRODUCTION,
    IRIS_PRIORITY_CLASS_SCAVENGER,
    IRIS_PRIORITY_CLASS_SYSTEM,
    IRIS_RUNTIME_LABEL,
    IRIS_TASK_CONTAINER_NAME,
    IRIS_TASK_ID_ANNOTATION,
    K8sResource,
    KubectlError,
    parse_k8s_cpu,
    parse_k8s_quantity,
    parse_k8s_timestamp,
)
from iris.cluster.procfs import stat_fields_after_comm
from iris.cluster.runtime.env import (
    IRIS_CONTROLLER_ADDRESS_ENV,
    IRIS_NODE_NAME_ENV,
    IRIS_TASK_TOKEN_ENV,
    IRIS_WORKER_REGION_ENV,
    OUTPUT_MOUNT,
    TASK_OUTPUT_FINALIZING_STATUS,
    VENV_PATH,
    WORKDIR_MOUNT,
    build_common_iris_env,
    cache_host_dirname,
    normalize_workdir_relative_path,
    render_setup_steps,
)
from iris.cluster.runtime.output_capture import task_output_storage_failure
from iris.cluster.runtime.profile import (
    DEFAULT_PROFILE_DURATION_SECONDS,
    PROFILER_WATCHDOG_GRACE_SECONDS,
    ExecResult,
    build_profile_row,
    capture_cpu,
    capture_memory_attach,
    capture_threads,
    sigcont_sweep_argv,
    wrap_with_kill_watchdog,
)
from iris.cluster.runtime.sandbox import TaskNetwork, task_isolation
from iris.cluster.runtime.types import ACCELERATOR_SHM_FALLBACK_BYTES, MountKind, MountSpec
from iris.cluster.secrets import (
    AWS_STORAGE_CREDENTIALS_FILENAME,
    AWS_TASK_HELPER,
    task_secret_files,
    task_secret_values,
)
from iris.cluster.stats.emitter import PeriodicEmitter
from iris.cluster.stats.tables import (
    IrisProfile,
    ProfileTrigger,
    TaskEventDiagnostics,
    TaskEventRow,
    TaskEventSeverity,
    stats_timestamp,
)
from iris.cluster.types import AttemptUid, CoschedulingConfig, JobName, WellKnownAttribute, get_gpu_count
from iris.preemption import SHUTDOWN_MARGIN, resolve_termination_grace
from iris.resources.limits import ResourceLimitReason
from iris.rpc import controller_pb2, job_pb2, worker_pb2
from iris.rpc.proto_display import ADMIN_PRIORITY_BAND_VALUES, priority_band_name, resolve_container_profile
from iris.time_proto import timestamp_to_proto

logger = logging.getLogger(__name__)

# Submitter credentials are provisioned automatically via OpenBao OIDC -> CoreWeave WIF.

_ARM64_ARCHITECTURES = frozenset({b"aarch64", b"arm64"})

# The NVIDIA plugin supplies IDs as a comma-separated list or as mount names.
# Keep numeric accelerator IDs for existing launchers that consume ordinals.
_PRIVILEGED_GPU_SETUP = r"""iris_set_cuda_devices() {
    local allocation=${NVIDIA_VISIBLE_DEVICES:-void}
    local path id inventory pci index uuid ordinal=0
    local -a assigned=() visible=()

    case "$allocation" in
        all|none|void) allocation=/var/run/nvidia-container-devices ;;
    esac
    if [[ $allocation == /* ]]; then
        for path in "$allocation"/*; do
            [[ -e $path && ! -d $path ]] && assigned+=("${path##*/}")
        done
    else
        IFS=, read -r -a assigned <<< "$allocation"
    fi
    [[ ${#assigned[@]} -eq $1 ]] || return 1

    inventory=$(
        set -o pipefail
        env -u CUDA_VISIBLE_DEVICES nvidia-smi --query-gpu=pci.bus_id,index,uuid --format=csv,noheader | LC_ALL=C sort
    ) || return 1
    while IFS=', ' read -r pci index uuid; do
        [[ -n $pci && -n $index && -n $uuid ]] || return 1
        for id in "${assigned[@]}"; do
            [[ $id == "$index" || $id == "$uuid" ]] || continue
            visible+=("$ordinal")
            break
        done
        ordinal=$((ordinal + 1))
    done <<< "$inventory"
    [[ ${#visible[@]} -eq $1 ]] || return 1

    local IFS=,
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="${visible[*]}"
}"""


class PodManifestError(ValueError):
    """A RunTaskRequest cannot produce a valid Pod manifest.

    Raised for request-level validation failures in manifest construction: an
    unsupported container profile, a coscheduling group_by with no topology
    mapping, an NVLink-domain gang larger than a rack's schedulable slice, or an unsupported
    constraint op. These are permanent — the identical request fails the same
    way on every retry — so ``sync`` fails the task terminally instead of
    treating it as a retryable worker loss and re-applying it every tick.
    """


# Label key prefix for iris-managed pod identification.
_LABEL_MANAGED = IRIS_MANAGED_LABEL
_LABEL_RUNTIME = IRIS_RUNTIME_LABEL
_LABEL_TASK_ID = "iris.task_id"
_LABEL_ATTEMPT_ID = IRIS_ATTEMPT_ID_LABEL
# Collision-resistant hash of the full (unsanitized) task_id; 16 hex chars (64 bits).
_LABEL_TASK_HASH = "iris.task_hash"
_LABEL_JOB_ID = "iris.job_id"
# Unique per attempt, even when a resubmitted job reuses the task ID and attempt number.
_LABEL_ATTEMPT_UID = "iris.attempt_uid"
_SANDBOX_STORAGE_LIMIT_ANNOTATION = "iris.sandbox_storage_limit_bytes"

# Runtime identifier for pods created by K8sTaskProvider.
_RUNTIME_LABEL_VALUE = IRIS_KUBERNETES_RUNTIME
_POD_PHASE_RUNNING = "Running"
_JOB_SECRET_VOLUME_NAME = "job-secrets"
_JOB_STORAGE_VOLUME_NAME = "job-storage-secrets"
_TASK_PROFILE_VOLUME_NAME = "task-storage-profile"
_CURRENT_KEY_VOLUME = "current-storage-key"
_CURRENT_KEY_DIR = Path("/run/rigging/storage-key")
_CURRENT_KEY = _CURRENT_KEY_DIR / AWS_CREDENTIAL_PROCESS_FILENAME
_OPENBAO_INLINE_SECRETS_VOLUME_NAME = "job-inline-secrets"
_OPENBAO_INLINE_SECRETS_MOUNT_PATH = "/run/rigging/inline-secrets"
_OPENBAO_SECRETS_TMPFS_SIZE_LIMIT = "16Mi"
_OPENBAO_FETCH_CONTAINER_NAME = "fetch-secrets"
_CONTROLLER_IMAGE_PYTHON = ".venv/bin/python"

# Native log-shipping sidecar (initContainer + restartPolicy: Always). It reads
# the task container's CRI log file from the node and pushes to finelog, so the
# controller never pulls pod logs through the apiserver.
_LOGSHIP_CONTAINER_NAME = "log-shipper"
_LOGSHIP_VOLUME_NAME = "varlogpods"
_NODE_POD_LOG_DIR = "/var/log/pods"
LOGSHIP_CPU_REQUEST = "50m"
OUTPUT_UPLOADER_CPU_REQUEST = "100m"

# Max pod name length is 253 chars in k8s. We stay well under it.
_MAX_POD_NAME_LEN = 63

# Map well-known Iris constraint keys to their k8s node label keys.
_CONSTRAINT_KEY_TO_NODE_LABEL: dict[str, str] = {
    "pool": "iris.pool",
}

# Kubernetes label values: max 63 chars, alphanumeric plus [-_.], must start/end alphanumeric.
_K8S_LABEL_MAX_LEN = 63

# Number of consecutive sync cycles where a pod is missing or has no actionable
# phase before declaring the attempt lost. Avoids false positives from
# transiently stale Kubernetes observations.
_POD_UNRESOLVED_GRACE_CYCLES = 3

# A terminal reason can carry a full log tail (an init container running under
# terminationMessagePolicy: FallbackToLogsOnError) or a Kueue eviction message,
# so bound what we persist.
_TERMINAL_REASON_MAX_CHARS = 500

# Terminal reason for a vanished pod whose disruption was never observed — the
# pod was deleted between two polls, so no condition survived to name the cause.
POD_DELETED_TERMINAL_REASON = "PodDeleted: pod was deleted while the attempt was active"
_POD_UNKNOWN_TERMINAL_REASON = "PodUnknown: pod remained in an unknown phase while the attempt was active"

_RESOLVED_POD_PHASES = frozenset({"Pending", "Running", "Succeeded", "Failed"})

# Kubernetes terminated reasons that indicate infrastructure failure (not application error).
# Evicted: kubelet evicted the pod due to resource pressure.
# DeadlineExceeded: pod's activeDeadlineSeconds expired.
# Preempting: scheduler preempted the pod for a higher-priority workload.
# NOTE: OOMKilled is intentionally excluded — it indicates a misconfigured job
# (requesting too little memory), not transient infrastructure failure.
_INFRASTRUCTURE_FAILURE_REASONS = frozenset({"Evicted", "DeadlineExceeded", "Preempting"})

# PodScheduled=False condition reason set by the scheduler while a pod is held by
# an admission gate (Kueue installs one); the pod is admitted only once the gate
# is removed. Drives Kueue-workload attribution on the diagnostic paths.
_REASON_SCHEDULING_GATED = "SchedulingGated"

# The control plane stamps a ``DisruptionTarget`` pod condition (status "True")
# whenever it disrupts a pod: scheduler preemption (PreemptionByScheduler),
# node-pressure or graceful node shutdown (TerminationByKubelet), taint eviction
# (DeletionByTaintManager), API eviction (EvictionByEvictionAPI), or pod GC
# (DeletionByPodGC). It is authoritative and independent of the container exit
# code, so it catches a preemption whose container was SIGKILLed after the grace
# period — which surfaces as ``reason="Error"``, exit 137 and is missed by
# _INFRASTRUCTURE_FAILURE_REASONS above. A container that OOMs against its own
# cgroup limit gets no such condition, so it correctly stays an application
# failure. GA since Kubernetes 1.26.
_DISRUPTION_TARGET_CONDITION = "DisruptionTarget"
# Kueue uses its own pod condition when it evicts an admitted Workload. The
# reason identifies a controller-authored Workload eviction; other
# TerminationTarget users must not turn application exits into infrastructure
# failures accidentally.
_KUEUE_TERMINATION_TARGET_CONDITION = "TerminationTarget"
_KUEUE_WORKLOAD_EVICTION_REASON_PREFIX = "WorkloadEvicted"

# ---------------------------------------------------------------------------
# Kueue gang admission (coscheduled jobs only)
# ---------------------------------------------------------------------------
# Iris expresses gang scheduling to Kueue's plain-pod-group integration. The
# mutating webhook injects a scheduling gate on any pod carrying the
# queue-name label and removes it only once the whole group's Workload is
# admitted, giving all-or-nothing startup. Kueue never recreates pods — Iris
# remains the only pod controller (the _terminate/_requeue sibling cascade in
# transitions.py owns retries). See .agents/projects/20260529_iris_k8s_gang_admission.md.
_KUEUE_POD_GROUP_NAME = "kueue.x-k8s.io/pod-group-name"
_KUEUE_POD_GROUP_TOTAL = "kueue.x-k8s.io/pod-group-total-count"
_KUEUE_ROLE_HASH = "kueue.x-k8s.io/role-hash"
# The Pod integration in Kueue v0.18 supports at most ten PodSets per Workload.
_KUEUE_MAX_POD_SETS = 10
_KUEUE_QUEUE_NAME = "kueue.x-k8s.io/queue-name"
_KUEUE_JOB_UID = "kueue.x-k8s.io/job-uid"
_KUEUE_PRIORITY_CLASS = "kueue.x-k8s.io/priority-class"
_KUEUE_REQUIRED_TOPOLOGY = "kueue.x-k8s.io/podset-required-topology"
_KUEUE_PREFERRED_TOPOLOGY = "kueue.x-k8s.io/podset-preferred-topology"
_KUEUE_UNCONSTRAINED_TOPOLOGY = "kueue.x-k8s.io/podset-unconstrained-topology"
# PodSet-slice request: partition the pod group into podset-slice-size chunks, each hard-bound
# to one domain of the named level. Kueue >= 0.13 (feature under TopologyAwareScheduling).
_KUEUE_SLICE_REQUIRED_TOPOLOGY = "kueue.x-k8s.io/podset-slice-required-topology"
_KUEUE_SLICE_SIZE = "kueue.x-k8s.io/podset-slice-size"
# Per-pod ordinal within the gang. Kueue's TAS plain-pod-group path uses it to
# assign each pod a topology domain rank; basic gang admission does not need it,
# but stamping it is required for slice membership to be rank-contiguous (slice k = pod indices
# [k*size, (k+1)*size)); without it the ungater assigns domains arbitrarily. Sourced from the
# task ordinal (JobName.task_index).
_KUEUE_POD_GROUP_POD_INDEX = "kueue.x-k8s.io/pod-group-pod-index"
# Pod finalizer Kueue's webhook stamps on admitted gang pods. Kueue only
# strips it for pods it considers accounted for; on teardown Iris removes it
# itself so the pod objects actually disappear instead of pinning the
# pod-group Workload (Kueue rebuilds it from surviving labeled pods).
_KUEUE_MANAGED_FINALIZER = "kueue.x-k8s.io/managed"

# CoreWeave-convention fallback for KueueConfig.topologies: group_by -> KueueTopologyBinding.
# Used only when the cluster config leaves topologies unset. group_by names the ACTUAL topology
# level the gang runs against (a convention, not a portable abstraction — CoreWeave names leak
# by design). The keys are the levels in CoreWeave's Kueue Topology CRs (see
# scripts/install_kueue.py):
#   leafgroup     soft (preferred): multi-node IB colocation on one leaf group
#                 (H100 InfiniBand deployments).
#   nvlink.domain hard (required): one GB200 NVLink domain (H100 has no
#                 nvlink.domain label, so this only binds on GB200 capacity).
#   nvlink.domain.preferred  soft (preferred) on the SAME nvlink.domain label: pack into as few
#                 whole NVLink domains as possible. Reachable only via explicit config/group_by.
#   nvlink.domain.sliced  PodSet-slice: partition a multi-rack GB200 gang into balanced per-rack
#                 slices, each hard-bound to its own nvlink.domain, with a soft leafgroup
#                 preference so the racks cluster on one IB leaf group.
# A cluster whose Topology uses different levels overrides this via
# kubernetes_provider.kueue.topologies.
_CW_DEFAULT_TOPOLOGIES: dict[str, KueueTopologyBinding] = {
    COSCHEDULE_LEAFGROUP: KueueTopologyBinding(CW_LABEL_LEAFGROUP, TopologyMode.PREFERRED),
    COSCHEDULE_NVLINK_DOMAIN: KueueTopologyBinding(CW_LABEL_NVLINK_DOMAIN, TopologyMode.REQUIRED),
    COSCHEDULE_NVLINK_DOMAIN_PREFERRED: KueueTopologyBinding(CW_LABEL_NVLINK_DOMAIN, TopologyMode.PREFERRED),
    COSCHEDULE_NVLINK_DOMAIN_SLICED: KueueTopologyBinding(
        CW_LABEL_NVLINK_DOMAIN, TopologyMode.SLICE_REQUIRED, coarse_preferred_label=CW_LABEL_LEAFGROUP
    ),
}

# Finest topology level (one node), the last level in both CoreWeave Topology CRs. The
# The cw-tas ResourceFlavor is topology-aware, so Kueue rejects any workload that
# carries no topology request against it. A non-coscheduled GPU pod has no colocation
# need, so it requests this always-satisfiable level as a soft preference — just enough
# to be a valid TAS workload — so single-host GPU jobs admit instead of hanging.
_KUEUE_SINGLE_POD_TOPOLOGY = "kubernetes.io/hostname"

_DEFAULT_PRIORITY_CLASS_NAMES: dict[int, str] = {
    job_pb2.PRIORITY_BAND_SYSTEM: IRIS_PRIORITY_CLASS_SYSTEM,
    job_pb2.PRIORITY_BAND_PRODUCTION: IRIS_PRIORITY_CLASS_PRODUCTION,
    job_pb2.PRIORITY_BAND_INTERACTIVE: IRIS_PRIORITY_CLASS_INTERACTIVE,
    job_pb2.PRIORITY_BAND_BATCH: IRIS_PRIORITY_CLASS_BATCH,
    job_pb2.PRIORITY_BAND_SCAVENGER: IRIS_PRIORITY_CLASS_SCAVENGER,
}


def _job_path(task_id: JobName) -> str:
    """Return the raw (unsanitized) parent job path of a task wire ID.

    Siblings of a coscheduled job share this path, so hashing it yields one
    pod-group identity for the whole gang. Distinct from _job_id_from_task,
    which sanitizes the result for use as a label *value*; here we want a
    collision-resistant input to _task_hash.
    """
    wire = task_id.to_wire()
    return wire.rsplit("/", 1)[0] if "/" in wire else wire


def _pod_group_name(task_id: JobName, attempt_id: int) -> str:
    """Kueue pod-group-name shared by every sibling of a coscheduled gang.

    Keyed by the job (parent path) so all siblings join one group, and by
    attempt_id as the generation key. A full-gang requeue bumps every
    sibling's attempt in lockstep (drain_for_dispatch promotes the gang
    all-or-none), so the retry gets a fresh pod-group-name and a fresh atomic
    admission; Kueue never resurrects the prior generation's Workload.
    """
    return f"iris-pg-{_task_hash(_job_path(task_id))}-{attempt_id}"


def _constraints_to_node_placement(
    constraints: Sequence[job_pb2.Constraint],
) -> tuple[dict[str, str], dict]:
    """Map placement constraints to Kubernetes selectors and required affinity.

    Unknown keys are silently skipped. Node-selector keys require EQ with a
    value; NVLink-domain exclusions require a hard NE constraint.
    """
    node_selector: dict[str, str] = {}
    domain_expressions = []
    for c in constraints:
        if c.key == COSCHEDULE_NVLINK_DOMAIN:
            if c.mode != job_pb2.CONSTRAINT_MODE_REQUIRED or c.op != job_pb2.CONSTRAINT_OP_NE:
                raise PodManifestError("NVLink domain exclusions require a hard NE constraint")
            if not c.HasField("value") or not c.value.string_value:
                raise PodManifestError("NVLink domain exclusions require a nonempty domain")
            domain_expressions.append(
                {"key": CW_LABEL_NVLINK_DOMAIN, "operator": "NotIn", "values": [c.value.string_value]}
            )
            continue
        label_key = _CONSTRAINT_KEY_TO_NODE_LABEL.get(c.key)
        if label_key is None:
            continue
        if c.op == job_pb2.CONSTRAINT_OP_EQ and c.HasField("value"):
            node_selector[label_key] = c.value.string_value
        else:
            raise PodManifestError(
                f"Unsupported constraint op={c.op} for key={c.key!r}: "
                f"only CONSTRAINT_OP_EQ is supported for nodeSelector mapping"
            )
    affinity = {}
    if domain_expressions:
        affinity = {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [{"matchExpressions": domain_expressions}]
                }
            }
        }
    return node_selector, affinity


def _region_constraint_error(constraints: Sequence[job_pb2.Constraint], regions: Sequence[str]) -> str | None:
    # Iris regions identify the backend, not a Kubernetes node label. CoreWeave
    # advertises US-EAST-08A while its nodes carry region US-EAST-08.
    required = [
        Constraint.from_proto(c)
        for c in constraints
        if c.key == WellKnownAttribute.REGION and c.mode != job_pb2.CONSTRAINT_MODE_PREFERRED
    ]
    if not required or any(all(evaluate_constraint(AttributeValue(region), c) for c in required) for region in regions):
        return None
    return f"Region constraints do not match Kubernetes backend regions {sorted(regions)}"


def _task_hash(task_id: str) -> str:
    """Return a 16-hex-char SHA-256 hash of task_id, safe as a k8s label value."""
    return hashlib.sha256(task_id.encode()).hexdigest()[:16]


def _sanitize_label_value(value: str) -> str:
    """Sanitize a string for use as a Kubernetes label value."""
    sanitized = []
    for ch in value:
        if ch.isalnum() or ch in "-_.":
            sanitized.append(ch)
        else:
            sanitized.append(".")
    result = "".join(sanitized)
    result = result.strip("-_.")
    if len(result) > _K8S_LABEL_MAX_LEN:
        result = result[:_K8S_LABEL_MAX_LEN].rstrip("-_.")
    return result or "unknown"


def _job_id_from_task(task_id: JobName) -> str:
    """Job path of a task, sanitized for use as a k8s label value.

    Shares the parent-path extraction with :func:`_job_path` (which returns the
    raw path for hashing); here we sanitize it. ``_sanitize_label_value`` falls
    back to "unknown" on an empty result.
    """
    return _sanitize_label_value(_job_path(task_id))


def _pod_name(task_id: JobName, attempt_id: int, attempt_uid: str = "") -> str:
    """Build a DNS-label-safe pod name from task_id, attempt_id, and attempt_uid.

    k8s pod names must match [a-z0-9][a-z0-9-]* and be at most 253 chars.
    We lowercase and replace non-alphanumeric chars with hyphens, then truncate.

    A 8-char task hash, the attempt_id, and the attempt_uid are reserved before
    truncating the readable prefix, so:
    - Different task IDs with the same long prefix cannot share a pod name
      (the task hash distinguishes them).
    - Different retry attempts of the same task cannot share a pod name
      (the attempt_id distinguishes them).
    - Different incarnations of the same (task, attempt) — a resubmit reuses the
      task name and resets attempt_id to 0 — cannot share a pod name (the
      per-attempt uid distinguishes them). This is what lets ``create`` always
      succeed for a fresh attempt instead of colliding with a previous run's
      leftover pod. ``attempt_uid`` is empty only off the direct-dispatch path
      (older controllers, tests), which keeps the pre-uid name.
    """
    task_id_wire = task_id.to_wire()
    # 8-char hash ensures different task IDs produce different pod names
    # even after prefix truncation.
    hash8 = hashlib.sha256(task_id_wire.encode()).hexdigest()[:8]
    uid_part = f"-{attempt_uid}" if attempt_uid else ""
    suffix = f"-{hash8}-{attempt_id}{uid_part}"
    prefix_raw = f"iris-{task_id_wire}"
    prefix = re.sub(r"[^a-z0-9-]", "-", prefix_raw.lower())
    prefix = re.sub(r"-{2,}", "-", prefix).strip("-")
    max_prefix_len = _MAX_POD_NAME_LEN - len(suffix)
    if len(prefix) > max_prefix_len:
        prefix = prefix[:max_prefix_len].rstrip("-")
    return (prefix + suffix) if prefix else f"iris-task{suffix}"


def _pod_name_candidates(task_id: JobName, attempt_id: int, attempt_uid: str, *, allow_legacy: bool) -> list[str]:
    """Pod names an attempt may be running under, current scheme first.

    Pods are created under the uid-embedded name; attempts dispatched before the
    name embedded ``attempt_uid`` run under the uid-less name, so lookups must
    accept it too. It ranks last, so an attempt whose uid-named pod exists always
    resolves to its own pod rather than a leftover one.

    ``allow_legacy`` must be false for any attempt this process dispatched. Such
    an attempt was created under the current name, and a resubmit reuses
    ``(task_id, attempt_id)``, so a uid-less pod sharing those is a previous
    incarnation's — adopting it is the collision #7518 removed. Drop the legacy
    candidate entirely once no attempt predating that change can still be running.
    """
    current = _pod_name(task_id, attempt_id, attempt_uid)
    if not allow_legacy:
        return [current]
    legacy = _pod_name(task_id, attempt_id)
    return [current] if legacy == current else [current, legacy]


def _lookup_pod(
    pods_by_name: dict[str, dict], task_id: JobName, attempt_id: int, attempt_uid: str, *, allow_legacy: bool
) -> tuple[str, dict | None]:
    """Resolve an attempt to its pod in *pods_by_name*, tolerating the pre-uid name.

    Returns the matched name and pod, or the current-scheme name and ``None``
    when the attempt has no pod under any candidate name.
    """
    candidates = _pod_name_candidates(task_id, attempt_id, attempt_uid, allow_legacy=allow_legacy)
    for name in candidates:
        pod = pods_by_name.get(name)
        if pod is not None:
            return name, pod
    return candidates[0], None


def _sandbox_image_owns_workdir(run_req: job_pb2.RunTaskRequest) -> bool:
    return (
        run_req.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX
        and not run_req.bundle_id
        and not run_req.entrypoint.workdir_files
        and not run_req.entrypoint.workdir_file_refs
    )


def _build_volumes_and_mounts(
    mount_specs: Sequence[MountSpec],
    cache_dir: str,
    shm_limit_bytes: int,
    *,
    image_owns_workdir: bool,
) -> tuple[list[dict], list[dict]]:
    """Build pod volumes and container volume mounts for ``mount_specs`` plus /dev/shm.

    ``mount_specs`` comes from the task's ``TaskIsolation.mounts``; for a
    sandbox task it has no CACHE entries, so no hostPath volume is created.
    Workdir, outputs and tmpfs use emptyDir; cache mounts use hostPath under
    cache_dir so they persist across pods on the same node. /dev/shm is
    memory-backed and shares the task container's memory limit when one is set.
    When ``image_owns_workdir`` is true, omit the workdir volume and mount to
    preserve the prepared image's files.

    NOTE: On CoreWeave bare-metal GPU nodes the root filesystem is a 15GB
    ramdisk. Set cache_dir to a path on the NVMe (e.g. /mnt/local/iris-cache)
    to avoid running out of space installing torch+CUDA. emptyDir is unaffected:
    it lives under the kubelet root, which is on the node NVMe.
    """
    volumes: list[dict] = []
    mounts: list[dict] = []
    for spec in mount_specs:
        if image_owns_workdir and spec.kind is MountKind.WORKDIR:
            # An empty workdir volume would hide the prepared image's /app.
            continue
        if spec.kind is MountKind.CACHE:
            volumes.append(
                {
                    "name": spec.name,
                    "hostPath": {
                        "path": f"{cache_dir}/{cache_host_dirname(spec.container_path)}",
                        "type": "DirectoryOrCreate",
                    },
                }
            )
        else:
            volumes.append({"name": spec.name, "emptyDir": {}})
        mounts.append({"name": spec.name, "mountPath": spec.container_path})

    shm_spec: dict = {"medium": "Memory"}
    if shm_limit_bytes:
        shm_spec["sizeLimit"] = str(shm_limit_bytes)
    volumes.append({"name": "dshm", "emptyDir": shm_spec})
    mounts.append({"name": "dshm", "mountPath": "/dev/shm"})

    return volumes, mounts


@dataclass(frozen=True)
class PodConfig:
    """Non-request parameters for pod manifest construction.

    Bundles the cluster-level settings that _build_pod_manifest needs beyond
    the RunTaskRequest itself, avoiding a long positional parameter list.
    """

    namespace: str
    default_image: str
    # Image for the log-shipper sidecar. The task default_image is a bare runtime
    # that only gains the iris package after the task's own `uv sync`, so the
    # sidecar instead runs the iris controller image (iris + finelog installed),
    # which can launch `python -m iris.cluster.backends.k8s.logship` directly.
    logship_image: str = ""
    cache_dir: str = DEFAULT_TASK_CACHE_DIR
    service_account: str = ""
    sandbox_runtime_class: str = DEFAULT_SANDBOX_RUNTIME_CLASS
    host_network: bool = False
    controller_address: str | None = None
    storage_broker_enabled: bool = False
    log_server_address: str | None = None
    managed_label: str = ""
    task_env: dict[str, str] = field(default_factory=dict)
    task_outputs: TaskOutputPolicy | None = None
    # Kueue LocalQueue for coscheduled gang admission. Coscheduled jobs REQUIRE
    # this: dispatching one with no LocalQueue configured raises (Kueue or
    # nothing — there is no non-Kueue colocation fallback).
    local_queue: str = ""
    # coscheduling group_by -> KueueTopologyBinding. Defaults to CoreWeave
    # conventions; a group_by with no entry carries no topology annotation.
    kueue_topologies: dict[str, KueueTopologyBinding] = field(default_factory=lambda: dict(_CW_DEFAULT_TOPOLOGIES))
    # PriorityBand -> Kubernetes PriorityClass name. Sets spec.priorityClassName.
    # UNSPECIFIED is treated as INTERACTIVE. Defaults to the iris-{band} classes
    # Iris creates at startup; override via kubernetes_provider.priority_classes.
    priority_class_names: dict[int, str] = field(default_factory=lambda: dict(_DEFAULT_PRIORITY_CLASS_NAMES))
    # Enables EGRESS_POLICY_ALLOWLIST: the cluster's allowlist and whether it is
    # the default. None rejects ALLOWLIST jobs.
    egress_allowlist: EgressAllowlistConfig | None = None


def _build_openbao_fetch_init_container(
    *,
    fetch_image: str,
    controller_address: str,
    task_token: str,
    has_inline_secrets: bool,
    mount_policy_secret: bool,
) -> dict:
    """Build the init container that mints a fresh OpenBao JWT on demand and populates memory tmpfs."""
    command = [
        _CONTROLLER_IMAGE_PYTHON,
        "-m",
        "iris.cluster.fetch_secrets",
        "--output-dir",
        str(SECRETS_DIR),
        "--file-mode",
        f"{SECRET_FILE_MODE:04o}",
    ]
    if has_inline_secrets:
        command.extend(["--merge-dir", _OPENBAO_INLINE_SECRETS_MOUNT_PATH])

    mounts: list[dict[str, object]] = [{"name": _JOB_SECRET_VOLUME_NAME, "mountPath": str(SECRETS_DIR)}]
    if has_inline_secrets or mount_policy_secret:
        mounts.append(
            {
                "name": _OPENBAO_INLINE_SECRETS_VOLUME_NAME,
                "mountPath": _OPENBAO_INLINE_SECRETS_MOUNT_PATH,
                "readOnly": True,
            }
        )
    return {
        "name": _OPENBAO_FETCH_CONTAINER_NAME,
        "image": fetch_image,
        "imagePullPolicy": "IfNotPresent",
        "command": command,
        "env": [
            {"name": IRIS_CONTROLLER_ADDRESS_ENV, "value": controller_address},
            {"name": IRIS_TASK_TOKEN_ENV, "value": task_token},
        ],
        "volumeMounts": mounts,
        "terminationMessagePolicy": "FallbackToLogsOnError",
        "securityContext": {
            "allowPrivilegeEscalation": False,
            "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]},
            "seccompProfile": {"type": "RuntimeDefault"},
        },
        "resources": {
            "requests": {"cpu": "100m", "memory": "64Mi"},
            "limits": {"cpu": "500m", "memory": "128Mi"},
        },
    }


def _storage_volume(pod_name: str, name: str, *files: str) -> dict:
    """Mount a controller-owned AWS profile and its selected companion files."""
    return {
        "name": name,
        "secret": {
            "secretName": _task_secret_name(pod_name),
            "defaultMode": SECRET_FILE_MODE,
            "items": [
                {"key": AWS_STORAGE_CREDENTIALS_FILENAME, "path": AWS_CREDENTIALS_FILENAME},
                *({"key": filename, "path": filename} for filename in files),
            ],
        },
    }


def _build_task_secret_volumes(
    pod_name: str,
    run_req: job_pb2.RunTaskRequest,
    *,
    job_secrets: Mapping[str, str],
    has_openbao: bool,
    network: TaskNetwork,
) -> tuple[list[dict], list[dict]]:
    """Build secret volumes and main-container volumeMounts for a task pod."""
    needs_policy_gate = _needs_task_policy(run_req, network)
    if not has_openbao and not job_secrets and not needs_policy_gate:
        return [], []

    for name in job_secrets:
        validate_secret_name(name)

    if has_openbao:
        # OpenBao secret payloads live strictly in memory-backed emptyDir (tmpfs)
        # populated by fetch-secrets. No OpenBao JWT is ever stored in etcd;
        # the Pod-owned Secret is only mounted when inline/broker secrets exist
        # or when a required Secret volume is needed to gate pod startup on the
        # Cilium egress policy.
        secret_volumes: list[dict] = [
            {
                "name": _JOB_SECRET_VOLUME_NAME,
                "emptyDir": {"medium": "Memory", "sizeLimit": _OPENBAO_SECRETS_TMPFS_SIZE_LIMIT},
            }
        ]
        if job_secrets:
            secret_volumes.append(
                {
                    "name": _OPENBAO_INLINE_SECRETS_VOLUME_NAME,
                    "secret": {
                        "secretName": _task_secret_name(pod_name),
                        "defaultMode": SECRET_FILE_MODE,
                        "items": [{"key": name, "path": name} for name in sorted(job_secrets)],
                    },
                }
            )
        elif needs_policy_gate:
            secret_volumes.append(
                {
                    "name": _OPENBAO_INLINE_SECRETS_VOLUME_NAME,
                    "secret": {"secretName": _task_secret_name(pod_name), "defaultMode": SECRET_FILE_MODE},
                }
            )
        secret_mounts: list[dict] = [{"name": _JOB_SECRET_VOLUME_NAME, "mountPath": str(SECRETS_DIR), "readOnly": True}]
        return secret_volumes, secret_mounts

    # The required volume also holds task startup until the pod's egress
    # policy exists: the provider writes the Secret after the policy.
    return (
        [
            {
                "name": _JOB_SECRET_VOLUME_NAME,
                "secret": {"secretName": _task_secret_name(pod_name), "defaultMode": SECRET_FILE_MODE},
            }
        ],
        [{"name": _JOB_SECRET_VOLUME_NAME, "mountPath": str(SECRETS_DIR), "readOnly": True}],
    )


def _build_task_script(run_req: job_pb2.RunTaskRequest, privileged_gpu_count: int, *, refresh_storage: bool) -> str:
    """Build a shell script that runs the setup steps then the run_command."""
    lines = ["set -e", "ulimit -c 0"]
    if refresh_storage:
        # Start before user setup. The container keeps its PID namespace until the task exits.
        lines.extend(
            [
                f"python3 -I {STORAGE_SECRETS_DIR}/{AWS_TASK_HELPER} "
                f"{STORAGE_SECRETS_DIR}/{AWS_CREDENTIAL_PROCESS_FILENAME} {_CURRENT_KEY} &",
                "refresh_pid=$!",
                f"until [ -s {_CURRENT_KEY} ]; do",
                '  kill -0 "$refresh_pid" 2>/dev/null || { wait "$refresh_pid"; exit 1; }',
                "  sleep 0.1",
                "done",
            ]
        )
    if run_req.environment.secret_refs:
        lines.extend(
            [
                f'[ -f "{SECRETS_DIR}/HF_TOKEN" ] && [ -z "${{HF_TOKEN_PATH:-}}" ] && '
                f'export HF_TOKEN_PATH="{SECRETS_DIR}/HF_TOKEN"',
                f'[ -f "{SECRETS_DIR}/{AWS_CREDENTIALS_FILENAME}" ] && [ -z "${{AWS_SHARED_CREDENTIALS_FILE:-}}" ] && '
                f'export AWS_SHARED_CREDENTIALS_FILE="{SECRETS_DIR}/{AWS_CREDENTIALS_FILENAME}"',
                f'[ -f "{SECRETS_DIR}/{AWS_CREDENTIALS_FILENAME}" ] && [ -z "${{AWS_CONFIG_FILE:-}}" ] && '
                f'export AWS_CONFIG_FILE="{SECRETS_DIR}/{AWS_CREDENTIALS_FILENAME}"',
            ]
        )
    if privileged_gpu_count:
        lines.extend(
            [
                _PRIVILEGED_GPU_SETUP,
                f"if ! iris_set_cuda_devices {privileged_gpu_count}; then",
                "    echo '[iris] Could not match the NVIDIA device plugin allocation to "
                f"{privileged_gpu_count} requested GPUs' >&2",
                "    exit 1",
                "fi",
            ]
        )
    lines.extend(['mkdir -p "$IRIS_WORKDIR"', 'cd "$IRIS_WORKDIR"'])
    lines.extend(render_setup_steps(run_req.entrypoint.setup_commands))
    # Activate the venv the setup script populated. Conditional on it existing so
    # a custom or no-setup script that brings its own environment runs as-is.
    lines.append('[ -f "$IRIS_VENV/bin/activate" ] && source "$IRIS_VENV/bin/activate"')
    if run_req.entrypoint.run_command.argv:
        lines.append("exec " + shlex.join(run_req.entrypoint.run_command.argv))
    return "\n".join(lines)


def _build_init_container_spec(
    run_req: job_pb2.RunTaskRequest,
    pod_name: str,
    default_image: str,
    controller_address: str | None,
) -> tuple[list[dict], list[dict], str | None]:
    """Build init containers for bundle fetch and workdir file staging.

    Returns (init_containers, extra_volumes, configmap_name_or_None).
    The init container runs a standalone Python script that downloads the
    bundle zip from the controller and copies workdir files from a ConfigMap.
    """
    has_bundle = bool(run_req.bundle_id) and bool(controller_address)
    workdir_files = dict(run_req.entrypoint.workdir_files)
    workdir_file_refs = dict(run_req.entrypoint.workdir_file_refs)
    has_blob_refs = bool(workdir_file_refs) and bool(controller_address)
    if not has_bundle and not workdir_files and not has_blob_refs:
        return [], [], None

    script_path = Path(__file__).parent / "bundle_fetch.py"
    bundle_script = script_path.read_text()

    # The init container stages the bundle into the same volume the task reads it
    # from, so both sides take the path and volume name from the one mount spec.
    init_env: list[dict] = [{"name": "IRIS_WORKDIR", "value": WORKDIR_MOUNT.container_path}]
    init_mounts: list[dict] = [{"name": WORKDIR_MOUNT.name, "mountPath": WORKDIR_MOUNT.container_path}]
    extra_volumes: list[dict] = []
    configmap_name: str | None = None

    if has_bundle or has_blob_refs:
        init_env.append({"name": "IRIS_CONTROLLER_URL", "value": controller_address})

    if has_bundle:
        init_env.append({"name": "IRIS_BUNDLE_ID", "value": run_req.bundle_id})

    if has_blob_refs:
        init_env.append({"name": "IRIS_WORKDIR_BLOB_REFS", "value": json.dumps(workdir_file_refs)})

    if workdir_files:
        configmap_name = f"{pod_name}-wf"
        extra_volumes.append(
            {
                "name": "workdir-files",
                "configMap": {
                    "name": configmap_name,
                    "items": [
                        {"key": f"f{i:04d}", "path": normalize_workdir_relative_path(name)}
                        for i, name in enumerate(workdir_files)
                    ],
                },
            }
        )
        init_mounts.append(
            {
                "name": "workdir-files",
                "mountPath": "/iris/staged-workdir-files",
                "readOnly": True,
            }
        )
        init_env.append({"name": "IRIS_WORKDIR_FILES_SRC", "value": "/iris/staged-workdir-files"})

    init_containers = [
        {
            "name": "stage-workdir",
            "image": default_image,
            "imagePullPolicy": "IfNotPresent",
            "command": ["python", "-c", bundle_script],
            "env": init_env,
            "volumeMounts": init_mounts,
            # _init_container_failure reports this container's terminated message, and
            # bounds it because it can be a full log tail — but with the default File
            # policy the kubelet never writes one, so every stage-workdir failure
            # degraded to a bare "Init:Error stage-workdir". An image built for the
            # wrong CPU architecture is the worst case: the whole cause is the runtime's
            # "exec format error", which reaches the log and nothing else.
            "terminationMessagePolicy": "FallbackToLogsOnError",
        }
    ]

    return init_containers, extra_volumes, configmap_name


def _build_logship_sidecar(
    task_id_wire: str,
    controller_address: str | None,
    logship_image: str,
    *,
    log_server_address: str | None = None,
) -> dict:
    """Build the native log-shipping sidecar container spec.

    A native sidecar (initContainer with ``restartPolicy: Always``) so it starts
    before the task container and is excluded from the pod-phase computation —
    the pod still reaches Succeeded/Failed when only the task container exits,
    and the kubelet terminates the sidecar after it. The sidecar tails the task
    container's CRI log file from the node (mounted read-only via the
    ``varlogpods`` hostPath) and pushes lines to finelog. When
    ``log_server_address`` is set, the sidecar connects directly to finelog
    without querying the controller's authenticated EndpointService.

    Runs ``logship_image`` (the iris controller image) rather than the task
    image, which lacks the iris package until the task's own dependency sync.
    """
    env: list[dict] = [
        {"name": "IRIS_TASK_ID", "value": task_id_wire},
        {"name": "IRIS_POD_NAMESPACE", "valueFrom": {"fieldRef": {"fieldPath": "metadata.namespace"}}},
        {"name": "IRIS_POD_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}},
    ]
    if controller_address:
        env.append({"name": IRIS_CONTROLLER_ADDRESS_ENV, "value": controller_address})
    if log_server_address:
        env.append({"name": "IRIS_LOG_SERVER_URL", "value": log_server_address})
    return {
        "name": _LOGSHIP_CONTAINER_NAME,
        "image": logship_image,
        "imagePullPolicy": "IfNotPresent",
        "restartPolicy": "Always",
        # iris is installed in the image's .venv (resolved relative to the image
        # WORKDIR), so launch the same interpreter the controller container does.
        "command": [_CONTROLLER_IMAGE_PYTHON, "-m", "iris.cluster.backends.k8s.logship"],
        "env": env,
        "volumeMounts": [{"name": _LOGSHIP_VOLUME_NAME, "mountPath": _NODE_POD_LOG_DIR, "readOnly": True}],
        "resources": {"requests": {"cpu": LOGSHIP_CPU_REQUEST, "memory": "64Mi"}},
    }


def _build_output_uploader(
    task_id_wire: str,
    attempt_uid: str,
    image: str,
    policy: TaskOutputPolicy,
    source_prefix: str | None,
    task_env: dict[str, str],
) -> dict:
    return {
        "name": OUTPUT_CONTAINER_NAME,
        "image": image,
        "imagePullPolicy": "IfNotPresent",
        "command": [_CONTROLLER_IMAGE_PYTHON, "-m", "iris.cluster.backends.k8s.outputship"],
        "env": [
            *[{"name": name, "value": value} for name, value in task_env.items()],
            *output_uploader_environment(task_id_wire, attempt_uid, policy, source_prefix),
        ],
        "volumeMounts": [
            {"name": OUTPUT_MOUNT.name, "mountPath": OUTPUT_MOUNT.container_path},
            {"name": OUTPUT_CONTROL_VOLUME_NAME, "mountPath": OUTPUT_CONTROL_PATH},
        ],
        "resources": {"requests": {"cpu": OUTPUT_UPLOADER_CPU_REQUEST, "memory": "128Mi"}},
        "terminationMessagePolicy": "File",
    }


def _is_coordinator_task(run_req: job_pb2.RunTaskRequest) -> bool:
    """Return whether a request is a single-task CPU coordinator."""
    if run_req.num_tasks > 1:
        return False
    if run_req.HasField("resources") and run_req.resources.HasField("device"):
        device = run_req.resources.device
        if device.HasField("gpu") or device.HasField("tpu"):
            return False
    return True


def _pdb_name(pod_name: str) -> str:
    """Derive a PDB name from a pod name."""
    return f"{pod_name}-pdb"


def _task_secret_name(pod_name: str) -> str:
    return f"{pod_name}-secrets"


def _build_pdb_manifest(
    pod_name: str,
    namespace: str,
    task_hash: str,
    priority_band: int,
    managed_label: str = "",
) -> dict:
    """Build a priority-aware PodDisruptionBudget for a coordinator task pod."""
    labels = {
        _LABEL_MANAGED: "true",
        _LABEL_RUNTIME: _RUNTIME_LABEL_VALUE,
        _LABEL_TASK_HASH: task_hash,
    }
    if managed_label:
        labels[managed_label] = "true"
    availability = {"minAvailable": 1} if priority_band in ADMIN_PRIORITY_BAND_VALUES else {"maxUnavailable": 1}
    return {
        "apiVersion": "policy/v1",
        "kind": "PodDisruptionBudget",
        "metadata": {
            "name": _pdb_name(pod_name),
            "namespace": namespace,
            "labels": labels,
        },
        "spec": {
            **availability,
            "selector": {"matchLabels": {_LABEL_TASK_HASH: task_hash}},
        },
    }


def _security_context(profile: int, has_tpu: bool) -> dict:
    """Build the container ``securityContext`` for a container security profile.

    DOCKER_ACCESS is rejected: k8s nodes run containerd, so there is no host
    docker socket to mount, and a weaker context would fake isolation the pod
    does not have.
    """
    resolved = resolve_container_profile(profile)

    if resolved == job_pb2.CONTAINER_PROFILE_DOCKER_ACCESS:
        raise PodManifestError(
            "container profile DOCKER_ACCESS is not supported on the Kubernetes backend "
            "(nodes run containerd, not dockerd, so there is no host docker socket); use "
            "the docker worker backend, or PRIVILEGED with an in-pod runtime"
        )

    if resolved == job_pb2.CONTAINER_PROFILE_RESTRICTED:
        return {
            "capabilities": {"drop": ["ALL"], "add": []},
            "allowPrivilegeEscalation": False,
            "seccompProfile": {"type": "RuntimeDefault"},
        }

    if resolved == job_pb2.CONTAINER_PROFILE_USERNS:
        # All capabilities stay confined to the pod's unprivileged user
        # namespace (spec.hostUsers=False). Unconfined seccomp and AppArmor are
        # needed on CoreWeave nodes so bubblewrap can call pivot_root and write
        # uid_map inside nested sandboxes.
        return {
            "procMount": "Unmasked",
            "allowPrivilegeEscalation": False,
            "capabilities": {"add": ["SYS_PTRACE", "SYS_ADMIN", "NET_ADMIN"]},
            "seccompProfile": {"type": "Unconfined"},
            "appArmorProfile": {"type": "Unconfined"},
        }

    # DEFAULT and PRIVILEGED keep the profiling cap; TPU adds the memlock cap.
    capabilities = ["SYS_PTRACE"]
    if has_tpu:
        capabilities.append("SYS_RESOURCE")
    ctx: dict = {"capabilities": {"add": capabilities}}
    if resolved == job_pb2.CONTAINER_PROFILE_PRIVILEGED:
        ctx["privileged"] = True
        ctx["allowPrivilegeEscalation"] = True
    return ctx


def _topology_request_annotations(
    binding: KueueTopologyBinding, *, group_by: str, num_tasks: int, gpu_count: int, task_ref: str
) -> dict[str, str]:
    """Kueue topology-request annotations for a coscheduled gang, per the binding's mode.

    PREFERRED/REQUIRED bind the whole gang to one ``node_label`` domain (soft/hard). For a hard
    nvlink.domain gang that exceeds a rack's guaranteed-schedulable slice — which could sit
    unschedulable whenever a rack is short a node — this raises instead (the CLI never emits it;
    the guard catches a programmatic or stale client).
    SLICE_REQUIRED partitions the gang into balanced per-rack slices (size from
    ``gpu_gang_rack_slice_size``), each hard-bound to one nvlink.domain, and pairs a soft coarse
    preference so the racks cluster on the IB fabric. The one-slice-per-rack guarantee holds only
    for node-saturating pods and a gang that splits into equal, more-than-half-a-rack slices;
    both are validated here.
    """
    node_label = binding.node_label
    if binding.mode is TopologyMode.SLICE_REQUIRED:
        try:
            slice_size = gpu_gang_rack_slice_size(gpu_count, num_tasks)
        except ValueError as e:
            raise PodManifestError(
                f"Coscheduled task {task_ref!r} on sliced level {group_by!r}: {e}. Round the gang size, or set "
                f"group_by={COSCHEDULE_NVLINK_DOMAIN_PREFERRED!r} for loose (unbalanced) packing."
            ) from e
        annotations = {_KUEUE_SLICE_REQUIRED_TOPOLOGY: node_label, _KUEUE_SLICE_SIZE: str(slice_size)}
        if binding.coarse_preferred_label:
            annotations[_KUEUE_PREFERRED_TOPOLOGY] = binding.coarse_preferred_label
        return annotations
    if binding.mode is TopologyMode.REQUIRED:
        if node_label == CW_LABEL_NVLINK_DOMAIN and num_tasks > SCHEDULABLE_RACK_NODES:
            raise PodManifestError(
                f"Coscheduled task {task_ref!r} requires a single {group_by!r} domain but num_tasks={num_tasks} "
                f"exceeds the guaranteed-schedulable rack slice ({SCHEDULABLE_RACK_NODES} of an {RACK_SIZE}-node "
                f"NVL72 rack). A hard NVLink-domain gang can hang if a rack is short a node; request "
                f"<= {SCHEDULABLE_RACK_NODES} replicas, or use the sliced level for a larger balanced gang."
            )
        return {_KUEUE_REQUIRED_TOPOLOGY: node_label}
    return {_KUEUE_PREFERRED_TOPOLOGY: node_label}


def _validate_locality_groups(
    coscheduling: job_pb2.CoschedulingConfig, num_tasks: int, gpu_count: int, config: PodConfig
) -> None:
    CoschedulingConfig(coscheduling.group_by, tuple(coscheduling.group_sizes)).validate(num_tasks)
    if len(coscheduling.group_sizes) > _KUEUE_MAX_POD_SETS:
        raise PodManifestError(f"Kueue supports at most {_KUEUE_MAX_POD_SETS} coscheduling groups per job")
    binding = config.kueue_topologies.get(coscheduling.group_by)
    if binding is None or binding.mode != TopologyMode.REQUIRED:
        raise PodManifestError("coscheduling group_sizes requires a required topology level")
    for size in coscheduling.group_sizes:
        _topology_request_annotations(
            binding, group_by=coscheduling.group_by, num_tasks=size, gpu_count=gpu_count, task_ref="locality group"
        )


def _uses_host_network(config: PodConfig, run_req: job_pb2.RunTaskRequest, network: TaskNetwork) -> bool:
    """Whether the task pod joins its node's network, when the cluster enables host networking.

    CLUSTER pods do, except legacy GVISOR (which needs CNI routes) and USERNS
    (Kubernetes rejects hostUsers: false with hostNetwork: true).
    """
    if not config.host_network or run_req.container_profile in (
        job_pb2.CONTAINER_PROFILE_GVISOR,
        job_pb2.CONTAINER_PROFILE_USERNS,
    ):
        return False
    return network is TaskNetwork.CLUSTER


def _needs_infiniband(num_tasks: int, device: job_pb2.DeviceConfig) -> bool:
    """Whether NCCL in a job needs its nodes' InfiniBand devices, which only host networking exposes."""
    return num_tasks > 1 and get_gpu_count(device) > 0


def _needs_task_policy(run_req: job_pb2.RunTaskRequest, network: TaskNetwork) -> bool:
    """Whether the pod gets a per-attempt Cilium policy for its job's own egress rules."""
    return network is TaskNetwork.ALLOWLIST and bool(run_req.egress_allow)


def _uses_storage_broker(run_req: job_pb2.RunTaskRequest, config: PodConfig) -> bool:
    return bool(
        config.storage_broker_enabled
        and config.controller_address
        and run_req.attempt_uid
        and run_req.task_token
        and has_coreweave_secret_pair(run_req.environment.secrets)
        and task_isolation(run_req.container_profile, run_req.egress_policy).reaches_controller
    )


def _build_pod_manifest(
    run_req: job_pb2.RunTaskRequest,
    config: PodConfig,
    *,
    worker_region: str | None,
) -> dict:
    """Build a Pod manifest dict from a RunTaskRequest and cluster config."""
    task_id = JobName.from_wire(run_req.task_id)
    attempt_id = run_req.attempt_id
    pod_name = _pod_name(task_id, attempt_id, run_req.attempt_uid)

    namespace = config.namespace
    # Per-task image override (RunTaskRequest.task_image) wins; otherwise the
    # cluster default. GPU tooling (nsys) is baked into the task image, so a GPU
    # job needs no special image and iris does not inspect the resource request.
    task_image = run_req.task_image or config.default_image
    cache_dir = config.cache_dir
    managed_label = config.managed_label
    isolation = task_isolation(run_req.container_profile, run_req.egress_policy)
    service_account = config.service_account if isolation.include_service_account else ""
    network = isolation.network
    if network is TaskNetwork.ALLOWLIST and config.egress_allowlist is None:
        # Without Cilium nothing enforces the allowlist, so a stored ALLOWLIST job runs on the cluster network.
        network = TaskNetwork.CLUSTER
    host_network = _uses_host_network(config, run_req, network)

    termination_grace = resolve_termination_grace(Duration.from_ms(run_req.termination_grace.milliseconds))

    # User env vars as base, then iris system env vars override.
    iris_env = build_common_iris_env(
        task_id=run_req.task_id,
        attempt_id=run_req.attempt_id,
        attempt_uid=run_req.attempt_uid,
        num_tasks=run_req.num_tasks,
        bundle_id=run_req.bundle_id,
        controller_address=config.controller_address if isolation.include_controller_address else None,
        task_token=run_req.task_token if isolation.include_task_token else None,
        environment=run_req.environment,
        constraints=run_req.constraints,
        ports=run_req.ports,
        resources=run_req.resources if run_req.HasField("resources") else None,
        termination_grace=termination_grace,
    )
    cluster_env = config.task_env if isolation.include_cluster_env else {}
    job_secrets = task_secret_values(run_req.environment)
    has_openbao = bool(run_req.environment.secret_refs)
    if has_openbao and not isolation.reaches_controller:
        raise PodManifestError("OpenBao secret_refs require a non-SANDBOX profile with CLUSTER or ALLOWLIST egress")
    job_env = dict(run_req.environment.env_vars)
    combined = {**cluster_env, **job_env, **iris_env}
    # Location comes from the dispatch backend, never from inherited or user env.
    combined.pop(IRIS_WORKER_REGION_ENV, None)
    if worker_region is not None:
        combined[IRIS_WORKER_REGION_ENV] = worker_region
    use_broker = _uses_storage_broker(run_req, config)
    if use_broker:
        combined.setdefault(AWS_CONFIG_FILE_ENV, STORAGE_CREDENTIALS_FILE)
        combined.setdefault(AWS_SHARED_CREDENTIALS_FILE_ENV, STORAGE_CREDENTIALS_FILE)
    if job_secrets or has_openbao:
        combined[SECRETS_DIR_ENV] = str(SECRETS_DIR)
        for name, value in secret_file_environment(job_secrets).items():
            combined.setdefault(name, value)
    # Parse resources first so device info is known before building volumes.
    resources: dict = {}
    gpu_count = 0
    has_tpu = False
    memory_limit_bytes = 0
    if run_req.HasField("resources"):
        res = run_req.resources
        limits: dict[str, str] = {}
        requests: dict[str, str] = {}
        if res.cpu_millicores:
            # Ordinary jobs can burst onto idle node CPU. Sandbox jobs use a
            # hard CPU ceiling so task resource declarations are enforced.
            # The scheduler still places by cpu_millicores, and
            # under contention CFS shares CPU proportionally to requests. This
            # matches the soft-cap behavior the docker runtime uses for
            # CAPACITY_TYPE_ON_DEMAND workers.
            requests["cpu"] = f"{res.cpu_millicores}m"
            if run_req.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX:
                limits["cpu"] = requests["cpu"]
        if res.memory_bytes:
            # Memory stays a hard cap — overshoot is fatal, not just slow.
            # Memory-backed emptyDir usage is charged to this same cgroup.
            memory_limit_bytes = res.memory_bytes
            limits["memory"] = str(res.memory_bytes)
            requests["memory"] = str(res.memory_bytes)
        if res.HasField("device"):
            gpu_count = get_gpu_count(res.device)
            has_tpu = res.device.HasField("tpu")
            if gpu_count > 0:
                # K8s treats accelerator limits as implicit requests.
                limits[NVIDIA_GPU_RESOURCE] = str(gpu_count)
                if host_network:
                    # Request RDMA/IB devices for multi-host NCCL over InfiniBand.
                    limits[RDMA_RESOURCE] = str(gpu_count)
        if limits:
            resources["limits"] = limits
        if requests:
            resources.setdefault("requests", {}).update(requests)
        if res.disk_bytes:
            disk_quantity = (
                str(res.disk_bytes)
                if run_req.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX
                else f"{max(1, res.disk_bytes // (1024**3))}Gi"
            )
            resources.setdefault("requests", {})["ephemeral-storage"] = disk_quantity
            resources.setdefault("limits", {})["ephemeral-storage"] = disk_quantity

    privileged_gpu_count = gpu_count if run_req.container_profile == job_pb2.CONTAINER_PROFILE_PRIVILEGED else 0
    if privileged_gpu_count:
        # Kubelet injects this value from the plugin after assigning the GPUs.
        combined.pop("NVIDIA_VISIBLE_DEVICES", None)
    env_list: list[dict] = [{"name": k, "value": v} for k, v in combined.items()]
    env_list.extend(
        [
            {"name": "IRIS_ADVERTISE_HOST", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
            {"name": IRIS_NODE_NAME_ENV, "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}},
        ]
    )

    is_gang = bool(run_req.coscheduling.group_by)
    has_accelerator = gpu_count > 0 or has_tpu
    shm_limit_bytes = memory_limit_bytes
    # ResourceSpec.memory defaults to zero, so low-level accelerator requests may omit it.
    if not shm_limit_bytes and has_accelerator:
        shm_limit_bytes = ACCELERATOR_SHM_FALLBACK_BYTES
    volumes, vol_mounts = _build_volumes_and_mounts(
        isolation.mounts,
        cache_dir,
        shm_limit_bytes=shm_limit_bytes,
        image_owns_workdir=_sandbox_image_owns_workdir(run_req),
    )

    container: dict = {
        "name": "task",
        "image": task_image,
        "imagePullPolicy": "IfNotPresent",
        "env": env_list,
        "workingDir": WORKDIR_MOUNT.container_path,
        "volumeMounts": vol_mounts,
        "command": ["bash", "-lc", _build_task_script(run_req, privileged_gpu_count, refresh_storage=use_broker)],
        # Without this, a non-zero exit leaves containerStatuses[].state.terminated
        # with an empty message and a bare "Error" reason, burying the actual
        # crash (JAX traceback, fatal-error banner, OOM abort, ...) in logs the
        # operator has to pull separately. This has the kubelet populate the
        # message with the container's own tail log output instead.
        "terminationMessagePolicy": "FallbackToLogsOnError",
    }
    secret_volumes, secret_mounts = _build_task_secret_volumes(
        pod_name,
        run_req,
        job_secrets=job_secrets,
        has_openbao=has_openbao,
        network=network,
    )
    volumes.extend(secret_volumes)
    container["volumeMounts"].extend(secret_mounts)
    if use_broker:
        # OpenBao copies application secrets to tmpfs at startup. Mount the AWS profile separately.
        volumes.append(
            _storage_volume(pod_name, _TASK_PROFILE_VOLUME_NAME, AWS_CREDENTIAL_PROCESS_FILENAME, AWS_TASK_HELPER)
        )
        volumes.append({"name": _CURRENT_KEY_VOLUME, "emptyDir": {"medium": "Memory", "sizeLimit": "1Mi"}})
        container["volumeMounts"].append({"name": _CURRENT_KEY_VOLUME, "mountPath": str(_CURRENT_KEY_DIR)})
        container["volumeMounts"].append(
            {"name": _TASK_PROFILE_VOLUME_NAME, "mountPath": STORAGE_SECRETS_DIR, "readOnly": True}
        )

    # Raises for DOCKER_ACCESS, which this backend rejects (see _security_context).
    container["securityContext"] = _security_context(run_req.container_profile, has_tpu)

    if resources:
        container["resources"] = resources

    job_id = _job_id_from_task(task_id)
    labels = {
        _LABEL_MANAGED: "true",
        _LABEL_RUNTIME: _RUNTIME_LABEL_VALUE,
        _LABEL_TASK_ID: _sanitize_label_value(run_req.task_id),
        _LABEL_ATTEMPT_ID: str(attempt_id),
        _LABEL_TASK_HASH: _task_hash(run_req.task_id),
        _LABEL_JOB_ID: job_id,
    }
    if run_req.attempt_uid:
        labels[_LABEL_ATTEMPT_UID] = run_req.attempt_uid
    node_selector, node_affinity = _constraints_to_node_placement(run_req.constraints)
    if managed_label:
        labels[managed_label] = "true"
    if network is not TaskNetwork.CLUSTER:
        labels[EGRESS_LABEL] = network.value
    metadata: dict = {
        "name": pod_name,
        "namespace": namespace,
        "labels": labels,
        "annotations": {IRIS_TASK_ID_ANNOTATION: run_req.task_id},
    }

    if run_req.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX and run_req.resources.disk_bytes:
        metadata["annotations"][_SANDBOX_STORAGE_LIMIT_ANNOTATION] = str(run_req.resources.disk_bytes)

    # Every pod is admitted through one Kueue TAS flavor: its accounting and
    # preemption arbitrate all capacity. A pod that bypassed Kueue would hold nodes
    # Kueue can neither count in its topology bookkeeping nor select as a victim.
    # The composer enforces a configured LocalQueue for the K8s backend.
    assert config.local_queue, "K8s backend requires a Kueue LocalQueue (kubernetes_provider.kueue.cluster_queue)"
    labels[_KUEUE_QUEUE_NAME] = config.local_queue
    effective_band = run_req.priority or job_pb2.PRIORITY_BAND_INTERACTIVE
    if is_gang:
        priority_kind = WorkloadPriorityKind.COSCHEDULED
    else:
        priority_kind = WorkloadPriorityKind.ACCELERATOR if has_accelerator else WorkloadPriorityKind.CPU
    labels[_KUEUE_PRIORITY_CLASS] = workload_priority_class_name(priority_band_name(effective_band), priority_kind)
    if is_gang:
        group_by = run_req.coscheduling.group_by
        # group_by must name a topology level this cluster provisioned. An
        # unmapped value is a misconfiguration: it would gang atomically but
        # land unconstrained, which is exactly the silent-placement bug the
        # topology annotation exists to prevent. Fail fast before stamping.
        topo = config.kueue_topologies.get(group_by)
        if topo is None:
            raise PodManifestError(
                f"Coscheduled task {run_req.task_id!r} has group_by={group_by!r}, which has no "
                f"topology mapping on this cluster (known: {sorted(config.kueue_topologies)}). "
                "group_by must name a topology level the cluster provisioned; configure "
                "kubernetes_provider.kueue.topologies or use a known level."
            )
        labels[_KUEUE_POD_GROUP_NAME] = _pod_group_name(task_id, attempt_id)
        pod_index = task_id.task_index
        group_size = run_req.num_tasks
        if run_req.coscheduling.group_sizes:
            _validate_locality_groups(run_req.coscheduling, run_req.num_tasks, gpu_count, config)
            if pod_index is None:
                raise PodManifestError("Locality groups require a task ordinal")
            for group_index, group_size in enumerate(run_req.coscheduling.group_sizes):
                if pod_index < group_size:
                    # Role hashes separate otherwise identical PodSets. TAS indexes Pods within each set.
                    metadata["annotations"][_KUEUE_ROLE_HASH] = f"iris-group-{group_index}"
                    break
                pod_index -= group_size
        labels[_KUEUE_POD_GROUP_POD_INDEX] = str(pod_index)
        metadata["annotations"].update(
            {
                _KUEUE_POD_GROUP_TOTAL: str(run_req.num_tasks),
                **_topology_request_annotations(
                    topo,
                    group_by=group_by,
                    num_tasks=group_size,
                    gpu_count=gpu_count,
                    task_ref=run_req.task_id,
                ),
            }
        )
    elif gpu_count > 0:
        # A non-coscheduled GPU pod has no gang to colocate, so ask only for the
        # finest, always-satisfiable level as a soft preference.
        metadata["annotations"][_KUEUE_PREFERRED_TOPOLOGY] = _KUEUE_SINGLE_POD_TOPOLOGY
    else:
        # Accelerator-free Pods remain in TAS without requesting colocation. This
        # records their per-node CPU usage in the same flavor as GPU gangs, so a
        # higher-priority gang can simulate reclaiming it before topology fit.
        metadata["annotations"][_KUEUE_UNCONSTRAINED_TOPOLOGY] = "true"

    # Native log-shipping sidecar: ships the task container's node-side CRI log
    # file to finelog. As an initContainer with restartPolicy: Always it is
    # excluded from pod-phase computation, so completion detection (which keys on
    # pod.status.phase) is unaffected. The hostPath volume gives it read-only
    # access to the node's pod log directory.
    #
    # A sandbox pod gets neither this nor the output uploader. Containers in a
    # pod share its network, so the task can use any route a sidecar has: a
    # finelog route exposes every job's logs, and the uploader needs the env
    # Secret's object-store keys and a route to the object store.
    sidecars = isolation.network in (TaskNetwork.CLUSTER, TaskNetwork.ALLOWLIST)
    init_containers: list[dict] = []
    if has_openbao:
        if not config.logship_image:
            raise PodManifestError(
                "OpenBao secret_refs require kubernetes_provider.logship_image (the iris controller image) "
                "to run the fetch-secrets init container"
            )
        if not config.controller_address:
            raise PodManifestError("OpenBao secret_refs require controller_address to mint a task OpenBao JWT")
        if not run_req.task_token:
            raise PodManifestError("OpenBao secret_refs require a controller-minted task_token to call MintOpenBaoToken")
        init_containers.append(
            _build_openbao_fetch_init_container(
                fetch_image=config.logship_image,
                controller_address=config.controller_address,
                task_token=run_req.task_token,
                has_inline_secrets=bool(job_secrets),
                mount_policy_secret=_needs_task_policy(run_req, network),
            )
        )
    if sidecars:
        init_containers.append(
            _build_logship_sidecar(
                iris_env["IRIS_TASK_ID"],
                config.controller_address,
                config.logship_image,
                log_server_address=config.log_server_address,
            )
        )
        volumes.append(
            {
                "name": _LOGSHIP_VOLUME_NAME,
                "hostPath": {"path": _NODE_POD_LOG_DIR, "type": "Directory"},
            }
        )

    containers = [container]
    if config.task_outputs is not None and sidecars:
        volumes.append({"name": OUTPUT_CONTROL_VOLUME_NAME, "emptyDir": {}})
        uploader = _build_output_uploader(
            iris_env["IRIS_TASK_ID"],
            iris_env.get("IRIS_ATTEMPT_UID", ""),
            config.logship_image,
            config.task_outputs,
            config.task_env.get("MARIN_PREFIX"),
            config.task_env,
        )
        if has_coreweave_secret_pair(job_secrets):
            # The task can replace the key, but it cannot change the command the uploader executes.
            files = () if use_broker else (AWS_CREDENTIAL_PROCESS_FILENAME,)
            volumes.append(_storage_volume(pod_name, _JOB_STORAGE_VOLUME_NAME, *files))
            uploader["volumeMounts"].append(
                {"name": _JOB_STORAGE_VOLUME_NAME, "mountPath": STORAGE_SECRETS_DIR, "readOnly": True}
            )
            uploader["env"].append({"name": AWS_SHARED_CREDENTIALS_FILE_ENV, "value": STORAGE_CREDENTIALS_FILE})
            if use_broker:
                uploader["volumeMounts"].append(
                    {"name": _CURRENT_KEY_VOLUME, "mountPath": str(_CURRENT_KEY_DIR), "readOnly": True}
                )
                uploader["env"].append({"name": AWS_CONFIG_FILE_ENV, "value": STORAGE_CREDENTIALS_FILE})
        containers.append(uploader)

    spec: dict = {
        "restartPolicy": "Never",
        "containers": containers,
        "initContainers": init_containers,
        "volumes": volumes,
        **({"securityContext": {"fsGroup": SECRET_GROUP}} if (job_secrets or has_openbao) else {}),
    }

    # The RuntimeClass isolates the pod; the container keeps the DEFAULT
    # securityContext (see _security_context).
    if run_req.container_profile in (job_pb2.CONTAINER_PROFILE_GVISOR, job_pb2.CONTAINER_PROFILE_SANDBOX):
        spec["runtimeClassName"] = config.sandbox_runtime_class
    if run_req.container_profile == job_pb2.CONTAINER_PROFILE_USERNS:
        spec["hostUsers"] = False
    if not isolation.include_service_account:
        spec["automountServiceAccountToken"] = False
        spec["enableServiceLinks"] = False

    if managed_label:
        node_selector[managed_label] = "true"
    if node_selector:
        spec["nodeSelector"] = node_selector
    if node_affinity:
        spec["affinity"] = node_affinity

    if gpu_count > 0:
        spec.setdefault("tolerations", []).append(NVIDIA_GPU_TOLERATION)
        # GPU pools are normally on-demand, but a pool may come up on CoreWeave
        # interruptable capacity (qos.coreweave.cloud/interruptable:NoExecute) when
        # on-demand is exhausted. Tolerate it so pods can land there and Kueue TAS can
        # place the gang (TAS excludes nodes whose NoExecute taints the pod doesn't
        # tolerate). Iris tasks are retryable, so interruptable capacity is acceptable.
        spec.setdefault("tolerations", []).append(COREWEAVE_INTERRUPTABLE_TOLERATION)

    if service_account:
        spec["serviceAccountName"] = service_account
    if host_network:
        spec["hostNetwork"] = True
        spec["dnsPolicy"] = "ClusterFirstWithHostNet"

    # K8s starts activeDeadlineSeconds at pod creation, so omit it for gangs that
    # may wait SchedulingGated while nodes provision. The controller times gangs
    # from execution start. Single pods keep the native execution deadline and
    # reserve the configured output-finalization window before K8s kills the pod.
    if run_req.HasField("timeout") and run_req.timeout.milliseconds > 0 and not is_gang:
        execution_deadline = max(1, run_req.timeout.milliseconds // 1000)
        finalization_grace = (
            (config.task_outputs.finalization_timeout.to_ms() + 999) // 1000 if config.task_outputs is not None else 0
        )
        spec["activeDeadlineSeconds"] = execution_deadline + finalization_grace

    termination_timeout_ms = (termination_grace + SHUTDOWN_MARGIN).to_ms()
    spec["terminationGracePeriodSeconds"] = (termination_timeout_ms + 999) // 1000

    # Stamp the native k8s PriorityClass so the scheduler knows how to preempt/queue this
    # pod relative to others. Dispatch resolves the band from job_config and re-stamps the
    # attempt before building this request, so ``priority`` is a real band in production.
    # The INTERACTIVE floor keeps a request built outside that path (an unset field reads
    # as INHERIT) from silently dropping to the cluster default. A band with no configured
    # class name leaves priorityClassName unset.
    priority_class_name = config.priority_class_names.get(effective_band)
    if priority_class_name:
        spec["priorityClassName"] = priority_class_name

    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": metadata,
        "spec": spec,
    }


def _task_container_status(pod: dict) -> dict | None:
    """Return the task container's status, matched by name.

    Returns None when the pod has no container statuses yet. Matching by name
    rather than by position keeps exit-code extraction pinned to the task
    container; falls back to the first status if none is named ``task``.
    """
    statuses = pod.get("status", {}).get("containerStatuses", [])
    if not statuses:
        return None
    for status in statuses:
        if status.get("name") == IRIS_TASK_CONTAINER_NAME:
            return status
    return statuses[0]


def _output_container_status(pod: dict) -> dict | None:
    for status in pod.get("status", {}).get("containerStatuses", []):
        if status.get("name") == OUTPUT_CONTAINER_NAME:
            return status
    return None


def _task_container_terminated(pod: dict) -> bool:
    status = _task_container_status(pod)
    return status is not None and bool(status.get("state", {}).get("terminated"))


def _output_archive_from_pod(pod: dict) -> job_pb2.TaskOutputArchive | None:
    status = _output_container_status(pod)
    if status is None:
        return None
    terminated = status.get("state", {}).get("terminated")
    if terminated is None:
        return None
    message = terminated.get("message", "")
    if not message:
        reason = terminated.get("reason") or "unknown reason"
        exit_code = terminated.get("exitCode")
        return task_output_storage_failure(RuntimeError(f"output uploader terminated: {reason} (exit code {exit_code})"))
    archive = job_pb2.TaskOutputArchive()
    try:
        json_format.Parse(message, archive)
    except json_format.ParseError:
        logger.warning("Invalid output-uploader termination message", exc_info=True)
        return job_pb2.TaskOutputArchive(
            state=job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_STATE_FAILED,
            error="invalid_uploader_result",
        )
    return archive


def _disruption_condition(pod: dict) -> dict | None:
    """Return the authoritative pod disruption condition, if present.

    Kubernetes stamps ``DisruptionTarget`` for native disruptions. Kueue stamps
    ``TerminationTarget`` with a ``WorkloadEvicted*`` reason before deleting a
    preempted Workload's pods.
    """
    for condition in pod.get("status", {}).get("conditions", []):
        if condition.get("status") != "True":
            continue
        if condition.get("type") == _DISRUPTION_TARGET_CONDITION:
            return condition
        if condition.get("type") == _KUEUE_TERMINATION_TARGET_CONDITION and str(condition.get("reason", "")).startswith(
            _KUEUE_WORKLOAD_EVICTION_REASON_PREFIX
        ):
            return condition
    return None


def _format_disruption_reason(condition: dict) -> str:
    """Render a disruption condition as a bounded ``<reason>: <message>`` for an
    attempt's terminal reason (Kueue's message names the preemptor's queue)."""
    short_reason = condition.get("reason", "") or condition.get("type", "")
    message = condition.get("message", "")
    reason = f"{short_reason}: {message}" if message else short_reason
    return reason[:_TERMINAL_REASON_MAX_CHARS]


def _disk_limit_exceeded(pod: dict) -> bool:
    # Only newly opted-in sandbox pods change retry semantics. Existing and
    # ordinary pods retain their original disruption classification.
    if _SANDBOX_STORAGE_LIMIT_ANNOTATION not in pod.get("metadata", {}).get("annotations", {}):
        return False
    status = pod.get("status", {})
    if status.get("reason") != "Evicted":
        return False
    message = status.get("message", "")
    # Kubelet's localStorageEviction messages. Node disk pressure also says
    # "ephemeral-storage", but does not establish that this task exceeded its limit.
    return message.startswith("Pod ephemeral local storage usage exceeds the total limit of containers") or (
        message.startswith("Container ") and " exceeded its local ephemeral storage limit" in message
    )


def _pod_failure_state(pod: dict) -> int:
    """Classify a failed pod as PREEMPTED, WORKER_FAILED, or FAILED.

    PREEMPTED and WORKER_FAILED both charge the preemption budget; the split
    tells a triager whether the control plane took the pod away or the node let
    it die.
    """
    # Exceeding a task storage ceiling charges the failure budget, even when
    # kubelet also marks the eviction as a disruption.
    if _disk_limit_exceeded(pod):
        return job_pb2.TASK_STATE_FAILED
    # Authoritative next: the control plane explicitly disrupted this pod
    # (preempted/evicted/drained), regardless of how the container exited. This
    # catches a preemption SIGKILLed after the grace period — reason="Error",
    # exit 137 — which the terminated-reason whitelist below misses. A container
    # that OOMs on its own cgroup limit carries no such condition and correctly
    # falls through to an application failure.
    if _disruption_condition(pod) is not None:
        return job_pb2.TASK_STATE_PREEMPTED
    status = _task_container_status(pod)
    if status is None:
        # Pod-level eviction: the pod status reason indicates infrastructure.
        reason = pod.get("status", {}).get("reason", "")
    else:
        reason = status.get("state", {}).get("terminated", {}).get("reason", "")
    if reason in _INFRASTRUCTURE_FAILURE_REASONS:
        return job_pb2.TASK_STATE_WORKER_FAILED
    return job_pb2.TASK_STATE_FAILED


def _task_update_from_pod(
    entry: RunningTaskEntry, pod: dict, workload: dict | None = None, node: dict | None = None
) -> TaskUpdate:
    """Build a TaskUpdate from a Kubernetes Pod dict.

    A control-plane disruption (Kueue preemption, node drain, API eviction) is
    reported as PREEMPTED and a node-level infrastructure failure as
    WORKER_FAILED; both count against max_retries_preemption, and the split lets
    a triager tell a capacity preemption from a broken node.
    Application failures (non-zero exit code) are reported as FAILED so they
    count against max_retries_failure (default: 0, no retries).

    ``status_message`` is set on every update so it clears (``""``) once the pod
    runs or terminates and carries the waiting/admission one-liner while Pending
    — the reconcile kernel only re-persists (and re-federates) it when it changes.
    """
    phase = pod.get("status", {}).get("phase", "Unknown")
    task_id = entry.task_id
    attempt_id = entry.attempt_id
    # Backend object identity is known once the pod exists; capture it on every
    # update (not only the terminal one) so a later preemption that deletes the pod
    # still leaves the identity persisted.
    metadata = pod.get("metadata", {})
    spec = pod.get("spec", {})
    # TAS can pin only the hostname. Read domain values from the assigned Node.
    annotations = metadata.get("annotations", {})
    topology_keys = {
        annotations.get(_KUEUE_REQUIRED_TOPOLOGY),
        annotations.get(_KUEUE_SLICE_REQUIRED_TOPOLOGY),
        annotations.get(_KUEUE_PREFERRED_TOPOLOGY),
        _KUEUE_SINGLE_POD_TOPOLOGY,
    }
    node_labels = node.get("metadata", {}).get("labels", {}) if node is not None else {}
    topology = {key: value for key, value in node_labels.items() if key in topology_keys}
    identity = {
        "pod_name": metadata.get("name") or None,
        "pod_uid": metadata.get("uid") or None,
        "node_name": spec.get("nodeName") or None,
        "topology": topology or None,
    }

    if phase == "Pending":
        return TaskUpdate(
            attempt_uid=AttemptUid(entry.attempt_uid),
            task_id=task_id,
            attempt_id=attempt_id,
            new_state=job_pb2.TASK_STATE_BUILDING,
            status_message=_pod_status_message(pod, workload),
            **identity,
        )

    if phase == _POD_PHASE_RUNNING:
        return TaskUpdate(
            attempt_uid=AttemptUid(entry.attempt_uid),
            task_id=task_id,
            attempt_id=attempt_id,
            new_state=job_pb2.TASK_STATE_RUNNING,
            status_message=TASK_OUTPUT_FINALIZING_STATUS if _task_container_terminated(pod) else "",
            **identity,
        )

    if phase == "Succeeded":
        return TaskUpdate(
            attempt_uid=AttemptUid(entry.attempt_uid),
            task_id=task_id,
            attempt_id=attempt_id,
            new_state=job_pb2.TASK_STATE_SUCCEEDED,
            status_message="",
            output_archive=_output_archive_from_pod(pod),
            **identity,
        )

    # _poll_pods holds unresolved phases through their grace period, so only a
    # definitive Failed phase can reach the failure classifier.
    exit_code = _extract_exit_code(pod)
    task_terminated = _task_container_terminated(pod)
    new_state = (
        job_pb2.TASK_STATE_SUCCEEDED
        if task_terminated and exit_code == 0 and _disruption_condition(pod) is None and not _disk_limit_exceeded(pod)
        else _pod_failure_state(pod)
    )
    terminal_reason = _extract_terminal_reason(pod)
    return TaskUpdate(
        attempt_uid=AttemptUid(entry.attempt_uid),
        task_id=task_id,
        attempt_id=attempt_id,
        new_state=new_state,
        exit_code=exit_code,
        error=(
            None
            if new_state == job_pb2.TASK_STATE_SUCCEEDED
            else (
                terminal_reason
                if new_state == job_pb2.TASK_STATE_PREEMPTED or _disk_limit_exceeded(pod)
                else _extract_error(pod)
            )
        ),
        status_message="",
        terminal_reason=terminal_reason,
        output_archive=_output_archive_from_pod(pod),
        **identity,
    )


def _extract_exit_code(pod: dict) -> int | None:
    """Extract exit code from the task container's terminated state."""
    status = _task_container_status(pod)
    if status is not None:
        terminated = status.get("state", {}).get("terminated", {})
        code = terminated.get("exitCode")
        if isinstance(code, int):
            return code
    return None


def _task_update_after_output_timeout(entry: RunningTaskEntry, pod: dict) -> TaskUpdate:
    exit_code = _extract_exit_code(pod)
    terminal_phase = (
        "Succeeded"
        if exit_code == 0 and _disruption_condition(pod) is None and not _disk_limit_exceeded(pod)
        else "Failed"
    )
    terminal_pod = {**pod, "status": {**pod.get("status", {}), "phase": terminal_phase}}
    update = _task_update_from_pod(entry, terminal_pod)
    return replace(
        update,
        status_message="",
        output_archive=job_pb2.TaskOutputArchive(
            state=job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_STATE_FAILED,
            error="deadline_exceeded",
        ),
    )


def _extract_error(pod: dict) -> str | None:
    """Extract error reason/message from the task container's status."""
    status = _task_container_status(pod)
    if status is None:
        return pod.get("status", {}).get("reason") or None
    terminated = status.get("state", {}).get("terminated", {})
    reason = terminated.get("reason", "")
    message = terminated.get("message", "")
    if reason == "Completed":
        return message or None
    if message and reason and reason != "Error":
        return f"{reason}: {message}"
    return message or reason or None


def _init_container_failure(pod: dict) -> str | None:
    """Return ``Init:<reason> <container>: <message>`` for the first init container
    that terminated non-zero (excluding the log-shipper sidecar), else ``None``.

    Task pods never surfaced init-container status, so a ``stage-workdir`` bundle
    fetch that 404s in init showed only as a generic ``Pending`` (#7542).
    """
    for status in pod.get("status", {}).get("initContainerStatuses", []):
        if status.get("name") == _LOGSHIP_CONTAINER_NAME:
            continue
        terminated = status.get("state", {}).get("terminated", {})
        code = terminated.get("exitCode")
        if isinstance(code, int) and code != 0:
            reason = terminated.get("reason") or "Error"
            message = (terminated.get("message") or "").strip()
            head = f"Init:{reason} {status.get('name', '?')}"
            return f"{head}: {message}" if message else head
    return None


def _extract_terminal_reason(pod: dict) -> str | None:
    """A bounded terminal-cause string for a failed attempt.

    Prefers a task storage-limit eviction, then an authoritative controller
    disruption condition, then an init-container failure invisible to the
    task-container extractors, over the task container's own terminal reason.
    """
    if _disk_limit_exceeded(pod):
        return f"{ResourceLimitReason.DISK}: {pod['status']['message']}"[:_TERMINAL_REASON_MAX_CHARS]
    condition = _disruption_condition(pod)
    condition_reason = _format_disruption_reason(condition) if condition is not None else None
    reason = condition_reason or _init_container_failure(pod) or _extract_error(pod)
    return reason[:_TERMINAL_REASON_MAX_CHARS] if reason is not None else None


def _format_bytes(n: int) -> str:
    """Format byte count as human-readable string."""
    if n >= 2**30:
        return f"{n / 2**30:.1f} GiB"
    if n >= 2**20:
        return f"{n / 2**20:.1f} MiB"
    if n >= 2**10:
        return f"{n / 2**10:.1f} KiB"
    return f"{n} B"


# Field selector to exclude completed pods from list calls. Reduces API server
# response payload when many tasks have finished.
_ACTIVE_PODS_FIELD_SELECTOR = "status.phase!=Succeeded,status.phase!=Failed"

# Standard label filter for iris-managed pods.
_MANAGED_POD_LABELS = {_LABEL_MANAGED: "true", _LABEL_RUNTIME: _RUNTIME_LABEL_VALUE}

# Garbage collection: how often the background GC thread runs a cleanup pass
# (seconds). 1 minute bounds how long a wedged gang can pin idle GPU nodes.
_GC_INTERVAL_SECONDS = 60

# Garbage collection: delete terminal pods and orphaned configmaps/PDBs older than this (seconds).
_GC_MAX_AGE_SECONDS = 3600  # 1 hour

# Garbage collection: shorter retention for terminal gang (Kueue pod-group)
# pods. Gang pods pin Kueue quota and the TAS topology reservation for as long
# as they exist — Kueue rebuilds the pod-group Workload from surviving labeled
# pods — so they cannot get the 1h debugging window plain pods do: every held
# slot is an idle GPU node. 1 minute is still far above pod-status poll
# latency (the reconcile loop runs every few seconds). Both retention windows
# start after the last container finishes so GC cannot immediately remove an
# old task's final status.
_GANG_GC_MAX_AGE_SECONDS = 60


def _pod_gpu_request(pod: dict) -> int:
    """Total GPUs the pod requests, counting limits as implicit requests."""
    total = 0
    for container in pod.get("spec", {}).get("containers", []):
        resources = container.get("resources", {})
        value = resources.get("requests", {}).get(NVIDIA_GPU_RESOURCE) or resources.get("limits", {}).get(
            NVIDIA_GPU_RESOURCE
        )
        if value:
            total += parse_k8s_quantity(str(value))
    return total


@dataclass(frozen=True)
class _KueueWorkloadIndex:
    by_name: dict[str, dict]
    by_pod_uid: dict[str, dict]


def _kueue_workload_index(workloads: list[dict]) -> _KueueWorkloadIndex:
    by_name = {}
    by_pod_uid = {}
    for workload in workloads:
        metadata = workload.get("metadata", {})
        name = metadata.get("name", "")
        if name:
            by_name[name] = workload

        job_uid = metadata.get("labels", {}).get(_KUEUE_JOB_UID, "")
        if job_uid:
            by_pod_uid[job_uid] = workload
        for owner in metadata.get("ownerReferences", []):
            owner_uid = owner.get("uid", "")
            if owner.get("kind") == "Pod" and owner_uid:
                by_pod_uid[owner_uid] = workload
    return _KueueWorkloadIndex(by_name=by_name, by_pod_uid=by_pod_uid)


def _format_kueue_condition(cond: dict) -> str:
    """Render one Kueue Workload condition as a compact diagnostic."""
    condition_type = cond.get("type", "Condition")
    status = cond.get("status", "")
    reason = cond.get("reason", "")
    message = cond.get("message", "")

    prefix = condition_type
    if status and status != "False":
        prefix = f"{prefix}={status}"
    if reason:
        prefix = f"{prefix} ({reason})"
    return f"{prefix}: {message}" if message else prefix


def _format_kueue_workload_status(pod: dict, workload: dict | None) -> str:
    """Return Kueue admission context for a gated pod."""
    metadata = pod.get("metadata", {})
    pod_group = metadata.get("labels", {}).get(_KUEUE_POD_GROUP_NAME, "")
    if workload is None:
        target = pod_group or metadata.get("name", "")
        return f"Kueue workload for {target!r} not found yet; waiting for Kueue to create or admit it"

    spec = workload.get("spec", {})
    status = workload.get("status", {})
    details = []

    cluster_queue = status.get("admission", {}).get("clusterQueue", "")
    queue_name = spec.get("queueName", "")
    if queue_name and cluster_queue:
        details.append(f"queue={queue_name}, clusterQueue={cluster_queue}")
    elif queue_name:
        details.append(f"queue={queue_name}")
    elif cluster_queue:
        details.append(f"clusterQueue={cluster_queue}")

    conditions = status.get("conditions", [])
    waiting_conditions = [
        _format_kueue_condition(cond)
        for cond in conditions
        if cond.get("status") != "True" and (cond.get("reason") or cond.get("message"))
    ]
    if waiting_conditions:
        details.extend(waiting_conditions)
    elif status.get("admission"):
        details.append("admitted by Kueue; waiting for scheduler gate removal")
    else:
        details.append("waiting for Kueue admission")

    workload_name = workload.get("metadata", {}).get("name", pod_group)
    return f"Kueue workload {workload_name}: " + "; ".join(details)


def _container_state_reason(pod: dict) -> tuple[str, str]:
    """The task container's ``(reason, message)`` from its waiting or terminated
    state, matched by container name; ``("", "")`` when the container is running,
    absent, or carries no reason."""
    status = _task_container_status(pod)
    if status is None:
        return "", ""
    state = status.get("state", {})
    for state_name in ("waiting", "terminated"):
        if state_name in state:
            return state[state_name].get("reason", ""), state[state_name].get("message", "")
    return "", ""


class _PodReason(NamedTuple):
    reason: str
    message: str
    last_transition: Timestamp


def _pod_reason_message(pod: dict, workload: dict | None) -> _PodReason:
    """The reason a not-yet-running pod is not running.

    The task container's waiting/terminated reason takes precedence; failing
    that, the failing ``PodScheduled`` condition; and a Kueue-gated pod's message
    carries the workload admission verdict. ``reason`` is ``""`` for a running or
    otherwise quiet pod.
    """
    reason, message = _container_state_reason(pod)
    last_ts = Timestamp.now()

    if not reason:
        for cond in pod.get("status", {}).get("conditions", []):
            if cond.get("status") == "False":
                reason = cond.get("reason", "")
                message = cond.get("message", "")
                last_transition_str = cond.get("lastTransitionTime", "")
                if last_transition_str:
                    try:
                        dt = parse_k8s_timestamp(last_transition_str)
                        last_ts = Timestamp.from_seconds(dt.timestamp())
                    except (ValueError, AttributeError):
                        pass
                break
    if reason == _REASON_SCHEDULING_GATED and _is_kueue_managed_pod(pod):
        kueue_status = _format_kueue_workload_status(pod, workload)
        message = f"{message}; {kueue_status}" if message else kueue_status
    return _PodReason(reason, message, last_ts)


def _pod_status_message(pod: dict, workload: dict | None) -> str:
    """One-liner explaining why a pod is not running yet; "" when running or quiet."""
    pr = _pod_reason_message(pod, workload)
    if pr.reason and pr.message:
        return f"{pr.reason}: {pr.message}"
    return pr.reason or pr.message


def _is_kueue_managed_pod(pod: dict) -> bool:
    labels = pod.get("metadata", {}).get("labels", {})
    return bool(labels.get(_KUEUE_POD_GROUP_NAME) or labels.get(_KUEUE_QUEUE_NAME))


def _workload_for_pod(pod: dict, workloads: _KueueWorkloadIndex) -> dict | None:
    """Resolve a gang Workload by group name or a singleton Workload by Pod UID."""
    metadata = pod.get("metadata", {})
    pod_group = metadata.get("labels", {}).get(_KUEUE_POD_GROUP_NAME, "")
    if pod_group:
        return workloads.by_name.get(pod_group)
    pod_uid = metadata.get("uid", "")
    return workloads.by_pod_uid.get(pod_uid) if pod_uid else None


# The layer that produced a task-event verdict, recorded as the event ``source``.
_EVENT_SOURCE_CONTAINER = "k8s/container"
_EVENT_SOURCE_DISRUPTION = "k8s/disruption"
_EVENT_SOURCE_KUEUE = "k8s/kueue"
_EVENT_SOURCE_SCHEDULER = "k8s/scheduler"

_NODE_DIAGNOSTIC_LABEL_PREFIXES = (
    "compute.coreweave.com/",
    "gpu.coreweave.cloud/",
    "gpu.nvidia.com/",
    "ib.coreweave.cloud/",
    "node.coreweave.cloud/",
    "node.kubernetes.io/",
    "topology.kubernetes.io/",
)
_NODE_DIAGNOSTIC_ANNOTATION_PREFIXES = (
    "cwnc.coreweave.com/",
    "gpu.coreweave.cloud/",
    "node.coreweave.cloud/",
)

# Pod/container reasons that are always operator-actionable failures (rather than
# a transient wait), surfaced as Warning-severity events.
_WARNING_EVENT_REASONS = frozenset(
    {
        "ImagePullBackOff",
        "ErrImagePull",
        "InvalidImageName",
        "CreateContainerConfigError",
        "CreateContainerError",
        "RunContainerError",
        "CrashLoopBackOff",
        "Unschedulable",
    }
)


@dataclass(frozen=True)
class _PodEvent:
    """A Kubernetes backend verdict ready to record in ``iris.task_event``."""

    source: str
    reason: str
    message: str
    severity: TaskEventSeverity
    diagnostics: TaskEventDiagnostics = field(default_factory=TaskEventDiagnostics)


def _diagnostic_metadata(values: dict, prefixes: tuple[str, ...]) -> dict:
    return {key: value for key, value in values.items() if key.startswith(prefixes)}


def _diagnostic_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _disruption_event(pod: dict, node: dict | None, disruption: dict) -> _PodEvent:
    pod_metadata = pod.get("metadata", {})
    pod_spec = pod.get("spec", {})
    node_metadata = node.get("metadata", {}) if node is not None else {}
    node_spec = node.get("spec", {}) if node is not None else {}
    node_status = node.get("status", {}) if node is not None else {}
    node_info = node_status.get("nodeInfo", {})

    return _PodEvent(
        source=_EVENT_SOURCE_DISRUPTION,
        reason=disruption.get("reason", "") or _DISRUPTION_TARGET_CONDITION,
        message=disruption.get("message", ""),
        severity=TaskEventSeverity.WARNING,
        diagnostics=TaskEventDiagnostics(
            pod_name=pod_metadata.get("name") or None,
            pod_uid=pod_metadata.get("uid") or None,
            pod_deletion_timestamp=pod_metadata.get("deletionTimestamp") or None,
            node_name=pod_spec.get("nodeName") or None,
            node_uid=node_metadata.get("uid") or None,
            node_provider_id=node_spec.get("providerID") or None,
            node_boot_id=node_info.get("bootID") or None,
            node_system_uuid=node_info.get("systemUUID") or None,
            node_unschedulable=bool(node_spec.get("unschedulable")) if node is not None else None,
            pod_tolerations_json=_diagnostic_json(pod_spec.get("tolerations", [])),
            pod_conditions_json=_diagnostic_json(pod.get("status", {}).get("conditions", [])),
            node_taints_json=_diagnostic_json(node_spec.get("taints", [])) if node is not None else None,
            node_conditions_json=_diagnostic_json(node_status.get("conditions", [])) if node is not None else None,
            node_labels_json=(
                _diagnostic_json(_diagnostic_metadata(node_metadata.get("labels", {}), _NODE_DIAGNOSTIC_LABEL_PREFIXES))
                if node is not None
                else None
            ),
            node_annotations_json=(
                _diagnostic_json(
                    _diagnostic_metadata(node_metadata.get("annotations", {}), _NODE_DIAGNOSTIC_ANNOTATION_PREFIXES)
                )
                if node is not None
                else None
            ),
        ),
    )


def _workload_admission_blocked(workload: dict | None) -> bool:
    """True when Kueue has evaluated the workload and cannot admit it yet.

    A ``QuotaReserved=False`` condition carrying a reason means Kueue looked at
    the workload and declined (quota/topology). A workload it has not evaluated
    (no such condition) or has already admitted is not "blocked" — a freshly
    gated pod that Kueue is about to admit should not read as an alarm.
    """
    if workload is None:
        return False
    for cond in workload.get("status", {}).get("conditions", []):
        if cond.get("type") == "QuotaReserved" and cond.get("status") == "False" and cond.get("reason"):
            return True
    return False


def _pod_event(pod: dict, workload: dict | None, node: dict | None = None) -> _PodEvent | None:
    """Return the pod's current actionable verdict, including disruptions."""
    disruption = _disruption_condition(pod)
    if disruption is not None and disruption.get("type") == _DISRUPTION_TARGET_CONDITION:
        return _disruption_event(pod, node, disruption)
    if disruption is not None and disruption.get("type") == _KUEUE_TERMINATION_TARGET_CONDITION:
        return _PodEvent(
            source=_EVENT_SOURCE_KUEUE,
            reason=disruption.get("reason", "") or _KUEUE_TERMINATION_TARGET_CONDITION,
            message=disruption.get("message", ""),
            severity=TaskEventSeverity.WARNING,
        )

    pr = _pod_reason_message(pod, workload)
    if not pr.reason:
        return None

    container_reason, _ = _container_state_reason(pod)
    if container_reason and container_reason == pr.reason:
        source = _EVENT_SOURCE_CONTAINER
    elif pr.reason == _REASON_SCHEDULING_GATED and _is_kueue_managed_pod(pod):
        source = _EVENT_SOURCE_KUEUE
    else:
        source = _EVENT_SOURCE_SCHEDULER

    warning = pr.reason in _WARNING_EVENT_REASONS or (
        source == _EVENT_SOURCE_KUEUE and _workload_admission_blocked(workload)
    )
    severity = TaskEventSeverity.WARNING if warning else TaskEventSeverity.NORMAL
    return _PodEvent(source=source, reason=pr.reason, message=pr.message, severity=severity)


def _build_pod_statuses(
    pods: list[dict], workloads: list[dict] | None = None
) -> list[controller_pb2.Controller.KubernetesPodStatus]:
    """Build pod status protos from raw kubectl pod objects."""
    statuses = []
    workload_index = _kueue_workload_index(workloads or [])
    for pod in pods:
        meta = pod.get("metadata", {})
        pod_name = meta.get("name", "")
        labels = meta.get("labels", {})
        task_id = labels.get(_LABEL_TASK_ID, "")
        node_name = pod.get("spec", {}).get("nodeName", "")
        phase = pod.get("status", {}).get("phase", "Unknown")
        pr = _pod_reason_message(pod, _workload_for_pod(pod, workload_index))

        ps = controller_pb2.Controller.KubernetesPodStatus(
            pod_name=pod_name,
            task_id=task_id,
            phase=phase,
            reason=pr.reason,
            message=pr.message,
            node_name=node_name,
        )
        ps.last_transition.CopyFrom(timestamp_to_proto(pr.last_transition))
        statuses.append(ps)
    return statuses


def _fetch_node_pools(kubectl: K8sService, managed_label: str) -> list[controller_pb2.Controller.NodePoolStatus]:
    """Fetch node pool statuses from the cluster."""
    try:
        np_labels = {managed_label: "true"} if managed_label else None
        pools = kubectl.list_json(K8sResource.NODE_POOLS, labels=np_labels)
    except Exception as e:
        logger.warning("Failed to query nodepools: %s", e)
        return []

    result = []
    for pool in pools:
        meta = pool.get("metadata", {})
        pool_labels = meta.get("labels", {})
        spec = pool.get("spec", {})
        status = pool.get("status", {})
        scale_group = ""
        for lk, lv in pool_labels.items():
            if "scale-group" in lk:
                scale_group = lv
                break
        result.append(
            controller_pb2.Controller.NodePoolStatus(
                name=meta.get("name", ""),
                instance_type=spec.get("instanceType", ""),
                scale_group=scale_group,
                target_nodes=spec.get("targetNodes", 0),
                current_nodes=status.get("currentNodes", 0),
                queued_nodes=status.get("queuedNodes", 0),
                in_progress_nodes=status.get("inProgressNodes", 0),
                autoscaling=spec.get("autoscaling", False),
                min_nodes=spec.get("minNodes", 0),
                max_nodes=spec.get("maxNodes", 0),
                capacity=status.get("capacity", ""),
                quota=status.get("quota", ""),
            )
        )
    return result


# Node labels vary by provider; try the standard key first, then the CoreWeave
# beta alias. Empty when neither is set.
_INSTANCE_TYPE_LABELS = ("node.kubernetes.io/instance-type", "beta.kubernetes.io/instance-type")
_REGION_LABELS = ("topology.kubernetes.io/region", "failure-domain.beta.kubernetes.io/region")
_GPU_MODEL_LABELS = ("gpu.nvidia.com/model",)


def _node_label(node: dict, keys: tuple[str, ...]) -> str:
    labels = node.get("metadata", {}).get("labels", {})
    for key in keys:
        if value := labels.get(key):
            return value
    return ""


def _node_ready(node: dict) -> bool:
    for cond in node.get("status", {}).get("conditions", []):
        if cond.get("type") == "Ready":
            return cond.get("status") == "True"
    return False


def _node_status_summary(node: dict) -> str:
    """Human-readable readiness like ``kubectl get nodes`` STATUS."""
    ready = "Ready" if _node_ready(node) else "NotReady"
    if node.get("spec", {}).get("unschedulable"):
        return f"{ready},SchedulingDisabled"
    return ready


def _node_cpu_millicores(node: dict) -> int:
    cpu_str = str(node.get("status", {}).get("allocatable", {}).get("cpu", "0"))
    return parse_k8s_cpu(cpu_str)


def _node_memory_bytes(node: dict) -> int:
    return parse_k8s_quantity(node.get("status", {}).get("allocatable", {}).get("memory", "0"))


def _node_disk_bytes(node: dict) -> int:
    return parse_k8s_quantity(node.get("status", {}).get("allocatable", {}).get("ephemeral-storage", "0"))


def _node_gpu_count(node: dict) -> int:
    gpu = node.get("status", {}).get("allocatable", {}).get(NVIDIA_GPU_RESOURCE)
    return int(parse_k8s_quantity(str(gpu))) if gpu else 0


def _running_pods_by_node(pods: list[dict]) -> dict[str, int]:
    """Count active managed pods per node from ``spec.nodeName``."""
    counts: dict[str, int] = {}
    for pod in pods:
        node_name = pod.get("spec", {}).get("nodeName")
        if node_name:
            counts[node_name] = counts.get(node_name, 0) + 1
    return counts


def _node_status_proto(
    node: dict,
    *,
    running_pods: int,
    cpu_mc: int,
    mem_bytes: int,
) -> controller_pb2.Controller.NodeStatus:
    """Build a NodeStatus proto from Kubernetes identity and capacity."""
    return controller_pb2.Controller.NodeStatus(
        name=node.get("metadata", {}).get("name", ""),
        ready=_node_ready(node),
        schedulable=not node.get("spec", {}).get("unschedulable", False),
        status_summary=_node_status_summary(node),
        instance_type=_node_label(node, _INSTANCE_TYPE_LABELS),
        region=_node_label(node, _REGION_LABELS),
        gpu_count=_node_gpu_count(node),
        gpu_model=_node_label(node, _GPU_MODEL_LABELS),
        cpu_millicores=cpu_mc,
        memory_bytes=mem_bytes,
        disk_bytes=_node_disk_bytes(node),
        running_pods=running_pods,
        created=node.get("metadata", {}).get("creationTimestamp", ""),
    )


class ClusterState:
    """Live cluster state maintained by the sync thread.

    update() is called once per sync cycle with the freshly-fetched raw
    kubectl data. to_status_response() may be called from any thread (e.g.
    the dashboard RPC handler) without holding any external lock — the
    internal lock is acquired only for the brief copy.

    Pods are kept sorted by name so that pagination is stable across
    consecutive dashboard polls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pods: list[dict] = []
        self._nodes: list[dict] = []
        self._workloads: list[dict] = []
        self._node_pools: list[controller_pb2.Controller.NodePoolStatus] = []

    def update(
        self,
        pods: list[dict],
        nodes: list[dict],
        workloads: list[dict],
        node_pools: list[controller_pb2.Controller.NodePoolStatus],
    ) -> None:
        """Atomically replace all cluster state from a completed sync cycle."""
        new_pods = sorted(pods, key=lambda p: p.get("metadata", {}).get("name", ""))
        new_nodes = sorted(nodes, key=lambda n: n.get("metadata", {}).get("name", ""))
        new_workloads = sorted(workloads, key=lambda w: w.get("metadata", {}).get("name", ""))
        with self._lock:
            self._pods = new_pods
            self._nodes = new_nodes
            self._workloads = new_workloads
            self._node_pools = list(node_pools)

    def gpu_capacity(self, priority_class_names: dict[int, str]) -> DeviceCapacity:
        """Approximate free vs. total GPUs across the cluster, split by holder priority.

        Best-effort federation availability hint inferred from the last periodic
        kubectl sync (no extra kubectl call): total ``nvidia.com/gpu`` allocatable
        across nodes, with the free count subtracting what *admitted* pods request.
        Counts GPUs on all nodes (GPU nodes are commonly tainted, and a taint a GPU
        pod tolerates does not make the GPU unavailable).

        Admitted means Kueue released the pod's scheduling gate — it has reserved the
        quota, whether or not the pod is bound to a node yet. A still-gated pod is
        waiting in the peer's queue and holds nothing, so it neither reduces the free
        count nor appears in the band split; counting it made a cluster with a long
        queue advertise nothing free and kept federated work out of it.

        ``held_by_band`` attributes each admitted pod's request to the ``PriorityBand``
        whose configured PriorityClass it carries, so a parent can see which of the
        held GPUs a higher-priority job would reclaim. A pod carrying no known class
        is dropped from the split (still counted as held) — it cannot be preempted on
        a band the parent can reason about.

        Deliberately imperfect — it lags the sync and ignores per-node packing,
        which federation routing tolerates (the peer's own Kueue is the backstop)."""
        band_by_class = {name: band for band, name in priority_class_names.items()}
        with self._lock:
            nodes = self._nodes[:]
            pods = self._pods[:]
        allocatable = 0
        for node in nodes:
            gpu = node.get("status", {}).get("allocatable", {}).get(NVIDIA_GPU_RESOURCE)
            if gpu:
                allocatable += int(parse_k8s_quantity(str(gpu)))
        held = 0
        held_by_band: dict[int, int] = {}
        for pod in pods:
            if pod.get("status", {}).get("phase", "") in ("Succeeded", "Failed"):
                continue
            if pod.get("spec", {}).get("schedulingGates"):  # not admitted: holds no capacity
                continue
            request = _pod_gpu_request(pod)
            if request <= 0:
                continue
            held += request
            band = band_by_class.get(pod.get("spec", {}).get("priorityClassName", ""))
            if band is not None:
                held_by_band[band] = held_by_band.get(band, 0) + request
        return DeviceCapacity(free=max(0, allocatable - held), total=allocatable, held_by_band=held_by_band)

    def to_status_response(self, namespace: str) -> controller_pb2.Controller.GetKubernetesClusterStatusResponse:
        """Build the dashboard RPC response from current state. No kubectl calls."""
        with self._lock:
            pods = self._pods[:]
            nodes = self._nodes[:]
            workloads = self._workloads[:]
            node_pools = self._node_pools[:]

        total_nodes = len(nodes)
        schedulable_nodes = 0
        total_cpu_mc = 0
        total_memory_bytes = 0
        running = _running_pods_by_node(pods)
        node_statuses: list[controller_pb2.Controller.NodeStatus] = []
        for node in nodes:
            spec = node.get("spec", {})
            taints = spec.get("taints", [])
            cpu_mc = _node_cpu_millicores(node)
            mem_bytes = _node_memory_bytes(node)
            if not any(t.get("effect") in ("NoSchedule", "NoExecute") for t in taints):
                schedulable_nodes += 1
                total_cpu_mc += cpu_mc
                total_memory_bytes += mem_bytes
            name = node.get("metadata", {}).get("name", "")
            node_statuses.append(
                _node_status_proto(
                    node,
                    running_pods=running.get(name, 0),
                    cpu_mc=cpu_mc,
                    mem_bytes=mem_bytes,
                )
            )

        return controller_pb2.Controller.GetKubernetesClusterStatusResponse(
            namespace=namespace,
            total_nodes=total_nodes,
            schedulable_nodes=schedulable_nodes,
            allocatable_cpu=f"{total_cpu_mc / 1000:.1f} cores" if total_cpu_mc else "0 cores",
            allocatable_memory=_format_bytes(total_memory_bytes),
            pod_statuses=_build_pod_statuses(pods, workloads),
            provider_version="iris-kubernetes/v1",
            node_pools=node_pools,
            nodes=node_statuses,
        )


# Periodic thread-dump cadence, 10 minutes to match the GCE/TPU worker cadence.
DEFAULT_PROFILE_POLL_INTERVAL = 600.0
# Cap on concurrent kubectl exec streams a single capture cycle opens, so a large
# gang is dumped near-simultaneously without exhausting the controller's k8s
# connection pool.
DEFAULT_PROFILE_MAX_CONCURRENCY = 8


@dataclass(frozen=True)
class _ProfileTarget:
    """Identity one periodic thread dump needs: the task/attempt the row is
    attributed to, the pod to exec into, and the node for the ``k8s/<node>``
    vm_id (falling back to the pod name when the pod is not yet scheduled)."""

    task_id: str
    attempt_id: int
    pod_name: str
    node_name: str


class PeriodicProfiler:
    """Dumps each running task pod's threads every ``poll_interval`` and appends
    one ``trigger="periodic"`` ``iris.profile`` row per pod.

    The reconcile loop declares the running-pod set via ``set_pods()``; captures
    then run on a background thread, off the reconcile path, on a bounded pool so
    a whole gang is dumped near-simultaneously. Thread dumps rather than CPU
    samples: a hung process samples no CPU, but a thread dump shows where each
    rank is blocked.
    """

    def __init__(
        self,
        kubectl: K8sService,
        profile_table: Table,
        *,
        poll_interval: float = DEFAULT_PROFILE_POLL_INTERVAL,
        max_concurrency: int = DEFAULT_PROFILE_MAX_CONCURRENCY,
    ):
        self._kubectl = kubectl
        self._table = profile_table
        self._max_concurrency = max(1, max_concurrency)
        self._targets: dict[tuple[str, int], _ProfileTarget] = {}
        self._lock = threading.Lock()
        self._emitter = PeriodicEmitter(self.collect_once, interval=poll_interval, name="periodic-profiler")

    def set_pods(self, targets: dict[tuple[str, int], _ProfileTarget]) -> None:
        """Declare the authoritative set of running pods to profile."""
        with self._lock:
            self._targets = dict(targets)

    def collect_once(self) -> None:
        """Dump every tracked pod once and append one profile row per pod.

        Runs each ``poll_interval`` on the emitter thread; also the unit of
        collection tests drive directly.
        """
        with self._lock:
            snapshot = list(self._targets.values())
        if not snapshot:
            return
        workers = min(self._max_concurrency, len(snapshot))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="k8s-profile") as pool:
            rows = [row for row in pool.map(self._capture, snapshot) if row is not None]
        if rows:
            self._table.write(rows)

    def _capture(self, target: _ProfileTarget) -> IrisProfile | None:
        """Dump one pod's threads; returns the row, or None on any failure.

        A pod whose venv lacks py-spy, or that vanished between reconcile and
        capture, fails here and is skipped rather than aborting the cycle.
        """
        dispatch = _K8sProfileDispatch(self._kubectl, target.pod_name)
        try:
            data = capture_threads(dispatch, pid="1", nonblocking=True)
        except Exception as e:
            logger.debug("PeriodicProfiler: thread dump failed for pod %s: %s", target.pod_name, e)
            return None
        if not data:
            return None
        return build_profile_row(
            source=target.task_id,
            attempt_id=target.attempt_id,
            vm_id=f"k8s/{target.node_name or target.pod_name}",
            duration_seconds=0,
            profile_type=job_pb2.ProfileType(threads=job_pb2.ThreadsProfile(locals=False)),
            profile_data=data,
            trigger=ProfileTrigger.PERIODIC,
        )

    def close(self) -> None:
        self._emitter.close()


class TaskEventLog:
    """Append changed Kubernetes verdicts to ``iris.task_event``.

    Verdicts are deduplicated per attempt by source, reason, severity, and node
    evidence availability. A disruption first observed without its node snapshot
    emits one enriched row when the snapshot becomes available.
    """

    def __init__(self, task_event_table: Table):
        self._table = task_event_table
        self._last_verdict: dict[RunningTaskEntry, tuple[str, str, TaskEventSeverity, bool]] = {}

    def observe(self, attempt: RunningTaskEntry, event: _PodEvent | None) -> None:
        """Record ``event`` for ``attempt`` if its verdict has changed."""
        if event is None:
            return
        has_node_evidence = event.diagnostics.node_uid is not None or event.diagnostics.node_conditions_json is not None
        verdict = (event.source, event.reason, event.severity, has_node_evidence)
        if self._last_verdict.get(attempt) == verdict:
            return
        row = TaskEventRow(
            task_id=attempt.task_id.to_wire(),
            attempt_id=attempt.attempt_id,
            attempt_uid=attempt.attempt_uid,
            ts=stats_timestamp(),
            type=event.severity,
            reason=event.reason,
            message=event.message,
            source=event.source,
            count=1,
            **asdict(event.diagnostics),
        )
        try:
            self._table.write([row])
        except Exception:
            logger.debug("TaskEventLog: write to iris.task_event failed", exc_info=True)
            return
        self._last_verdict[attempt] = verdict

    def retain(self, active: set[RunningTaskEntry]) -> None:
        """Forget verdicts for attempts not in ``active`` (terminal or gone)."""
        for key in list(self._last_verdict):
            if key not in active:
                del self._last_verdict[key]


def _get_pod_node_name(kubectl: K8sService, pod_name: str) -> str:
    """Return the pod's spec.nodeName, or empty string if unschedulable / not yet bound."""
    try:
        pod = kubectl.get_json(K8sResource.PODS, pod_name)
    except KubectlError:
        return ""
    if pod is None:
        return ""
    return pod.get("spec", {}).get("nodeName", "") or ""


@dataclass(frozen=True)
class _K8sProfileDispatch:
    """``ProfileDispatch`` backed by ``kubectl exec`` into a task pod.

    Profiler and transform commands run with the task venv activated. Profilers
    run in the pod's isolated PID namespace, so ``exec_profiler`` applies the
    kill-watchdog and SIGCONT recovery (see ``runtime.profile``).
    """

    kubectl: K8sService
    pod_name: str
    pyspy_bin: str = "py-spy"
    memray_bin: str = "memray"

    @contextmanager
    def scratch(self, *suffixes: str) -> Iterator[tuple[str, ...]]:
        paths = tuple(f"/tmp/iris-profile.{suffix}" for suffix in suffixes)
        try:
            yield paths
        finally:
            self.kubectl.rm_files(self.pod_name, list(paths), container="task")

    def exec_profiler(self, cmd: list[str], *, sample_timeout: int) -> ExecResult:
        watchdog_cmd = wrap_with_kill_watchdog(cmd, sample_timeout)
        try:
            return self._venv_exec(watchdog_cmd, timeout=sample_timeout + PROFILER_WATCHDOG_GRACE_SECONDS)
        finally:
            self._sigcont_sweep()

    def exec(self, cmd: list[str], *, timeout: int) -> ExecResult:
        return self._venv_exec(cmd, timeout=timeout)

    def read_file(self, path: str) -> bytes:
        return self.kubectl.read_file(self.pod_name, path, container="task")

    def _venv_exec(self, cmd: list[str], *, timeout: int) -> ExecResult:
        shell_cmd = ["bash", "-lc", f"source {VENV_PATH}/bin/activate 2>/dev/null; {shlex.join(cmd)}"]
        result = self.kubectl.exec(self.pod_name, shell_cmd, container="task", timeout=timeout)
        return ExecResult(result.returncode, (result.stdout or "").encode("utf-8"), result.stderr or "")

    def _sigcont_sweep(self) -> None:
        try:
            self.kubectl.exec(self.pod_name, sigcont_sweep_argv(), container="task", timeout=10)
        except Exception as e:
            logger.warning("SIGCONT sweep failed for pod %s: %s", self.pod_name, e)


# Reads the task pod's PID-1 vitals from /proc in one exec, mirroring how profiling
# reaches the pod (kubectl exec into the ``task`` container). Emits marker-delimited
# raw file contents; parsing (including the two CPU samples) happens controller-side
# in ``_parse_pod_proc_status``. The 0.5s gap between the two /proc/1/stat reads is the
# CPU sampling interval; a container whose sleep rejects fractions just yields ~0 cpu.
_POD_PROC_STATUS_SCRIPT = r"""
echo "@@hostname"; cat /proc/sys/kernel/hostname 2>/dev/null
echo "@@uptime1"; cat /proc/uptime 2>/dev/null
echo "@@stat1"; cat /proc/1/stat 2>/dev/null
sleep 0.5 2>/dev/null || sleep 1
echo "@@uptime2"; cat /proc/uptime 2>/dev/null
echo "@@stat2"; cat /proc/1/stat 2>/dev/null
echo "@@statm"; cat /proc/1/statm 2>/dev/null
echo "@@threads"; grep -i '^Threads:' /proc/1/status 2>/dev/null
echo "@@fds"; ls /proc/1/fd 2>/dev/null | wc -l
echo "@@memtotal"; grep -i '^MemTotal:' /proc/meminfo 2>/dev/null
echo "@@nproc"; nproc 2>/dev/null
echo "@@clktck"; getconf CLK_TCK 2>/dev/null
echo "@@pagesize"; getconf PAGE_SIZE 2>/dev/null
"""
# kubectl-exec overhead plus the in-pod sampling sleep; a task-pod /proc read is quick.
_POD_PROC_STATUS_TIMEOUT = 15


def _proc_int(text: str, default: int = 0) -> int:
    try:
        return int(text.strip())
    except (ValueError, AttributeError):
        return default


def _parse_pod_proc_status(output: str) -> job_pb2.ProcessInfo:
    """Parse ``_POD_PROC_STATUS_SCRIPT`` output into a ``ProcessInfo`` for PID 1.

    Reports the OS-level vitals of the pod's main process (the task command).
    Daemon-specific fields the worker path fills from its own interpreter
    (``python_version``, build ``provenance``) have no pod equivalent and are left
    unset. ``cpu_millicores`` is the instantaneous rate across the two samples;
    ``thread_count`` is the kernel task count, not a Python-level count.
    """
    sections: dict[str, str] = {}
    key: str | None = None
    buf: list[str] = []
    for line in output.splitlines():
        if line.startswith("@@"):
            if key is not None:
                sections[key] = "\n".join(buf).strip()
            key, buf = line[2:], []
        else:
            buf.append(line)
    if key is not None:
        sections[key] = "\n".join(buf).strip()

    clk_tck = _proc_int(sections.get("clktck", ""), 100) or 100
    page_size = _proc_int(sections.get("pagesize", ""), 4096) or 4096

    def _uptime(section: str) -> float:
        try:
            return float(sections.get(section, "").split()[0])
        except (ValueError, IndexError):
            return 0.0

    def _cpu_ticks(fields: list[str]) -> int:
        # utime (field 14) + stime (field 15) => indices 11, 12 after comm.
        return _proc_int(fields[11]) + _proc_int(fields[12]) if len(fields) >= 13 else 0

    stat1 = stat_fields_after_comm(sections.get("stat1", ""))
    stat2 = stat_fields_after_comm(sections.get("stat2", ""))
    uptime1, uptime2 = _uptime("uptime1"), _uptime("uptime2")

    interval = uptime2 - uptime1
    cpu_millicores = 0
    if interval > 0 and stat1 and stat2:
        cpu_millicores = max(0, round((_cpu_ticks(stat2) - _cpu_ticks(stat1)) / clk_tck / interval * 1000))

    uptime_ms = 0
    if len(stat1) >= 20 and uptime1 > 0:
        # starttime is field 22 => index 19 after comm.
        uptime_ms = max(0, round((uptime1 - _proc_int(stat1[19]) / clk_tck) * 1000))

    statm = sections.get("statm", "").split()
    vms = _proc_int(statm[0]) * page_size if len(statm) >= 1 else 0
    rss = _proc_int(statm[1]) * page_size if len(statm) >= 2 else 0

    threads_line = sections.get("threads", "")
    thread_count = _proc_int(threads_line.split(":")[-1]) if ":" in threads_line else 0

    mem_parts = sections.get("memtotal", "").split()  # "MemTotal:  N kB"
    mem_total = _proc_int(mem_parts[1]) * 1024 if len(mem_parts) >= 2 else 0

    return job_pb2.ProcessInfo(
        hostname=sections.get("hostname", ""),
        pid=1,
        uptime_ms=uptime_ms,
        memory_rss_bytes=rss,
        memory_vms_bytes=vms,
        cpu_millicores=cpu_millicores,
        thread_count=thread_count,
        open_fd_count=_proc_int(sections.get("fds", "")),
        memory_total_bytes=mem_total,
        cpu_count=_proc_int(sections.get("nproc", "")),
    )


@dataclass
class K8sTaskProvider:
    """Executes tasks as Kubernetes Pods without worker daemons.

    A cluster :class:`~iris.cluster.controller.backend.TaskBackend`: Kueue owns
    placement, so ``schedule`` and ``autoscale`` are no-ops; ``reconcile``
    consumes the dispatch drain (``tasks_to_run`` + ``running_tasks``) carried on
    the :class:`ReconcileRequest` and returns neutral task ``updates``. K8s pods
    are launched and monitored directly via kubectl rather than through a worker
    gRPC daemon.

    Capacity is derived from node allocatable resources minus running pod
    resource requests, queried via kubectl each sync cycle.

    Pod naming: iris-{task_id_sanitized}-{attempt_id}
    """

    descriptor: BackendDescriptor
    kubectl: K8sService
    # Cluster-level pod settings; also the source of the namespace and managed
    # label this backend uses for its own ConfigMap/PDB writes and kubectl scans.
    pods: PodConfig
    # Pre-resolved iris.task_event Table handle.
    # When None (tests without finelog) the scheduling/admission event log is
    # disabled; task state still flows, only the diagnostic timeline is skipped.
    task_event_table: Table | None = None
    # Pre-resolved iris.profile Table handle.
    # None in test mode.
    profile_table: Table | None = None
    # Cadence at which PeriodicProfiler dumps each running pod's threads to
    # iris.profile (trigger=periodic), so a silently hung collective is caught in
    # the profile timeline even though nothing polls a k8s pod otherwise.
    profile_poll_interval: float = DEFAULT_PROFILE_POLL_INTERVAL
    # Cluster-wide kubectl scans (pod list, stray-pod GC, pod poll, node refresh)
    # are coarse-grained: the controller ticks reconcile at poll_interval (1s),
    # but these LISTs run at most once per cluster_scan_interval to bound kubectl
    # load. New-pod application (dispatch) is NOT gated — it runs every tick.
    # Tests set this to 0.0 so every reconcile scans.
    node_health: NodeHealthConfig | None = None
    cluster_scan_interval: float = 5.0
    _pod_unresolved_counts: dict[RunningTaskEntry, int] = field(default_factory=dict, init=False, repr=False)
    # The disruption condition last seen on an attempt's pod, keyed by the
    # incarnation (a resubmit reuses task_id/attempt_id under a fresh uid) and
    # dropped once the attempt leaves the poll set.
    _disruption_reasons: dict[RunningTaskEntry, str] = field(default_factory=dict, init=False, repr=False)
    # (task_id_wire, attempt_id) this process has dispatched a pod for. Those pods
    # were created under the current name, so their lookups must never consider the
    # pre-uid name — see _pod_name_candidates.
    _dispatched_attempts: set[tuple[str, int]] = field(default_factory=set, init=False, repr=False)
    _periodic_profiler: PeriodicProfiler | None = field(default=None, init=False, repr=False)
    _task_event_log: TaskEventLog | None = field(default=None, init=False, repr=False)
    _cluster_state: ClusterState = field(default_factory=ClusterState, init=False, repr=False)
    _last_cluster_scan: float = field(default=0.0, init=False, repr=False)
    # Terminal-resource GC runs on its own thread. _gc_lock guards the deferred-cleanup
    # pod-name set, the one piece of state it shares with the control loop.
    _gc_emitter: PeriodicEmitter | None = field(default=None, init=False, repr=False)
    _gc_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _pending_gc_pods: set[str] = field(default_factory=set, init=False, repr=False)
    _output_finalization_started: dict[RunningTaskEntry, float] = field(default_factory=dict, init=False, repr=False)
    _released_output_attempts: set[RunningTaskEntry] = field(default_factory=set, init=False, repr=False)

    def _ensure_periodic_profiler(self) -> PeriodicProfiler | None:
        if self.profile_table is None:
            return None
        if self._periodic_profiler is None:
            self._periodic_profiler = PeriodicProfiler(
                self.kubectl,
                self.profile_table,
                poll_interval=self.profile_poll_interval,
            )
        return self._periodic_profiler

    def _ensure_task_event_log(self) -> TaskEventLog | None:
        if self.task_event_table is None:
            return None
        if self._task_event_log is None:
            self._task_event_log = TaskEventLog(self.task_event_table)
        return self._task_event_log

    def runtime_image(self, requested_image: str) -> str:
        return requested_image or self.pods.default_image

    def _resource_capacity(self) -> dict[str, DeviceCapacity] | None:
        """Free and total GPUs inferred from the periodic kubectl cluster sync.

        Kueue owns placement, so there is no per-worker Iris capacity view here; instead
        we infer best-effort GPU counts from the cached node/pod state
        (:meth:`ClusterState.gpu_capacity`) and attribute them to this backend's
        advertised GPU ``device-variant`` so a parent's ``available:<variant>`` gate
        lines up. Only when the backend advertises exactly one GPU variant can the
        GPUs be attributed unambiguously; otherwise it returns ``None`` (unset —
        shape-only federation)."""
        variants = self.descriptor.advertised_attributes.get(WellKnownAttribute.DEVICE_VARIANT)
        if not variants or len(variants) != 1:
            return None
        variant = next(iter(variants)).strip().lower()
        return {variant: self._cluster_state.gpu_capacity(self.pods.priority_class_names)}

    def schedule(self, request: ScheduleRequest) -> ScheduleResult:
        """No-op: Kueue owns placement, so Iris makes no scheduling decisions."""
        return ScheduleResult()

    def autoscale(self, request: AutoscaleRequest) -> AutoscaleResult:
        """No-op: the cluster autoscaler + Kueue provision nodes; K8s has no
        Iris-managed slices to tear down."""
        return AutoscaleResult()

    def initialize(self, request: BackendRecoveryRequest) -> BackendRecoveryResult:
        return BackendRecoveryResult()

    def observe(self, request: BackendObservationRequest) -> BackendObservation:
        return BackendObservation(
            status=controller_pb2.Controller.BackendStatus(kubernetes=self.get_cluster_status()),
            resource_capacity=self._resource_capacity(),
        )

    def reconcile(self, request: ReconcileRequest) -> ReconcileObservation:
        """Converge Pods and return exact task-attempt observations."""
        if not isinstance(request, DirectReconcileRequest):
            raise ValueError("Kubernetes backend requires DirectReconcileRequest")
        return ReconcileObservation(task_updates=self.sync(request))

    def collect_garbage(self) -> None:
        """Run one garbage-collection pass for eligible Kubernetes resources."""
        self._gc_terminal_resources(self._list_active_pods())

    def remove_capacity(self, request: RemoveCapacityRequest) -> RemoveCapacityResult:
        return RemoveCapacityResult()

    def job_feasibility(self, request: JobFeasibilityRequest) -> str | None:
        return None

    def validate_job(self, request: controller_pb2.Controller.LaunchJobRequest) -> str | None:
        if request.egress_policy in (job_pb2.EGRESS_POLICY_NONE, job_pb2.EGRESS_POLICY_INTERNET) and (
            request.bundle_blob
            or request.bundle_id
            or request.entrypoint.workdir_file_refs
            or any(len(data) > WORKDIR_FILE_OFFLOAD_THRESHOLD for data in request.entrypoint.workdir_files.values())
        ):
            policy = job_pb2.EgressPolicy.Name(request.egress_policy)
            return (
                f"{policy} blocks the Iris controller; Kubernetes cannot fetch workspace bundles or offloaded "
                "workdir files. Use a self-contained image or a policy that reaches the controller."
            )
        if error := _region_constraint_error(
            request.constraints, sorted(self.descriptor.advertised_attributes.get(WellKnownAttribute.REGION, ()))
        ):
            return error
        if request.coscheduling.group_sizes:
            try:
                _validate_locality_groups(
                    request.coscheduling, request.replicas, get_gpu_count(request.resources.device), self.pods
                )
            except ValueError as error:
                return str(error)
        return None

    def egress_allowlist_mode(self, request: controller_pb2.Controller.LaunchJobRequest) -> EgressAllowlistMode:
        allowlist = self.pods.egress_allowlist
        # Pod policy cannot restrict a host-network pod.
        if allowlist is None or (
            self.pods.host_network and _needs_infiniband(request.replicas, request.resources.device)
        ):
            return EgressAllowlistMode.UNAVAILABLE
        return EgressAllowlistMode.DEFAULT if allowlist.default else EgressAllowlistMode.OPT_IN

    def sync(self, request: DirectReconcileRequest) -> list[TaskUpdate]:
        """Sync task state: apply new pods, delete strays, poll running pods.

        Kill targets are derived here, not buffered in the controller: any
        managed pod whose ``(task_hash, attempt_id)`` is not in the desired
        set (``tasks_to_run`` union ``running_tasks``) is deleted on this tick.
        Producing transitions only need to update ``tasks.state``; the next
        sync sees the diff.

        New-pod application runs every tick so dispatch stays responsive; the
        cluster-wide kubectl scans (pod list, stray-pod GC, pod poll, node
        refresh) run at most once per ``cluster_scan_interval``, and continue to
        run on an idle cluster (the controller never gates a cluster backend's
        reconcile on having work) so orphaned pods are reaped.
        """
        apply_failures: list[TaskUpdate] = []
        for run_req in request.tasks_to_run:
            try:
                self._apply_pod(run_req)
            except PodManifestError as exc:
                logger.error("Task %s has an invalid manifest and cannot be scheduled: %s", run_req.task_id, exc)
                # The request itself is invalid, so it can never produce a pod: every
                # retry rebuilds the same broken manifest, wedging this backend's
                # reconcile tick (the error would otherwise escape sync and abort the
                # remaining applies/polls). Fail the task terminally with the reason
                # instead of the retryable WORKER_FAILED used for transient apply loss.
                apply_failures.append(
                    TaskUpdate(
                        attempt_uid=AttemptUid(run_req.attempt_uid),
                        task_id=JobName.from_wire(run_req.task_id),
                        attempt_id=run_req.attempt_id,
                        new_state=job_pb2.TASK_STATE_FAILED,
                        error=str(exc),
                    )
                )
            except KubectlError as exc:
                logger.error("Failed to apply pod for task %s: %s", run_req.task_id, exc)
                # The pod was never created, so there is no k8s verdict to track
                # and nothing ran. Treat any apply failure as worker loss so the
                # task retries (ASSIGNED -> WORKER_FAILED rolls back to PENDING
                # without charging the preemption budget) and the next sync
                # re-applies. The raw k8s error is logged above.
                apply_failures.append(
                    TaskUpdate(
                        attempt_uid=AttemptUid(run_req.attempt_uid),
                        task_id=JobName.from_wire(run_req.task_id),
                        attempt_id=run_req.attempt_id,
                        new_state=job_pb2.TASK_STATE_WORKER_FAILED,
                        error=str(exc),
                    )
                )

        now = time.time()
        if now - self._last_cluster_scan < self.cluster_scan_interval:
            return apply_failures
        self._last_cluster_scan = now
        if self.node_health is not None and self.node_health.storage is not None:
            reconcile_storage_health(self.kubectl, self.node_health.storage, self.node_health.max_cordoned_nodes)

        # Single pod list for the entire cycle — excludes terminal pods via field selector.
        managed_pods = self.kubectl.list_json(
            K8sResource.PODS,
            labels=_MANAGED_POD_LABELS,
            field_selector=_ACTIVE_PODS_FIELD_SELECTOR,
        )

        desired_keys: set[tuple[str, int]] = set()
        for run_req in request.tasks_to_run:
            desired_keys.add((_task_hash(run_req.task_id), int(run_req.attempt_id)))
        for entry in request.running_tasks:
            desired_keys.add((_task_hash(entry.task_id.to_wire()), int(entry.attempt_id)))
        self._delete_stray_pods(managed_pods, desired_keys)

        # Fetched before polling so a still-Pending pod's status_message can carry the
        # Kueue admission verdict (why a gated pod is not being admitted). Tolerates an
        # empty list on a degraded tick — the message then omits the Kueue detail.
        try:
            workloads = self.kubectl.list_json(K8sResource.WORKLOADS)
        except Exception as e:
            logger.warning("Failed to query Kueue workloads: %s", e)
            workloads = []

        try:
            nodes = self.kubectl.list_json(K8sResource.NODES)
        except Exception as e:
            logger.warning("Failed to query node resources: %s", e)
            nodes = []

        updates = apply_failures + self._poll_pods(request.running_tasks, managed_pods, workloads, nodes)

        node_pools = _fetch_node_pools(self.kubectl, self.pods.managed_label)
        self._cluster_state.update(managed_pods, nodes, workloads, node_pools)

        self._start_terminal_gc()

        return updates

    def _lookup_entry_pod(self, pods_by_name: dict[str, dict], entry: RunningTaskEntry) -> tuple[str, dict | None]:
        """Resolve a running entry to its pod, allowing the pre-uid name only when this
        process did not dispatch the attempt."""
        return _lookup_pod(
            pods_by_name,
            entry.task_id,
            entry.attempt_id,
            entry.attempt_uid,
            allow_legacy=(entry.task_id.to_wire(), entry.attempt_id) not in self._dispatched_attempts,
        )

    def _live_pod_name(self, target: TaskTarget) -> str:
        """Pod name for *target*, preferring the current scheme over the pre-uid name.

        Probes the uid-embedded name and returns it when that pod exists,
        otherwise returns the pre-uid name unprobed — a target with no pod under
        either name still yields a name for the caller to fail against.
        """
        candidates = _pod_name_candidates(
            JobName.from_wire(target.task_id),
            target.attempt_id,
            target.attempt_uid,
            allow_legacy=(target.task_id, target.attempt_id) not in self._dispatched_attempts,
        )
        for name in candidates[:-1]:
            if self.kubectl.get_json(K8sResource.PODS, name) is not None:
                return name
        return candidates[-1]

    def profile_task(
        self,
        target: TaskTarget,
        request: job_pb2.ProfileTaskRequest,
        timeout_ms: int,
    ) -> job_pb2.ProfileTaskResponse:
        """Profile a running task pod via kubectl exec.

        On success, writes one IrisProfile row to the finelog profile_table
        (when not None). On failure, returns ProfileTaskResponse(error=...) and
        skips the write. ``timeout_ms`` is unused — kubectl exec is bounded by
        the profile duration itself.
        """
        attempt_id = target.attempt_id
        pod_name = self._live_pod_name(target)
        duration = request.duration_seconds or DEFAULT_PROFILE_DURATION_SECONDS
        dispatch = _K8sProfileDispatch(self.kubectl, pod_name)
        profile_type = job_pb2.ProfileType()
        profile_type.CopyFrom(request.profile_type)
        # py-spy 0.4.2's native unwinder can segfault on Linux ARM64 before it
        # writes an output file. Keep native frames on other architectures and
        # when explicitly requested, but default to Python frames on ARM64.
        if profile_type.HasField("cpu") and not profile_type.cpu.HasField("native"):
            architecture = dispatch.exec(["uname", "-m"], timeout=10)
            if architecture.returncode == 0 and architecture.stdout.strip().lower() in _ARM64_ARCHITECTURES:
                profile_type.cpu.native = False

        try:
            if profile_type.HasField("threads"):
                data = capture_threads(
                    dispatch,
                    pid="1",
                    include_locals=profile_type.threads.locals,
                    include_native=profile_type.threads.native,
                )
            elif profile_type.HasField("cpu"):
                data = capture_cpu(dispatch, profile_type.cpu, duration, pid="1")
            elif profile_type.HasField("memory"):
                data = capture_memory_attach(dispatch, profile_type.memory, duration, pid="1")
            else:
                return job_pb2.ProfileTaskResponse(error="Unknown profile type")
        except Exception as e:
            return job_pb2.ProfileTaskResponse(error=str(e))

        resp = job_pb2.ProfileTaskResponse(profile_data=data)

        if self.profile_table is not None and resp.profile_data:
            pod_node_name = _get_pod_node_name(self.kubectl, pod_name)
            row = build_profile_row(
                source=request.target,
                attempt_id=attempt_id,
                vm_id=f"k8s/{pod_node_name or pod_name}",
                duration_seconds=duration,
                profile_type=profile_type,
                profile_data=resp.profile_data,
            )
            self.profile_table.write([row])

        return resp

    def exec_in_container(
        self,
        target: TaskTarget,
        request: worker_pb2.Worker.ExecInContainerRequest,
        timeout_seconds: int = 60,
    ) -> worker_pb2.Worker.ExecInContainerResponse:
        """Execute a command in a running task pod via kubectl exec."""
        command = list(request.command)
        effective_timeout: float | None = timeout_seconds if timeout_seconds >= 0 else None
        try:
            pod_name = self._live_pod_name(target)
            pod = self.kubectl.get_json(K8sResource.PODS, pod_name)
            phase = pod.get("status", {}).get("phase", "unknown") if pod is not None else "missing"
            if phase != _POD_PHASE_RUNNING:
                return worker_pb2.Worker.ExecInContainerResponse(
                    error=(
                        f"Task {target.task_id} attempt {target.attempt_id} has no live container "
                        f"(pod {pod_name}: {phase})"
                    )
                )
            result = self.kubectl.exec(pod_name, command, container="task", timeout=effective_timeout)
            return worker_pb2.Worker.ExecInContainerResponse(
                exit_code=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        except Exception as e:
            return worker_pb2.Worker.ExecInContainerResponse(error=str(e))

    def get_process_status(
        self,
        target: TaskTarget,
        request: job_pb2.GetProcessStatusRequest,
    ) -> job_pb2.GetProcessStatusResponse:
        """Report the task pod's PID-1 vitals, collected via ``kubectl exec``.

        There is no worker daemon in the pod, so — like profiling — this reaches
        the task container directly and reads ``/proc`` for the main process's
        memory, cpu, thread, and fd counters. Logs are served separately via
        FetchLogs, so ``log_entries`` stays empty.
        """
        pod_name = self._live_pod_name(target)
        result = self.kubectl.exec(
            pod_name, ["sh", "-c", _POD_PROC_STATUS_SCRIPT], container="task", timeout=_POD_PROC_STATUS_TIMEOUT
        )
        if result.returncode != 0:
            raise ProviderError(f"process status exec in pod {pod_name} failed: {result.stderr.strip() or 'no output'}")
        return job_pb2.GetProcessStatusResponse(process_info=_parse_pod_proc_status(result.stdout or ""))

    def close(self) -> None:
        if self._gc_emitter is not None:
            self._gc_emitter.close()
        if self._periodic_profiler is not None:
            self._periodic_profiler.close()

    def get_cluster_status(self) -> controller_pb2.Controller.GetKubernetesClusterStatusResponse:
        """Return cluster status from the latest sync() snapshot. No kubectl calls."""
        return self._cluster_state.to_status_response(self.pods.namespace)

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _apply_pod(self, run_req: job_pb2.RunTaskRequest) -> None:
        """Create or update the Pod for a task attempt."""
        regions = sorted(self.descriptor.advertised_attributes.get(WellKnownAttribute.REGION, ()))
        if error := _region_constraint_error(run_req.constraints, regions):
            raise PodManifestError(error)
        manifest = _build_pod_manifest(run_req, self.pods, worker_region=regions[0] if len(regions) == 1 else None)

        task_id_name = JobName.from_wire(run_req.task_id)
        pod_name = _pod_name(task_id_name, run_req.attempt_id, run_req.attempt_uid)
        self._dispatched_attempts.add((run_req.task_id, run_req.attempt_id))

        init_containers, extra_volumes, configmap_name = _build_init_container_spec(
            run_req,
            pod_name,
            self.pods.default_image,
            self.pods.controller_address,
        )

        if configmap_name:
            workdir_files = dict(run_req.entrypoint.workdir_files)
            cm = {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {
                    "name": configmap_name,
                    "namespace": self.pods.namespace,
                    "labels": {
                        _LABEL_MANAGED: "true",
                        _LABEL_RUNTIME: _RUNTIME_LABEL_VALUE,
                        _LABEL_TASK_HASH: _task_hash(run_req.task_id),
                        **(({self.pods.managed_label: "true"}) if self.pods.managed_label else {}),
                    },
                },
                "binaryData": {
                    f"f{i:04d}": base64.b64encode(data).decode() for i, (_name, data) in enumerate(workdir_files.items())
                },
            }
            self.kubectl.apply_json(cm)

        # Prepend the workdir-staging init containers before the log-shipper
        # native sidecar already on the manifest: staging must run to completion
        # first; the native sidecar starts before the task container regardless
        # of its position in the list.
        if init_containers:
            manifest["spec"]["initContainers"] = init_containers + manifest["spec"]["initContainers"]
        if extra_volumes:
            manifest["spec"]["volumes"].extend(extra_volumes)

        network = TaskNetwork(manifest["metadata"]["labels"].get(EGRESS_LABEL, TaskNetwork.CLUSTER.value))
        task_policy = None
        if _needs_task_policy(run_req, network):
            # A stale policy can outlive its pod briefly; selecting on the attempt
            # UID keeps it from granting its rules to a resubmitted job's pod.
            assert run_req.attempt_uid, "a job's own egress rules need the attempt UID to select its pod"
            task_policy = task_policy_manifest(
                pod_name,
                self.pods.namespace,
                {_LABEL_ATTEMPT_UID: run_req.attempt_uid},
                run_req.egress_allow,
            )

        task_id = run_req.task_id
        if _is_coordinator_task(run_req):
            # Protect the retry as soon as its pod appears, even if GC removes the old PDB.
            pdb = _build_pdb_manifest(
                pod_name,
                self.pods.namespace,
                _task_hash(task_id),
                run_req.priority,
                managed_label=self.pods.managed_label,
            )
            self.kubectl.apply_json(pdb)
            logger.info("Applied PDB %s for coordinator task %s", pdb["metadata"]["name"], task_id)

        self.kubectl.apply_json(manifest)
        job_secrets = task_secret_values(run_req.environment)
        if job_secrets or task_policy is not None:
            files = task_secret_files(
                job_secrets,
                storage_directory=Path(STORAGE_SECRETS_DIR),
                current_key=_CURRENT_KEY if _uses_storage_broker(run_req, self.pods) else None,
            )
            self._apply_pod_owned_resources(pod_name, task_policy, files)
        logger.info(
            "Applied pod %s for task %s attempt %d",
            manifest["metadata"]["name"],
            task_id,
            run_req.attempt_id,
        )

    def _apply_pod_owned_resources(
        self,
        pod_name: str,
        task_policy: dict | None,
        files: dict[str, str],
    ) -> None:
        """Apply the Pod's egress policy, if any, and then its Secret, both owned by the Pod.

        Kubernetes deletes them with the Pod however it is removed. The Pod's
        required Secret volume holds task startup until the Secret exists, and
        the Secret comes last, so the task's first connections already see the
        job's egress rules.
        """
        pod = self.kubectl.get_json(K8sResource.PODS, pod_name)
        if pod is None:
            raise KubectlError(f"Pod {pod_name} disappeared before its Secret and policy were applied")
        owner = [{"apiVersion": "v1", "kind": "Pod", "name": pod_name, "uid": pod["metadata"]["uid"]}]
        if task_policy is not None:
            task_policy["metadata"]["ownerReferences"] = owner
            self.kubectl.apply_json(task_policy)
        self.kubectl.apply_json(
            {
                "apiVersion": "v1",
                "kind": "Secret",
                "metadata": {
                    "name": _task_secret_name(pod_name),
                    "namespace": self.pods.namespace,
                    "ownerReferences": owner,
                },
                "type": "Opaque",
                "data": {name: base64.b64encode(value.encode()).decode() for name, value in files.items()},
            }
        )

    def _delete_stray_pods(self, cached_pods: list[dict], desired_keys: set[tuple[str, int]]) -> None:
        """Delete pods that aren't in the desired ``(task_hash, attempt_id)`` set.

        Stray = the controller no longer wants this attempt running (task is
        terminal in ``tasks``, or the attempt has rolled to a newer one). The
        producing transition has already updated ``tasks.state``; we observe
        the absence here and tear the pod down.

        ConfigMaps and PDBs are cleaned up by the periodic GC pass
        (_gc_terminal_resources) to avoid listing all configmaps/PDBs on
        every sync cycle — which was an O(total_resources) scan on the hot
        path.
        """
        stray_pod_names: list[str] = []
        stray_pod_groups: set[str] = set()
        stray_gang_pod_names: list[str] = []
        for pod in cached_pods:
            labels = pod.get("metadata", {}).get("labels", {})
            task_hash = labels.get(_LABEL_TASK_HASH)
            attempt_str = labels.get(_LABEL_ATTEMPT_ID)
            if not task_hash or attempt_str is None:
                continue
            try:
                attempt_id = int(attempt_str)
            except (ValueError, TypeError):
                continue
            if (task_hash, attempt_id) in desired_keys:
                continue
            pod_name = pod.get("metadata", {}).get("name")
            if pod_name:
                stray_pod_names.append(pod_name)
                pod_group = labels.get(_KUEUE_POD_GROUP_NAME)
                if pod_group:
                    stray_pod_groups.add(pod_group)
                    stray_gang_pod_names.append(pod_name)

        if not stray_pod_names:
            return

        # Retain exact attempt names even if deletion or reservation release fails.
        with self._gc_lock:
            self._pending_gc_pods.update(stray_pod_names)
        self.kubectl.delete_many(K8sResource.PODS, stray_pod_names, wait=False)
        # The GC pass re-drives any gang pods that survive this teardown.
        self._release_gang_reservations(stray_gang_pod_names, stray_pod_groups)

        logger.info(
            "Deleted %d stray pods (%d Kueue workloads released, CM/PDB cleanup deferred to GC)",
            len(stray_pod_names),
            len(stray_pod_groups),
        )

    def _release_gang_reservations(self, gang_pod_names: list[str], pod_groups: set[str]) -> None:
        """Release the Kueue gang reservation for torn-down pod-group generations.

        Kueue parks a coscheduled Workload in WaitingForReplacementPods when its
        pods are deleted, holding the quota until the Workload itself is removed;
        a gang requeue (which bumps to a new pod-group generation) would deadlock
        behind the old generation's still-reserved quota. Stripping Kueue's pod
        finalizer is what guarantees the labeled pods actually disappear —
        otherwise Kueue rebuilds the Workload from the surviving pods and
        re-holds the quota/TAS slots.
        """
        for pod_name in gang_pod_names:
            self.kubectl.remove_finalizer(K8sResource.PODS, pod_name, _KUEUE_MANAGED_FINALIZER)
        self._delete_kueue_workloads(pod_groups)

    def _delete_kueue_workloads(self, pod_group_names: set[str]) -> None:
        """Delete the Kueue Workload backing each coscheduled pod-group generation.

        Kueue names the Workload after the pod-group-name, so the name Iris
        stamped on the pods is the Workload name. Deletion is idempotent
        (NotFound is ignored), so it is safe for non-Kueue clusters and for
        groups whose Workload Kueue already finished on its own.
        """
        for name in pod_group_names:
            self.kubectl.delete(K8sResource.WORKLOADS, name, wait=False)

    def _start_terminal_gc(self) -> None:
        """Start the background GC thread, which deletes terminal (Succeeded/Failed)
        pods and their associated configmaps/PDBs older than _GC_MAX_AGE_SECONDS, and
        sweeps terminal gang pods (with their Kueue Workloads) on the shorter gang
        retention.

        Without this, completed pods and their configmaps accumulate in etcd indefinitely
        since the sync loop's field selector excludes terminal pods from its queries.

        The pass costs one API round trip per deleted pod, so a backlog takes minutes
        of serial requests. It runs on its own thread — never the control loop — so a
        slow pass cannot stall scheduling or task-state reconciliation.
        """
        if self._gc_emitter is None:
            self._gc_emitter = PeriodicEmitter(self._gc_once, interval=_GC_INTERVAL_SECONDS, name="terminal-gc")

    def _list_active_pods(self) -> list[dict]:
        """List managed pods in a non-terminal phase — the set a sweep must protect."""
        return self.kubectl.list_json(
            K8sResource.PODS,
            labels=_MANAGED_POD_LABELS,
            field_selector=_ACTIVE_PODS_FIELD_SELECTOR,
        )

    def _gc_once(self) -> None:
        """One GC pass, against active pods this thread reads itself rather than a
        snapshot handed over by a sync cycle that may have run much earlier."""
        try:
            self._gc_terminal_resources(self._list_active_pods())
        except Exception:
            # PeriodicEmitter logs a bare warning naming the thread. #7881 was GC
            # silently ceasing to work, so name it and keep the traceback.
            logger.exception("GC pass failed; will retry next interval")

    def _gc_terminal_resources(self, active_pods: list[dict]) -> None:
        """One GC pass: deferred CM/PDB cleanup, the 1h terminal-pod sweep, and a
        short-retention sweep of terminal gang pods that strips the Kueue pod
        finalizer and deletes the pod-group Workloads they would otherwise pin.

        Runs on the GC thread, never the control loop, and reads the terminal pods
        through a lazy paged iterator, so neither its duration nor the size of the
        backlog it sweeps is anyone else's problem.
        """
        now = Timestamp.now()
        cutoff = now.add(Duration.from_seconds(-_GC_MAX_AGE_SECONDS))
        gang_cutoff = now.add(Duration.from_seconds(-_GANG_GC_MAX_AGE_SECONDS))

        # Pod-groups with live (Pending/Running) members share one Kueue
        # Workload across the gang; releasing it would evict the running
        # siblings, so the gang sweep must skip those groups entirely.
        active_gang_groups = {
            g for pod in active_pods if (g := pod.get("metadata", {}).get("labels", {}).get(_KUEUE_POD_GROUP_NAME))
        }

        # Resource names include the pod's attempt UID. Never delete by task hash:
        # dispatch can create a retry's ConfigMap after the active-pod snapshot.
        with self._gc_lock:
            pending = self._pending_gc_pods.copy()
        cleaned: set[str] = set()
        try:
            for pod_name in pending:
                self.kubectl.delete(K8sResource.CONFIGMAPS, f"{pod_name}-wf", wait=False)
                self.kubectl.delete(K8sResource.PDBS, _pdb_name(pod_name), wait=False)
                self.kubectl.delete(K8sResource.SECRETS, _task_secret_name(pod_name), wait=False)
                cleaned.add(pod_name)
        except KubectlError:
            # Keep failed cleanup queued without preventing the terminal-pod sweep.
            logger.exception("GC: CM/PDB cleanup failed after %d of %d pods", len(cleaned), len(pending))
        finally:
            with self._gc_lock:
                self._pending_gc_pods -= cleaned
        if cleaned:
            logger.info("GC: cleaned up CMs/PDBs for %d pods", len(cleaned))

        old_pod_names: list[str] = []
        gang_pod_names: list[str] = []
        gang_pod_groups: set[str] = set()
        for pod in self._iter_terminal_pods():
            meta = pod.get("metadata", {})
            created = meta.get("creationTimestamp", "")
            if not created:
                continue
            finish_times = (
                container_status.get("state", {}).get("terminated", {}).get("finishedAt")
                for status_kind in ("initContainerStatuses", "containerStatuses")
                for container_status in pod.get("status", {}).get(status_kind, [])
            )
            ts = max(
                (
                    Timestamp.from_seconds(parse_k8s_timestamp(finished).timestamp())
                    for finished in finish_times
                    if finished
                ),
                default=Timestamp.from_seconds(parse_k8s_timestamp(created).timestamp()),
            )
            pod_group = meta.get("labels", {}).get(_KUEUE_POD_GROUP_NAME)
            # Gang sweep: a deletionTimestamp means a prior delete is
            # wedged on the Kueue finalizer; otherwise the shorter gang
            # retention applies. Handled pods are excluded from the 1h
            # sweep below. Pods whose group still has live members are
            # deferred wholesale (not even age-swept): a partial delete
            # would wedge on the finalizer, and releasing the shared
            # Workload would evict the running siblings.
            if pod_group and pod_group in active_gang_groups:
                continue
            if pod_group and (meta.get("deletionTimestamp") or ts < gang_cutoff):
                gang_pod_names.append(meta["name"])
                gang_pod_groups.add(pod_group)
                continue
            if ts < cutoff:
                old_pod_names.append(meta["name"])

        # Queue before deleting the pods so a partial failure cannot orphan their resources.
        with self._gc_lock:
            self._pending_gc_pods.update(gang_pod_names)
            self._pending_gc_pods.update(old_pod_names)

        if gang_pod_names:
            # force (gracePeriodSeconds=0): these pods are already terminal, so
            # there is nothing to terminate gracefully, and force unsticks
            # deletion when the node's kubelet is gone (node failure).
            self.kubectl.delete_many(K8sResource.PODS, gang_pod_names, force=True, wait=False)
            self._release_gang_reservations(gang_pod_names, gang_pod_groups)
            logger.info(
                "GC: swept %d terminal gang pods, released %d Kueue workloads",
                len(gang_pod_names),
                len(gang_pod_groups),
            )

        if old_pod_names:
            self.kubectl.delete_many(K8sResource.PODS, old_pod_names, wait=False)
            logger.info(
                "GC: deleted %d terminal pods, deferred CM/PDB cleanup (age > %ds)",
                len(old_pod_names),
                _GC_MAX_AGE_SECONDS,
            )

    def _iter_terminal_pods(self) -> Iterator[dict]:
        """Yield managed pods in a terminal phase (Succeeded or Failed), page by page.

        Paged and lazy, so neither caller materializes a whole terminal backlog and a
        caller that resolves what it needs early stops paying for the rest.
        """
        # Field selectors AND their comma-separated terms, so a single
        # status.phase==Succeeded,status.phase==Failed matches nothing (a pod is
        # never both); list each terminal phase separately.
        for phase in ("Succeeded", "Failed"):
            yield from self.kubectl.iter_json(
                K8sResource.PODS,
                labels=_MANAGED_POD_LABELS,
                field_selector=f"status.phase={phase}",
            )

    def _finalize_task_outputs(
        self,
        entry: RunningTaskEntry,
        pod_name: str,
        pod: dict,
    ) -> TaskUpdate | None:
        policy = self.pods.task_outputs
        if policy is None or pod.get("status", {}).get("phase") != "Running" or not _task_container_terminated(pod):
            return None
        # A running pod reports every container, so no status means no uploader (a sandbox pod).
        uploader = _output_container_status(pod)
        if uploader is None:
            return None

        started = self._output_finalization_started.setdefault(entry, time.monotonic())
        uploader_running = "running" in uploader.get("state", {})
        if uploader_running and entry not in self._released_output_attempts:
            try:
                release = self.kubectl.exec(
                    pod_name,
                    ["touch", OUTPUT_RELEASE_PATH],
                    container=OUTPUT_CONTAINER_NAME,
                    timeout=10,
                )
                if release.returncode == 0:
                    self._released_output_attempts.add(entry)
                else:
                    logger.warning("Failed to release task output uploader in pod %s: %s", pod_name, release.stderr)
            except Exception:
                # Output release is best effort; a failed pod must not block the rest of this scan.
                logger.warning("Failed to release task output uploader in pod %s", pod_name, exc_info=True)

        if time.monotonic() - started < policy.finalization_timeout.to_seconds():
            return None

        self.kubectl.delete(K8sResource.PODS, pod_name, force=True, wait=False)
        self._output_finalization_started.pop(entry, None)
        self._released_output_attempts.discard(entry)
        return _task_update_after_output_timeout(entry, pod)

    def _poll_pods(
        self,
        running: list[RunningTaskEntry],
        cached_pods: list[dict],
        workloads: list[dict] | None = None,
        nodes: list[dict] | None = None,
    ) -> list[TaskUpdate]:
        """Poll pod phases for all running tasks.

        Uses the pre-fetched active-pods list (terminal pods excluded by field
        selector). Running tasks whose pod has left that list have either
        completed (phase moved to Succeeded/Failed) or vanished; they are
        resolved with a single bulk terminal-pods list rather than a per-pod
        get_json each, so the reconcile thread issues only bulk LISTs even when a
        whole gang finishes in one cycle. A pod absent from both lists falls to
        the grace-period path below.

        Task logs are shipped by the per-pod log-shipper sidecar, not pulled
        here. This method drives task state and registers running pods with the
        periodic profiler.
        """
        if not running:
            if self._periodic_profiler is not None:
                self._periodic_profiler.set_pods({})
            if self._task_event_log is not None:
                self._task_event_log.retain(set())
            self._pod_unresolved_counts.clear()
            self._disruption_reasons.clear()
            self._output_finalization_started.clear()
            self._released_output_attempts.clear()
            return []

        running_set = set(running)
        self._output_finalization_started = {
            entry: started for entry, started in self._output_finalization_started.items() if entry in running_set
        }
        self._released_output_attempts.intersection_update(running_set)

        pods_by_name: dict[str, dict] = {pod.get("metadata", {}).get("name", ""): pod for pod in cached_pods}
        nodes_by_name = {node.get("metadata", {}).get("name", ""): node for node in nodes or []}
        workload_index = _kueue_workload_index(workloads or [])
        updates: list[TaskUpdate] = []

        # Resolve running tasks whose pod has left the active list (completed or
        # vanished) by scanning terminal pods, instead of a per-pod GET each. Only
        # scanned on cycles where at least one pod is missing, so steady-state cycles
        # add no call, and the scan stops as soon as every missing attempt is
        # accounted for: this runs on the control loop, and the terminal collection
        # holds up to a full retention window of pods. setdefault keeps the active
        # entry if a name somehow appears in both.
        #
        # Only the name _lookup_entry_pod returns for a miss settles an entry: that is
        # its preferred candidate, and _lookup_pod prefers it, so a match there is
        # final. A match on the pre-uid name is not — the preferred pod could still be
        # further into the scan, and stopping would resolve the attempt to a previous
        # incarnation's pod.
        settled_by: dict[str, RunningTaskEntry] = {}
        unresolved: set[RunningTaskEntry] = set()
        for entry in running:
            name, pod = self._lookup_entry_pod(pods_by_name, entry)
            if pod is None:
                unresolved.add(entry)
                settled_by[name] = entry
        if unresolved:
            for pod in self._iter_terminal_pods():
                name = pod.get("metadata", {}).get("name", "")
                pods_by_name.setdefault(name, pod)
                settled = settled_by.get(name)
                if settled is not None:
                    unresolved.discard(settled)
                    if not unresolved:
                        break

        # The running set carries the node name so the periodic profiler can
        # stamp the k8s/<node> vm_id without a per-pod GET.
        profile_targets: dict[tuple[str, int], _ProfileTarget] = {}
        event_log = self._ensure_task_event_log()

        for entry in running:
            pod_name, pod = self._lookup_entry_pod(pods_by_name, entry)
            task_key = (entry.task_id.to_wire(), entry.attempt_id)

            phase = pod.get("status", {}).get("phase", "") if pod is not None else ""
            workload = _workload_for_pod(pod, workload_index) if pod is not None else None
            output_update = self._finalize_task_outputs(entry, pod_name, pod) if pod is not None else None
            if output_update is not None:
                updates.append(output_update)
                continue
            if pod is not None:
                disruption = _disruption_condition(pod)
                if disruption is not None:
                    self._disruption_reasons[entry] = _format_disruption_reason(disruption)
            pod_unresolved = pod is None or phase not in _RESOLVED_POD_PHASES
            if pod_unresolved:
                count = self._pod_unresolved_counts.get(entry, 0) + 1
                self._pod_unresolved_counts[entry] = count
                if count < _POD_UNRESOLVED_GRACE_CYCLES:
                    metadata = pod.get("metadata", {}) if pod is not None else {}
                    updates.append(
                        TaskUpdate(
                            attempt_uid=AttemptUid(entry.attempt_uid),
                            task_id=entry.task_id,
                            attempt_id=entry.attempt_id,
                            new_state=entry.state,
                            status_message=_pod_status_message(pod, workload) if pod is not None else "",
                            pod_name=metadata.get("name") or None,
                            pod_uid=metadata.get("uid") or None,
                            node_name=(pod.get("spec", {}).get("nodeName") or None) if pod is not None else None,
                        )
                    )
                    continue
                self._pod_unresolved_counts.pop(entry, None)
                if pod is None:
                    # Grace exhausted — the pod is truly gone. Absence is not an
                    # application failure, so charge the preemption budget either
                    # way: PREEMPTED when the pod was seen terminating under a
                    # disruption (Kueue deletes every pod of a preempted Workload,
                    # leaving no terminal status), WORKER_FAILED when the cause was
                    # never observed.
                    disruption_reason = self._disruption_reasons.get(entry)
                    terminal_reason = disruption_reason or POD_DELETED_TERMINAL_REASON
                    new_state = (
                        job_pb2.TASK_STATE_PREEMPTED
                        if disruption_reason is not None
                        else job_pb2.TASK_STATE_WORKER_FAILED
                    )
                    updates.append(
                        TaskUpdate(
                            attempt_uid=AttemptUid(entry.attempt_uid),
                            task_id=entry.task_id,
                            attempt_id=entry.attempt_id,
                            new_state=new_state,
                            error=terminal_reason,
                            terminal_reason=terminal_reason,
                            status_message="",
                        )
                    )
                else:
                    disruption_reason = self._disruption_reasons.get(entry)
                    terminal_reason = disruption_reason or _POD_UNKNOWN_TERMINAL_REASON
                    metadata = pod.get("metadata", {})
                    updates.append(
                        TaskUpdate(
                            attempt_uid=AttemptUid(entry.attempt_uid),
                            task_id=entry.task_id,
                            attempt_id=entry.attempt_id,
                            new_state=(
                                job_pb2.TASK_STATE_PREEMPTED
                                if disruption_reason is not None
                                else job_pb2.TASK_STATE_WORKER_FAILED
                            ),
                            error=terminal_reason,
                            terminal_reason=terminal_reason,
                            status_message="",
                            pod_name=metadata.get("name") or None,
                            pod_uid=metadata.get("uid") or None,
                            node_name=pod.get("spec", {}).get("nodeName") or None,
                        )
                    )
                continue

            self._pod_unresolved_counts.pop(entry, None)
            update = _task_update_from_pod(
                entry, pod, workload, node=nodes_by_name.get(pod.get("spec", {}).get("nodeName", ""))
            )
            updates.append(update)
            phase = pod.get("status", {}).get("phase", "")
            if phase == _POD_PHASE_RUNNING:
                profile_targets[task_key] = _ProfileTarget(
                    task_id=entry.task_id.to_wire(),
                    attempt_id=entry.attempt_id,
                    pod_name=pod_name,
                    node_name=pod.get("spec", {}).get("nodeName", "") or "",
                )
            if event_log is not None:
                node = nodes_by_name.get(pod.get("spec", {}).get("nodeName", ""))
                event_log.observe(entry, _pod_event(pod, workload, node))

        periodic_profiler = self._ensure_periodic_profiler()
        if periodic_profiler is not None:
            periodic_profiler.set_pods(profile_targets)
        if event_log is not None:
            event_log.retain(set(running))
        for stale_entry in self._pod_unresolved_counts.keys() - set(running):
            del self._pod_unresolved_counts[stale_entry]
        for stale_entry in self._disruption_reasons.keys() - set(running):
            del self._disruption_reasons[stale_entry]

        return updates
