# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only CoreWeave k8s control-plane state, as flat JSON rows.

One K8sSource per cluster speaks to the public CKS API server with plain httpx
GETs and the CW read-role bearer token — no kubernetes client. K8sFleet fans a
query out across every cluster and stamps a ``cluster`` column, so one response
covers the fleet.

The pod-level scans (crashloops, pending, workload allocations, termination
candidates) cover every namespace except the provider-managed prefixes in
PROVIDER_NAMESPACE_PREFIXES: CoreWeave's per-node daemons are thousands of
pods of someone else's infrastructure. Workload pod counts in our namespaces
grow with the Iris fleet.

Failure semantics: a cluster that cannot be queried becomes labeled rows inside
the aggregate response — never an empty result — so healthy clusters keep
rendering and alert rules keep one row per cluster. Errors are classified
(auth / network / timeout / http) so a revoked token reads differently from a
dead API server. On the alert routes every numeric falls back to zero for an
unreachable cluster: for the crashloop and degraded rules zero means "no
evidence, no page" (the unreachable rule pages instead), while for
webhook_ready zero means "no ready endpoints", so unreachability also fires the
webhook rule — deliberate, because unknown admission state is exactly the
failure class it watches.
"""

import json
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import TypeVar

import httpx
from config import (
    PROVIDER_NAMESPACE_PREFIXES,
    WATCHED_COMPONENTS,
    WATCHED_WEBHOOKS,
    K8sClusterTarget,
    WatchedComponent,
    WatchedWebhook,
)
from finelog_health import FinelogHealth, FinelogRole

logger = logging.getLogger(__name__)

_LIST_PAGE = 500
_MAX_LIST_PAGES = 10
_MAX_RETRY_AFTER = 3.0
# Warning events returned per cluster, most recent first.
_EVENT_LIMIT = 100
_EVENT_MESSAGE_LIMIT = 200

# A pod is a stuck-termination candidate only after its API deletion deadline has
# been expired for this long. Grafana holds the alert for another five minutes.
STUCK_TERMINATION_OVERDUE_SECONDS = 120

_GPU_RESOURCE = "nvidia.com/gpu"
_IRIS_TASK_ID_ENV = "IRIS_TASK_ID"
_IRIS_TASK_RESOURCES_ENV = "IRIS_TASK_RESOURCES"
_IRIS_MANAGED_LABEL = "iris.managed"
_IRIS_JOB_ID_LABEL = "iris.job_id"
_IRIS_TASK_ID_ANNOTATION = "iris.task_id"
_IRIS_TASK_CONTAINER = "task"
_TERMINAL_POD_PHASES = frozenset(("Succeeded", "Failed"))
_FINELOG_CONTAINER = "finelog"
_FINELOG_FORWARDING_ENV = "FINELOG_FORWARDING"
_FINELOG_FALLBACK_SERVER = "finelog-mirror"

# CoreWeave node inventory and physical-topology labels exposed to Grafana.
_RACK_LABEL = "node.coreweave.cloud/rack"
_RACK_NAME_LABEL = "ds.coreweave.com/physical-topology.rack-name"
_INSTANCE_TYPE_LABEL = "node.kubernetes.io/instance-type"
_NODE_POOL_LABEL = "compute.coreweave.com/node-pool"
_COMPUTE_CLASS_LABEL = "compute.coreweave.com/compute-class"
_GPU_MODEL_LABEL = "gpu.nvidia.com/model"
_RACK_SLOT_LABEL = "node.coreweave.cloud/slot"
_NODE_STATE_LABEL = "node.coreweave.cloud/state"
_IB_FABRIC_LABEL = "ib.coreweave.cloud/fabric"
_IB_SPEED_LABEL = "ib.coreweave.cloud/speed.current"
_GPU_DRIVER_LABEL = "gpu.coreweave.cloud/driver-version"
_CORDON_REASON_ANNOTATION = "node.coreweave.cloud/cordonReason"
_KERNEL_DEADLOCK_CONDITION = "KernelDeadlock"
_PENDING_PHASE_CONDITION = "PendingPhaseState"
_NODE_POOLS_PATH = "/apis/compute.coreweave.com/v1alpha1/nodepools"
_NODE_POOL_VALIDATED_CONDITION = "Validated"
_NODE_POOL_AT_TARGET_CONDITION = "AtTarget"
_NODE_POOL_CAPACITY_CONDITION = "Capacity"
_NODE_POOL_QUOTA_CONDITION = "Quota"
_NODE_POOL_RECONFIGURATION_CONDITION = "NodeReconfigurationRequired"
_NODE_POOL_PROBLEM_CONDITIONS = (
    (_NODE_POOL_VALIDATED_CONDITION, True),
    (_NODE_POOL_CAPACITY_CONDITION, True),
    (_NODE_POOL_QUOTA_CONDITION, True),
    (_NODE_POOL_RECONFIGURATION_CONDITION, False),
)

# gpu_racks' tray/rack concept — many nodes sharing one liquid-cooled rack, with a
# fleet-wide expected tray count — is specific to GB200 NVL72. Other instance types
# (e.g. gd-8xh100ib-i128, a standalone 8-GPU H100 server) get their own CoreWeave
# rack label too, but mostly 1 node per rack: cw-us-east-02a has 29 racks, 26 of them
# with exactly one node. Grouping those in made every one read as "1 of 18 trays" and
# fired the below-16 alert on hardware the threshold was never about.
_GB200_INSTANCE_TYPE_SUBSTRING = "gb200"

# Container waiting reasons the crashloop rows report.
BACKOFF_REASONS = ("CrashLoopBackOff", "ImagePullBackOff")

# An image built for the wrong CPU architecture fails at exec, not at pull, and the
# kubelet records no distinct reason for it. The runtime's "exec format error" goes to
# the container log, which reaches the termination record only under
# terminationMessagePolicy: FallbackToLogsOnError. Verified on cw-us-east-08a by running
# an amd64 image on an arm64 node under both policies: File left message empty, the
# fallback policy recorded "exec /bin/echo: exec format error".
#
# So a recorded message decides the match (EVIDENCE_MESSAGE — unambiguous): other exec
# failures, such as "argument list too long", share the exit code and runtime but name
# their own cause. Without a message the scan falls back to the runtime signature of exit
# 255, reason Error, and a sub-second runtime (EVIDENCE_SIGNATURE). The fallback is
# indirect: any program exiting 255 immediately matches, so such a row means "a container
# died the way an arch mismatch dies", not proof about the image. Measured against
# cw-us-east-08a the signature matched 0 of 11182 container statuses across all 208 nodes,
# and it matches the 2026-07-29 incident record. Iris sets the fallback policy on
# stage-workdir and task, so new failures there carry the message; other workloads keep
# the default and the signature.
EXEC_FORMAT_EXIT_CODE = 255
EXEC_FORMAT_MAX_RUNTIME_SECONDS = 1
_EXEC_FORMAT_REASON = "Error"
_EXEC_FORMAT_MESSAGE = "exec format error"

# Which of the two tests matched, reported per row so an operator can tell a proven
# mismatch from a lookalike without re-deriving it.
EVIDENCE_MESSAGE = "message"
EVIDENCE_SIGNATURE = "signature"

# How far back a terminated container still counts as evidence. Failed pods linger
# until garbage collection, so without a window one morning's bad image would keep
# the alert firing for as long as its pods survive.
ARCH_MISMATCH_LOOKBACK_SECONDS = 3600

# Crashloop scope labels: pods of a watched component vs everything else. The alert
# rules filter on these values (the crashloops rule pages only on SCOPE_CONTROL_PLANE).
SCOPE_CONTROL_PLANE = "control-plane"
SCOPE_WORKLOAD = "workload"


def _deployment_has_container(deployment: dict, container_name: str) -> bool:
    return _deployment_container(deployment, container_name) is not None


def _deployment_container(deployment: dict, container_name: str) -> dict | None:
    pod_spec = ((deployment.get("spec") or {}).get("template") or {}).get("spec") or {}
    return next(
        (container for container in pod_spec.get("containers") or [] if container.get("name") == container_name),
        None,
    )


def _finelog_forwards(deployment: dict) -> bool:
    container = _deployment_container(deployment, _FINELOG_CONTAINER) or {}
    return any(env.get("name") == _FINELOG_FORWARDING_ENV for env in container.get("env") or [])


class K8sErrorClass(StrEnum):
    """Why a cluster query failed, coarse enough to be an alert label."""

    AUTH = "auth"  # 401/403: token missing, revoked, or under-privileged
    NETWORK = "network"  # connect/TLS failure
    TIMEOUT = "timeout"
    HTTP = "http"  # any other non-200


class TerminationClass(StrEnum):
    """Operator action implied by an overdue terminating pod."""

    INVALID_TIMESTAMP = "invalid_timestamp"
    FINALIZER = "finalizer"
    TERMINAL = "terminal"
    UNBOUND = "unbound"
    NODE_CLEANUP = "node_cleanup"


@dataclass(frozen=True)
class WorkloadAllocation:
    """Current placement and resource request for one Iris task pod."""

    namespace: str
    pod: str
    node: str
    job: str
    task: str
    phase: str
    ready: bool
    priority_class: str
    age_seconds: int
    cpu_request_millicores: int
    memory_request_bytes: int
    gpu_request_count: int
    gpu_variant: str


@dataclass(frozen=True)
class TerminatingPod:
    """A pod termination record that requires operator visibility."""

    cluster: str
    namespace: str
    pod: str
    node: str
    phase: str
    deletion_timestamp: str
    deletion_grace_seconds: int | None
    overdue_seconds: int | None
    gpu_count: int
    task_attempt: str
    task_label: str
    job_label: str
    priority_class: str
    finalizers: str
    classification: TerminationClass


@dataclass(frozen=True)
class TerminatingPodError:
    """A cluster query failure returned beside healthy clusters' pod records."""

    cluster: str
    error_class: str
    error: str


TerminatingPodResult = TerminatingPod | TerminatingPodError


@dataclass(frozen=True)
class FinelogPod:
    """Runtime and provisioning details for one Kubernetes finelog pod."""

    cluster: str
    namespace: str
    deployment: str
    pod: str
    node: str
    phase: str
    ready: bool
    restarts: int
    last_exit_code: int | None
    last_exit_reason: str
    image: str
    cpu_request: str
    cpu_limit: str
    memory_request: str
    memory_limit: str
    startup_probe: bool
    readiness_probe: bool
    liveness_probe: bool
    pvc: str
    storage_class: str
    storage_capacity: str


@dataclass(frozen=True)
class FinelogPodError:
    """A cluster query failure returned beside healthy finelog pod records."""

    cluster: str
    error_class: str
    error: str


FinelogPodResult = FinelogPod | FinelogPodError
_Row = TypeVar("_Row")


class K8sError(Exception):
    """A per-cluster query failure, carrying its class for error rows."""

    def __init__(self, error_class: K8sErrorClass, message: str) -> None:
        self.error_class = error_class
        super().__init__(message)


def _age_seconds(timestamp: str | None) -> int | None:
    if not timestamp:
        return None
    created = datetime.fromisoformat(timestamp)
    return max(int((datetime.now(UTC) - created).total_seconds()), 0)


def _age_seconds_or_none(timestamp: str | None) -> int | None:
    """Seconds since an API timestamp, or None when it is missing or malformed."""
    try:
        return _age_seconds(timestamp)
    except (TypeError, ValueError):
        return None


def _epoch_ms(timestamp: str | None) -> int | None:
    if not timestamp:
        return None
    return round(datetime.fromisoformat(timestamp).timestamp() * 1000)


def _retry_after(response: httpx.Response) -> float:
    try:
        return min(float(response.headers.get("retry-after", "1")), _MAX_RETRY_AFTER)
    except ValueError:
        return 1.0


class K8sSource:
    """A query handle for one cluster's k8s API server.

    Every method raises K8sError on failure; K8sFleet turns that into labeled
    rows. Rows carry no cluster column — the fleet stamps it.
    """

    def __init__(self, target: K8sClusterTarget, *, token: str | None, timeout: float) -> None:
        self._target = target
        self._token = token
        headers = {"authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(base_url=target.api_server, timeout=timeout, headers=headers)

    @property
    def target(self) -> K8sClusterTarget:
        return self._target

    def _get(self, path: str, params: dict | None = None, *, none_on_404: bool = False) -> dict | None:
        """GET one API path as JSON, retrying a 429 once after its Retry-After."""
        if self._token is None:
            raise K8sError(K8sErrorClass.AUTH, "CW_READ_TOKEN is not set")
        for attempt in (1, 2):
            try:
                response = self._client.get(path, params=params)
            except httpx.TimeoutException as err:
                raise K8sError(K8sErrorClass.TIMEOUT, f"{path}: {type(err).__name__}") from err
            except httpx.TransportError as err:
                # httpcore may include the rejected Authorization header in protocol
                # errors, so never copy a transport exception's text into logs.
                raise K8sError(K8sErrorClass.NETWORK, f"{path}: {type(err).__name__}") from err
            if response.status_code == 429 and attempt == 1:
                time.sleep(_retry_after(response))
                continue
            if response.status_code == 404 and none_on_404:
                return None
            if response.status_code in (401, 403):
                raise K8sError(K8sErrorClass.AUTH, f"{path}: HTTP {response.status_code}")
            if response.status_code != 200:
                raise K8sError(K8sErrorClass.HTTP, f"{path}: HTTP {response.status_code}")
            try:
                return response.json()
            except json.JSONDecodeError as err:
                raise K8sError(K8sErrorClass.HTTP, f"{path}: invalid JSON at position {err.pos}") from None
        raise AssertionError("unreachable")

    def _list(self, path: str, params: dict | None = None) -> list[dict]:
        return list(self._iter_list(path, params))

    def _iter_list(self, path: str, params: dict | None = None) -> Iterator[dict]:
        """Yield resource dictionaries while retaining only the current LIST page."""
        params = dict(params or {})
        params["limit"] = _LIST_PAGE
        for _ in range(_MAX_LIST_PAGES):
            page = self._get(path, params)
            assert page is not None
            yield from page.get("items", [])
            cont = (page.get("metadata") or {}).get("continue")
            del page
            if not cont:
                return
            params["continue"] = cont
        logger.warning("%s: %s pagination stopped after %d pages", self._target.name, path, _MAX_LIST_PAGES)

    def probe(self) -> int:
        """Round-trip /version (cheap, still authenticated) and return the latency in ms."""
        started = time.monotonic()
        self._get("/version")
        return round((time.monotonic() - started) * 1000)

    def _deployment(self, component: WatchedComponent) -> dict | None:
        path = f"/apis/apps/v1/namespaces/{component.namespace}/deployments/{component.deployment}"
        return self._get(path, none_on_404=True)

    def _deployment_pods(self, namespace: str, deployment: dict) -> list[dict]:
        match_labels = ((deployment.get("spec") or {}).get("selector") or {}).get("matchLabels") or {}
        if not match_labels:
            return []
        selector = ",".join(f"{key}={value}" for key, value in sorted(match_labels.items()))
        return self._list(f"/api/v1/namespaces/{namespace}/pods", {"labelSelector": selector})

    def component_status(self, component: WatchedComponent) -> dict:
        """Ready/desired replicas plus restart and waiting state from the pods behind one Deployment.

        A missing Deployment reports desired=1, ready=0 with waiting_reason=Missing, so
        a deleted control-plane component reads as degraded rather than healthy.
        """
        deployment = self._deployment(component)
        if deployment is None:
            return {
                "kind": "component",
                "component": component.key,
                "ready": 0,
                "desired": 1,
                "restarts": 0,
                "waiting_reason": "Missing",
            }
        desired = (deployment.get("spec") or {}).get("replicas")
        desired = 1 if desired is None else desired
        ready = (deployment.get("status") or {}).get("readyReplicas") or 0
        restarts = 0
        waiting_reason = ""
        for pod in self._deployment_pods(component.namespace, deployment):
            for status in _container_statuses(pod):
                restarts += status.get("restartCount") or 0
                reason = ((status.get("state") or {}).get("waiting") or {}).get("reason")
                if reason and not waiting_reason:
                    waiting_reason = reason
        return {
            "kind": "component",
            "component": component.key,
            "ready": ready,
            "desired": desired,
            "restarts": restarts,
            "waiting_reason": waiting_reason,
        }

    def webhook_ready_endpoints(self, webhook: WatchedWebhook) -> int:
        """Count ready endpoints across the service's EndpointSlices (nil ready counts as ready)."""
        slices = self._list(
            f"/apis/discovery.k8s.io/v1/namespaces/{webhook.namespace}/endpointslices",
            {"labelSelector": f"kubernetes.io/service-name={webhook.service}"},
        )
        ready = 0
        for slice_ in slices:
            for endpoint in slice_.get("endpoints") or []:
                if (endpoint.get("conditions") or {}).get("ready") is not False:
                    ready += 1
        return ready

    def control_plane(self) -> list[dict]:
        """One row per watched component, then one per watched webhook service."""
        rows = [self.component_status(component) for component in WATCHED_COMPONENTS]
        for webhook in WATCHED_WEBHOOKS:
            rows.append(
                {
                    "kind": "webhook",
                    "component": webhook.key,
                    "ready_endpoints": self.webhook_ready_endpoints(webhook),
                }
            )
        return rows

    def finelog_health(self) -> FinelogHealth:
        """Report the mirror's HTTP-probe readiness from its Deployment status."""
        # Name and namespace belong to finelog's deploy config, which is not in this
        # image; discover by the stable container name instead of mirroring config.
        # The mirror is the finelog Deployment that forwards to the hub. The hub on
        # cw-us-east-02a has the same container name but no forwarding config.
        deployments = [deployment for deployment in self._finelog_deployments() if _finelog_forwards(deployment)]
        if len(deployments) != 1:
            return FinelogHealth(
                cluster=self._target.name,
                server=_FINELOG_FALLBACK_SERVER,
                role=FinelogRole.MIRROR,
                responsive=False,
                ready=0,
                desired=1,
                latency_ms=None,
                error_class="discovery",
                error=f"expected one forwarding finelog Deployment, found {len(deployments)}",
            )
        deployment = deployments[0]
        server = (deployment.get("metadata") or {}).get("name") or _FINELOG_FALLBACK_SERVER
        desired = (deployment.get("spec") or {}).get("replicas", 1)
        ready = (deployment.get("status") or {}).get("readyReplicas") or 0
        responsive = desired > 0 and ready >= desired
        return FinelogHealth(
            cluster=self._target.name,
            server=server,
            role=FinelogRole.MIRROR,
            responsive=responsive,
            ready=ready,
            desired=desired,
            latency_ms=None,
            error_class="" if responsive else "readiness",
            error="" if responsive else "HTTP /health probe is not Ready",
        )

    def _finelog_deployments(self) -> list[dict]:
        return [
            deployment
            for deployment in self._list("/apis/apps/v1/deployments")
            if _deployment_has_container(deployment, _FINELOG_CONTAINER)
        ]

    def finelog_pods(self) -> list[FinelogPod]:
        """Report each finelog Deployment, including a Missing row when it has no pod."""
        rows: list[FinelogPod] = []
        for deployment in self._finelog_deployments():
            metadata = deployment.get("metadata") or {}
            namespace = metadata.get("namespace") or "default"
            deployment_name = metadata.get("name") or _FINELOG_FALLBACK_SERVER
            pod_spec = ((deployment.get("spec") or {}).get("template") or {}).get("spec") or {}
            container = _deployment_container(deployment, _FINELOG_CONTAINER) or {}
            resources = container.get("resources") or {}
            requests = resources.get("requests") or {}
            limits = resources.get("limits") or {}
            pvc_name = next(
                (
                    (volume.get("persistentVolumeClaim") or {}).get("claimName")
                    for volume in pod_spec.get("volumes") or []
                    if (volume.get("persistentVolumeClaim") or {}).get("claimName")
                ),
                "",
            )
            pvc = None
            if pvc_name:
                pvc = self._get(
                    f"/api/v1/namespaces/{namespace}/persistentvolumeclaims/{pvc_name}",
                    none_on_404=True,
                )
            pvc_spec = (pvc or {}).get("spec") or {}
            pvc_status = (pvc or {}).get("status") or {}
            storage_capacity = (pvc_status.get("capacity") or {}).get("storage")
            if storage_capacity is None:
                storage_capacity = ((pvc_spec.get("resources") or {}).get("requests") or {}).get("storage", "")

            pods = self._deployment_pods(namespace, deployment)
            if not pods:
                pods = [{"metadata": {}, "spec": {}, "status": {}}]
            for pod in pods:
                pod_metadata = pod.get("metadata") or {}
                runtime_spec = pod.get("spec") or {}
                status = pod.get("status") or {}
                container_status = next(
                    (item for item in status.get("containerStatuses") or [] if item.get("name") == _FINELOG_CONTAINER),
                    {},
                )
                last_terminated = (container_status.get("lastState") or {}).get("terminated") or {}
                rows.append(
                    FinelogPod(
                        cluster=self._target.name,
                        namespace=namespace,
                        deployment=deployment_name,
                        pod=pod_metadata.get("name") or "",
                        node=runtime_spec.get("nodeName") or "",
                        phase=status.get("phase") or "Missing",
                        ready=bool(container_status.get("ready")),
                        restarts=container_status.get("restartCount") or 0,
                        last_exit_code=last_terminated.get("exitCode"),
                        last_exit_reason=last_terminated.get("reason") or "",
                        image=container.get("image") or "",
                        cpu_request=str(requests.get("cpu", "")),
                        cpu_limit=str(limits.get("cpu", "")),
                        memory_request=str(requests.get("memory", "")),
                        memory_limit=str(limits.get("memory", "")),
                        startup_probe=bool(container.get("startupProbe")),
                        readiness_probe=bool(container.get("readinessProbe")),
                        liveness_probe=bool(container.get("livenessProbe")),
                        pvc=pvc_name,
                        storage_class=pvc_spec.get("storageClassName") or "",
                        storage_capacity=str(storage_capacity),
                    )
                )
        return rows

    def _scanned_namespaces(self) -> list[str]:
        """Namespaces the pod scans cover: everything not provider-managed by prefix."""
        namespaces = self._list("/api/v1/namespaces")
        names = [(ns.get("metadata") or {}).get("name") or "" for ns in namespaces]
        return [name for name in names if name and not name.startswith(PROVIDER_NAMESPACE_PREFIXES)]

    def _scan_pods(self, field_selector: str | None, *, label_selector: str | None = None) -> Iterator[dict]:
        params = {}
        if field_selector:
            params["fieldSelector"] = field_selector
        if label_selector:
            params["labelSelector"] = label_selector
        for namespace in self._scanned_namespaces():
            yield from self._iter_list(f"/api/v1/namespaces/{namespace}/pods", params)

    def crashloops(self) -> list[dict]:
        """One row per container sitting in a backoff waiting state, across the scanned namespaces."""
        pods = self._scan_pods("status.phase!=Succeeded,status.phase!=Failed")
        rows = []
        for pod in pods:
            for status in _container_statuses(pod):
                reason = ((status.get("state") or {}).get("waiting") or {}).get("reason")
                if reason not in BACKOFF_REASONS:
                    continue
                metadata = pod.get("metadata") or {}
                rows.append(
                    {
                        "namespace": metadata.get("namespace"),
                        "pod": metadata.get("name"),
                        "container": status.get("name"),
                        "reason": reason,
                        "restarts": status.get("restartCount") or 0,
                        "scope": _pod_scope(metadata, WATCHED_COMPONENTS),
                    }
                )
        return rows

    def control_plane_crashloop_count(self) -> int:
        """Count backoff containers only in the watched deployments."""
        count = 0
        for component in WATCHED_COMPONENTS:
            deployment = self._deployment(component)
            if deployment is None:
                continue
            for pod in self._deployment_pods(component.namespace, deployment):
                count += sum(
                    ((status.get("state") or {}).get("waiting") or {}).get("reason") in BACKOFF_REASONS
                    for status in _container_statuses(pod)
                )
        return count

    def pending(self) -> list[dict]:
        """One row per Pending pod in the scanned namespaces, split into scheduling_gated vs pending, oldest first."""
        pods = self._scan_pods("status.phase=Pending")
        rows = []
        for pod in pods:
            metadata = pod.get("metadata") or {}
            scheduled = _pod_condition(pod, "PodScheduled")
            gated = bool((pod.get("spec") or {}).get("schedulingGates")) or scheduled.get("reason") == "SchedulingGated"
            rows.append(
                {
                    "namespace": metadata.get("namespace"),
                    "pod": metadata.get("name"),
                    "state": "scheduling_gated" if gated else "pending",
                    "reason": scheduled.get("reason") or "",
                    "age_seconds": _age_seconds(metadata.get("creationTimestamp")),
                }
            )
        rows.sort(key=lambda row: row["age_seconds"] or 0, reverse=True)
        return rows

    def workload_allocations(self) -> list[WorkloadAllocation]:
        """Live Iris task placement and requested resources, one row per pod."""
        rows: list[WorkloadAllocation] = []
        for pod in self._scan_pods(
            "status.phase!=Succeeded,status.phase!=Failed", label_selector=f"{_IRIS_MANAGED_LABEL}=true"
        ):
            metadata = pod.get("metadata") or {}
            labels = metadata.get("labels") or {}
            if labels.get(_IRIS_MANAGED_LABEL) != "true":
                continue
            status = pod.get("status") or {}
            phase = status.get("phase") or ""
            if phase in _TERMINAL_POD_PHASES:
                continue
            task = (metadata.get("annotations") or {}).get(_IRIS_TASK_ID_ANNOTATION) or _iris_task_attempt(pod)
            if not task:
                continue
            resources = _iris_task_resources(pod)
            gpu = (resources.get("device") or {}).get("gpu") or {}
            spec = pod.get("spec") or {}
            rows.append(
                WorkloadAllocation(
                    namespace=metadata.get("namespace") or "",
                    pod=metadata.get("name") or "",
                    node=spec.get("nodeName") or "",
                    job=_root_job_id(task, labels.get(_IRIS_JOB_ID_LABEL) or ""),
                    task=task,
                    phase=phase,
                    ready=_pod_condition(pod, "Ready").get("status") == "True",
                    priority_class=spec.get("priorityClassName") or "",
                    age_seconds=_age_seconds(metadata.get("creationTimestamp")) or 0,
                    cpu_request_millicores=int(resources.get("cpu_millicores") or 0),
                    memory_request_bytes=int(resources.get("memory_bytes") or 0),
                    gpu_request_count=int(gpu.get("count") or 0),
                    gpu_variant=gpu.get("variant") or "",
                )
            )
        return sorted(rows, key=lambda row: (row.node, row.job, row.task))

    def node_architectures(self) -> dict[str, str]:
        architectures = {}
        for node in self._list("/api/v1/nodes"):
            name = (node.get("metadata") or {}).get("name")
            if not name:
                continue
            architectures[name] = ((node.get("status") or {}).get("nodeInfo") or {}).get("architecture") or ""
        return architectures

    def arch_mismatch_containers(self) -> list[dict]:
        """One row per container matching the exec-format signature, most recent first."""
        architectures = self.node_architectures()
        rows = []
        for pod in self._scan_pods(None):
            metadata = pod.get("metadata") or {}
            node_name = (pod.get("spec") or {}).get("nodeName") or ""
            node_arch = architectures.get(node_name, "")
            if not node_arch:
                continue
            for status in _container_statuses(pod):
                match = _exec_format_termination(status)
                if match is None:
                    continue
                terminated, evidence = match
                age = _age_seconds_or_none(terminated.get("finishedAt"))
                if age is None or age > ARCH_MISMATCH_LOOKBACK_SECONDS:
                    continue
                rows.append(
                    {
                        "namespace": metadata.get("namespace") or "",
                        "pod": metadata.get("name") or "",
                        "container": status.get("name") or "",
                        "node": node_name,
                        "node_arch": node_arch,
                        "image": status.get("image") or "",
                        "image_id": status.get("imageID") or "",
                        "evidence": evidence,
                        "exit_code": terminated.get("exitCode"),
                        "finished_at": _epoch_ms(terminated.get("finishedAt")),
                        "age_seconds": age,
                    }
                )
        rows.sort(key=lambda row: row["age_seconds"])
        return rows

    def termination_candidates(self) -> list[TerminatingPod]:
        """Return overdue terminating pods and invalid deletion timestamps.

        Raises:
            ValueError: A candidate has a malformed GPU resource quantity.
        """
        rows = []
        for pod in self._scan_pods(None):
            metadata = pod.get("metadata") or {}
            deletion_timestamp = metadata.get("deletionTimestamp")
            if not deletion_timestamp:
                continue
            overdue_seconds = _age_seconds_or_none(deletion_timestamp)
            if overdue_seconds is not None and overdue_seconds < STUCK_TERMINATION_OVERDUE_SECONDS:
                continue
            spec = pod.get("spec") or {}
            status = pod.get("status") or {}
            labels = metadata.get("labels") or {}
            finalizers = sorted(metadata.get("finalizers") or [])
            rows.append(
                TerminatingPod(
                    cluster=self._target.name,
                    namespace=metadata.get("namespace") or "",
                    pod=metadata.get("name") or "",
                    node=spec.get("nodeName") or "",
                    phase=status.get("phase") or "",
                    deletion_timestamp=deletion_timestamp,
                    deletion_grace_seconds=metadata.get("deletionGracePeriodSeconds"),
                    overdue_seconds=overdue_seconds,
                    gpu_count=_pod_gpu_count(pod),
                    task_attempt=_iris_task_attempt(pod),
                    task_label=labels.get("iris.task_id") or "",
                    job_label=labels.get(_IRIS_JOB_ID_LABEL) or "",
                    priority_class=spec.get("priorityClassName") or "",
                    finalizers=",".join(finalizers),
                    classification=_termination_class(pod, overdue_seconds),
                )
            )
        rows.sort(key=lambda row: row.overdue_seconds if row.overdue_seconds is not None else -1, reverse=True)
        return rows

    def kueue(self) -> list[dict]:
        """Unadmitted, unfinished Kueue Workloads aggregated per local queue."""
        workloads = self._list("/apis/kueue.x-k8s.io/v1beta2/workloads")
        queues: dict[str, dict] = {}
        for workload in workloads:
            conditions = {c.get("type"): c.get("status") for c in (workload.get("status") or {}).get("conditions") or []}
            if conditions.get("Admitted") == "True" or conditions.get("Finished") == "True":
                continue
            queue = (workload.get("spec") or {}).get("queueName") or "unknown"
            age = _age_seconds((workload.get("metadata") or {}).get("creationTimestamp")) or 0
            bucket = queues.setdefault(queue, {"queue": queue, "unadmitted": 0, "oldest_age_seconds": 0})
            bucket["unadmitted"] += 1
            bucket["oldest_age_seconds"] = max(bucket["oldest_age_seconds"], age)
        return [queues[queue] for queue in sorted(queues)]

    def warning_events(self) -> list[dict]:
        """The most recent Warning events, newest first."""
        events = self._list("/api/v1/events", {"fieldSelector": "type=Warning"})
        rows = []
        for event in events:
            involved = event.get("involvedObject") or {}
            last_seen = (
                event.get("lastTimestamp")
                or event.get("eventTime")
                or (event.get("metadata") or {}).get("creationTimestamp")
            )
            rows.append(
                {
                    "namespace": involved.get("namespace"),
                    "object": f"{involved.get('kind', '?')}/{involved.get('name', '?')}",
                    "reason": event.get("reason"),
                    "message": (event.get("message") or "")[:_EVENT_MESSAGE_LIMIT],
                    "count": event.get("count") or 1,
                    "last_seen": _epoch_ms(last_seen),
                }
            )
        rows.sort(key=lambda row: row["last_seen"] or 0, reverse=True)
        return rows[:_EVENT_LIMIT]

    def nodes(self) -> list[dict]:
        """Node inventory, topology, readiness, and CoreWeave lifecycle state."""
        rows = []
        for node in self._list("/api/v1/nodes"):
            metadata = node.get("metadata") or {}
            annotations = metadata.get("annotations") or {}
            labels = metadata.get("labels") or {}
            allocatable = (node.get("status") or {}).get("allocatable") or {}
            conditions = {
                condition.get("type"): condition
                for condition in (node.get("status") or {}).get("conditions") or []
                if condition.get("type")
            }
            deadlock = conditions.get(_KERNEL_DEADLOCK_CONDITION) or {}
            pending_phase = conditions.get(_PENDING_PHASE_CONDITION) or {}
            rows.append(
                {
                    "node": metadata.get("name", ""),
                    "instance_type": labels.get(_INSTANCE_TYPE_LABEL, ""),
                    "node_pool": labels.get(_NODE_POOL_LABEL, ""),
                    "compute_class": labels.get(_COMPUTE_CLASS_LABEL, ""),
                    "gpu_model": labels.get(_GPU_MODEL_LABEL, ""),
                    "gpu_capacity": _node_gpu_capacity(node),
                    "cpu_allocatable": allocatable.get("cpu", ""),
                    "memory_allocatable": allocatable.get("memory", ""),
                    "gpu_allocatable": _node_gpu_allocatable(node),
                    "rack": labels.get(_RACK_LABEL, ""),
                    "rack_name": labels.get(_RACK_NAME_LABEL, ""),
                    "rack_slot": labels.get(_RACK_SLOT_LABEL, ""),
                    "node_state": labels.get(_NODE_STATE_LABEL, ""),
                    "ib_fabric": labels.get(_IB_FABRIC_LABEL, ""),
                    "ib_speed": labels.get(_IB_SPEED_LABEL, ""),
                    "gpu_driver": labels.get(_GPU_DRIVER_LABEL, ""),
                    "ready": _node_ready(node),
                    "unschedulable": bool((node.get("spec") or {}).get("unschedulable")),
                    "cordon_reason": annotations.get(_CORDON_REASON_ANNOTATION, ""),
                    "kernel_deadlock": deadlock.get("status") == "True",
                    "deadlock_reason": deadlock.get("reason", ""),
                    "deadlock_message": deadlock.get("message", ""),
                    "pending_phase": pending_phase.get("reason", "") if pending_phase.get("status") == "True" else "",
                }
            )
        return sorted(rows, key=lambda row: row["node"])

    def node_pools(self) -> list[dict]:
        """CoreWeave NodePool capacity, autoscaling policy, and conditions."""
        rows = []
        for pool in self._list(_NODE_POOLS_PATH):
            metadata = pool.get("metadata") or {}
            spec = pool.get("spec") or {}
            status = pool.get("status") or {}
            conditions = {
                condition.get("type"): condition for condition in status.get("conditions") or [] if condition.get("type")
            }
            active_conditions = {name for name, condition in conditions.items() if condition.get("status") == "True"}

            target_nodes = status.get("targetNodes")
            if target_nodes is None:
                target_nodes = spec.get("targetNodes") or 0
            current_nodes = status.get("currentNodes") or 0
            at_target = _NODE_POOL_AT_TARGET_CONDITION in active_conditions
            problem_reasons = []
            for name, expected in _NODE_POOL_PROBLEM_CONDITIONS:
                condition = conditions.get(name) or {}
                if (name in active_conditions) != expected:
                    problem_reasons.append(f"{name}: {condition.get('reason') or 'Unknown'}")
            rows.append(
                {
                    "node_pool": metadata.get("name", ""),
                    "instance_type": spec.get("instanceType", ""),
                    "compute_class": spec.get("computeClass", ""),
                    "autoscaling": bool(spec.get("autoscaling")),
                    "scale_down_strategy": (spec.get("lifecycle") or {}).get("scaleDownStrategy", ""),
                    "min_nodes": spec.get("minNodes") or 0,
                    "max_nodes": spec.get("maxNodes") or 0,
                    "target_nodes": target_nodes,
                    "current_nodes": current_nodes,
                    "in_progress_nodes": status.get("inProgress") or 0,
                    "queued_nodes": status.get("queuedNodes") or 0,
                    "prefill_nodes": status.get("prefillNodes") or 0,
                    "missing_nodes": max(target_nodes - current_nodes, 0),
                    "off_target": int(not at_target),
                    "validated": _NODE_POOL_VALIDATED_CONDITION in active_conditions,
                    "at_target": at_target,
                    "capacity_available": _NODE_POOL_CAPACITY_CONDITION in active_conditions,
                    "under_quota": _NODE_POOL_QUOTA_CONDITION in active_conditions,
                    "reconfiguration_required": _NODE_POOL_RECONFIGURATION_CONDITION in active_conditions,
                    "problems": "; ".join(problem_reasons),
                }
            )
        return sorted(rows, key=lambda row: row["node_pool"])

    def gpu_racks(self) -> list[dict]:
        """One row per physical rack of GB200 nodes: trays registered vs. Ready.

        Scoped to GB200 NVL72 instance types (see _GB200_INSTANCE_TYPE_SUBSTRING):
        other GPU instance types carry a CoreWeave rack label too, but with a
        different physical-rack topology the 16/18-tray expectation doesn't apply to.

        Raises:
            ValueError: A node has a malformed nvidia.com/gpu capacity quantity.
        """
        racks: dict[str, dict] = {}
        for node in self._list("/api/v1/nodes"):
            if _node_gpu_capacity(node) <= 0:
                continue
            labels = (node.get("metadata") or {}).get("labels") or {}
            instance_type = labels.get(_INSTANCE_TYPE_LABEL, "")
            if _GB200_INSTANCE_TYPE_SUBSTRING not in instance_type:
                continue
            rack = labels.get(_RACK_LABEL)
            if rack is None:
                continue
            bucket = racks.setdefault(
                rack,
                {
                    "rack": rack,
                    "rack_name": labels.get(_RACK_NAME_LABEL, ""),
                    "instance_type": instance_type,
                    "trays_total": 0,
                    "trays_ready": 0,
                },
            )
            bucket["trays_total"] += 1
            if _node_ready(node):
                bucket["trays_ready"] += 1
        return [racks[rack] for rack in sorted(racks, key=int)]


@dataclass(frozen=True)
class Gb200Capacity:
    """Ready, schedulable GB200 GPUs per cluster and node.

    `unavailable` names the clusters whose node listing failed; their counts are unknown, not zero.
    """

    ready_gpus: dict[str, dict[str, int]]
    unavailable: frozenset[str]


def _node_gpu_capacity(node: dict) -> int:
    return _node_gpu_quantity(node, "capacity")


def _node_gpu_allocatable(node: dict) -> int:
    return _node_gpu_quantity(node, "allocatable")


def _node_gpu_quantity(node: dict, field: str) -> int:
    raw = ((node.get("status") or {}).get(field) or {}).get(_GPU_RESOURCE, 0)
    try:
        return int(raw)
    except (TypeError, ValueError) as err:
        raise ValueError(f"invalid {_GPU_RESOURCE} {field} quantity: {raw!r}") from err


def _node_ready(node: dict) -> bool:
    conditions = (node.get("status") or {}).get("conditions") or []
    return any(c.get("type") == "Ready" and c.get("status") == "True" for c in conditions)


def _container_statuses(pod: dict) -> list[dict]:
    status = pod.get("status") or {}
    return list(status.get("initContainerStatuses") or []) + list(status.get("containerStatuses") or [])


def _terminated_runtime_seconds(terminated: dict) -> float | None:
    """Wall-clock seconds the container ran, or None when either timestamp is unusable."""
    started, finished = terminated.get("startedAt"), terminated.get("finishedAt")
    if not started or not finished:
        return None
    try:
        return (datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds()
    except (TypeError, ValueError):
        return None


def _exec_format_termination(status: dict) -> tuple[dict, str] | None:
    """Return the matching termination record and which evidence matched, else None."""
    for state_key in ("state", "lastState"):
        terminated = (status.get(state_key) or {}).get("terminated") or {}
        if not terminated:
            continue
        message = terminated.get("message") or ""
        if _EXEC_FORMAT_MESSAGE in message.lower():
            return terminated, EVIDENCE_MESSAGE
        if message:
            continue
        if terminated.get("exitCode") != EXEC_FORMAT_EXIT_CODE:
            continue
        if terminated.get("reason") != _EXEC_FORMAT_REASON:
            continue
        runtime = _terminated_runtime_seconds(terminated)
        if runtime is None or runtime > EXEC_FORMAT_MAX_RUNTIME_SECONDS:
            continue
        return terminated, EVIDENCE_SIGNATURE
    return None


def _pod_condition(pod: dict, condition_type: str) -> dict:
    for condition in (pod.get("status") or {}).get("conditions") or []:
        if condition.get("type") == condition_type:
            return condition
    return {}


def _pod_scope(metadata: dict, watched_components: Sequence[WatchedComponent]) -> str:
    """SCOPE_CONTROL_PLANE if the pod belongs to a watched Deployment, else SCOPE_WORKLOAD."""
    namespace, name = metadata.get("namespace"), metadata.get("name") or ""
    for component in watched_components:
        if namespace == component.namespace and name.startswith(f"{component.deployment}-"):
            return SCOPE_CONTROL_PLANE
    return SCOPE_WORKLOAD


def _resource_gpu_count(resources: dict | None) -> int:
    resources = resources or {}
    values = []
    for field in ("requests", "limits"):
        raw = (resources.get(field) or {}).get(_GPU_RESOURCE, 0)
        try:
            values.append(int(raw))
        except (TypeError, ValueError) as err:
            raise ValueError(f"invalid {_GPU_RESOURCE} {field} quantity: {raw!r}") from err
    return max(values, default=0)


def _pod_gpu_count(pod: dict) -> int:
    """Return the effective GPU request Kubernetes uses to schedule the pod."""
    spec = pod.get("spec") or {}
    app_total = sum(_resource_gpu_count(c.get("resources")) for c in spec.get("containers") or [])
    restartable_total = 0
    init_peak = 0
    for container in spec.get("initContainers") or []:
        count = _resource_gpu_count(container.get("resources"))
        if container.get("restartPolicy") == "Always":
            restartable_total += count
        else:
            init_peak = max(init_peak, restartable_total + count)
    return max(app_total + restartable_total, init_peak)


def _iris_task_attempt(pod: dict) -> str:
    return _iris_task_environment_value(pod, _IRIS_TASK_ID_ENV)


def _iris_task_environment_value(pod: dict, variable: str) -> str:
    for container in (pod.get("spec") or {}).get("containers") or []:
        if container.get("name") != _IRIS_TASK_CONTAINER:
            continue
        for item in container.get("env") or []:
            if item.get("name") == variable:
                return item.get("value") or ""
    return ""


def _iris_task_resources(pod: dict) -> dict:
    return json.loads(_iris_task_environment_value(pod, _IRIS_TASK_RESOURCES_ENV) or "{}")


def _root_job_id(task: str, fallback: str) -> str:
    parts = task.removeprefix("/").split("/")
    if task.startswith("/") and len(parts) >= 2:
        return f"/{parts[0]}/{parts[1]}"
    return fallback or task


def _termination_class(pod: dict, overdue_seconds: int | None) -> TerminationClass:
    metadata = pod.get("metadata") or {}
    if overdue_seconds is None:
        return TerminationClass.INVALID_TIMESTAMP
    if metadata.get("finalizers"):
        return TerminationClass.FINALIZER
    status = pod.get("status") or {}
    if status.get("phase") in _TERMINAL_POD_PHASES:
        return TerminationClass.TERMINAL
    if not (pod.get("spec") or {}).get("nodeName"):
        return TerminationClass.UNBOUND
    return TerminationClass.NODE_CLEANUP


class K8sFleet:
    """Fans one query out across every cluster, one thread each, stamping ``cluster``."""

    def __init__(self, sources: Sequence[K8sSource]) -> None:
        self._sources = tuple(sources)
        self._executor = ThreadPoolExecutor(max_workers=max(len(self._sources), 1), thread_name_prefix="k8s")

    def gb200_capacity(self, nodes: list[dict]) -> Gb200Capacity:
        """Project `nodes()` rows to Ready, schedulable GB200 GPU counts for every fleet cluster."""
        ready_gpus: dict[str, dict[str, int]] = {source.target.name: {} for source in self._sources}
        unavailable: set[str] = set()
        for row in nodes:
            if "error_class" in row:
                unavailable.add(row["cluster"])
                continue
            if _GB200_INSTANCE_TYPE_SUBSTRING not in row["instance_type"]:
                continue
            if row["ready"] and not row["unschedulable"] and row["gpu_capacity"] > 0:
                ready_gpus[row["cluster"]][row["node"]] = row["gpu_capacity"]
        return Gb200Capacity(ready_gpus, frozenset(unavailable))

    def _collect(
        self,
        fn: Callable[[K8sSource], list[_Row]],
        on_error: Callable[[K8sSource, K8sError], list[_Row]],
    ) -> list[_Row]:
        futures = [(source, self._executor.submit(fn, source)) for source in self._sources]
        rows: list[_Row] = []
        for source, future in futures:
            try:
                rows.extend(future.result())
            except K8sError as err:
                logger.warning("k8s query failed for %s: %s", source.target.name, err)
                rows.extend(on_error(source, err))
        return rows

    def _fan_out(
        self,
        fn: Callable[[K8sSource], list[dict]],
        on_error: Callable[[K8sError], list[dict]],
    ) -> list[dict]:
        def stamped(source: K8sSource) -> list[dict]:
            return [{"cluster": source.target.name, **row} for row in fn(source)]

        def stamped_error(source: K8sSource, err: K8sError) -> list[dict]:
            return [{"cluster": source.target.name, **row} for row in on_error(err)]

        return self._collect(stamped, stamped_error)

    @staticmethod
    def _error_row(err: K8sError) -> list[dict]:
        return [{"error_class": str(err.error_class), "error": str(err)}]

    def control_plane(self) -> list[dict]:
        return self._fan_out(lambda s: s.control_plane(), self._error_row)

    def crashloops(self) -> list[dict]:
        return self._fan_out(lambda s: s.crashloops(), self._error_row)

    def pending(self) -> list[dict]:
        return self._fan_out(lambda s: s.pending(), self._error_row)

    def workload_allocations(self) -> list[dict]:
        return self._fan_out(lambda source: [asdict(row) for row in source.workload_allocations()], self._error_row)

    def termination_candidates(self) -> list[TerminatingPodResult]:
        return self._collect(
            lambda source: source.termination_candidates(),
            lambda source, err: [TerminatingPodError(source.target.name, str(err.error_class), str(err))],
        )

    def kueue(self) -> list[dict]:
        return self._fan_out(lambda s: s.kueue(), self._error_row)

    def warning_events(self) -> list[dict]:
        return self._fan_out(lambda s: s.warning_events(), self._error_row)

    def nodes(self) -> list[dict]:
        return self._fan_out(lambda s: s.nodes(), self._error_row)

    def node_pools(self) -> list[dict]:
        return self._fan_out(lambda s: s.node_pools(), self._error_row)

    def gpu_racks(self) -> list[dict]:
        return self._fan_out(lambda s: s.gpu_racks(), self._error_row)

    def arch_mismatch_containers(self) -> list[dict]:
        return self._fan_out(lambda s: s.arch_mismatch_containers(), self._error_row)

    def finelog_health(self) -> list[FinelogHealth]:
        """One health row per k8s finelog mirror, including API failures."""

        def on_error(source: K8sSource, err: K8sError) -> list[FinelogHealth]:
            return [
                FinelogHealth(
                    cluster=source.target.name,
                    server=_FINELOG_FALLBACK_SERVER,
                    role=FinelogRole.MIRROR,
                    responsive=False,
                    ready=0,
                    desired=1,
                    latency_ms=None,
                    error_class=str(err.error_class),
                    error=str(err),
                )
            ]

        return self._collect(
            lambda source: [source.finelog_health()],
            on_error,
        )

    def finelog_pods(self) -> list[FinelogPodResult]:
        return self._collect(
            lambda source: source.finelog_pods(),
            lambda source, err: [FinelogPodError(source.target.name, str(err.error_class), str(err))],
        )

    def alert_gpu_rack_trays(self) -> list[dict]:
        """Per rack: trays_ready as ``value``, for the below-minimum-trays alert.

        Unlike the other alert routes, an unreachable cluster contributes no rows
        here rather than an explicit safe value: we don't know its rack set to fill
        in placeholders for, and a fabricated value below the threshold would
        double-page alongside K8sClusterUnreachable, which already covers that
        failure mode. noDataState=Alerting still pages if the whole fleet drops out.
        """

        def counts(source: K8sSource) -> list[dict]:
            return [
                {"rack": row["rack"], "rack_name": row["rack_name"], "value": row["trays_ready"]}
                for row in source.gpu_racks()
            ]

        return self._fan_out(counts, lambda err: [])

    def health(self) -> list[dict]:
        """One row per cluster: reachable, error class, and API server latency."""

        def probe(source: K8sSource) -> list[dict]:
            return [{"reachable": True, "error_class": "", "error": "", "latency_ms": source.probe()}]

        def on_error(err: K8sError) -> list[dict]:
            return [{"reachable": False, "error_class": str(err.error_class), "error": str(err), "latency_ms": None}]

        return self._fan_out(probe, on_error)

    def alert_unreachable(self) -> list[dict]:
        """Per cluster: value=1 with its error class when the API server cannot be read."""

        def probe(source: K8sSource) -> list[dict]:
            source.probe()
            return [{"error_class": "none", "value": 0}]

        return self._fan_out(probe, lambda err: [{"error_class": str(err.error_class), "value": 1}])

    def alert_crashloops(self) -> list[dict]:
        """Per cluster: backoff container counts for both scopes, zero rows included."""

        def counts(source: K8sSource) -> list[dict]:
            by_scope = {SCOPE_CONTROL_PLANE: 0, SCOPE_WORKLOAD: 0}
            for row in source.crashloops():
                by_scope[row["scope"]] += 1
            return [{"scope": scope, "value": count} for scope, count in by_scope.items()]

        return self._fan_out(
            counts, lambda err: [{"scope": s, "value": 0} for s in (SCOPE_CONTROL_PLANE, SCOPE_WORKLOAD)]
        )

    def alert_control_plane_crashloops(self) -> list[dict]:
        return self._fan_out(
            lambda source: [{"scope": SCOPE_CONTROL_PLANE, "value": source.control_plane_crashloop_count()}],
            lambda _err: [{"scope": SCOPE_CONTROL_PLANE, "value": 0}],
        )

    def alert_webhook_ready(self) -> list[dict]:
        """Per cluster and watched webhook: the ready-endpoint count (0 when unreachable)."""

        def counts(source: K8sSource) -> list[dict]:
            return [{"webhook": w.key, "value": source.webhook_ready_endpoints(w)} for w in WATCHED_WEBHOOKS]

        return self._fan_out(counts, lambda err: [{"webhook": w.key, "value": 0} for w in WATCHED_WEBHOOKS])

    def alert_degraded(self) -> list[dict]:
        """Per cluster and watched component: desired minus ready replicas."""

        def gaps(source: K8sSource) -> list[dict]:
            rows = []
            for component in WATCHED_COMPONENTS:
                status = source.component_status(component)
                rows.append({"component": component.key, "value": max(status["desired"] - status["ready"], 0)})
            return rows

        def on_error(source: K8sSource, _err: K8sError) -> list[dict]:
            return [
                {"cluster": source.target.name, "component": component.key, "value": 0}
                for component in WATCHED_COMPONENTS
            ]

        return self._collect(
            lambda source: [{"cluster": source.target.name, **row} for row in gaps(source)],
            on_error,
        )

    def alert_node_deadlocks(self) -> list[dict]:
        """Per deadlocked node, with an explicit healthy row for every other cluster."""

        def deadlocks(source: K8sSource) -> list[dict]:
            rows = [
                {
                    "node": row["node"],
                    "reason": row["deadlock_reason"],
                    "value": 1,
                }
                for row in source.nodes()
                if row["kernel_deadlock"]
            ]
            return rows or [{"node": "", "reason": "", "value": 0}]

        return self._fan_out(deadlocks, lambda _err: [{"node": "", "reason": "", "value": 0}])

    def _counts_with_zero_rows(self, counts: dict[tuple[str, ...], int], labels: Sequence[str]) -> list[dict]:
        """Project counts keyed by ``(cluster, *labels)``, keeping one row per cluster so NoData stays unreachable."""
        rows = [
            {"cluster": key[0], **dict(zip(labels, key[1:], strict=True)), "value": count}
            for key, count in sorted(counts.items())
        ]
        affected = {key[0] for key in counts}
        rows.extend(
            {"cluster": source.target.name, **dict.fromkeys(labels, ""), "value": 0}
            for source in self._sources
            if source.target.name not in affected
        )
        return rows

    def alert_arch_mismatch(self, rows: Sequence[dict] | None = None) -> list[dict]:
        """Per cluster, node, and image: matching-container count, zero where clean or unreachable."""
        scanned = list(rows) if rows is not None else self.arch_mismatch_containers()
        counts: dict[tuple[str, ...], int] = {}
        for row in scanned:
            if row.get("error_class"):
                continue
            key = (row.get("cluster") or "", row.get("node") or "", row.get("image") or "")
            counts[key] = counts.get(key, 0) + 1
        return self._counts_with_zero_rows(counts, ("node", "image"))

    def alert_stuck_gpu_pods(self, candidates: Sequence[TerminatingPodResult] | None = None) -> list[dict]:
        """Return node-grouped counts plus zero rows where no qualifying evidence exists."""
        rows = list(candidates) if candidates is not None else self.termination_candidates()
        counts: dict[tuple[str, ...], int] = {}
        for row in rows:
            if not isinstance(row, TerminatingPod):
                continue
            if row.classification != TerminationClass.NODE_CLEANUP or row.gpu_count <= 0:
                continue
            key = (row.cluster, row.node)
            counts[key] = counts.get(key, 0) + 1
        return self._counts_with_zero_rows(counts, ("node",))
