# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the k8s source: flattening of canned API-server JSON, pagination,
error classification, and the fleet's always-one-row-per-cluster alert contract."""

from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from conftest import (
    FINELOG_DEPLOYMENTS_PATH,
    FINELOG_RELAY_ENV,
    IRIS_DEPLOY,
    KUEUE_DEPLOY,
    KUEUE_SLICES,
    NODE_POOLS,
    bridge_config,
    deployment,
    healthy_k8s_routes,
    k8s_api,
    make_k8s_source,
    node,
    pod,
)
from finelog_health import FinelogRole
from github_source import GithubSource
from k8s_source import K8sError, K8sErrorClass, K8sFleet
from server import create_app
from starlette.testclient import TestClient
from wandb_source import WandbSource

GPU_RESOURCE = "nvidia.com/gpu"
STALE_DELETION_TIMESTAMP = "2000-01-01T00:00:00Z"


def _workload(name: str, queue: str, *, conditions: list | None = None, created: str = "2026-07-19T00:00:00Z") -> dict:
    return {
        "metadata": {"namespace": "iris", "name": name, "creationTimestamp": created},
        "spec": {"queueName": queue},
        "status": {"conditions": conditions or []},
    }


def _namespace(name: str) -> dict:
    return {"metadata": {"name": name}}


def _termination_candidate(
    name: str,
    *,
    node: str | None = None,
    timestamp: str = STALE_DELETION_TIMESTAMP,
    phase: str = "Running",
    finalizers: list[str] | None = None,
) -> dict:
    manifest = pod("iris", name)
    manifest["metadata"]["deletionTimestamp"] = timestamp
    if finalizers:
        manifest["metadata"]["finalizers"] = finalizers
    manifest["spec"]["containers"] = [{"name": "task", "resources": {}}]
    if node is not None:
        manifest["spec"]["nodeName"] = node
    manifest["status"]["phase"] = phase
    return manifest


def _with_gpu(manifest: dict, quantity: str) -> dict:
    manifest["spec"]["containers"][0]["resources"]["limits"] = {GPU_RESOURCE: quantity}
    return manifest


def _with_task_attempt(manifest: dict, task_attempt: str) -> dict:
    manifest["spec"]["containers"][0]["env"] = [{"name": "IRIS_TASK_ID", "value": task_attempt}]
    return manifest


# --- K8sSource --------------------------------------------------------------


def test_control_plane_flattens_components_and_webhooks():
    routes = healthy_k8s_routes()
    routes[KUEUE_DEPLOY] = deployment("kueue-system", "kueue-controller-manager", ready=0)
    routes["/api/v1/namespaces/kueue-system/pods"] = [
        pod("kueue-system", "kueue-controller-manager-abc", waiting="CrashLoopBackOff", restarts=7)
    ]
    routes[KUEUE_SLICES] = [
        # nil ready counts as ready per the EndpointSlice contract; False does not.
        {"endpoints": [{"conditions": {"ready": True}}, {"conditions": {}}]},
        {"endpoints": [{"conditions": {"ready": False}}]},
    ]
    rows = make_k8s_source(k8s_api(routes)).control_plane()

    kueue = rows[0]
    assert kueue == {
        "kind": "component",
        "component": "kueue-system/kueue-controller-manager",
        "ready": 0,
        "desired": 1,
        "restarts": 7,
        "waiting_reason": "CrashLoopBackOff",
    }
    assert rows[-1] == {"kind": "webhook", "component": "kueue-system/kueue-webhook-service", "ready_endpoints": 2}


def test_missing_deployment_reads_as_degraded_not_healthy():
    routes = healthy_k8s_routes()
    del routes[IRIS_DEPLOY]
    rows = make_k8s_source(k8s_api(routes)).control_plane()
    iris = next(row for row in rows if row["component"] == "iris/iris-controller")
    assert iris["ready"] == 0 and iris["desired"] == 1 and iris["waiting_reason"] == "Missing"


def test_list_follows_continue_pagination():
    pages = [
        {"items": [pod("iris", "task-1", waiting="CrashLoopBackOff")], "metadata": {"continue": "tok"}},
        {"items": [pod("iris", "task-2", waiting="ImagePullBackOff")], "metadata": {}},
    ]
    seen_continues = []

    def pods(request: httpx.Request) -> httpx.Response:
        seen_continues.append(request.url.params.get("continue"))
        return httpx.Response(200, json=pages[len(seen_continues) - 1])

    routes = {"/api/v1/namespaces": [_namespace("iris")], "/api/v1/namespaces/iris/pods": pods}
    rows = make_k8s_source(k8s_api(routes)).crashloops()
    assert [row["pod"] for row in rows] == ["task-1", "task-2"]
    assert seen_continues == [None, "tok"]


def test_429_is_retried_once_after_retry_after():
    responses = [httpx.Response(429, headers={"retry-after": "0"}), httpx.Response(200, json={"gitVersion": "v1"})]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    source = make_k8s_source(handler)
    assert isinstance(source.probe(), int)
    assert not responses


@pytest.mark.parametrize(
    ("failure", "expected_class"),
    [
        (lambda request: httpx.Response(401, json={}), K8sErrorClass.AUTH),
        (lambda request: httpx.Response(403, json={}), K8sErrorClass.AUTH),
        (lambda request: httpx.Response(500, json={}), K8sErrorClass.HTTP),
        (lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused", request=request)), K8sErrorClass.NETWORK),
        (lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=request)), K8sErrorClass.TIMEOUT),
    ],
)
def test_failures_are_classified(failure, expected_class):
    with pytest.raises(K8sError) as excinfo:
        make_k8s_source(failure).probe()
    assert excinfo.value.error_class == expected_class


def test_missing_token_is_an_auth_error_without_a_network_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be sent without a token")

    with pytest.raises(K8sError) as excinfo:
        make_k8s_source(handler, token=None).probe()
    assert excinfo.value.error_class == K8sErrorClass.AUTH


def test_transport_error_does_not_expose_authorization_header():
    def rejected_header(_request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("Illegal header value b'Bearer secret\\n'")

    with pytest.raises(K8sError) as excinfo:
        make_k8s_source(rejected_header, token="secret\n").probe()

    assert excinfo.value.error_class == K8sErrorClass.NETWORK
    assert "LocalProtocolError" in str(excinfo.value)
    assert "secret" not in str(excinfo.value)


def test_crashloop_scope_separates_watched_components_from_workloads():
    routes = {
        "/api/v1/namespaces": [_namespace("iris")],
        "/api/v1/namespaces/iris/pods": [
            pod("iris", "iris-controller-7f9-x2", waiting="CrashLoopBackOff", restarts=3),
            pod("iris", "some-user-task-0", waiting="ImagePullBackOff"),
            pod("iris", "healthy-task-0"),
        ],
    }
    rows = make_k8s_source(k8s_api(routes)).crashloops()
    assert [(row["pod"], row["scope"], row["reason"]) for row in rows] == [
        ("iris-controller-7f9-x2", "control-plane", "CrashLoopBackOff"),
        ("some-user-task-0", "workload", "ImagePullBackOff"),
    ]


def test_provider_namespaces_are_excluded_from_pod_scans():
    # Only the iris pods route exists: a scan reaching cw-* or kube-* would 404
    # and raise, so a passing scan proves the exclusion.
    routes = {
        "/api/v1/namespaces": [_namespace("cw-exporters"), _namespace("kube-system"), _namespace("iris")],
        "/api/v1/namespaces/iris/pods": [pod("iris", "task-0", waiting="CrashLoopBackOff")],
    }
    assert [row["pod"] for row in make_k8s_source(k8s_api(routes)).crashloops()] == ["task-0"]


def test_pending_splits_gated_from_pending_and_sorts_oldest_first():
    unschedulable = [{"type": "PodScheduled", "status": "False", "reason": "Unschedulable"}]
    gated = [{"type": "PodScheduled", "status": "False", "reason": "SchedulingGated"}]
    routes = {
        "/api/v1/namespaces": [_namespace("iris")],
        "/api/v1/namespaces/iris/pods": [
            pod("iris", "young-gated", created="2026-07-19T12:00:00Z", conditions=gated),
            pod("iris", "old-stuck", created="2026-07-01T00:00:00Z", conditions=unschedulable),
        ],
    }
    rows = make_k8s_source(k8s_api(routes)).pending()
    assert [(row["pod"], row["state"]) for row in rows] == [
        ("old-stuck", "pending"),
        ("young-gated", "scheduling_gated"),
    ]
    assert rows[0]["reason"] == "Unschedulable"
    assert rows[0]["age_seconds"] > rows[1]["age_seconds"]


def test_kueue_counts_unadmitted_per_queue_skipping_admitted_and_finished():
    admitted = [{"type": "Admitted", "status": "True"}]
    finished = [{"type": "Finished", "status": "True"}]
    routes = {
        "/apis/kueue.x-k8s.io/v1beta2/workloads": [
            _workload("running", "q1", conditions=admitted),
            _workload("done", "q1", conditions=finished),
            _workload("waiting-old", "q1", created="2026-07-01T00:00:00Z"),
            _workload("waiting-new", "q1", created="2026-07-19T00:00:00Z"),
            _workload("waiting-other", "q2"),
        ]
    }
    rows = make_k8s_source(k8s_api(routes)).kueue()
    assert [(row["queue"], row["unadmitted"]) for row in rows] == [("q1", 2), ("q2", 1)]
    assert rows[0]["oldest_age_seconds"] > rows[1]["oldest_age_seconds"]


def test_warning_events_flatten_newest_first():
    routes = {
        "/api/v1/events": [
            {
                "involvedObject": {"kind": "Pod", "name": "task-0", "namespace": "iris"},
                "reason": "FailedScheduling",
                "message": "0/5 nodes are available",
                "count": 4,
                "lastTimestamp": "2026-07-19T10:00:00Z",
            },
            {
                "involvedObject": {
                    "kind": "Deployment",
                    "name": "kueue-controller-manager",
                    "namespace": "kueue-system",
                },
                "reason": "BackOff",
                "message": "x" * 500,
                "lastTimestamp": "2026-07-19T11:00:00Z",
            },
        ]
    }
    rows = make_k8s_source(k8s_api(routes)).warning_events()
    assert [row["object"] for row in rows] == ["Deployment/kueue-controller-manager", "Pod/task-0"]
    assert rows[1]["count"] == 4
    assert len(rows[0]["message"]) == 200


def test_terminating_classifies_node_and_api_cleanup_cases():
    recent = datetime.now(UTC).isoformat()
    labels = {"iris.task_id": "sanitized.task", "iris.job_id": "sanitized.job"}
    stuck_gpu = _with_task_attempt(
        _with_gpu(_termination_candidate("stuck-gpu", node="node-a"), "4"), "/user/full-job/0:3"
    )
    stuck_gpu["metadata"].update({"deletionGracePeriodSeconds": 30, "labels": labels})
    routes = {
        "/api/v1/namespaces": [_namespace("iris")],
        "/api/v1/namespaces/iris/pods": [
            stuck_gpu,
            _termination_candidate("finalizer", node="node-b", finalizers=["z", "a"]),
            _termination_candidate("terminal", node="node-c", phase="Succeeded"),
            _termination_candidate("unbound"),
            _with_gpu(_termination_candidate("invalid", node="node-d", timestamp="not-a-time"), "1"),
            _termination_candidate("within-threshold", node="node-e", timestamp=recent),
        ],
    }
    rows = make_k8s_source(k8s_api(routes)).termination_candidates()
    by_name = {row.pod: row for row in rows}

    assert set(by_name) == {"stuck-gpu", "finalizer", "terminal", "unbound", "invalid"}
    stuck_gpu = asdict(by_name["stuck-gpu"])
    assert stuck_gpu.pop("cluster") == "cw-a"
    overdue_seconds = stuck_gpu.pop("overdue_seconds")
    assert stuck_gpu == {
        "namespace": "iris",
        "pod": "stuck-gpu",
        "node": "node-a",
        "phase": "Running",
        "deletion_timestamp": STALE_DELETION_TIMESTAMP,
        "deletion_grace_seconds": 30,
        "gpu_count": 4,
        "task_attempt": "/user/full-job/0:3",
        "task_label": "sanitized.task",
        "job_label": "sanitized.job",
        "priority_class": "",
        "finalizers": "",
        "classification": "node_cleanup",
    }
    assert overdue_seconds > 0
    assert by_name["finalizer"].classification == "finalizer"
    assert by_name["finalizer"].finalizers == "a,z"
    assert by_name["terminal"].classification == "terminal"
    assert by_name["unbound"].classification == "unbound"
    assert by_name["invalid"].classification == "invalid_timestamp"
    assert by_name["invalid"].overdue_seconds is None


def test_terminating_gpu_count_uses_requests_limits_and_init_peak():
    manifest = _with_gpu(_termination_candidate("mixed-resources", node="node-a"), "2")
    manifest["spec"]["containers"][0]["resources"]["requests"] = {GPU_RESOURCE: "1"}
    manifest["spec"]["containers"].append({"name": "sidecar", "resources": {"requests": {GPU_RESOURCE: "1"}}})
    manifest["spec"]["initContainers"] = [
        {"name": "setup", "resources": {"limits": {GPU_RESOURCE: "4"}}},
        {
            "name": "restartable",
            "restartPolicy": "Always",
            "resources": {"limits": {GPU_RESOURCE: "1"}},
        },
    ]
    routes = {
        "/api/v1/namespaces": [_namespace("iris")],
        "/api/v1/namespaces/iris/pods": [manifest],
    }
    (row,) = make_k8s_source(k8s_api(routes)).termination_candidates()
    assert row.gpu_count == 4


def test_terminating_rejects_an_invalid_gpu_quantity():
    routes = {
        "/api/v1/namespaces": [_namespace("iris")],
        "/api/v1/namespaces/iris/pods": [_with_gpu(_termination_candidate("invalid-gpu", node="node-a"), "many")],
    }
    with pytest.raises(ValueError):
        make_k8s_source(k8s_api(routes)).termination_candidates()


def test_gpu_racks_groups_by_rack_and_counts_ready():
    routes = {
        "/api/v1/nodes": [
            node("g1", rack="169", rack_name="dh1-r169-us-east-08a", instance_type="gb200-4x", gpu_capacity=4),
            node("g2", rack="169", rack_name="dh1-r169-us-east-08a", instance_type="gb200-4x", gpu_capacity=4),
            node(
                "g3", rack="397", rack_name="dh1-r397-us-east-08a", instance_type="gb200-4x", gpu_capacity=4, ready=False
            ),
        ]
    }
    rows = make_k8s_source(k8s_api(routes)).gpu_racks()
    assert rows == [
        {
            "rack": "169",
            "rack_name": "dh1-r169-us-east-08a",
            "instance_type": "gb200-4x",
            "trays_total": 2,
            "trays_ready": 2,
        },
        {
            "rack": "397",
            "rack_name": "dh1-r397-us-east-08a",
            "instance_type": "gb200-4x",
            "trays_total": 1,
            "trays_ready": 0,
        },
    ]


def test_gpu_racks_excludes_non_gpu_and_unlabeled_nodes():
    routes = {
        "/api/v1/nodes": [
            node("cpu-1", rack="122", instance_type="gb200-4x", gpu_capacity=0),
            node("no-rack-label", instance_type="gb200-4x", gpu_capacity=4),
            node("g1", rack="169", instance_type="gb200-4x", gpu_capacity=4),
        ]
    }
    rows = make_k8s_source(k8s_api(routes)).gpu_racks()
    assert [row["rack"] for row in rows] == ["169"]


def test_gpu_racks_excludes_non_gb200_instance_types():
    # cw-us-east-02a's H100 fleet (gd-8xh100ib-i128) carries a CoreWeave rack label
    # too, but mostly one node per rack — grouping it in misapplies the GB200
    # 16/18-tray thresholds to hardware they were never about.
    routes = {
        "/api/v1/nodes": [
            node("h100-1", rack="2", instance_type="gd-8xh100ib-i128", gpu_capacity=8),
            node("g1", rack="169", instance_type="gb200-4x", gpu_capacity=4),
        ]
    }
    rows = make_k8s_source(k8s_api(routes)).gpu_racks()
    assert [row["rack"] for row in rows] == ["169"]


def test_gpu_racks_sorts_numerically_not_lexically():
    routes = {
        "/api/v1/nodes": [
            node("g1", rack="10", instance_type="gb200-4x", gpu_capacity=4),
            node("g2", rack="9", instance_type="gb200-4x", gpu_capacity=4),
        ]
    }
    rows = make_k8s_source(k8s_api(routes)).gpu_racks()
    assert [row["rack"] for row in rows] == ["9", "10"]


def test_gpu_racks_rejects_an_invalid_gpu_capacity_quantity():
    bad_node = node("g1", rack="169", instance_type="gb200-4x", gpu_capacity=4)
    bad_node["status"]["capacity"][GPU_RESOURCE] = "many"
    with pytest.raises(ValueError):
        make_k8s_source(k8s_api({"/api/v1/nodes": [bad_node]})).gpu_racks()


def test_nodes_report_coreweave_kernel_deadlock_and_pending_reboot():
    routes = {
        "/api/v1/nodes": [
            node(
                "cpu-1",
                instance_type="cd-gp-i64-erapids",
                unschedulable=True,
                kernel_deadlock_reason="CPUSoftLockup",
                node_pool="cpu-erapids",
                compute_class="default",
                gpu_model="NVIDIA H100 80GB HBM3",
                rack="14",
                rack_name="dh1-r014-us-east-02a",
                rack_slot="dh1-r014-node-01",
                node_state="production",
                ib_fabric="US-EAST-02A-FAB14",
                ib_speed="800G",
                gpu_driver="595.71.05",
            )
        ]
    }

    assert make_k8s_source(k8s_api(routes)).nodes() == [
        {
            "node": "cpu-1",
            "instance_type": "cd-gp-i64-erapids",
            "node_pool": "cpu-erapids",
            "compute_class": "default",
            "gpu_model": "NVIDIA H100 80GB HBM3",
            "gpu_capacity": 0,
            "cpu_allocatable": "",
            "memory_allocatable": "",
            "gpu_allocatable": 0,
            "rack": "14",
            "rack_name": "dh1-r014-us-east-02a",
            "rack_slot": "dh1-r014-node-01",
            "node_state": "production",
            "ib_fabric": "US-EAST-02A-FAB14",
            "ib_speed": "800G",
            "gpu_driver": "595.71.05",
            "ready": True,
            "unschedulable": True,
            "cordon_reason": "KernelDeadlock,NLCCPendingExitProduction",
            "kernel_deadlock": True,
            "deadlock_reason": "CPUSoftLockup",
            "deadlock_message": "watchdog: CPU stuck",
            "pending_phase": "production-reboot",
        }
    ]


def test_workload_allocations_report_live_iris_jobs_and_requested_resources():
    workload = {
        "metadata": {
            "namespace": "iris",
            "name": "train-worker-0",
            "creationTimestamp": "2026-07-19T00:00:00Z",
            "labels": {"iris.managed": "true", "iris.job_id": "alice-train"},
            "annotations": {"iris.task_id": "/alice/train/0"},
        },
        "spec": {
            "nodeName": "gpu-a",
            "priorityClassName": "iris-production",
            "containers": [
                {
                    "name": "task",
                    "env": [
                        {
                            "name": "IRIS_TASK_RESOURCES",
                            "value": (
                                '{"cpu_millicores": 8000, "memory_bytes": "68719476736", '
                                '"device": {"gpu": {"count": 4, "variant": "H100"}}}'
                            ),
                        }
                    ],
                }
            ],
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}],
        },
    }
    terminal = {
        **workload,
        "metadata": {**workload["metadata"], "name": "finished-worker"},
        "status": {"phase": "Succeeded"},
    }
    unmanaged = {
        **workload,
        "metadata": {
            **workload["metadata"],
            "name": "other-workload",
            "labels": {},
            "annotations": {},
        },
    }
    routes = {
        "/api/v1/namespaces": [_namespace("iris")],
        "/api/v1/namespaces/iris/pods": [workload, terminal, unmanaged],
    }

    (row,) = make_k8s_source(k8s_api(routes)).workload_allocations()

    row_dict = asdict(row)
    age_seconds = row_dict.pop("age_seconds")
    assert row_dict == {
        "namespace": "iris",
        "pod": "train-worker-0",
        "node": "gpu-a",
        "job": "/alice/train",
        "task": "/alice/train/0",
        "phase": "Running",
        "ready": True,
        "priority_class": "iris-production",
        "cpu_request_millicores": 8000,
        "memory_request_bytes": 68719476736,
        "gpu_request_count": 4,
        "gpu_variant": "H100",
    }
    assert age_seconds > 0


def test_node_pools_project_capacity_policy_and_problem_conditions():
    routes = {
        NODE_POOLS: [
            {
                "metadata": {"name": "h100-8x"},
                "spec": {
                    "autoscaling": True,
                    "computeClass": "default",
                    "instanceType": "gd-8xh100ib-i128",
                    "lifecycle": {"scaleDownStrategy": "IdleOnly"},
                    "minNodes": 8,
                    "maxNodes": 32,
                    "targetNodes": 16,
                },
                "status": {
                    "currentNodes": 14,
                    "targetNodes": 16,
                    "inProgress": 1,
                    "queuedNodes": 1,
                    "prefillNodes": 0,
                    "conditions": [
                        {"type": "Validated", "status": "True", "reason": "Valid"},
                        {"type": "AtTarget", "status": "False", "reason": "Scaling"},
                        {"type": "Capacity", "status": "False", "reason": "Insufficient"},
                        {"type": "Quota", "status": "True", "reason": "Under"},
                        {"type": "NodeReconfigurationRequired", "status": "True", "reason": "Pending"},
                    ],
                },
            }
        ]
    }

    assert make_k8s_source(k8s_api(routes)).node_pools() == [
        {
            "node_pool": "h100-8x",
            "instance_type": "gd-8xh100ib-i128",
            "compute_class": "default",
            "autoscaling": True,
            "scale_down_strategy": "IdleOnly",
            "min_nodes": 8,
            "max_nodes": 32,
            "target_nodes": 16,
            "current_nodes": 14,
            "in_progress_nodes": 1,
            "queued_nodes": 1,
            "prefill_nodes": 0,
            "missing_nodes": 2,
            "off_target": 1,
            "validated": True,
            "at_target": False,
            "capacity_available": False,
            "under_quota": True,
            "reconfiguration_required": True,
            "problems": "Capacity: Insufficient; NodeReconfigurationRequired: Pending",
        }
    ]


# --- K8sFleet ---------------------------------------------------------------


def _fleet(*handlers_by_name: tuple[str, object]) -> K8sFleet:
    return K8sFleet([make_k8s_source(handler, name=name) for name, handler in handlers_by_name])


def _forbidden(request: httpx.Request) -> httpx.Response:
    return httpx.Response(403, json={})


def test_fleet_stamps_cluster_and_keeps_healthy_clusters_on_partial_failure():
    fleet = _fleet(("cw-a", k8s_api(healthy_k8s_routes())), ("cw-b", _forbidden))
    rows = fleet.control_plane()
    healthy = [row for row in rows if row["cluster"] == "cw-a"]
    assert len(healthy) == 5  # 4 components + 1 webhook
    (error_row,) = [row for row in rows if row["cluster"] == "cw-b"]
    assert error_row["error_class"] == "auth"
    assert "403" in error_row["error"]


def test_finelog_health_reports_http_probe_readiness_for_each_mirror():
    fleet = _fleet(("cw-a", k8s_api(healthy_k8s_routes())))

    (health,) = fleet.finelog_health()
    assert (health.cluster, health.server, health.role) == ("cw-a", "finelog-cw-a", FinelogRole.MIRROR)
    assert health.responsive is True
    assert (health.ready, health.desired, health.error_class) == (1, 1, "")


def test_finelog_health_reports_not_ready_and_k8s_api_failures():
    routes = healthy_k8s_routes()
    routes[FINELOG_DEPLOYMENTS_PATH] = [
        deployment("iris", "finelog-cw-a", ready=0, containers=("finelog",), env=FINELOG_RELAY_ENV)
    ]
    fleet = _fleet(("cw-a", k8s_api(routes)), ("cw-b", _forbidden))

    health = fleet.finelog_health()
    assert [(row.cluster, row.server, row.responsive, row.error_class) for row in health] == [
        ("cw-a", "finelog-cw-a", False, "readiness"),
        ("cw-b", "finelog-mirror", False, "auth"),
    ]


def test_finelog_health_reports_the_forwarding_relay_when_the_hub_shares_the_cluster():
    routes = healthy_k8s_routes()
    routes[FINELOG_DEPLOYMENTS_PATH] = [
        deployment("finelog-hub", "finelog-marin-hub", containers=("finelog",)),
        deployment("iris", "finelog-cw-a", containers=("finelog",), env=FINELOG_RELAY_ENV),
    ]

    (health,) = _fleet(("cw-a", k8s_api(routes))).finelog_health()
    assert (health.server, health.responsive, health.error_class) == ("finelog-cw-a", True, "")


def test_finelog_health_reports_missing_deployment():
    routes = healthy_k8s_routes()
    routes[FINELOG_DEPLOYMENTS_PATH] = []

    (health,) = _fleet(("cw-a", k8s_api(routes))).finelog_health()
    assert (health.cluster, health.server, health.responsive, health.error_class) == (
        "cw-a",
        "finelog-mirror",
        False,
        "discovery",
    )


def test_finelog_pods_reports_runtime_resources_probes_and_pvc():
    manifest = deployment("iris", "finelog-cw-a", containers=("finelog",))
    container = manifest["spec"]["template"]["spec"]["containers"][0]
    container.update(
        {
            "image": "ghcr.io/marin-community/finelog@sha256:abc",
            "resources": {
                "requests": {"cpu": "2", "memory": "16Gi"},
                "limits": {"cpu": "8", "memory": "32Gi"},
            },
            "startupProbe": {"httpGet": {"path": "/health", "port": 10001}},
            "readinessProbe": {"httpGet": {"path": "/health", "port": 10001}},
            "livenessProbe": {"httpGet": {"path": "/health", "port": 10001}},
        }
    )
    manifest["spec"]["template"]["spec"]["volumes"] = [
        {"name": "cache", "persistentVolumeClaim": {"claimName": "finelog-cw-a-cache"}}
    ]
    finelog_pod = pod("iris", "finelog-cw-a-abc", restarts=9)
    finelog_pod["spec"].update({"nodeName": "cpu-1", "containers": [container]})
    finelog_pod["status"].update(
        {
            "phase": "Running",
            "containerStatuses": [
                {
                    "name": "finelog",
                    "ready": True,
                    "restartCount": 9,
                    "state": {"running": {}},
                    "lastState": {"terminated": {"reason": "Error", "exitCode": 137}},
                }
            ],
        }
    )
    routes = {
        FINELOG_DEPLOYMENTS_PATH: [manifest],
        "/api/v1/namespaces/iris/pods": [finelog_pod],
        "/api/v1/namespaces/iris/persistentvolumeclaims/finelog-cw-a-cache": {
            "spec": {"storageClassName": "shared-vast", "resources": {"requests": {"storage": "250Gi"}}},
            "status": {"capacity": {"storage": "250Gi"}},
        },
    }

    (row,) = make_k8s_source(k8s_api(routes)).finelog_pods()

    assert asdict(row) == {
        "cluster": "cw-a",
        "namespace": "iris",
        "deployment": "finelog-cw-a",
        "pod": "finelog-cw-a-abc",
        "node": "cpu-1",
        "phase": "Running",
        "ready": True,
        "restarts": 9,
        "last_exit_code": 137,
        "last_exit_reason": "Error",
        "image": "ghcr.io/marin-community/finelog@sha256:abc",
        "cpu_request": "2",
        "cpu_limit": "8",
        "memory_request": "16Gi",
        "memory_limit": "32Gi",
        "startup_probe": True,
        "readiness_probe": True,
        "liveness_probe": True,
        "pvc": "finelog-cw-a-cache",
        "storage_class": "shared-vast",
        "storage_capacity": "250Gi",
    }


TASK_IMAGE = "ghcr.io/marin-community/iris-task:latest"


def _exec_format_pod(
    name: str,
    *,
    node_name: str = "gpu-a",
    image: str = TASK_IMAGE,
    exit_code: int = 255,
    reason: str = "Error",
    runtime_seconds: float = 0.0,
    finished_ago_seconds: int = 60,
    state_key: str = "state",
    message: str | None = None,
) -> dict:
    finished = datetime.now(UTC) - timedelta(seconds=finished_ago_seconds)
    started = finished - timedelta(seconds=runtime_seconds)
    terminated = {
        "exitCode": exit_code,
        "reason": reason,
        "startedAt": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finishedAt": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if message is not None:
        terminated["message"] = message
    return {
        "metadata": {"namespace": "iris", "name": name},
        "spec": {"nodeName": node_name},
        "status": {
            "phase": "Failed",
            "initContainerStatuses": [
                {"name": "stage-workdir", "image": image, "imageID": "sha256:abc", state_key: {"terminated": terminated}}
            ],
        },
    }


def _arch_routes(pods: list[dict], *, nodes: list[dict] | None = None) -> dict:
    routes = healthy_k8s_routes()
    routes["/api/v1/namespaces"] = [_namespace("iris")]
    routes["/api/v1/namespaces/iris/pods"] = pods
    routes["/api/v1/nodes"] = nodes if nodes is not None else [node("gpu-a", arch="arm64")]
    return routes


def test_arch_mismatch_reports_exec_format_failures_on_a_non_amd64_node():
    routes = _arch_routes([_exec_format_pod("task-0")])
    (row,) = make_k8s_source(k8s_api(routes)).arch_mismatch_containers()
    assert row["pod"] == "task-0"
    assert row["container"] == "stage-workdir"
    assert row["node"] == "gpu-a"
    assert row["node_arch"] == "arm64"
    assert row["image"] == TASK_IMAGE
    assert row["exit_code"] == 255


def test_arch_mismatch_reports_an_arm64_image_stranded_on_an_amd64_node():
    # The mismatch runs both ways: an arm64-only push breaks the amd64 CPU nodes.
    routes = _arch_routes(
        [_exec_format_pod("task-0", node_name="cpu-a")],
        nodes=[node("cpu-a", arch="amd64")],
    )
    (row,) = make_k8s_source(k8s_api(routes)).arch_mismatch_containers()
    assert row["node_arch"] == "amd64"


def test_arch_mismatch_matches_the_recorded_incident_termination():
    # Verbatim from iris-held-hero-run-4 stage-workdir on s4bk6j84, 2026-07-29, with
    # the timestamps moved into the lookback window. Note the absent message field:
    # terminationMessagePolicy is File, which is why detection cannot read the text.
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    incident = {
        "metadata": {"namespace": "iris", "name": "iris-held-hero-run-4-code-glm52-ro-702515a5-68"},
        "spec": {"nodeName": "gpu-a"},
        "status": {
            "phase": "Failed",
            "initContainerStatuses": [
                {
                    "name": "stage-workdir",
                    "image": TASK_IMAGE,
                    "state": {
                        "terminated": {
                            "containerID": (
                                "containerd://0ac499e38fd7324dc14a7f16e78a9a681ce961f52064efad4b9c53329a5655eb"
                            ),
                            "exitCode": 255,
                            "reason": "Error",
                            "startedAt": stamp,
                            "finishedAt": stamp,
                        }
                    },
                }
            ],
        },
    }
    (row,) = make_k8s_source(k8s_api(_arch_routes([incident]))).arch_mismatch_containers()
    assert row["container"] == "stage-workdir"
    assert row["image"] == TASK_IMAGE


def test_arch_mismatch_also_matches_an_unrelated_instant_exit_255():
    # Known limit of the signature fallback, not a bug: without a message these are
    # indistinguishable. The row says so via evidence=signature.
    routes = _arch_routes([_exec_format_pod("unrelated", image="ghcr.io/example/other:v1")])
    (row,) = make_k8s_source(k8s_api(routes)).arch_mismatch_containers()
    assert row["evidence"] == "signature"


def test_arch_mismatch_prefers_the_runtime_message_when_the_kubelet_records_one():
    # Verbatim shape produced under terminationMessagePolicy: FallbackToLogsOnError.
    routes = _arch_routes([_exec_format_pod("task-0", message="exec /usr/local/bin/python: exec format error\n")])
    (row,) = make_k8s_source(k8s_api(routes)).arch_mismatch_containers()
    assert row["evidence"] == "message"


def test_arch_mismatch_message_evidence_does_not_need_the_signature():
    # A message is conclusive on its own, so an exec-format failure still reports
    # when the exit code or runtime falls outside the fallback signature.
    routes = _arch_routes([_exec_format_pod("task-0", exit_code=1, runtime_seconds=600, message="exec format error")])
    (row,) = make_k8s_source(k8s_api(routes)).arch_mismatch_containers()
    assert row["evidence"] == "message"


def test_arch_mismatch_ignores_the_signature_when_the_message_names_another_cause():
    # Verbatim from an Iris task on cw-rno2a, 2026-12-29, whose command exceeded the
    # kernel's per-argument limit. It exited 255 in under a second, like a mismatch.
    routes = _arch_routes([_exec_format_pod("task-0", message="exec /usr/bin/bash: argument list too long\n")])
    assert make_k8s_source(k8s_api(routes)).arch_mismatch_containers() == []


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"exit_code": 1}, id="ordinary-failure-exit-1"),
        pytest.param({"reason": "OOMKilled"}, id="other-termination-reason"),
        pytest.param({"runtime_seconds": 600}, id="ran-too-long-to-be-exec-failure"),
        pytest.param({"finished_ago_seconds": 7200}, id="older-than-the-lookback-window"),
    ],
)
def test_arch_mismatch_rejects_terminations_outside_the_signature(kwargs):
    routes = _arch_routes([_exec_format_pod("task-0", **kwargs)])
    assert make_k8s_source(k8s_api(routes)).arch_mismatch_containers() == []


def test_arch_mismatch_reads_last_state_for_a_restarting_container():
    routes = _arch_routes([_exec_format_pod("task-0", state_key="lastState")])
    (row,) = make_k8s_source(k8s_api(routes)).arch_mismatch_containers()
    assert row["pod"] == "task-0"


def test_arch_mismatch_skips_pods_on_a_node_the_scan_cannot_resolve():
    routes = _arch_routes([_exec_format_pod("task-0", node_name="")])
    assert make_k8s_source(k8s_api(routes)).arch_mismatch_containers() == []


def test_alert_arch_mismatch_groups_by_node_and_image_with_zero_rows_elsewhere():
    routes = _arch_routes(
        [
            _exec_format_pod("task-0"),
            _exec_format_pod("task-1"),
            _exec_format_pod("task-2", node_name="gpu-b"),
            _exec_format_pod("ok", exit_code=0),
        ],
        nodes=[node("gpu-a", arch="arm64"), node("gpu-b", arch="arm64")],
    )
    fleet = _fleet(("cw-a", k8s_api(routes)), ("cw-b", k8s_api(healthy_k8s_routes())))
    assert fleet.alert_arch_mismatch() == [
        {"cluster": "cw-a", "node": "gpu-a", "image": TASK_IMAGE, "value": 2},
        {"cluster": "cw-a", "node": "gpu-b", "image": TASK_IMAGE, "value": 1},
        {"cluster": "cw-b", "node": "", "image": "", "value": 0},
    ]


def test_alert_arch_mismatch_reports_zero_for_an_unreachable_cluster():
    fleet = _fleet(("cw-a", _forbidden))
    assert fleet.alert_arch_mismatch() == [{"cluster": "cw-a", "node": "", "image": "", "value": 0}]


def test_alert_gpu_rack_trays_maps_trays_ready_to_value():
    fleet = _fleet(("cw-a", k8s_api(healthy_k8s_routes())))
    assert fleet.alert_gpu_rack_trays() == [
        {"cluster": "cw-a", "rack": "169", "rack_name": "dh1-r169-us-east-08a", "value": 1}
    ]


def test_alert_gpu_rack_trays_omits_rows_for_an_unreachable_cluster():
    # Unlike the other alert routes, an unreachable cluster contributes no rows: we
    # don't know its rack set, and a fabricated below-threshold value would double-page
    # alongside K8sClusterUnreachable.
    fleet = _fleet(("cw-a", k8s_api(healthy_k8s_routes())), ("cw-b", _forbidden))
    assert [row["cluster"] for row in fleet.alert_gpu_rack_trays()] == ["cw-a"]


def test_alert_routes_return_explicit_zeros_when_healthy():
    fleet = _fleet(("cw-a", k8s_api(healthy_k8s_routes())))
    assert fleet.alert_unreachable() == [{"cluster": "cw-a", "error_class": "none", "value": 0}]
    assert fleet.alert_crashloops() == [
        {"cluster": "cw-a", "scope": "control-plane", "value": 0},
        {"cluster": "cw-a", "scope": "workload", "value": 0},
    ]
    assert fleet.alert_webhook_ready() == [
        {"cluster": "cw-a", "webhook": "kueue-system/kueue-webhook-service", "value": 1}
    ]
    assert fleet.alert_degraded() == [
        {"cluster": "cw-a", "component": "kueue-system/kueue-controller-manager", "value": 0},
        {"cluster": "cw-a", "component": "iris/iris-controller", "value": 0},
        {"cluster": "cw-a", "component": "traefik/traefik", "value": 0},
        {"cluster": "cw-a", "component": "cert-manager/cert-manager", "value": 0},
    ]
    assert fleet.alert_stuck_gpu_pods() == [{"cluster": "cw-a", "node": "", "value": 0}]
    assert fleet.alert_node_deadlocks() == [{"cluster": "cw-a", "node": "", "reason": "", "value": 0}]
    assert fleet.alert_arch_mismatch() == [{"cluster": "cw-a", "node": "", "image": "", "value": 0}]


def test_alert_routes_keep_one_row_per_cluster_when_unreachable():
    # Zeros everywhere except unreachable: no fabricated health evidence, and only
    # webhook_ready (where zero means empty) also fires alongside unreachable.
    fleet = _fleet(("cw-a", _forbidden))
    assert fleet.alert_unreachable() == [{"cluster": "cw-a", "error_class": "auth", "value": 1}]
    assert {row["value"] for row in fleet.alert_crashloops()} == {0}
    assert fleet.alert_webhook_ready() == [
        {"cluster": "cw-a", "webhook": "kueue-system/kueue-webhook-service", "value": 0}
    ]
    assert {row["value"] for row in fleet.alert_degraded()} == {0}
    assert {row["value"] for row in fleet.alert_stuck_gpu_pods()} == {0}
    assert fleet.alert_node_deadlocks() == [{"cluster": "cw-a", "node": "", "reason": "", "value": 0}]


def test_node_deadlock_alert_labels_the_affected_node_and_reason():
    routes = healthy_k8s_routes()
    routes["/api/v1/nodes"] = [
        node("gpu-1", gpu_capacity=8),
        node("cpu-1", unschedulable=True, kernel_deadlock_reason="CPUSoftLockup"),
    ]

    assert _fleet(("cw-a", k8s_api(routes))).alert_node_deadlocks() == [
        {
            "cluster": "cw-a",
            "node": "cpu-1",
            "reason": "CPUSoftLockup",
            "value": 1,
        }
    ]


def test_stuck_gpu_alert_groups_only_node_cleanup_rows_by_node():
    routes_a = healthy_k8s_routes()
    routes_a["/api/v1/namespaces"] = [_namespace("iris")]
    routes_a["/api/v1/namespaces/iris/pods"] = [
        _with_task_attempt(_with_gpu(_termination_candidate("task-b", node="node-a"), "2"), "/u/job/1:2"),
        _with_task_attempt(_with_gpu(_termination_candidate("task-a", node="node-a"), "1"), "/u/job/0:2"),
        _with_gpu(_termination_candidate("terminal", node="node-b", phase="Failed"), "4"),
        _with_gpu(_termination_candidate("finalizer", node="node-c", finalizers=["x"]), "4"),
        _with_gpu(_termination_candidate("unbound"), "4"),
        _termination_candidate("cpu-only", node="node-d"),
    ]
    fleet = _fleet(("cw-a", k8s_api(routes_a)), ("cw-b", k8s_api(healthy_k8s_routes())))
    rows = fleet.alert_stuck_gpu_pods(fleet.termination_candidates())
    assert rows == [
        {
            "cluster": "cw-a",
            "node": "node-a",
            "value": 2,
        },
        {"cluster": "cw-b", "node": "", "value": 0},
    ]


def test_crashloop_alert_counts_by_scope():
    routes = healthy_k8s_routes()
    routes["/api/v1/namespaces"] = [_namespace("iris")]
    routes["/api/v1/namespaces/iris/pods"] = [
        pod("iris", "iris-controller-7f9-x2", waiting="CrashLoopBackOff"),
        pod("iris", "task-a-0", waiting="CrashLoopBackOff"),
        pod("iris", "task-b-0", waiting="ImagePullBackOff"),
    ]
    assert _fleet(("cw-a", k8s_api(routes))).alert_crashloops() == [
        {"cluster": "cw-a", "scope": "control-plane", "value": 1},
        {"cluster": "cw-a", "scope": "workload", "value": 2},
    ]


# --- endpoints --------------------------------------------------------------


def _client(fleet: K8sFleet) -> TestClient:
    return TestClient(
        create_app(bridge_config(), {}, {}, GithubSource(auth=None, timeout=5.0), fleet, WandbSource(timeout=5.0))
    )


def test_k8s_routes_serve_fleet_rows():
    client = _client(_fleet(("cw-a", k8s_api(healthy_k8s_routes()))))
    for path in (
        "/k8s/control_plane",
        "/k8s/crashloops",
        "/k8s/pending",
        "/k8s/kueue",
        "/k8s/events",
        "/k8s/gpu_racks",
        "/k8s/node_pools",
    ):
        assert client.get(path).status_code == 200
    health = client.get("/k8s/health").json()
    assert health[0]["cluster"] == "cw-a" and health[0]["reachable"] is True

    (rack,) = client.get("/k8s/gpu_racks").json()
    assert rack == {
        "cluster": "cw-a",
        "rack": "169",
        "rack_name": "dh1-r169-us-east-08a",
        "instance_type": "gb200-4x",
        "trays_total": 1,
        "trays_ready": 1,
    }


def test_node_routes_filter_cached_fleet_rows():
    routes_a = healthy_k8s_routes()
    routes_b = healthy_k8s_routes()
    gpu_node = node("g2", gpu_capacity=8)
    gpu_node["status"]["allocatable"] = {"cpu": "94", "memory": "1000Gi", "nvidia.com/gpu": "7"}
    routes_b["/api/v1/nodes"] = [gpu_node]
    routes_b[NODE_POOLS] = [
        {
            "metadata": {"name": "h100"},
            "spec": {"targetNodes": 1},
            "status": {
                "currentNodes": 1,
                "conditions": [
                    {"type": "Validated", "status": "True"},
                    {"type": "AtTarget", "status": "True"},
                    {"type": "Capacity", "status": "True"},
                    {"type": "Quota", "status": "True"},
                ],
            },
        }
    ]
    client = _client(_fleet(("cw-a", k8s_api(routes_a)), ("cw-b", k8s_api(routes_b)), ("cw-c", k8s_api({}))))

    assert client.get("/k8s/nodes", params={"cluster": "cw-b", "node": "g2"}).json() == [
        {
            "cluster": "cw-b",
            "node": "g2",
            "instance_type": "",
            "node_pool": "",
            "compute_class": "",
            "gpu_model": "",
            "gpu_capacity": 8,
            "cpu_allocatable": "94",
            "memory_allocatable": "1000Gi",
            "gpu_allocatable": 7,
            "rack": "",
            "rack_name": "",
            "rack_slot": "",
            "node_state": "",
            "ib_fabric": "",
            "ib_speed": "",
            "gpu_driver": "",
            "ready": True,
            "unschedulable": False,
            "cordon_reason": "",
            "kernel_deadlock": False,
            "deadlock_reason": "",
            "deadlock_message": "",
            "pending_phase": "",
        }
    ]
    assert [row["node_pool"] for row in client.get("/k8s/node_pools", params={"cluster": "cw-b"}).json()] == ["h100"]
    (error_row,) = client.get("/k8s/nodes", params={"cluster": "cw-c", "node": "missing"}).json()
    assert error_row["cluster"] == "cw-c"
    assert error_row["error_class"] == "http"
    assert "node" not in error_row


def test_workload_route_filters_cached_fleet_rows_by_cluster_and_job():
    routes_a = healthy_k8s_routes()
    routes_b = healthy_k8s_routes()
    for routes, task in ((routes_a, "/alice/train/0"), (routes_b, "/bob/eval/0")):
        routes["/api/v1/namespaces"] = [_namespace("iris")]
        workload = pod("iris", task.replace("/", "-").strip("-"))
        workload["metadata"]["labels"] = {"iris.managed": "true"}
        workload["metadata"]["annotations"] = {"iris.task_id": task}
        workload["spec"]["containers"] = [{"name": "task", "env": []}]
        workload["status"]["phase"] = "Running"
        routes["/api/v1/namespaces/iris/pods"] = [workload]

    client = _client(_fleet(("cw-a", k8s_api(routes_a)), ("cw-b", k8s_api(routes_b))))

    assert [
        row["task"] for row in client.get("/k8s/workloads", params={"cluster": "cw-b", "job": "/bob/eval"}).json()
    ] == ["/bob/eval/0"]


def test_finelog_route_serializes_pod_diagnostics():
    routes = healthy_k8s_routes()
    finelog_pod = pod("iris", "finelog-cw-a-abc", restarts=2)
    finelog_pod["spec"]["nodeName"] = "cpu-1"
    finelog_pod["status"]["phase"] = "Running"
    finelog_pod["status"]["containerStatuses"] = [
        {
            "name": "finelog",
            "ready": True,
            "restartCount": 2,
            "state": {"running": {}},
            "lastState": {"terminated": {"reason": "Error", "exitCode": 137}},
        }
    ]
    routes["/api/v1/namespaces/iris/pods"] = [finelog_pod]

    response = _client(_fleet(("cw-a", k8s_api(routes)))).get("/k8s/finelog")

    assert response.status_code == 200
    (row,) = response.json()
    assert {
        "cluster": row["cluster"],
        "deployment": row["deployment"],
        "pod": row["pod"],
        "node": row["node"],
        "phase": row["phase"],
        "ready": row["ready"],
        "restarts": row["restarts"],
        "last_exit_code": row["last_exit_code"],
    } == {
        "cluster": "cw-a",
        "deployment": "finelog-cw-a",
        "pod": "finelog-cw-a-abc",
        "node": "cpu-1",
        "phase": "Running",
        "ready": True,
        "restarts": 2,
        "last_exit_code": 137,
    }


def test_finelog_events_route_filters_kubernetes_warnings():
    routes = healthy_k8s_routes()
    routes["/api/v1/events"] = [
        {
            "involvedObject": {"kind": "Pod", "name": "finelog-cw-a-abc", "namespace": "iris"},
            "reason": "Unhealthy",
            "message": "Readiness probe failed",
            "lastTimestamp": "2026-07-23T02:00:00Z",
        },
        {
            "involvedObject": {"kind": "PersistentVolumeClaim", "name": "cache", "namespace": "iris"},
            "reason": "ProvisioningFailed",
            "message": "finelog volume could not be mounted",
            "lastTimestamp": "2026-07-23T01:59:00Z",
        },
        {
            "involvedObject": {"kind": "Pod", "name": "trainer-0", "namespace": "training"},
            "reason": "FailedScheduling",
            "message": "no GPU nodes available",
            "lastTimestamp": "2026-07-23T01:58:00Z",
        },
    ]

    response = _client(_fleet(("cw-a", k8s_api(routes)))).get("/k8s/finelog_events")

    assert response.status_code == 200
    assert [row["object"] for row in response.json()] == ["Pod/finelog-cw-a-abc", "PersistentVolumeClaim/cache"]


def test_stuck_termination_routes_return_classification_and_alert_projection():
    routes = healthy_k8s_routes()
    routes["/api/v1/namespaces"] = [_namespace("iris")]
    routes["/api/v1/namespaces/iris/pods"] = [
        _with_task_attempt(_with_gpu(_termination_candidate("task-0", node="gpu-node"), "4"), "/user/job/0:1")
    ]
    client = _client(_fleet(("cw-a", k8s_api(routes))))

    (terminating,) = client.get("/k8s/termination_candidates").json()
    assert terminating["cluster"] == "cw-a"
    assert terminating["pod"] == "task-0"
    assert terminating["classification"] == "node_cleanup"
    assert client.get("/k8s/alerts/stuck_gpu_pods").json() == [
        {
            "cluster": "cw-a",
            "node": "gpu-node",
            "value": 1,
        }
    ]


def test_alerts_crashloops_scope_param_filters_rows():
    client = _client(_fleet(("cw-a", k8s_api(healthy_k8s_routes()))))
    rows = client.get("/k8s/alerts/crashloops", params={"scope": "control-plane"}).json()
    assert rows == [{"cluster": "cw-a", "scope": "control-plane", "value": 0}]


def test_control_plane_crashloop_alert_uses_deployment_selectors():
    routes = healthy_k8s_routes()
    # Namespace enumeration is deliberately unavailable: the paging alert must
    # not scan the workload fleet to inspect a handful of deployments.
    routes.pop("/api/v1/namespaces", None)

    def iris_pods(request):
        assert request.url.params["labelSelector"] == "app=iris-controller"
        return httpx.Response(200, json={"items": [pod("iris", "iris-controller-a", waiting="CrashLoopBackOff")]})

    routes["/api/v1/namespaces/iris/pods"] = iris_pods
    client = _client(_fleet(("cw-a", k8s_api(routes))))
    response = client.get("/k8s/alerts/crashloops", params={"scope": "control-plane"})
    assert response.status_code == 200
    assert response.json() == [{"cluster": "cw-a", "scope": "control-plane", "value": 1}]


def test_malformed_pod_page_reports_query_failure_without_partial_counts():
    routes = healthy_k8s_routes()
    routes["/api/v1/namespaces"] = [_namespace("iris")]

    def pods(request):
        if request.url.params.get("continue"):
            return httpx.Response(200, content=b'{"items": [{"secret": "truncated')
        return httpx.Response(
            200,
            json={
                "items": [pod("iris", "task-1", waiting="CrashLoopBackOff")],
                "metadata": {"continue": "next"},
            },
        )

    routes["/api/v1/namespaces/iris/pods"] = pods
    client = _client(_fleet(("cw-a", k8s_api(routes))))
    response = client.get("/k8s/crashloops")
    assert response.status_code == 200
    (row,) = response.json()
    assert row["error_class"] == "http"
    assert "invalid JSON" in row["error"]
    assert "secret" not in row["error"]
