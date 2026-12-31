# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Federation: peer config, capability heartbeat, and the submit router.

Covers peer config parse/validation, the capability heartbeat forwarding a peer's
live backends, the ListPeers view, and the submit router's decision matrix
(prefer-local, hand off when locally infeasible, explicit ``cluster`` pin).
"""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pydantic
import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.backends.k8s.tasks import ClusterState
from iris.cluster.backends.rpc.backend import EXEC_IN_CONTAINER_MAX_TIMEOUT
from iris.cluster.config import (
    IrisClusterConfig,
    PeerConfig,
    ScaleGroupConfig,
    ScaleGroupResources,
    backend_attribute_sets,
    config_to_dict,
    parse_config,
    user_admitted,
)
from iris.cluster.constraints import (
    Constraint,
    ConstraintOp,
    WellKnownAttribute,
    availability_constraint,
    peer_availability_gate,
    preemptible_constraint,
)
from iris.cluster.controller.federation_store import ControllerFederationStore, build_queued_candidates
from iris.cluster.federation import peer as peer_module
from iris.cluster.federation.availability import AVAILABILITY_METRIC_VERSION, QueuedCandidate, WorkingCapacity
from iris.cluster.federation.manager import FederationManager
from iris.cluster.federation.peer import FederationPeer, build_peers
from iris.cluster.federation.router import PeerRouter, RoutingRequest, SubmitDisposition
from iris.cluster.platforms.k8s.fake import FakeNode, FakeNodeResources
from iris.cluster.types import AcceleratorType, CapacityType, JobName
from iris.managed_thread import get_thread_container, thread_container_scope
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.proto_display import PRIORITY_BAND_VALUES
from iris.testing.controller import (
    make_controller_service,
    make_controller_state,
    make_direct_job_request,
    make_mock_controller,
)
from rigging.timing import Duration, ExponentialBackoff


def _device_backend(backend_id: str, device_type: str) -> controller_pb2.Controller.BackendSummary:
    return _backend(
        backend_id,
        advertised_attributes={WellKnownAttribute.DEVICE_TYPE: controller_pb2.StringList(values=[device_type])},
    )


def _device_constraint(device_type: str) -> Constraint:
    return Constraint.create(key=WellKnownAttribute.DEVICE_TYPE, op=ConstraintOp.EQ, value=device_type)


def _gpu_backend(backend_id: str, variant: str) -> controller_pb2.Controller.BackendSummary:
    """A peer GPU backend advertising both the device type and the variant."""
    return _backend(
        backend_id,
        advertised_attributes={
            WellKnownAttribute.DEVICE_TYPE: controller_pb2.StringList(values=["gpu"]),
            WellKnownAttribute.DEVICE_VARIANT: controller_pb2.StringList(values=[variant]),
        },
    )


def _gpu_constraints(variant: str) -> list[Constraint]:
    """The routing constraints ``constraints_from_resources`` emits for a GPU request."""
    return [
        Constraint.create(key=WellKnownAttribute.DEVICE_TYPE, op=ConstraintOp.EQ, value="gpu"),
        Constraint.create(key=WellKnownAttribute.DEVICE_VARIANT, op=ConstraintOp.EQ, value=variant),
    ]


def _config(**extra) -> dict:
    return {"name": "parent", "platform": {"local": {}}, **extra}


def _backend(backend_id: str, **fields) -> controller_pb2.Controller.BackendSummary:
    return controller_pb2.Controller.BackendSummary(backend_id=backend_id, **fields)


# ---------------------------------------------------------------------------
# peers: config parse + validation
# ---------------------------------------------------------------------------


def test_peers_config_round_trips_through_serialization():
    config = parse_config(
        _config(
            peers={
                "cw-east": {
                    "controller_address": "http://cw:10000",
                    "cluster": "cw-east",
                }
            }
        )
    )
    reparsed = parse_config(config_to_dict(config))
    peer = reparsed.peers["cw-east"]
    assert peer.controller_address == "http://cw:10000"
    assert peer.cluster == "cw-east"


def test_no_peers_configured_is_valid_and_empty():
    assert parse_config(_config()).peers == {}


def test_peers_config_rejects_empty_controller_address():
    with pytest.raises(ValueError, match="controller_address is required"):
        parse_config(_config(peers={"cw": {"controller_address": ""}}))


def test_peers_config_rejects_unknown_field():
    # Capabilities are advertised live, never declared in config; a stray field is
    # a typo we reject rather than silently ignore (extra="forbid").
    with pytest.raises(pydantic.ValidationError):
        parse_config(_config(peers={"cw": {"controller_address": "http://cw", "capabilities": ["H100"]}}))


# ---------------------------------------------------------------------------
# peer heartbeat + ListPeers view (the parent side)
# ---------------------------------------------------------------------------


class _StubConnection:
    """A peer connection whose ListBackends probe returns a canned answer."""

    def __init__(self, backends: tuple[controller_pb2.Controller.BackendSummary, ...], *, fail: bool = False):
        self.backends = backends
        self.fail = fail
        self.probe_count = 0
        self.shutdown_count = 0

    def list_backends(self) -> list[controller_pb2.Controller.BackendSummary]:
        self.probe_count += 1
        if self.fail:
            raise ConnectionError("peer unreachable")
        return list(self.backends)

    def shutdown(self) -> None:
        self.shutdown_count += 1


def _peer(peer_id: str, connection: _StubConnection) -> FederationPeer:
    return FederationPeer(peer_id, PeerConfig(controller_address="http://cw:10000"), connection)


def test_peer_probe_populates_backends_and_reachability():
    peer = _peer("cw", _StubConnection((_backend("tpu-fleet", kind="worker-daemon"),)))
    peer.probe()
    heartbeat = peer.heartbeat()
    assert heartbeat.reachable is True
    assert [b.backend_id for b in heartbeat.backends] == ["tpu-fleet"]
    assert heartbeat.last_contact_ms > 0


def test_peer_probe_failure_marks_unreachable_and_keeps_last_backends():
    connection = _StubConnection((_backend("tpu-fleet"),))
    peer = _peer("cw", connection)
    peer.probe()  # first probe succeeds
    connection.fail = True
    peer.probe()  # second probe fails
    heartbeat = peer.heartbeat()
    assert heartbeat.reachable is False
    assert [b.backend_id for b in heartbeat.backends] == ["tpu-fleet"]  # last-known backends retained


def test_list_peers_view_surfaces_heartbeat_backends():
    backend = _backend("tpu-fleet", kind="worker-daemon", worker_count=3)
    peer = _peer("cw-east", _StubConnection((backend,)))
    manager = FederationManager([peer], threads=get_thread_container())
    peer.probe()
    (summary,) = manager.peer_summaries()
    assert summary.peer_id == "cw-east"
    assert summary.controller_address == "http://cw:10000"
    assert summary.reachable is True
    (forwarded,) = summary.backends
    assert forwarded.backend_id == "tpu-fleet"
    assert forwarded.kind == "worker-daemon"
    assert forwarded.worker_count == 3
    assert summary.last_contact_ms > 0
    assert summary.last_sync_ms == 0


def _availability_backend(backend_id: str, version: int) -> controller_pb2.Controller.BackendSummary:
    """A GPU backend reporting the capacity metric at ``version``."""
    backend = _gpu_backend(backend_id, "h100")
    backend.availability.version = version
    backend.availability.observation_epoch_ms = 1000
    backend.availability.amounts["h100"] = 8
    backend.availability.held_by_band.add(band=job_pb2.PRIORITY_BAND_BATCH, amounts={"h100": 16})
    return backend


def test_list_peers_hides_stale_capacity_when_peer_is_unreachable():
    connection = _StubConnection((_availability_backend("gpu", AVAILABILITY_METRIC_VERSION),))
    peer = _peer("cw", connection)
    manager = FederationManager([peer], threads=get_thread_container())
    peer.probe()
    assert manager.peer_summaries()[0].backends[0].availability.amounts["h100"] == 8

    connection.fail = True
    peer.probe()
    (summary,) = manager.peer_summaries()
    assert not summary.reachable
    assert not summary.backends[0].HasField("availability")
    assert summary.backends[0].advertised_attributes[WellKnownAttribute.DEVICE_VARIANT].values == ["h100"]
    assert peer.heartbeat().backends[0].availability.amounts["h100"] == 8

    connection.fail = False
    peer.probe()
    assert manager.peer_summaries()[0].backends[0].availability.amounts["h100"] == 8


@pytest.mark.parametrize(("cpu_millicores", "expected_peer"), [(96_000, "b"), (64_001, "b"), (64_000, "a")])
def test_federation_checks_cpu_on_the_node_with_free_gpus(tmp_path, log_client, cpu_millicores, expected_peer):
    interactive = job_pb2.PRIORITY_BAND_INTERACTIVE
    batch = job_pb2.PRIORITY_BAND_BATCH
    classes = {interactive: "interactive", batch: "batch"}
    hardware = FakeNodeResources(cpu_millicores=128_000, gpu_count=8)
    node = FakeNode("n1", {}, [], hardware).to_k8s_dict()
    peers = []
    for name, band, cpu, gpus in [("a", interactive, "63950m", 0), ("b", batch, "128", 8)]:
        resources = {"requests": {"cpu": cpu}, "limits": {"nvidia.com/gpu": str(gpus)}}
        spec = {"nodeName": "n1", "priorityClassName": classes[band], "containers": [{"resources": resources}]}
        if band == interactive:
            # The task and its log shipper hold 64 CPUs together.
            spec["initContainers"] = [{"restartPolicy": "Always", "resources": {"requests": {"cpu": "50m"}}}]
        state = ClusterState()
        state.update(pods=[{"spec": spec}], nodes=[node], workloads=[], node_pools=[])
        backend = _gpu_backend("gpu", "h100")
        backend.detail.kubernetes.CopyFrom(state.to_status_response("iris", classes))
        capacity = state.gpu_capacity(classes)
        backend.availability.amounts["h100"] = capacity.free
        for holder, amount in capacity.held_by_band.items():
            backend.availability.held_by_band.add(band=holder, amounts={"h100": amount})
        peer = _peer(name, _StubConnection((backend,)))
        peer.probe()
        peers.append(peer)

    with make_controller_state() as parent:
        controller = make_mock_controller()
        controller.backend.job_feasibility.return_value = "no local GPU backend"
        controller.federation = FederationManager(
            peers, threads=get_thread_container(), store=ControllerFederationStore(parent._db)
        )
        service = make_controller_service(parent, log_client, controller, tmp_path)
        request = make_direct_job_request("train", priority_band=interactive)
        request.resources.cpu_millicores = cpu_millicores
        request.resources.device.gpu.CopyFrom(job_pb2.GpuDevice(variant="h100", count=8))
        service.launch_job(request, None)
        with parent._db.read_snapshot() as tx:
            promotions = controller.federation.plan_federation(build_queued_candidates(tx))
        assert [p.peer_id for p in promotions] == [expected_peer]


def test_availability_at_a_known_version_is_read_in_full():
    peer = _peer("cw", _StubConnection((_availability_backend("gpu", AVAILABILITY_METRIC_VERSION),)))
    manager = FederationManager([peer], threads=get_thread_container())
    peer.probe()
    ((backend,),) = [p.backends for p in manager.peer_availability()]
    assert backend.capacity == WorkingCapacity({"h100": 8}, {job_pb2.PRIORITY_BAND_BATCH: {"h100": 16}})


def test_availability_held_at_an_unknown_band_is_not_reclaimable():
    # A peer on a newer version can report a band this parent cannot rank. Ranking it
    # would raise in every assignment pass, so the parent leaves that capacity out.
    unknown_band = max(PRIORITY_BAND_VALUES) + 1
    backend = _availability_backend("gpu", AVAILABILITY_METRIC_VERSION)
    backend.availability.held_by_band.add(band=unknown_band, amounts={"h100": 8})
    peer = _peer("cw", _StubConnection((backend,)))
    manager = FederationManager([peer], threads=get_thread_container())
    peer.probe()
    ((projected,),) = [p.backends for p in manager.peer_availability()]
    assert projected.capacity == WorkingCapacity({"h100": 8}, {job_pb2.PRIORITY_BAND_BATCH: {"h100": 16}})


def test_availability_from_an_older_metric_version_is_still_read():
    # v1 reports free amounts and no band split. Its numbers are conservative under v2
    # semantics, so a rolling upgrade keeps gating on them rather than dropping the gate.
    backend = _availability_backend("gpu", 1)
    backend.availability.ClearField("held_by_band")
    peer = _peer("cw", _StubConnection((backend,)))
    manager = FederationManager([peer], threads=get_thread_container())
    peer.probe()
    ((projected,),) = [p.backends for p in manager.peer_availability()]
    assert projected.capacity == WorkingCapacity({"h100": 8}, {})


def test_availability_from_a_newer_metric_version_is_treated_as_unsupplied():
    # The parent cannot know what a future version's amounts mean, so it falls back to
    # shape-only matching for that backend instead of acting on numbers it misreads.
    peer = _peer("cw", _StubConnection((_availability_backend("gpu", AVAILABILITY_METRIC_VERSION + 1),)))
    manager = FederationManager([peer], threads=get_thread_container())
    peer.probe()
    ((backend,),) = [p.backends for p in manager.peer_availability()]
    assert backend.capacity is None
    assert backend.generation == 0


class _RecordingStub:
    """A controller stub that records the deadline each RPC was given."""

    def __init__(self):
        self.exec_timeout_ms = 0
        self.list_backends_timeout_ms: int | None = None

    def list_backends(self, _request, timeout_ms=None):
        self.list_backends_timeout_ms = timeout_ms
        return controller_pb2.Controller.ListBackendsResponse()

    def exec_in_container(self, request, timeout_ms):
        self.exec_timeout_ms = timeout_ms
        return controller_pb2.Controller.ExecInContainerResponse()

    def close(self):
        pass


def test_exec_proxy_deadline_outlasts_the_peer(monkeypatch):
    """The parent->peer exec hop must give the peer at least its own exec budget.

    A negative ("no caller limit") timeout is capped at EXEC_IN_CONTAINER_MAX_TIMEOUT
    on the peer, so the parent's deadline must clear that cap rather than collapse to
    the proxy margin; a positive timeout carries the caller's budget plus margin.
    """
    stub = _RecordingStub()
    monkeypatch.setattr(peer_module, "ControllerServiceClientSync", lambda **kwargs: stub)
    connection = peer_module._PeerRpcConnection("http://peer:10000", [])

    connection.exec_in_container(controller_pb2.Controller.ExecInContainerRequest(task_id="/u/j/0", timeout_seconds=-1))
    assert stub.exec_timeout_ms >= EXEC_IN_CONTAINER_MAX_TIMEOUT.to_ms()

    connection.exec_in_container(controller_pb2.Controller.ExecInContainerRequest(task_id="/u/j/0", timeout_seconds=30))
    assert stub.exec_timeout_ms > 30 * 1000


def test_heartbeat_rpc_has_a_finite_deadline(monkeypatch):
    stub = _RecordingStub()
    monkeypatch.setattr(peer_module, "ControllerServiceClientSync", lambda **kwargs: stub)
    connection = peer_module._PeerRpcConnection("http://peer:10000", [])

    connection.list_backends()

    assert stub.list_backends_timeout_ms is not None


@pytest.mark.parametrize("method, stall", [("sync", "body"), ("cancel", "headers")])
def test_peer_rpc_stall_times_out_and_next_sync_succeeds(monkeypatch, method, stall):
    monkeypatch.setattr(peer_module, "_PEER_RPC_TIMEOUT_MS", 200)
    release = threading.Event()
    response = controller_pb2.Controller.FederationSyncResponse(next_cursor="recovered").SerializeToString()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if stall == "headers" and not release.is_set():
                release.wait(timeout=3)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/proto")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            if not release.is_set():
                release.wait(timeout=3)
                return
            self.wfile.write(response)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = peer_module._PeerRpcConnection(f"http://127.0.0.1:{server.server_port}", [])
    request = controller_pb2.Controller.FederationSyncRequest(requester_id="parent")
    try:
        with pytest.raises(ConnectError) as exc_info:
            if method == "sync":
                connection.federation_sync(request)
            else:
                connection.terminate_job(JobName.from_string("/u/job"))
        assert exc_info.value.code == Code.DEADLINE_EXCEEDED

        release.set()
        assert connection.federation_sync(request).next_cursor == "recovered"
    finally:
        release.set()
        connection.shutdown()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class _BlockingStub(_StubConnection):
    """A peer connection whose ListBackends call does not return until released."""

    def __init__(self):
        super().__init__((_backend("blocked"),))
        self.entered = threading.Event()
        self.release = threading.Event()

    def list_backends(self) -> list[controller_pb2.Controller.BackendSummary]:
        self.entered.set()
        self.release.wait()
        return super().list_backends()


class _TimeoutOnceStub(_StubConnection):
    """A peer connection whose first heartbeat exceeds its deadline."""

    def __init__(self):
        super().__init__((_backend("recovered"),))
        self.timed_out = False

    def list_backends(self) -> list[controller_pb2.Controller.BackendSummary]:
        if not self.timed_out:
            self.timed_out = True
            raise ConnectError(Code.DEADLINE_EXCEEDED, "Request timed out")
        return super().list_backends()


def test_heartbeat_loop_retries_after_rpc_deadline_exceeded():
    peer = _peer("recovering", _TimeoutOnceStub())

    with thread_container_scope() as threads:
        manager = FederationManager([peer], threads=threads, heartbeat_interval=Duration.from_seconds(0.02))
        manager.start()
        try:
            recovered = ExponentialBackoff(initial=0.01, maximum=0.05).wait_until(
                lambda: manager.peer_summaries()[0].reachable,
                timeout=Duration.from_seconds(0.5),
            )
            assert recovered
            assert manager.peer_summaries()[0].backends[0].backend_id == "recovered"
        finally:
            manager.stop()


def test_stalled_peer_does_not_stop_other_peer_heartbeats():
    healthy_connection = _StubConnection((_backend("first"),))
    healthy_peer = _peer("healthy", healthy_connection)
    blocked_connection = _BlockingStub()
    blocked_peer = _peer("blocked", blocked_connection)

    with thread_container_scope() as threads:
        manager = FederationManager(
            [healthy_peer, blocked_peer],
            threads=threads,
            heartbeat_interval=Duration.from_seconds(0.02),
        )
        manager.start()
        try:
            assert blocked_connection.entered.wait(timeout=1.0)
            healthy_connection.backends = (_backend("second"),)
            refreshed = ExponentialBackoff(initial=0.01, maximum=0.05).wait_until(
                lambda: manager.peer_summaries()[1].backends[0].backend_id == "second",
                timeout=Duration.from_seconds(0.5),
            )
            assert refreshed
        finally:
            blocked_connection.release.set()
            manager.stop()


def test_heartbeat_loop_refreshes_backends_and_stop_releases_connections():
    connection = _StubConnection((_backend("cpu-fleet"),))
    peer = _peer("local", connection)
    with thread_container_scope() as threads:
        manager = FederationManager([peer], threads=threads, heartbeat_interval=Duration.from_seconds(0.02))
        manager.start()
        try:
            reached = ExponentialBackoff(initial=0.01, maximum=0.1).wait_until(
                lambda: peer.heartbeat().reachable, timeout=Duration.from_seconds(3.0)
            )
            assert reached
            assert [b.backend_id for b in manager.peer_summaries()[0].backends] == ["cpu-fleet"]
        finally:
            manager.stop()
    assert connection.shutdown_count == 1


def test_manager_without_peers_is_inert():
    with thread_container_scope() as threads:
        manager = FederationManager([], threads=threads)
        manager.start()  # nothing to probe; no heartbeat thread
        assert manager.peer_summaries() == []
        request = RoutingRequest(constraints=[], local_feasible=True)
        assert manager.classify_submit(request).disposition == SubmitDisposition.LOCAL
        manager.stop()  # idempotent no-op


def test_build_peers_orders_by_id_and_uses_injected_factory():
    created: list[str] = []

    def fake_connect(config: PeerConfig) -> _StubConnection:
        created.append(config.controller_address)
        return _StubConnection((_backend("cpu-fleet"),))

    peers = build_peers(
        {
            "b": PeerConfig(controller_address="http://b"),
            "a": PeerConfig(controller_address="http://a"),
        },
        connect=fake_connect,
    )
    assert [peer.peer_id for peer in peers] == ["a", "b"]
    assert created == ["http://a", "http://b"]


# ---------------------------------------------------------------------------
# router decision matrix
# ---------------------------------------------------------------------------


def test_router_prefers_local_when_feasible_even_with_a_reachable_peer():
    peer = _peer("cw", _StubConnection((_device_backend("tpu-fleet", "tpu"),)))
    peer.probe()
    request = RoutingRequest(constraints=[_device_constraint("tpu")], local_feasible=True)
    plan = PeerRouter([peer]).classify(request)
    assert plan.disposition == SubmitDisposition.LOCAL
    assert plan.pinned_peer_id == ""


def test_router_queues_when_local_infeasible_and_a_peer_can_host():
    peer = _peer("cw", _StubConnection((_device_backend("tpu-fleet", "tpu"),)))
    peer.probe()
    request = RoutingRequest(constraints=[_device_constraint("tpu")], local_feasible=False)
    plan = PeerRouter([peer]).classify(request)
    # Submit does not pick a peer — it queues; the tick assigns by availability.
    assert plan.disposition == SubmitDisposition.QUEUE
    assert plan.pinned_peer_id == ""


def test_router_rejects_when_no_peer_can_host_the_shape():
    # The peer only advertises CPU; a TPU job it cannot host is rejected now (no queue
    # could help) rather than wedged on an incapable peer.
    peer = _peer("cw", _StubConnection((_device_backend("cpu-fleet", "cpu"),)))
    peer.probe()
    request = RoutingRequest(constraints=[_device_constraint("tpu")], local_feasible=False)
    assert PeerRouter([peer]).classify(request).disposition == SubmitDisposition.REJECT


def test_router_rejects_when_the_only_shape_matching_peer_is_unreachable():
    connection = _StubConnection((_device_backend("tpu-fleet", "tpu"),))
    peer = _peer("cw", connection)
    peer.probe()
    connection.fail = True
    peer.probe()  # now unreachable; its last-known backends are stale
    request = RoutingRequest(constraints=[_device_constraint("tpu")], local_feasible=False)
    assert PeerRouter([peer]).classify(request).disposition == SubmitDisposition.REJECT


def test_router_cluster_pin_queues_to_the_peer_even_when_locally_feasible():
    peer = _peer("cw", _StubConnection((_device_backend("tpu-fleet", "tpu"),)))
    peer.probe()
    request = RoutingRequest(constraints=[], local_feasible=True, cluster_pin="cw")
    plan = PeerRouter([peer]).classify(request)
    assert plan.disposition == SubmitDisposition.QUEUE
    assert plan.pinned_peer_id == "cw"


def test_router_queues_a_gpu_job_to_a_peer_advertising_the_matching_variant():
    # The matching mechanism: a peer whose backend advertises device-type=gpu and the
    # requested device-variant can host a GPU job (both routing constraints satisfied),
    # so an unpinned job queues for peer availability instead of being rejected.
    peer = _peer("cw", _StubConnection((_gpu_backend("h100-fleet", "h100"),)))
    peer.probe()
    request = RoutingRequest(constraints=_gpu_constraints("h100"), local_feasible=False)
    plan = PeerRouter([peer]).classify(request)
    assert plan.disposition == SubmitDisposition.QUEUE
    assert plan.pinned_peer_id == ""


@pytest.mark.parametrize(
    "variant, capacity_type, disposition",
    [
        (" H100 ", CapacityType.ON_DEMAND, SubmitDisposition.QUEUE),
        ("A100", CapacityType.ON_DEMAND, SubmitDisposition.REJECT),
        ("H100", CapacityType.PREEMPTIBLE, SubmitDisposition.REJECT),
    ],
)
def test_cpu_reserve_routes_only_to_a_compatible_peer(variant, capacity_type, disposition):
    config = IrisClusterConfig(
        scale_groups={
            "workers": ScaleGroupConfig(
                name="workers",
                num_vms=1,
                resources=ScaleGroupResources(
                    device_type=AcceleratorType.GPU, device_variant=variant, capacity_type=capacity_type
                ),
            )
        }
    )
    backend = _backend(
        "fleet",
        advertised_attributes={
            key: controller_pb2.StringList(values=sorted(values))
            for key, values in backend_attribute_sets(config).items()
        },
        # A CPU reservation can use a peer with no free GPUs.
        availability=controller_pb2.Controller.ResourceAvailability(
            version=AVAILABILITY_METRIC_VERSION, observation_epoch_ms=1000, amounts={"h100": 0}
        ),
    )
    peer = _peer("cw", _StubConnection((backend,)))
    peer.probe()
    constraints = [availability_constraint("H100"), preemptible_constraint(False)]
    candidate = QueuedCandidate(
        job_id=JobName.from_string("/u/cpu-reserve"),
        pinned_peer_id="",
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        submitted_at_ms=0,
        shape_constraints=constraints,
        availability_gate=peer_availability_gate(job_pb2.DeviceConfig(cpu=job_pb2.CpuDevice()), replicas=1),
        replicas=1,
        node_request={},
    )

    with thread_container_scope() as threads:
        manager = FederationManager([peer], threads=threads)
        plan = manager.classify_submit(RoutingRequest(constraints=constraints, local_feasible=False))
        assert plan.disposition == disposition
        promotions = manager.plan_federation([candidate])

    if disposition == SubmitDisposition.QUEUE:
        assert plan.pinned_peer_id == ""
        assert [(p.job_id, p.peer_id, p.backend_id, p.reserved) for p in promotions] == [
            (candidate.job_id, "cw", "fleet", {})
        ]
    else:
        assert promotions == []


def test_router_rejects_a_gpu_job_when_a_peer_advertises_no_device_attributes():
    # A peer backend that advertises nothing cannot satisfy device-type=gpu, so an
    # auto-match GPU job is rejected — the operational gap that keeps GPU auto-federation
    # off until the backend advertises its device attributes (a pin still bypasses this).
    peer = _peer("cw", _StubConnection((_backend("gpu-fleet"),)))
    peer.probe()
    request = RoutingRequest(constraints=_gpu_constraints("h100"), local_feasible=False)
    assert PeerRouter([peer]).classify(request).disposition == SubmitDisposition.REJECT


def test_router_pin_queues_a_gpu_peer_even_without_advertised_attributes():
    # An explicit pin queues to that peer regardless of advertised capability, so a GPU
    # handoff to CoreWeave works even when auto-match would not (see the case above).
    peer = _peer("cw", _StubConnection((_backend("gpu-fleet"),)))
    peer.probe()
    request = RoutingRequest(constraints=_gpu_constraints("h100"), local_feasible=False, cluster_pin="cw")
    plan = PeerRouter([peer]).classify(request)
    assert plan.disposition == SubmitDisposition.QUEUE
    assert plan.pinned_peer_id == "cw"


# ---------------------------------------------------------------------------
# submitter allowlist (auth.allowed_submitters, enforced by the cluster the job lands on)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "allowed, user, admitted",
    [
        (["*"], "anyone@anywhere.com", True),
        (["*@openathena.ai"], "alice@openathena.ai", True),
        (["*@openathena.ai"], "alice@OPENATHENA.AI", True),  # domain match is case-insensitive
        (["*@openathena.ai"], "mallory@evil.com", False),
        (["*@openathena.ai"], "local_admin", False),  # no @ — never a domain match
        (["alice@openathena.ai"], "alice@openathena.ai", True),  # exact identity
        (["alice@openathena.ai"], "bob@openathena.ai", False),
    ],
)
def test_user_admitted_matches_wildcard_domain_and_exact(allowed, user, admitted):
    assert user_admitted(allowed, user) is admitted
