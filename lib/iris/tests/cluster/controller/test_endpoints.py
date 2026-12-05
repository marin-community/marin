# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Service-endpoint leasing, end to end.

Covers the leased projection (expiry/sweep), the ``EndpointServiceImpl``
register-or-renew RPC, and the ``EndpointClient`` driving that real service in
process. The lease *renewer* is exercised separately against a deterministic
clock, since its behavior is "when does it re-register", which real wall-clock
time cannot observe.
"""

import uuid
from pathlib import Path

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.bundle import BundleStore
from iris.cluster.client.endpoint_client import EndpointClient, EndpointLeaseRenewer, renew_interval
from iris.cluster.config import AuthConfig
from iris.cluster.controller import ops
from iris.cluster.controller.auth import MAX_ENDPOINT_TOKEN_TTL_SECONDS, create_controller_auth
from iris.cluster.controller.endpoint_service import EndpointServiceImpl
from iris.cluster.controller.endpoints import (
    ENDPOINT_LEASE,
    MIN_ENDPOINT_LEASE,
    ProxyRegistryReset,
)
from iris.cluster.controller.projections.endpoints import EndpointRow
from iris.cluster.controller.pruner import prune_old_data
from iris.cluster.controller.reconcile import dispatch
from iris.cluster.controller.schema import tasks_table
from iris.cluster.controller.service import ControllerServiceImpl
from iris.cluster.types import PROXY_TIMEOUT_METADATA_KEY, JobName, TaskAttempt
from iris.rpc import controller_pb2, job_pb2
from iris.testing.controller import make_job_request, query_task, submit_job
from iris.time_proto import duration_to_proto
from rigging.server_auth import VerifiedIdentity, identity_scope
from rigging.timing import Duration, ExponentialBackoff, Timestamp
from rigging.token_authority import generate_ed25519_keypair
from sqlalchemy import update as sa_update


def _service(state, *, lease: Duration = ENDPOINT_LEASE) -> EndpointServiceImpl:
    return EndpointServiceImpl(db=state._db, lease=lease)


def _row(endpoint_id: str, name: str, task_id: JobName, *, lease_deadline: Timestamp | None) -> EndpointRow:
    return EndpointRow(
        endpoint_id=endpoint_id,
        name=name,
        address="h:1",
        task_id=task_id,
        metadata={},
        registered_at=Timestamp.now(),
        lease_deadline=lease_deadline,
    )


def _register_request(
    name: str,
    task_id: JobName,
    *,
    attempt_id: int,
    attempt_uid: str = "",
    endpoint_id: str = "",
    address: str = "h:1",
    lease: Duration | None = None,
) -> controller_pb2.Controller.RegisterEndpointRequest:
    return controller_pb2.Controller.RegisterEndpointRequest(
        name=name,
        address=address,
        task_id=task_id.to_wire(),
        attempt_id=attempt_id,
        attempt_uid=attempt_uid,
        endpoint_id=endpoint_id,
        lease_duration=duration_to_proto(lease) if lease is not None else None,
    )


def _live_task(state) -> tuple[JobName, int]:
    """Submit a job and return its single task with its current attempt id."""
    task = submit_job(state, "j", make_job_request("j"))[0].task_id
    return task, query_task(state, task).current_attempt_id


class _ServiceStub:
    """In-process ``EndpointStub`` over a real ``EndpointServiceImpl``.

    Drives the actual leased registry — reads go through the projection — while
    recording register/unregister RPCs and optionally failing so tests can
    exercise the retry and best-effort-close paths.
    """

    def __init__(self, service: EndpointServiceImpl, *, fail_register: bool = False, fail_unregister: bool = False):
        self._service = service
        self._fail_register = fail_register
        self._fail_unregister = fail_unregister
        self.registered: list[controller_pb2.Controller.RegisterEndpointRequest] = []
        self.unregistered: list[str] = []
        self.closed = False

    def register_endpoint(self, request, *, timeout_ms=None):
        self.registered.append(request)
        if self._fail_register:
            raise RuntimeError("controller unavailable")
        return self._service.register_endpoint(request, None)

    def unregister_endpoint(self, request, *, timeout_ms=None):
        if self._fail_unregister:
            raise RuntimeError("controller unavailable")
        self.unregistered.append(request.endpoint_id)
        return self._service.unregister_endpoint(request, None)

    def list_endpoints(self, request, *, timeout_ms=None):
        return self._service.list_endpoints(request, None)

    def close(self):
        self.closed = True


# --- Projection: expiry hides rows from reads --------------------------------


def test_expired_lease_hidden_from_reads(state):
    task = submit_job(state, "j", make_job_request("j"))[0].task_id
    past = Timestamp.now().add(Duration.from_ms(-1000))
    future = Timestamp.now().add(Duration.from_hours(1))
    with state._db.transaction() as cur:
        state._endpoints.add(cur, _row("dead", "svc", task, lease_deadline=past))
        state._endpoints.add(cur, _row("live", "svc", task, lease_deadline=future))

    service = _service(state)
    listed = service.list_endpoints(controller_pb2.Controller.ListEndpointsRequest(prefix="svc", exact=True), None)
    assert [endpoint.endpoint_id for endpoint in listed.endpoints] == ["live"]
    assert service.resolve_endpoint("svc") == "h:1"


def test_sweep_expired_deletes_only_expired(state):
    task = submit_job(state, "j", make_job_request("j"))[0].task_id
    past = Timestamp.now().add(Duration.from_ms(-1000))
    future = Timestamp.now().add(Duration.from_hours(1))
    with state._db.transaction() as cur:
        state._endpoints.add(cur, _row("dead", "a", task, lease_deadline=past))
        state._endpoints.add(cur, _row("live", "b", task, lease_deadline=future))

    result = prune_old_data(
        state._db,
        state._health,
        job_retention=Duration.from_hours(1),
        worker_retention=Duration.from_hours(1),
        slice_retention=Duration.from_hours(1),
        pause_between_s=0,
    )

    service = _service(state)
    listed = service.list_endpoints(controller_pb2.Controller.ListEndpointsRequest(), None)
    assert result.endpoints_deleted == 1
    assert [endpoint.endpoint_id for endpoint in listed.endpoints] == ["live"]


# --- EndpointService: register-or-renew --------------------------------------


def test_register_returns_lease_duration(state):
    task, attempt = _live_task(state)
    svc = _service(state)

    response = svc.register_endpoint(_register_request("svc", task, attempt_id=attempt), None)

    assert response.endpoint_id
    assert response.lease_duration.milliseconds == ENDPOINT_LEASE.to_ms()
    listed = svc.list_endpoints(controller_pb2.Controller.ListEndpointsRequest(prefix="svc", exact=True), None)
    assert [(endpoint.name, endpoint.address) for endpoint in listed.endpoints] == [("svc", "h:1")]


def test_proxy_registry_publishes_deltas_and_snapshots(state):
    task, attempt = _live_task(state)
    service = _service(state)
    deltas = []
    service.subscribe_proxy_updates(deltas.append)

    response = service.register_endpoint(
        _register_request("svc", task, attempt_id=attempt, endpoint_id="endpoint-1"),
        None,
    )
    service.register_system_endpoint("/system/log-server", "http://logs:9000")

    assert response.endpoint_id == "endpoint-1"
    assert [(delta.base_generation, delta.next_generation) for delta in deltas] == [(0, 1), (1, 2)]
    assert [mapping.endpoint_id for mapping in deltas[0].upserts] == ["endpoint-1"]
    assert [mapping.endpoint_id for mapping in deltas[1].upserts] == ["system:/system/log-server"]

    snapshot = service.proxy_registry_snapshot()
    assert snapshot.generation == 2
    assert {mapping.endpoint_id for mapping in snapshot.endpoints} == {
        "endpoint-1",
        "system:/system/log-server",
    }

    service.unregister_endpoint(
        controller_pb2.Controller.UnregisterEndpointRequest(endpoint_id="endpoint-1"),
        None,
    )
    assert deltas[-1].base_generation == 2
    assert deltas[-1].next_generation == 3
    assert deltas[-1].deletes == ("endpoint-1",)


def test_proxy_registry_omits_tcp_endpoint_without_hiding_it(state):
    task, attempt = _live_task(state)
    service = _service(state)
    updates = []
    service.subscribe_proxy_updates(updates.append)
    service.register_system_endpoint("/system/log-server", "http://logs:9000")
    updates.clear()

    service.register_endpoint(
        _register_request(
            "jax-coordinator",
            task,
            attempt_id=attempt,
            endpoint_id="tcp-endpoint",
            address="tcp://10.0.0.1:8476",
        ),
        None,
    )

    [delta] = updates
    assert delta.upserts == ()
    assert delta.deletes == ("tcp-endpoint",)
    assert [mapping.endpoint_id for mapping in service.proxy_registry_snapshot().endpoints] == [
        "system:/system/log-server"
    ]
    listed = service.list_endpoints(
        controller_pb2.Controller.ListEndpointsRequest(prefix="jax-coordinator", exact=True),
        None,
    )
    assert [(endpoint.endpoint_id, endpoint.address) for endpoint in listed.endpoints] == [
        ("tcp-endpoint", "tcp://10.0.0.1:8476")
    ]


def test_proxy_registry_requires_snapshot_after_database_replace(state, tmp_path: Path):
    service = _service(state)
    updates = []
    service.subscribe_proxy_updates(updates.append)
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir()
    state._db.backup_to(backup_dir / "controller.sqlite3")
    state._db.backup_to(backup_dir / "auth.sqlite3")

    state._db.replace_from(backup_dir)

    assert len(updates) == 1
    reset = updates[0]
    assert isinstance(reset, ProxyRegistryReset)
    assert service.proxy_registry_snapshot().generation == 1


def test_register_honors_and_clamps_requested_lease(state):
    task, attempt = _live_task(state)
    svc = _service(state)  # ceiling is the default ENDPOINT_LEASE

    def granted(lease: Duration) -> int:
        request = _register_request("svc", task, attempt_id=attempt, lease=lease)
        return svc.register_endpoint(request, None).lease_duration.milliseconds

    assert granted(Duration.from_minutes(10)) == Duration.from_minutes(10).to_ms()  # in range → honored
    assert granted(Duration.from_seconds(1)) == MIN_ENDPOINT_LEASE.to_ms()  # below floor → clamped up
    assert granted(Duration.from_hours(999)) == ENDPOINT_LEASE.to_ms()  # above ceiling → clamped down


def test_reregister_renews_expired_endpoint(state):
    """Re-registering the same endpoint_id renews its lease, bringing an expired
    endpoint back into reads — the register-or-renew contract."""
    task, attempt = _live_task(state)
    endpoint_id = str(uuid.uuid4())
    expired = _service(state, lease=Duration.from_ms(0))
    live = _service(state, lease=Duration.from_hours(72))

    expired.register_endpoint(_register_request("svc", task, attempt_id=attempt, endpoint_id=endpoint_id), None)
    initially_listed = expired.list_endpoints(
        controller_pb2.Controller.ListEndpointsRequest(prefix="svc", exact=True), None
    )
    assert initially_listed.endpoints == []

    renewed = live.register_endpoint(_register_request("svc", task, attempt_id=attempt, endpoint_id=endpoint_id), None)
    assert renewed.endpoint_id == endpoint_id
    listed = live.list_endpoints(controller_pb2.Controller.ListEndpointsRequest(prefix="svc", exact=True), None)
    assert [endpoint.endpoint_id for endpoint in listed.endpoints] == [endpoint_id]


def test_register_terminal_task_raises(state):
    task = submit_job(state, "j", make_job_request("j"))[0].task_id
    with state._db.transaction() as tx:
        tx.execute(
            sa_update(tasks_table).where(tasks_table.c.task_id == task).values(state=job_pb2.TASK_STATE_SUCCEEDED)
        )
    svc = _service(state)

    with pytest.raises(ConnectError) as excinfo:
        svc.register_endpoint(_register_request("svc", task, attempt_id=0), None)
    assert excinfo.value.code is Code.FAILED_PRECONDITION


def test_register_rejects_stale_attempt_uid_after_job_resubmit(state):
    """A zombie pod from a cancelled incarnation (same task_id and attempt_id=0, older
    attempt_uid) cannot overwrite the replacement incarnation's endpoint, while legacy
    clients omitting attempt_uid remain accepted."""
    svc = _service(state)
    tasks_v1 = submit_job(state, "svc-job", make_job_request("svc-job"))
    task_id = tasks_v1[0].task_id
    job_id = task_id.parent
    assert job_id is not None
    with state._db.transaction() as cur:
        batch_v1 = dispatch.drain_for_dispatch(cur)
    old_uid = batch_v1.tasks_to_run[0].attempt_uid
    assert old_uid

    svc.register_endpoint(
        _register_request("/test-user/svc-job", task_id, attempt_id=0, attempt_uid=old_uid, address="old:1"),
        None,
    )
    assert svc.resolve_endpoint("/test-user/svc-job") == "old:1"

    # Cancel, remove, and resubmit under the same job name -> attempt_id resets to 0 with a new uid.
    with state._db.transaction() as cur:
        ops.job.cancel(cur, job_id=job_id, reason="cancelled")
        ops.job.remove_finished(cur, job_id)
    submit_job(state, "svc-job", make_job_request("svc-job"))
    with state._db.transaction() as cur:
        batch_v2 = dispatch.drain_for_dispatch(cur)
    new_uid = batch_v2.tasks_to_run[0].attempt_uid
    assert new_uid
    assert new_uid != old_uid

    svc.register_endpoint(
        _register_request("/test-user/svc-job", task_id, attempt_id=0, attempt_uid=new_uid, address="new:2"),
        None,
    )
    assert svc.resolve_endpoint("/test-user/svc-job") == "new:2"

    # Zombie re-registration with stale attempt_uid must fail and leave the live endpoint intact.
    with pytest.raises(ConnectError) as excinfo:
        svc.register_endpoint(
            _register_request("/test-user/svc-job", task_id, attempt_id=0, attempt_uid=old_uid, address="old:1"),
            None,
        )
    assert excinfo.value.code is Code.FAILED_PRECONDITION
    assert svc.resolve_endpoint("/test-user/svc-job") == "new:2"

    # Rolling-upgrade compatibility: an older client omitting attempt_uid still registers.
    svc.register_endpoint(
        _register_request("/test-user/svc-job", task_id, attempt_id=0, attempt_uid="", address="legacy:3"),
        None,
    )
    assert svc.resolve_endpoint("/test-user/svc-job") == "legacy:3"


def test_system_endpoints_resolve_and_list(state):
    svc = _service(state)
    svc.register_system_endpoint("/system/log-server", "logs:9000")

    assert svc.resolve_endpoint("/system/log-server") == "logs:9000"
    listed = svc.list_endpoints(
        controller_pb2.Controller.ListEndpointsRequest(prefix="/system/log-server", exact=True), None
    )
    assert [(e.name, e.address) for e in listed.endpoints] == [("/system/log-server", "logs:9000")]


# --- Per-endpoint access mode --------------------------------------------------


def _register_with_access(name, task, attempt, access):
    return controller_pb2.Controller.RegisterEndpointRequest(
        name=name, address="h:1", task_id=task.to_wire(), attempt_id=attempt, access=access
    )


def test_register_defaults_to_private_and_persists_access(state):
    """UNSPECIFIED registers as PRIVATE; an explicit mode is stored and resolved."""
    task, attempt = _live_task(state)
    svc = _service(state)

    svc.register_endpoint(_register_with_access("/j/private", task, attempt, 0), None)  # UNSPECIFIED
    svc.register_endpoint(
        _register_with_access("/j/link", task, attempt, controller_pb2.Controller.ENDPOINT_ACCESS_LINK), None
    )

    listed = svc.list_endpoints(controller_pb2.Controller.ListEndpointsRequest(prefix="/j/"), None)
    access_by_name = {endpoint.name: endpoint.access for endpoint in listed.endpoints}
    assert access_by_name == {
        "/j/private": controller_pb2.Controller.ENDPOINT_ACCESS_PRIVATE,
        "/j/link": controller_pb2.Controller.ENDPOINT_ACCESS_LINK,
    }


@pytest.mark.parametrize(
    ("metadata_value", "expected"),
    [
        ({PROXY_TIMEOUT_METADATA_KEY: "600"}, 600.0),  # registered override surfaces
        ({}, None),  # unset -> proxy default
        ({PROXY_TIMEOUT_METADATA_KEY: "nope"}, None),  # non-numeric -> ignored
        ({PROXY_TIMEOUT_METADATA_KEY: "0"}, None),  # non-positive -> ignored
    ],
)
def test_proxy_registry_reads_timeout_metadata(state, metadata_value, expected):
    """The native registry carries a valid timeout override or the default marker."""
    task, attempt = _live_task(state)
    svc = _service(state)
    svc.register_endpoint(
        controller_pb2.Controller.RegisterEndpointRequest(
            name="/serve/foo",
            address="up:8000",
            task_id=task.to_wire(),
            attempt_id=attempt,
            metadata=metadata_value,
        ),
        None,
    )
    [mapping] = svc.proxy_registry_snapshot().endpoints
    assert mapping.timeout_seconds == expected


def test_resolve_task_endpoint_returns_owner_row(state):
    task, attempt = _live_task(state)
    svc = _service(state)
    svc.register_endpoint(_register_with_access("/serve/foo", task, attempt, 0), None)

    row = svc.resolve_task_endpoint("/serve/foo")
    assert row is not None and row.task_id == task
    assert svc.resolve_task_endpoint("serve.foo") is not None  # dotted form too
    # /system/ endpoints have no owning task and are not returned.
    svc.register_system_endpoint("/system/log-server", "logs:9000")
    assert svc.resolve_task_endpoint("/system/log-server") is None


# --- MintEndpointToken RPC -----------------------------------------------------


def _mint_service(state, mock_controller, log_client, tmp_path):
    """A ControllerServiceImpl with auth enabled (a provider ⇒ owner authz on)."""
    auth = create_controller_auth(
        AuthConfig(trusted_cidrs=["10.0.0.0/8"]),
        cluster_name="test-cluster",
        signing_key_pem=generate_ed25519_keypair().private_pem,
    )
    endpoint_service = EndpointServiceImpl(db=state._db)
    service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "bundles")),
        log_client=log_client,
        db=state._db,
        auth=auth,
        endpoint_service=endpoint_service,
    )
    return service, endpoint_service, auth


def _mint_request(name, ttl=None):
    return controller_pb2.Controller.MintEndpointTokenRequest(
        endpoint_name=name, ttl=duration_to_proto(ttl) if ttl is not None else None
    )


def test_mint_endpoint_token_by_owner(state, mock_controller, log_client, tmp_path):
    """The endpoint's owning user mints a scoped token bound to its wire name."""
    task, attempt = _live_task(state)  # owner segment is the job's user
    service, endpoint_service, auth = _mint_service(state, mock_controller, log_client, tmp_path)
    endpoint_service.register_endpoint(
        _register_with_access("/serve/foo", task, attempt, controller_pb2.Controller.ENDPOINT_ACCESS_LINK), None
    )

    with identity_scope(VerifiedIdentity(user_id=task.user, role="user")):
        resp = service.mint_endpoint_token(_mint_request("/serve/foo"), None)

    identity = auth.jwt_manager.verify(resp.token)
    assert identity.audience == "/serve/foo"
    assert resp.HasField("expires_at")


def test_mint_endpoint_token_denies_non_owner(state, mock_controller, log_client, tmp_path):
    task, attempt = _live_task(state)
    service, endpoint_service, _ = _mint_service(state, mock_controller, log_client, tmp_path)
    endpoint_service.register_endpoint(
        _register_with_access("/serve/foo", task, attempt, controller_pb2.Controller.ENDPOINT_ACCESS_LINK), None
    )

    with identity_scope(VerifiedIdentity(user_id="intruder", role="user")), pytest.raises(ConnectError) as exc:
        service.mint_endpoint_token(_mint_request("/serve/foo"), None)
    assert exc.value.code is Code.PERMISSION_DENIED


def test_mint_endpoint_token_unknown_endpoint(state, mock_controller, log_client, tmp_path):
    service, _, _ = _mint_service(state, mock_controller, log_client, tmp_path)
    with identity_scope(VerifiedIdentity(user_id="owner", role="admin")), pytest.raises(ConnectError) as exc:
        service.mint_endpoint_token(_mint_request("/serve/missing"), None)
    assert exc.value.code is Code.NOT_FOUND


def test_mint_endpoint_token_clamps_ttl(state, mock_controller, log_client, tmp_path, monkeypatch):
    """A requested TTL above the ceiling is clamped down to the ceiling, not honored verbatim."""
    now = Timestamp.from_ms(1_800_000_000_000)
    monkeypatch.setattr(Timestamp, "now", classmethod(lambda cls: now))
    task, attempt = _live_task(state)
    service, endpoint_service, _ = _mint_service(state, mock_controller, log_client, tmp_path)
    endpoint_service.register_endpoint(
        _register_with_access("/serve/foo", task, attempt, controller_pb2.Controller.ENDPOINT_ACCESS_LINK), None
    )

    with identity_scope(VerifiedIdentity(user_id=task.user, role="user")):
        # A month is well past the week-long ceiling, so the result pins to the max.
        resp = service.mint_endpoint_token(_mint_request("/serve/foo", ttl=Duration.from_hours(24 * 30)), None)

    assert resp.expires_at.epoch_ms == now.epoch_ms() + MAX_ENDPOINT_TOKEN_TTL_SECONDS * 1000


def test_mint_endpoint_token_honors_multiday_ttl(state, mock_controller, log_client, tmp_path, monkeypatch):
    """A multi-day TTL under the week ceiling is honored — the long-running datagen/eval case."""
    now = Timestamp.from_ms(1_800_000_000_000)
    monkeypatch.setattr(Timestamp, "now", classmethod(lambda cls: now))
    task, attempt = _live_task(state)
    service, endpoint_service, _ = _mint_service(state, mock_controller, log_client, tmp_path)
    endpoint_service.register_endpoint(
        _register_with_access("/serve/foo", task, attempt, controller_pb2.Controller.ENDPOINT_ACCESS_LINK), None
    )

    requested = Duration.from_hours(96)
    with identity_scope(VerifiedIdentity(user_id=task.user, role="user")):
        resp = service.mint_endpoint_token(_mint_request("/serve/foo", ttl=requested), None)

    assert resp.expires_at.epoch_ms == now.epoch_ms() + requested.to_ms()


# --- EndpointClient: registers and keeps leases against the real service ------


def test_register_resolves_through_service(state):
    task, attempt = _live_task(state)
    stub = _ServiceStub(_service(state))
    client = EndpointClient(stub)

    endpoint_id = client.register("svc", "h:1", TaskAttempt(task_id=task, attempt_id=attempt))

    assert [r.endpoint_id for r in stub.registered] == [endpoint_id]
    listed = stub.list_endpoints(controller_pb2.Controller.ListEndpointsRequest(prefix="svc", exact=True))
    assert [(endpoint.endpoint_id, endpoint.address) for endpoint in listed.endpoints] == [(endpoint_id, "h:1")]
    client.close()


def test_close_unregisters_each_registered_endpoint(state):
    task, attempt = _live_task(state)
    stub = _ServiceStub(_service(state))
    client = EndpointClient(stub)
    first = client.register("a", "h:1", TaskAttempt(task_id=task, attempt_id=attempt))
    second = client.register("b", "h:2", TaskAttempt(task_id=task, attempt_id=attempt))

    client.close()

    assert sorted(stub.unregistered) == sorted([first, second])
    assert stub.closed
    assert stub.list_endpoints(controller_pb2.Controller.ListEndpointsRequest()).endpoints == []


def test_unregister_then_close_does_not_redelete(state):
    task, attempt = _live_task(state)
    stub = _ServiceStub(_service(state))
    client = EndpointClient(stub)
    endpoint_id = client.register("svc", "h:1", TaskAttempt(task_id=task, attempt_id=attempt))

    client.unregister(endpoint_id)
    client.close()

    # Unregistered exactly once: close() must not re-issue a delete for an
    # endpoint already removed from the registry.
    assert stub.unregistered == [endpoint_id]


def test_close_is_best_effort_when_unregister_fails(state):
    task, attempt = _live_task(state)
    stub = _ServiceStub(_service(state), fail_unregister=True)
    client = EndpointClient(stub)
    client.register("svc", "h:1", TaskAttempt(task_id=task, attempt_id=attempt))

    # A failing delete must not abort shutdown; the stub is still closed and the
    # lease is left to expire on its own.
    client.close()

    assert stub.closed


# --- Lease renewer: re-registers on a deterministic clock --------------------


def test_due_lease_is_reregistered_with_same_request(state):
    task, attempt = _live_task(state)
    stub = _ServiceStub(_service(state))
    renewer = EndpointLeaseRenewer(stub.register_endpoint)
    request = _register_request("svc", task, attempt_id=attempt, endpoint_id="e1")
    start = Timestamp.now()
    renewer.track(request, Duration.from_hours(24), now=start)

    interval = renew_interval(Duration.from_hours(24))
    renewer.tick(now=start.add(interval).add(Duration.from_ms(-1)))
    assert stub.registered == []  # not yet due
    renewer.tick(now=start.add(interval).add(Duration.from_ms(1)))
    assert stub.registered == [request]  # re-sent, which the service treats as a renew
    listed = stub.list_endpoints(controller_pb2.Controller.ListEndpointsRequest(prefix="svc", exact=True))
    assert [endpoint.endpoint_id for endpoint in listed.endpoints] == ["e1"]


def test_renewal_paces_off_the_granted_lease(state):
    # Lease asks for a 24h cadence but the service grants 30m; later renewals
    # must follow the grant, not the original ask.
    task, attempt = _live_task(state)
    stub = _ServiceStub(_service(state, lease=Duration.from_minutes(30)))
    renewer = EndpointLeaseRenewer(stub.register_endpoint)
    start = Timestamp.now()
    renewer.track(
        _register_request("svc", task, attempt_id=attempt, endpoint_id="e1"), Duration.from_hours(24), now=start
    )

    first = start.add(renew_interval(Duration.from_hours(24)))
    renewer.tick(now=first.add(Duration.from_ms(1)))
    assert len(stub.registered) == 1

    # One granted interval (10m) later it renews again — far sooner than the 8h
    # the original 24h lease would have implied.
    granted_interval = renew_interval(Duration.from_minutes(30))
    renewer.tick(now=first.add(granted_interval).add(Duration.from_ms(-1)))
    assert len(stub.registered) == 1  # not yet due under the granted cadence
    renewer.tick(now=first.add(granted_interval).add(Duration.from_ms(1)))
    assert len(stub.registered) == 2


def test_failed_renewal_keeps_lease_and_retries(state):
    stub = _ServiceStub(_service(state), fail_register=True)
    renewer = EndpointLeaseRenewer(stub.register_endpoint)
    start = Timestamp.now()
    renewer.track(
        _register_request("svc", JobName.from_wire("/u/j/0"), attempt_id=0, endpoint_id="e1"),
        Duration.from_hours(24),
        now=start,
    )

    due = start.add(renew_interval(Duration.from_hours(24))).add(Duration.from_ms(1))
    renewer.tick(now=due)  # must not raise
    assert len(stub.registered) == 1

    # The lease is kept and retried: a later tick re-attempts the renewal rather
    # than dropping the endpoint.
    renewer.tick(now=due.add(Duration.from_minutes(10)))
    assert len(stub.registered) == 2


def test_untracked_lease_is_not_renewed(state):
    stub = _ServiceStub(_service(state))
    renewer = EndpointLeaseRenewer(stub.register_endpoint)
    start = Timestamp.now()
    renewer.track(
        _register_request("svc", JobName.from_wire("/u/j/0"), attempt_id=0, endpoint_id="e1"),
        Duration.from_hours(24),
        now=start,
    )

    renewer.untrack("e1")
    renewer.tick(now=start.add(Duration.from_hours(24)))

    assert stub.registered == []


def test_start_then_close_stops_the_renewer(state):
    renewer = EndpointLeaseRenewer(_ServiceStub(_service(state)).register_endpoint)
    renewer.start()
    assert renewer.is_running

    renewer.close()
    stopped = ExponentialBackoff(initial=0.01, maximum=0.1).wait_until(
        lambda: not renewer.is_running, timeout=Duration.from_seconds(5)
    )
    assert stopped


def test_endpoint_client_propagates_attempt_uid_and_renewer_stops_on_stale(state):
    """EndpointClient forwards attempt_uid on RegisterEndpointRequest, and the renewer
    stops retrying once the controller rejects a superseded attempt with FAILED_PRECONDITION."""
    tasks_v1 = submit_job(state, "renew-job", make_job_request("renew-job"))
    task_id = tasks_v1[0].task_id
    job_id = task_id.parent
    assert job_id is not None
    with state._db.transaction() as cur:
        batch_v1 = dispatch.drain_for_dispatch(cur)
    old_uid = batch_v1.tasks_to_run[0].attempt_uid
    assert old_uid

    svc = _service(state)
    stub = _ServiceStub(svc)
    endpoint_client = EndpointClient(stub)
    endpoint_id = endpoint_client.register(
        "/test-user/renew-job",
        "old:1",
        TaskAttempt(task_id=task_id, attempt_id=0),
        attempt_uid=old_uid,
    )
    assert len(stub.registered) == 1
    assert stub.registered[0].attempt_uid == old_uid
    endpoint_client.close()

    # Replace the job so old_uid becomes stale while attempt_id resets to 0.
    with state._db.transaction() as cur:
        ops.job.cancel(cur, job_id=job_id, reason="cancelled")
        ops.job.remove_finished(cur, job_id)
    submit_job(state, "renew-job", make_job_request("renew-job"))
    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur)

    renew_stub = _ServiceStub(svc)
    renewer = EndpointLeaseRenewer(renew_stub.register_endpoint)
    start = Timestamp.now()
    renewer.track(
        _register_request(
            "/test-user/renew-job",
            task_id,
            attempt_id=0,
            attempt_uid=old_uid,
            endpoint_id=endpoint_id,
            address="old:1",
        ),
        Duration.from_hours(24),
        now=start,
    )

    due = start.add(renew_interval(Duration.from_hours(24))).add(Duration.from_ms(1))
    renewer.tick(now=due)
    assert len(renew_stub.registered) == 1

    # Subsequent ticks must not retry the permanently rejected lease.
    renewer.tick(now=due.add(Duration.from_hours(1)))
    assert len(renew_stub.registered) == 1
