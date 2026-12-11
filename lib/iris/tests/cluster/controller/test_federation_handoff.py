# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Federated handoff, FederationSync, and routed cancel end-to-end.

Wires two in-process controllers — a parent and a peer — through a delegating
``PeerConnection`` and drives the whole federated life cycle: a ``cluster``-pinned
job is handed off (no local tasks, a ``federated_jobs`` handle in ``HANDED_OFF``),
the peer materializes and owns it, one sync mirrors the peer's state back onto the
parent's handle, a routed cancel tombstones it, and the next sync drops the handle.
Also covers handoff admission/idempotency, the incremental-tombstone path, and the
full-resync set-replacement path.
"""

import json
import threading
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import Mock

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.bundle import content_id
from iris.cluster.config import (
    AuthConfig,
    IrisClusterConfig,
    PeerConfig,
    resolve_config_secrets,
    resolve_principal_references,
)
from iris.cluster.controller import reads, writes
from iris.cluster.controller.auth import ControllerAuth, create_controller_auth
from iris.cluster.controller.federation_store import ControllerFederationStore, build_queued_candidates
from iris.cluster.controller.jobs import WORKDIR_FILE_OFFLOAD_THRESHOLD, peer_status
from iris.cluster.controller.projections.run_templates import RunTemplatesProjection
from iris.cluster.controller.reconcile import dispatch
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.controller.service import ControllerServiceImpl
from iris.cluster.federation.manager import FederationManager
from iris.cluster.federation.peer import FederationPeer
from iris.cluster.federation.store import HandoffAdmission, HandoffSpec, HandoffState
from iris.cluster.types import LOCAL_ADMIN_SUBMITTER, LOCAL_CLUSTER, AttemptUid, JobName
from iris.managed_thread import get_thread_container
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import FEDERATION_PEER_ROLE
from iris.testing.controller import (
    assign_task,
    dispatch_task,
    make_direct_job_request,
    make_job_request,
    promote_queued_federation,
    query_job,
    query_task,
    query_tasks_for_job,
    register_worker,
    submit_job,
    transition_task,
)
from iris.testing.controller_state import ControllerTestState
from iris.testing.federation import PEER_IDENTITY as _PEER_IDENTITY
from iris.testing.federation import WIRE_CONTEXT as _WIRE_CTX
from iris.testing.federation import (
    BatchOccupiedGpuPeerConnection as _BatchOccupiedGpuPeerConnection,
)
from iris.testing.federation import (
    FullGpuPeerConnection as _FullGpuPeerConnection,
)
from iris.testing.federation import (
    InProcessPeerConnection as _InProcessPeerConnection,
)
from iris.testing.federation import (
    RefusingPeerConnection as _RefusingPeerConnection,
)
from iris.testing.federation import (
    UnreachablePeerConnection as _UnreachablePeerConnection,
)
from iris.testing.federation import (
    attach_federation as _attach_federation,
)
from iris.testing.federation import (
    cluster_pinned_request as _cluster_pinned_request,
)
from iris.testing.federation import (
    make_service as _make_service,
)
from iris.testing.transitions import commit_dispatch_updates
from rigging.filesystem.cross_region import TransferBudgetExceeded
from rigging.server_auth import VerifiedIdentity, identity_scope
from rigging.timing import Duration, Timestamp

_USER = "test-user"


def _received_handoff_request(
    name: str, requester_id: str, handoff_nonce: str = ""
) -> controller_pb2.Controller.LaunchJobRequest:
    """A handoff request as a peer receives it: the federation field carries the
    requester (parent) cluster id, the asserted owner principal, and the handoff
    incarnation nonce. The job id is cluster-invariant, so it is the plain
    ``/test-user/<name>`` the parent submitted."""
    request = make_direct_job_request(name, replicas=1)
    request.federation.requester_id = requester_id
    request.federation.owner_principal = _USER
    request.federation.handoff_nonce = handoff_nonce
    return request


def _handle(state: ControllerTestState, job_id: JobName):
    """The federated handle for ``job_id`` (or ``None``), via a scoped snapshot."""
    with state._db.read_snapshot() as tx:
        return reads.federated_handle(tx, job_id)


def _peer_status_of(service: ControllerServiceImpl, job_id: JobName) -> int:
    """The ``peer_status`` GetJobStatus reports for ``job_id``."""
    return service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=job_id.to_wire()), None
    ).job.peer_status


def _report_peer_backend_task(
    peer_state: ControllerTestState,
    job_id: JobName,
    *,
    new_state: int,
    error: str | None = None,
    exit_code: int | None = None,
    pod_name: str | None = None,
    pod_uid: str | None = None,
    node_name: str | None = None,
    terminal_reason: str | None = None,
) -> None:
    worker = register_worker(peer_state, "w1", "w1:8080", job_pb2.WorkerMetadata(hostname="w1"))
    (task,) = query_tasks_for_job(peer_state, job_id)
    assign_task(peer_state, task, worker)
    update = TaskUpdate(
        task_id=task.task_id,
        attempt_id=query_task(peer_state, task.task_id).current_attempt_id,
        new_state=new_state,
        error=error,
        exit_code=exit_code,
        pod_name=pod_name,
        pod_uid=pod_uid,
        node_name=node_name,
        terminal_reason=terminal_reason,
    )
    with peer_state._db.transaction() as cur:
        commit_dispatch_updates(cur, [update], now=Timestamp.now())


def _run_peer_task_to_success(peer_state: ControllerTestState, job_id: JobName) -> None:
    """Register a worker on the peer and drive the handed-off job's task to SUCCEEDED."""
    worker = register_worker(peer_state, "w1", "w1:8080", job_pb2.WorkerMetadata(hostname="w1"))
    (task,) = query_tasks_for_job(peer_state, job_id)
    dispatch_task(peer_state, task, worker)
    transition_task(peer_state, task.task_id, job_pb2.TASK_STATE_SUCCEEDED)


def _run_peer_task_to_failure(peer_state: ControllerTestState, job_id: JobName) -> None:
    """Register a worker on the peer and drive the handed-off job's task to FAILED."""
    worker = register_worker(peer_state, "w1", "w1:8080", job_pb2.WorkerMetadata(hostname="w1"))
    (task,) = query_tasks_for_job(peer_state, job_id)
    dispatch_task(peer_state, task, worker)
    transition_task(peer_state, task.task_id, job_pb2.TASK_STATE_FAILED, error="boom", exit_code=1)


# ---------------------------------------------------------------------------
# blobs: a content id resolves only against the store that minted it
# ---------------------------------------------------------------------------


def test_a_federated_job_carries_its_workspace_bundle_to_the_peer(tmp_path, log_client):
    """The peer's tasks fetch the bundle from the peer's own store, so the handoff
    carries the bytes rather than the parent's content id."""
    blob = b"PK\x03\x04 pretend workspace zip"
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        request = _cluster_pinned_request("fed-bundle")
        request.bundle_blob = blob
        parent_service.launch_job(request, None)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()

        assert peer_service._bundle_store.get(content_id(blob)) == blob


def test_sync_once_records_last_sync_ms_only_after_apply(tmp_path, log_client, monkeypatch):
    """A failed batch apply must not advance last_sync_ms; a completed sync_once does."""
    with ExitStack() as stack:
        parent_service, _ = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        assert manager.peer_summaries()[0].last_sync_ms == 0

        def fail_apply(*_args, **_kwargs):
            raise RuntimeError("store write failed")

        monkeypatch.setattr(manager._store, "apply_sync_batch", fail_apply)
        with pytest.raises(RuntimeError, match="store write failed"):
            manager.sync_once()
        assert manager.peer_summaries()[0].last_sync_ms == 0

        monkeypatch.undo()
        manager.sync_once()
        assert manager.peer_summaries()[0].last_sync_ms > 0


def test_an_unreadable_bundle_delays_only_its_own_handoff(tmp_path, log_client, monkeypatch):
    """A blob read that fails (here the cross-region budget) keeps that handoff pending
    for the next pass; the rest of the batch is still delivered."""
    stuck_blob, ready_blob = b"PK\x03\x04 stuck", b"PK\x03\x04 ready"
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))
        job_ids = {}
        for name, blob in (("fed-stuck", stuck_blob), ("fed-ready", ready_blob)):
            request = _cluster_pinned_request(name)
            request.bundle_blob = blob
            job_ids[name] = JobName.from_wire(parent_service.launch_job(request, None).job_id)

        store = parent_service._bundle_store
        read = store.get

        def exhausted_for_stuck(cid: str) -> bytes:
            if cid == content_id(stuck_blob):
                raise TransferBudgetExceeded(10 * 1024**3, len(stuck_blob), 10 * 1024**3, cid)
            return read(cid)

        monkeypatch.setattr(store, "get", exhausted_for_stuck)
        promote_queued_federation(manager, parent_state)  # promotes, then delivers the batch

        assert _handle(parent_state, job_ids["fed-stuck"]).handoff_state == int(HandoffState.PENDING_HANDOFF)
        assert _handle(parent_state, job_ids["fed-ready"]).handoff_state == int(HandoffState.HANDED_OFF)

        monkeypatch.setattr(store, "get", read)
        manager.sync_once()

        assert _handle(parent_state, job_ids["fed-stuck"]).handoff_state == int(HandoffState.HANDED_OFF)


def test_a_failed_sync_step_does_not_end_the_peer_sync_loop(tmp_path, log_client):
    """The per-peer sync thread is never restarted, so an unexpected error in one pass
    must leave it running for the next."""

    class _FailsOnceConnection(_InProcessPeerConnection):
        def __init__(self, service):
            super().__init__(service)
            self.calls = 0
            self.recovered = threading.Event()

        def federation_sync(self, request):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("unexpected failure in one sync pass")
            self.recovered.set()
            return super().federation_sync(request)

    with ExitStack() as stack:
        parent_service, _ = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        connection = _FailsOnceConnection(peer_service)
        peer = FederationPeer("cw", PeerConfig(controller_address="http://peer:10000"), connection)
        manager = FederationManager(
            [peer],
            threads=get_thread_container(),
            store=ControllerFederationStore(parent_service._db),
            bundles=parent_service._bundle_store,
            cluster_id="parent",
            sync_interval=Duration.from_seconds(0.01),
        )
        manager.start()
        stack.callback(manager.stop)

        assert connection.recovered.wait(timeout=5)


def _promote_without_delivery(manager, state: ControllerTestState) -> None:
    """Promote every queued handle to ``PENDING_HANDOFF``, one capped tick at a time, and
    leave delivery to ``sync_once``."""
    while True:
        with state._db.read_snapshot() as tx:
            promotions = manager.plan_federation(build_queued_candidates(tx))
        if not promotions:
            return
        with state._db.transaction() as cur:
            confirmed = [p for p in promotions if writes.promote_queued_handoff(cur, p.job_id, p.peer_id)]
        manager.confirm_promotions(confirmed)


def test_handoffs_that_always_fail_do_not_starve_later_ones(tmp_path, log_client, monkeypatch):
    """Each pass delivers a bounded batch; repeatedly failing handoffs go to the back of it."""
    broken = [b"PK\x03\x04 broken-1", b"PK\x03\x04 broken-2"]
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(
            parent_service, _InProcessPeerConnection(peer_service), max_handoffs_per_cycle=len(broken)
        )
        job_ids = []
        for index, blob in enumerate([*broken, b"PK\x03\x04 readable"]):
            request = _cluster_pinned_request(f"fed-{index}")
            request.bundle_blob = blob
            job_ids.append(JobName.from_wire(parent_service.launch_job(request, None).job_id))
        *broken_ids, readable_id = job_ids

        store = parent_service._bundle_store
        read = store.get
        unreadable = {content_id(blob) for blob in broken}

        def fail_broken(cid: str) -> bytes:
            if cid in unreadable:
                raise FileNotFoundError(cid)
            return read(cid)

        monkeypatch.setattr(store, "get", fail_broken)
        _promote_without_delivery(manager, parent_state)
        manager.sync_once()
        manager.sync_once()

        assert _handle(parent_state, readable_id).handoff_state == int(HandoffState.HANDED_OFF)
        for job_id in broken_ids:
            assert _handle(parent_state, job_id).handoff_state == int(HandoffState.PENDING_HANDOFF)


def test_an_unexpected_heartbeat_error_marks_the_peer_unreachable(tmp_path, log_client):
    """Placement routes only to reachable peers, so a probe that cannot complete must not
    leave the last good heartbeat standing."""

    class _AuthFailingConnection(_InProcessPeerConnection):
        def list_backends(self):
            raise RuntimeError("could not mint the peer token")

    with ExitStack() as stack:
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        connection = _AuthFailingConnection(peer_service)
        peer = FederationPeer("cw", PeerConfig(controller_address="http://peer:10000"), connection)
        peer._heartbeat = replace(peer.heartbeat(), reachable=True)

        with pytest.raises(RuntimeError):
            peer.probe()

        assert not peer.heartbeat().reachable


def test_a_failing_cancel_does_not_stop_status_sync_for_the_peer(tmp_path, log_client):
    class _CancelFailingConnection(_InProcessPeerConnection):
        def terminate_job(self, job_id: JobName) -> None:
            raise RuntimeError("cancel bug")

    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _CancelFailingConnection(peer_service))
        finished, cancelled = (
            JobName.from_wire(parent_service.launch_job(_cluster_pinned_request(name), None).job_id)
            for name in ("fed-finished", "fed-cancelled")
        )
        promote_queued_federation(manager, parent_state)
        parent_service.terminate_job(controller_pb2.Controller.TerminateJobRequest(job_id=cancelled.to_wire()), None)
        _run_peer_task_to_success(peer_state, finished)

        manager.sync_once()

        assert query_job(parent_state, finished).state == job_pb2.JOB_STATE_SUCCEEDED


def test_a_federated_job_carries_its_externalized_workdir_files_to_the_peer(tmp_path, log_client):
    """A workdir file large enough to be externalized becomes a content id in the
    parent's store; the peer must receive the bytes, not that id."""
    big = b"x" * (WORKDIR_FILE_OFFLOAD_THRESHOLD + 1)
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        request = _cluster_pinned_request("fed-workdir")
        request.entrypoint.workdir_files["big.bin"] = big
        parent_service.launch_job(request, None)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()

        assert peer_service._bundle_store.get(content_id(big)) == big


def test_a_federated_job_carries_its_inline_workdir_files_to_the_peer(tmp_path, log_client):
    """A workdir file small enough to stay inline is in no blob store, so only the
    handoff request itself can carry it.

    A queued handoff is rebuilt from the parent's stored job state, which keeps these
    files outside ``entrypoint_json``; a reconstruction that forgets them delivers a
    ``from_callable`` job with no ``_callable_runner.py`` and the peer's task dies on
    ``can't open file '/app/_callable_runner.py'``.
    """
    runner = b"import pickle; pickle.load(open('_callable.pkl', 'rb'))()"
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        request = _cluster_pinned_request("fed-inline-workdir")
        request.entrypoint.workdir_files["_callable_runner.py"] = runner
        parent_service.launch_job(request, None)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()

        job_id = JobName.root(_USER, "fed-inline-workdir")
        with peer_state._db.read_snapshot() as tx:
            template = tx.caches[RunTemplatesProjection].get(tx, job_id)
        assert template is not None
        assert dict(template.entrypoint.workdir_files) == {"_callable_runner.py": runner}


def test_a_federated_job_carries_its_container_profile_to_the_peer(tmp_path, log_client):
    """The peer runs the job under the profile the parent authorized.

    An elevated profile is the parent's decision (it gated the submitter), and the peer
    trusts it on a received handoff — so the handoff must state it. Losing it silently
    downgrades the task to the default profile, and a nested runtime (gVisor) that needs
    it fails on the peer.
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        request = _cluster_pinned_request("fed-profile")
        request.container_profile = job_pb2.CONTAINER_PROFILE_PRIVILEGED
        parent_service.launch_job(request, None)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()

        job_id = JobName.root(_USER, "fed-profile")
        with peer_state._db.read_snapshot() as tx:
            template = tx.caches[RunTemplatesProjection].get(tx, job_id)
        assert template is not None
        assert template.container_profile == job_pb2.CONTAINER_PROFILE_PRIVILEGED


def test_a_federated_job_carries_its_tags_and_description_to_the_peer(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        request = _cluster_pinned_request("fed-tags")
        request.tags.CopyFrom(job_pb2.JobTags(category="evaluation"))
        request.description = "Sweep sizes."
        parent_service.launch_job(request, None)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()

        root = JobName.root(_USER, "fed-tags")
        child = root.child("shard")
        submit_job(peer_state, child.to_wire(), make_job_request(child.to_wire()))

        expected = {"category": "evaluation"}
        with peer_state._db.read_snapshot() as tx:
            assert json.loads(reads.get_job_detail(tx, root).tags_json) == expected
            assert json.loads(reads.get_job_detail(tx, child).tags_json) == expected
            # The description is the handed-off job's own; its child on the peer has none.
            assert reads.get_job_detail(tx, root).description == "Sweep sizes."
            assert reads.get_job_detail(tx, child).description is None
        status = peer_service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=root.to_wire()), None)
        assert status.request.description == "Sweep sizes."


# ---------------------------------------------------------------------------
# inbound admission: an enforcing peer gates who may hand off
# ---------------------------------------------------------------------------

# An enforcing peer (a provider is configured) that admits only openathena submitters.
_ENFORCING_AUTH = ControllerAuth(provider="cidr", allowed_submitters=("*@openathena.ai",))


def _peer_handoff_request(name: str, requester_id: str, submitting_user: str):
    """A handoff request carrying the peer-verified requester and the asserted submitter."""
    request = _received_handoff_request(name, requester_id)
    request.federation.submitting_user = submitting_user
    return request


@pytest.mark.parametrize(
    ("submitter", "admitted"),
    [("alice@openathena.ai", True), ("personal@example.com", True), ("outside@example.com", False)],
)
def test_inbound_handoff_resolves_personal_admission_without_broadening_access(
    tmp_path, log_client, monkeypatch, submitter, admitted
):
    monkeypatch.setenv("TEST_PRINCIPAL_DIRECTORY", json.dumps({"human-999": "personal@example.com"}))
    config = IrisClusterConfig(
        auth=AuthConfig(
            trusted_cidrs=["127.0.0.1/32"],
            principal_directory="env:TEST_PRINCIPAL_DIRECTORY",
            allowed_submitters=["*@openathena.ai", "principal:human-999"],
        )
    )
    resolved = resolve_principal_references(resolve_config_secrets(config))
    auth = create_controller_auth(resolved.auth, cluster_name="peer")
    with ExitStack() as stack:
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client, auth=auth)
        request = _peer_handoff_request("fed-job", "parent-cluster", submitter)
        with identity_scope(VerifiedIdentity("parent-cluster", FEDERATION_PEER_ROLE)):
            if admitted:
                response = peer_service.launch_job(request, None)
                assert JobName.from_wire(response.job_id).name == "fed-job"
            else:
                with pytest.raises(ConnectError) as exc:
                    peer_service.launch_job(request, None)
                assert exc.value.code == Code.PERMISSION_DENIED


def test_inbound_handoff_rejects_a_submitter_outside_the_allowlist(tmp_path, log_client):
    """A verified peer cannot federate a submitter the receiving cluster does not admit."""
    with ExitStack() as stack:
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client, auth=_ENFORCING_AUTH)
        request = _peer_handoff_request("fed-job", "parent-cluster", "eve@gmail.com")
        with identity_scope(VerifiedIdentity("parent-cluster", FEDERATION_PEER_ROLE)):
            with pytest.raises(ConnectError) as exc:
                peer_service.launch_job(request, None)
        assert exc.value.code == Code.PERMISSION_DENIED


def test_inbound_handoff_rejects_a_requester_that_mismatches_the_peer(tmp_path, log_client):
    """The asserted requester must equal the authenticated peer — a peer cannot relay a
    handoff under another cluster's requester id."""
    with ExitStack() as stack:
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client, auth=_ENFORCING_AUTH)
        request = _peer_handoff_request("fed-job", "other-cluster", "alice@openathena.ai")
        with identity_scope(VerifiedIdentity("parent-cluster", FEDERATION_PEER_ROLE)):
            with pytest.raises(ConnectError) as exc:
                peer_service.launch_job(request, None)
        assert exc.value.code == Code.PERMISSION_DENIED


def test_inbound_handoff_rejects_a_non_peer_identity(tmp_path, log_client):
    """An ordinary authenticated user cannot forge a handoff by setting the field."""
    with ExitStack() as stack:
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client, auth=_ENFORCING_AUTH)
        request = _peer_handoff_request("fed-job", "parent-cluster", "alice@openathena.ai")
        with identity_scope(VerifiedIdentity("alice@openathena.ai", "user")):
            with pytest.raises(ConnectError) as exc:
                peer_service.launch_job(request, None)
        assert exc.value.code == Code.PERMISSION_DENIED


def test_enforcing_parent_refuses_to_federate_a_local_admin_submission(tmp_path, log_client):
    """With auth on, a local_admin (CIDR/loopback) submission is refused before handoff
    with a clear message — even to a peer whose policy would admit it — because a
    federated job must carry an authenticated user."""
    with ExitStack() as stack:
        parent_service, _ = _make_service(stack, "parent", tmp_path, log_client, auth=_ENFORCING_AUTH)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        _attach_federation(parent_service, _InProcessPeerConnection(peer_service))
        # No identity scope: an unauthenticated (CIDR/loopback) caller resolves to local_admin.
        with pytest.raises(ConnectError) as exc:
            parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        assert exc.value.code == Code.PERMISSION_DENIED


def test_a_child_job_a_peer_could_host_is_refused_as_unfederatable(tmp_path, log_client):
    """A sub-job dispatched from inside a running job never crosses to a peer.

    Its submitter is the worker running the parent, which authenticates by network location
    as local_admin. The refusal names the structural limit (INVALID_ARGUMENT), not the
    identity gate (PERMISSION_DENIED) that gates a root submission, and reaches no peer.
    """
    with ExitStack() as stack:
        parent_service, _ = _make_service(stack, "parent", tmp_path, log_client, auth=_ENFORCING_AUTH)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        connection = _InProcessPeerConnection(peer_service)
        _attach_federation(parent_service, connection)

        root = JobName.root(_USER, "root-job")
        with identity_scope(VerifiedIdentity(_USER, "admin")):
            parent_service.launch_job(make_direct_job_request("root-job"), None)

        child = _cluster_pinned_request("gpu-child")
        child.name = root.child("gpu-child").to_wire()
        with pytest.raises(ConnectError) as exc:
            parent_service.launch_job(child, None)

        assert exc.value.code == Code.INVALID_ARGUMENT
        assert connection.launch_calls == 0


def test_inbound_handoff_rejects_a_local_admin_submitter(tmp_path, log_client):
    """A local_admin (CIDR/loopback) identity is never a valid federation submitter,
    even for a verified peer — rejected regardless of the allowlist."""
    with ExitStack() as stack:
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client, auth=_ENFORCING_AUTH)
        request = _peer_handoff_request("fed-job", "parent-cluster", LOCAL_ADMIN_SUBMITTER)
        with identity_scope(VerifiedIdentity("parent-cluster", FEDERATION_PEER_ROLE)):
            with pytest.raises(ConnectError) as exc:
                peer_service.launch_job(request, None)
        assert exc.value.code == Code.PERMISSION_DENIED


def test_federation_sync_binds_the_requester_to_the_authenticated_peer(tmp_path, log_client):
    """A peer may sync only its own requester set; another requester's is denied and its
    own is authorized."""
    with ExitStack() as stack:
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client, auth=_ENFORCING_AUTH)
        with identity_scope(VerifiedIdentity("parent-cluster", FEDERATION_PEER_ROLE)):
            with pytest.raises(ConnectError) as exc:
                peer_service.federation_sync(
                    controller_pb2.Controller.FederationSyncRequest(requester_id="other-cluster"), None
                )
            assert exc.value.code == Code.PERMISSION_DENIED
            # Its own requester is authorized (an empty set, but not denied).
            peer_service.federation_sync(
                controller_pb2.Controller.FederationSyncRequest(requester_id="parent-cluster"), None
            )


def test_federation_sync_rejects_an_ordinary_user(tmp_path, log_client):
    """Only a federation peer (or admin) may sync — an ordinary user cannot read another
    requester's federated set."""
    with ExitStack() as stack:
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client, auth=_ENFORCING_AUTH)
        with identity_scope(VerifiedIdentity("alice", "user")):
            with pytest.raises(ConnectError) as exc:
                peer_service.federation_sync(
                    controller_pb2.Controller.FederationSyncRequest(requester_id="parent-cluster"), None
                )
        assert exc.value.code == Code.PERMISSION_DENIED


# ---------------------------------------------------------------------------
# handoff + sync
# ---------------------------------------------------------------------------


def test_sync_mirrors_attempt_history_and_backend_identity(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)

        _report_peer_backend_task(
            peer_state,
            job_id,
            new_state=job_pb2.TASK_STATE_RUNNING,
            pod_name="iris-fed-job-0-a1",
            pod_uid="pod-uid-a",
            node_name="node-a",
        )
        transition_task(peer_state, job_id.task(0), job_pb2.TASK_STATE_SUCCEEDED)
        manager.sync_once()

        (mirrored,) = query_tasks_for_job(parent_state, job_id)
        task = parent_service.get_task_status(
            controller_pb2.Controller.GetTaskStatusRequest(task_id=mirrored.task_id.to_wire()), None
        ).task

        assert task.cluster == "cw"
        assert task.worker_id == "w1"
        assert len(task.attempts) == 1
        assert task.attempts[0].state == job_pb2.TASK_STATE_SUCCEEDED
        assert task.attempts[0].worker_id == ""  # no local worker FK for a mirrored attempt
        assert task.attempts[0].pod_name == "iris-fed-job-0-a1"
        assert task.attempts[0].pod_uid == "pod-uid-a"
        assert task.attempts[0].node_name == "node-a"

        # A mirrored attempt has no local worker row and cannot enter local routing.
        with peer_state._db.read_snapshot() as tx:
            (peer_attempt,) = reads.all_attempts_for_tasks(tx, [job_id.task(0)])[job_id.task(0)]
        with parent_state._db.read_snapshot() as tx:
            (attempt_row,) = reads.all_attempts_for_tasks(tx, [mirrored.task_id])[mirrored.task_id]
            assert attempt_row.attempt_uid == peer_attempt.attempt_uid
            assert "~" not in attempt_row.attempt_uid
            assert reads.resolve_attempt_uids(tx, [AttemptUid(attempt_row.attempt_uid)]) == {}


def test_sync_mirrors_attempt_terminal_reason(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-terminal-reason"), None)
        job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)

        terminal_reason = "init failed: disk corrupt"
        _report_peer_backend_task(
            peer_state,
            job_id,
            new_state=job_pb2.TASK_STATE_FAILED,
            error=terminal_reason,
            exit_code=1,
            terminal_reason=terminal_reason,
        )
        manager.sync_once()

        (mirrored,) = query_tasks_for_job(parent_state, job_id)
        task = parent_service.get_task_status(
            controller_pb2.Controller.GetTaskStatusRequest(task_id=mirrored.task_id.to_wire()), None
        ).task
        assert task.attempts[0].terminal_reason == terminal_reason


def _dispatch_building(peer_state, task_id: JobName, attempt_id: int, status_message: str | None) -> None:
    """Land a direct-provider (k8s-style) BUILDING observation on the peer, carrying
    ``status_message``. Models the K8sTaskProvider observation path, which —
    unlike the worker-observation wire — carries the message."""
    with peer_state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    new_state=job_pb2.TASK_STATE_BUILDING,
                    status_message=status_message,
                )
            ],
            now=Timestamp.now(),
        )


def test_sync_mirrors_status_message_on_a_same_state_building_tick(tmp_path, log_client):
    """A stuck-BUILDING task's reason reaches the hub even though it never changes
    state. The peer sets status_message on a second BUILDING observation (same state
    as the first) — the exact case the reconcile fast-path would drop. The change must
    still append a federation changelog row, so the next sync mirrors it and the hub's
    GetTaskStatus renders the reason (e.g. a Kueue admission verdict). Without the
    changelog trigger the hub stays dark until the task's next real state change (its
    timeout)."""
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-stuck"), None)
        job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)

        # Peer drives the task to BUILDING with no message, and the parent mirrors it.
        worker = register_worker(peer_state, "w1", "w1:8080", job_pb2.WorkerMetadata(hostname="w1"))
        (peer_task,) = query_tasks_for_job(peer_state, job_id)
        assign_task(peer_state, peer_task, worker)
        (peer_task,) = query_tasks_for_job(peer_state, job_id)
        _dispatch_building(peer_state, peer_task.task_id, peer_task.current_attempt_id, None)
        manager.sync_once()
        (mirrored,) = query_tasks_for_job(parent_state, job_id)
        assert mirrored.state == job_pb2.TASK_STATE_BUILDING
        assert not parent_service.get_task_status(
            controller_pb2.Controller.GetTaskStatusRequest(task_id=mirrored.task_id.to_wire()), None
        ).task.status_message

        # Same state, new reason: BUILDING -> BUILDING carrying the admission verdict.
        reason = 'Kueue workload wl-x: [QuotaReserved] (Pending): couldn\'t assign flavors; excluded: resource "cpu"'
        _dispatch_building(peer_state, peer_task.task_id, peer_task.current_attempt_id, reason)
        manager.sync_once()

        task = parent_service.get_task_status(
            controller_pb2.Controller.GetTaskStatusRequest(task_id=mirrored.task_id.to_wire()), None
        ).task
        assert task.state == job_pb2.TASK_STATE_BUILDING
        assert task.status_message == reason


def test_sync_mirrors_submit_time_and_preemptions_faithfully(tmp_path, log_client):
    """The mirror carries the peer's real submit time and preemption counter: a
    not-yet-started federated task keeps the peer's submitted_at (not epoch 0 or
    the started_at fallback), and a preemption on the peer shows up in the
    mirrored row's counter."""
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        request = _cluster_pinned_request("fed-timing")
        request.max_retries_preemption = 1
        response = parent_service.launch_job(request, None)
        job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)

        # Sync while the peer's task is still pending: no attempt has started,
        # yet the peer's submit time survives the mirror (not epoch 0).
        manager.sync_once()
        (peer_task,) = query_tasks_for_job(peer_state, job_id)
        (mirrored,) = query_tasks_for_job(parent_state, job_id)
        assert peer_task.submitted_at_ms.epoch_ms() > 0
        assert mirrored.submitted_at_ms == peer_task.submitted_at_ms
        assert mirrored.started_at_ms is None

        # One preemption (worker failure with budget to retry), then success, on
        # the peer; the mirrored row carries the peer's real counter, not 0.
        worker = register_worker(peer_state, "w1", "w1:8080", job_pb2.WorkerMetadata(hostname="w1"))
        dispatch_task(peer_state, peer_task, worker)
        transition_task(peer_state, peer_task.task_id, job_pb2.TASK_STATE_WORKER_FAILED)
        (peer_task,) = query_tasks_for_job(peer_state, job_id)
        # preemption_count is derived from the peer's attempt rows, not a stored column.
        assert query_task(peer_state, peer_task.task_id).preemption_count == 1
        dispatch_task(peer_state, peer_task, worker)
        transition_task(peer_state, peer_task.task_id, job_pb2.TASK_STATE_SUCCEEDED)
        manager.sync_once()

        (mirrored,) = query_tasks_for_job(parent_state, job_id)
        assert mirrored.state == job_pb2.TASK_STATE_SUCCEEDED
        # The parent derives the mirrored count from the mirrored attempt rows —
        # it matches the peer without any scalar on the sync wire.
        assert query_task(parent_state, mirrored.task_id).preemption_count == 1


def test_dashboard_reads_expose_cluster_and_filter_by_it(tmp_path, log_client):
    """The dashboard reads see a federated job: GetJobStatus stamps ``cluster``, and
    the ListJobs ``cluster`` filter isolates federated jobs from local ones."""
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        fed = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        local = parent_service.launch_job(make_direct_job_request("local-job", replicas=1), None)
        promote_queued_federation(manager, parent_state)

        # GetJobStatus exposes the cluster coordinate: the owning peer for a federated job.
        fed_status = parent_service.get_job_status(
            controller_pb2.Controller.GetJobStatusRequest(job_id=fed.job_id), None
        ).job
        assert fed_status.cluster == "cw"
        # Handed off but not yet reported on: the peer accepted the handoff but has
        # mirrored no tasks, so the posture is ASSIGNED and the pending reason names
        # the peer, not the local scheduler diagnostic (never sees a federated job).
        assert fed_status.peer_status == job_pb2.PEER_STATUS_ASSIGNED
        assert fed_status.pending_reason == "Handed off to peer cw; awaiting first status report"

        # A local job carries the reserved 'local' sentinel, no peer posture, and
        # keeps the local scheduler diagnostic.
        local_status = parent_service.get_job_status(
            controller_pb2.Controller.GetJobStatusRequest(job_id=local.job_id), None
        ).job
        assert local_status.cluster == LOCAL_CLUSTER
        assert local_status.peer_status == job_pb2.PEER_STATUS_NONE
        assert "peer" not in local_status.pending_reason.lower()

        def _list(cluster: str) -> set[str]:
            resp = parent_service.list_jobs(
                controller_pb2.Controller.ListJobsRequest(query=controller_pb2.Controller.JobQuery(cluster=cluster)),
                None,
            )
            return {j.job_id for j in resp.jobs}

        # Unfiltered: both jobs. Filtered to the peer: only the federated one.
        assert {fed.job_id, local.job_id} <= _list("")
        assert _list("cw") == {fed.job_id}
        assert _list("no-such-peer") == set()


def test_federated_pending_reason_distinguishes_queued_from_delivered(tmp_path, log_client):
    """A job waiting in the federation queue reads as queued, not as awaiting the peer.

    Both postures are ``PENDING_SCHEDULING``, but they are the two sides of the queue:
    a queued job waits for a peer to report free capacity (nothing has been sent), while
    a promoted one waits for the peer to accept what was sent. An operator watching a
    job that sits for hours needs to know which. The task count is the requested replica
    count in both (no task rows yet) — checked on the detail path and the batch-loading
    list path.
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _UnreachablePeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("awaiting-ack", replicas=3), None)
        job_id = JobName.from_wire(response.job_id)
        # Submit only queues: no tick has run, so the job is not assigned to a peer yet.
        assert _handle(parent_state, job_id).handoff_state == int(HandoffState.QUEUED_HANDOFF)
        assert query_tasks_for_job(parent_state, job_id) == []

        def _detail():
            return parent_service.get_job_status(
                controller_pb2.Controller.GetJobStatusRequest(job_id=response.job_id), None
            ).job

        def _listed():
            (job,) = parent_service.list_jobs(
                controller_pb2.Controller.ListJobsRequest(query=controller_pb2.Controller.JobQuery(cluster="cw")),
                None,
            ).jobs
            return job

        for status in (_detail(), _listed()):
            assert status.peer_status == job_pb2.PEER_STATUS_PENDING_SCHEDULING
            assert status.task_count == 3
            assert status.pending_reason == "Queued for peer cw to report free capacity"

        # The tick promotes it to its pinned peer, whose delivery then fails transiently.
        # The same job now reads as awaiting the peer's acceptance: it has been sent.
        promote_queued_federation(manager, parent_state)
        assert _handle(parent_state, job_id).handoff_state == int(HandoffState.PENDING_HANDOFF)
        for status in (_detail(), _listed()):
            assert status.peer_status == job_pb2.PEER_STATUS_PENDING_SCHEDULING
            assert status.pending_reason == "Awaiting acceptance by peer cw"


def test_a_job_the_peer_has_no_room_for_waits_in_the_queue_unassigned(tmp_path, log_client):
    """A GPU job the peer advertises but has no free chips for stays queued, undelivered.

    The point of the queue: the peer can host the shape (so submit admits the job rather
    than failing it as unschedulable), but its availability metric says nothing is free,
    so the tick's pass places it nowhere. Nothing is sent to the peer, and the job names
    no peer — the tick stamps a cluster coordinate only when it promotes.
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        connection = _FullGpuPeerConnection(peer_service)
        manager = _attach_federation(parent_service, connection)
        # No local backend can host an H100 job, so the unpinned job classifies as QUEUE
        # (a locally feasible job would just run here).
        parent_service._controller.backend.job_feasibility = Mock(return_value="no local GPU backend")

        request = make_direct_job_request("no-room", replicas=1)
        request.resources.device.CopyFrom(job_pb2.DeviceConfig(gpu=job_pb2.GpuDevice(variant="h100", count=8)))
        response = parent_service.launch_job(request, None)
        job_id = JobName.from_wire(response.job_id)

        promote_queued_federation(manager, parent_state)

        handle = _handle(parent_state, job_id)
        assert handle.handoff_state == int(HandoffState.QUEUED_HANDOFF)
        assert handle.peer_id == ""
        assert connection.launch_calls == 0

        status = parent_service.get_job_status(
            controller_pb2.Controller.GetJobStatusRequest(job_id=response.job_id), None
        ).job
        assert status.pending_reason == "Queued for a federation peer to report free capacity"


@pytest.mark.parametrize(
    ("band", "handoff_state", "peer_id", "launch_calls"),
    [
        (job_pb2.PRIORITY_BAND_INTERACTIVE, HandoffState.HANDED_OFF, "cw", 1),
        (job_pb2.PRIORITY_BAND_BATCH, HandoffState.QUEUED_HANDOFF, "", 0),
    ],
    ids=["interactive-outranks-the-held-band", "batch-outranks-nothing"],
)
def test_a_peer_with_no_free_gpus_receives_only_work_that_outranks_the_holder(
    band, handoff_state, peer_id, launch_calls, tmp_path, log_client
):
    """The peer reports 0 free and 8 held at PRIORITY_BAND_BATCH.

    An interactive job outranks that band, so the pass places it and the handoff is
    delivered. A batch job outranks nothing, so it stays queued at the parent. Delivery
    is the boundary this test owns — whether the peer's Kueue then evicts the batch work
    is the peer's decision, not the parent's.
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        connection = _BatchOccupiedGpuPeerConnection(peer_service)
        manager = _attach_federation(parent_service, connection)
        parent_service._controller.backend.job_feasibility = Mock(return_value="no local GPU backend")

        request = make_direct_job_request("held-by-batch", replicas=1)
        request.priority_band = band
        request.resources.device.CopyFrom(job_pb2.DeviceConfig(gpu=job_pb2.GpuDevice(variant="h100", count=8)))
        response = parent_service.launch_job(request, None)

        promote_queued_federation(manager, parent_state)

        handle = _handle(parent_state, JobName.from_wire(response.job_id))
        assert handle.handoff_state == int(handoff_state)
        assert handle.peer_id == peer_id
        assert connection.launch_calls == launch_calls


@pytest.mark.parametrize(
    ("cluster", "handoff_state", "has_reported_tasks", "expected"),
    [
        # A local job is never a peer job, whatever the other inputs.
        (LOCAL_CLUSTER, None, False, job_pb2.PEER_STATUS_NONE),
        (LOCAL_CLUSTER, None, True, job_pb2.PEER_STATUS_NONE),
        # Handed off, peer has not acked yet, nothing mirrored.
        ("cw", int(HandoffState.PENDING_HANDOFF), False, job_pb2.PEER_STATUS_PENDING_SCHEDULING),
        # Peer acked, but no task set mirrored back yet.
        ("cw", int(HandoffState.HANDED_OFF), False, job_pb2.PEER_STATUS_ASSIGNED),
        # Peer acked and its task set is mirrored.
        ("cw", int(HandoffState.HANDED_OFF), True, job_pb2.PEER_STATUS_SYNCED),
        # Mirrored tasks win over a stale PENDING_HANDOFF handle: the sync loop can
        # mirror a job's state before a transient RPC failure lets mark_handed_off
        # run, so tasks-present is the more current signal (never "awaiting peer").
        ("cw", int(HandoffState.PENDING_HANDOFF), True, job_pb2.PEER_STATUS_SYNCED),
        # Peer rejected the handoff (id collision); terminal.
        ("cw", int(HandoffState.HANDOFF_REJECTED), False, job_pb2.PEER_STATUS_REJECTED),
        # A missing handle (can't-happen for a live federated job) reads as handed off.
        ("cw", None, False, job_pb2.PEER_STATUS_ASSIGNED),
    ],
)
def test_peer_status_derivation(cluster, handoff_state, has_reported_tasks, expected):
    """The full truth table of the PeerStatus derivation, including REJECTED and
    the mirrored-tasks-beat-a-stale-PENDING_HANDOFF ordering."""
    assert peer_status(cluster, handoff_state, has_reported_tasks) == expected


def test_cancel_routes_to_peer_and_tombstone_drops_the_handle(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)

        # Cancel the parent handle: it routes TerminateJob to the peer, which kills
        # the job there (the same, cluster-invariant id).
        parent_service.terminate_job(controller_pb2.Controller.TerminateJobRequest(job_id=parent_job_id.to_wire()), None)
        assert query_job(peer_state, parent_job_id).state == job_pb2.JOB_STATE_KILLED

        # The peer prunes the terminal job (writing a tombstone); the next sync
        # applies it and the parent drops the handle and its jobs row.
        with peer_state._db.transaction() as cur:
            writes.delete_job(cur, parent_job_id)
        manager.sync_once()

        assert _handle(parent_state, parent_job_id) is None
        assert query_job(parent_state, parent_job_id) is None


def test_full_resync_drops_a_handle_absent_from_the_peers_active_set(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()  # parent's cursor advances past the peer's current max seq
        assert query_job(parent_state, parent_job_id) is not None

        # The peer prunes the job, and the parent loses its cursor (reset to "", as
        # after a state reset / first contact). The next sync is therefore a full
        # resync, whose active set no longer contains the job — so the parent drops
        # it by set-replacement, not by a tombstone delta.
        with peer_state._db.transaction() as cur:
            writes.delete_job(cur, parent_job_id)
        with parent_state._db.transaction() as cur:
            writes.upsert_sync_cursor(cur, "cw", "")
        manager.sync_once()

        assert _handle(parent_state, parent_job_id) is None
        assert query_job(parent_state, parent_job_id) is None


def test_cancel_while_queued_is_never_promoted_or_delivered(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _peer_state = _make_service(stack, "peer", tmp_path, log_client)
        connection = _InProcessPeerConnection(peer_service)
        manager = _attach_federation(parent_service, connection)

        # Submitting queues the job on the parent; nothing is delivered yet.
        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.from_wire(response.job_id)
        assert connection.launch_calls == 0
        assert _handle(parent_state, parent_job_id).handoff_state == int(HandoffState.QUEUED_HANDOFF)

        # Cancelling a queued handle bumps its intent and terminalizes it locally. The
        # next tick must then never promote it: the promotion CAS is gated on
        # cancel_intent_version == 0, so cancel wins the race and no peer is contacted.
        parent_service.terminate_job(controller_pb2.Controller.TerminateJobRequest(job_id=parent_job_id.to_wire()), None)
        promote_queued_federation(manager, parent_state)
        assert connection.launch_calls == 0  # never promoted, never delivered
        assert query_job(parent_state, parent_job_id).state == job_pb2.JOB_STATE_KILLED


def test_a_queued_job_past_its_scheduling_deadline_fails_unschedulable(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _peer_state = _make_service(stack, "peer", tmp_path, log_client)
        connection = _InProcessPeerConnection(peer_service)
        manager = _attach_federation(parent_service, connection)

        # A queued handoff owns no task rows, so the task-level scheduling-timeout scan
        # never sees it; the tick's own expiry pass must fail it once its deadline lapses.
        request = _cluster_pinned_request("fed-job")
        request.scheduling_timeout.milliseconds = 1
        response = parent_service.launch_job(request, None)
        parent_job_id = JobName.from_wire(response.job_id)
        assert _handle(parent_state, parent_job_id).handoff_state == int(HandoffState.QUEUED_HANDOFF)

        # Run the tick's expiry well past the 1 ms deadline: the job flips UNSCHEDULABLE.
        future_ms = Timestamp.now().epoch_ms() + 60_000
        with parent_state._db.read_snapshot() as tx:
            assert reads.expired_queued_handoffs(tx, future_ms) == [parent_job_id]
        with parent_state._db.transaction() as cur:
            writes.mark_federated_job_unschedulable(cur, parent_job_id, now_ms=future_ms, error="deadline")

        # The promotion pass then skips the terminalized job — it is never handed to a peer.
        promote_queued_federation(manager, parent_state)
        assert connection.launch_calls == 0
        assert query_job(parent_state, parent_job_id).state == job_pb2.JOB_STATE_UNSCHEDULABLE


def test_a_queued_job_without_a_deadline_is_never_swept_as_expired(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _peer_state = _make_service(stack, "peer", tmp_path, log_client)
        _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.from_wire(response.job_id)
        assert _handle(parent_state, parent_job_id).handoff_state == int(HandoffState.QUEUED_HANDOFF)

        # No scheduling_timeout -> no deadline row, so it never expires however far ahead we look.
        with parent_state._db.read_snapshot() as tx:
            assert reads.expired_queued_handoffs(tx, Timestamp.now().epoch_ms() + 10**9) == []


def test_redrive_of_a_handle_the_peer_already_has_is_idempotent(tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        connection = _InProcessPeerConnection(peer_service)
        manager = _attach_federation(parent_service, connection)

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)
        assert connection.launch_calls == 1

        # Force the handle back to PENDING_HANDOFF (as if the parent crashed after
        # delivery but before recording it). The re-drive must re-send under the
        # same id and the peer's federation-aware admission dedups — no second job,
        # no error, and the handle settles in HANDED_OFF.
        with parent_state._db.transaction() as cur:
            writes.set_handoff_state(cur, parent_job_id, int(HandoffState.PENDING_HANDOFF))
        manager.sync_once()

        assert connection.launch_calls == 2  # re-sent once
        assert _handle(parent_state, parent_job_id).handoff_state == int(HandoffState.HANDED_OFF)
        assert len(query_tasks_for_job(peer_state, parent_job_id)) == 1  # idempotent re-drive — no duplicate


@pytest.mark.parametrize("code", [Code.PERMISSION_DENIED, Code.INVALID_ARGUMENT])
def test_a_handoff_the_peer_refuses_is_rejected_at_delivery_and_stops_the_redrive(code, tmp_path, log_client):
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _peer_state = _make_service(stack, "peer", tmp_path, log_client)
        connection = _RefusingPeerConnection(peer_service, code, "submitter not in allowlist")
        manager = _attach_federation(parent_service, connection)

        # Submit queues the job (it no longer picks a peer synchronously), so the peer's
        # refusal is discovered at delivery, not at submit — the submission succeeds.
        parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.root(_USER, "fed-job")
        promote_queued_federation(manager, parent_state)  # tick promotes; delivery hits the peer's refusal

        # The peer's terminal verdict lands on the handle and fails the job with its message.
        handle = _handle(parent_state, parent_job_id)
        assert handle.handoff_state == int(HandoffState.HANDOFF_REJECTED)
        job = query_job(parent_state, parent_job_id)
        assert job.state == job_pb2.JOB_STATE_KILLED
        assert "submitter not in allowlist" in job.error

        # Terminalized, so the sync loop has nothing left to re-drive.
        manager.sync_once()
        assert connection.launch_calls == 1


def test_a_refused_handoff_does_not_propagate_out_of_the_redrive(tmp_path, log_client):
    # _deliver_handoff runs on the sync thread too, which dies on an uncaught
    # exception. A peer that starts refusing between delivery attempts must
    # terminalize the handle there, not take the whole sync loop down with it.
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _peer_state = _make_service(stack, "peer", tmp_path, log_client)
        connection = _RefusingPeerConnection(peer_service, Code.UNAVAILABLE, "peer is booting")
        manager = _attach_federation(parent_service, connection)

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)  # promoted; a transient UNAVAILABLE leaves it pending
        assert _handle(parent_state, parent_job_id).handoff_state == int(HandoffState.PENDING_HANDOFF)

        connection.code = Code.PERMISSION_DENIED
        manager.sync_once()

        assert _handle(parent_state, parent_job_id).handoff_state == int(HandoffState.HANDOFF_REJECTED)
        assert query_job(parent_state, parent_job_id).state == job_pb2.JOB_STATE_KILLED


def test_a_handoff_the_peer_could_not_authenticate_stays_pending(tmp_path, log_client):
    # UNAUTHENTICATED is a key/clock/rollout transient — the federation bearer is
    # minted per request, so a later attempt can clear it. The handle stays pending
    # and the submission succeeds.
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _peer_state = _make_service(stack, "peer", tmp_path, log_client)
        connection = _RefusingPeerConnection(peer_service, Code.UNAUTHENTICATED, "bad token")
        manager = _attach_federation(parent_service, connection)

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)  # promoted + one delivery attempt (transient auth failure)
        assert _handle(parent_state, parent_job_id).handoff_state == int(HandoffState.PENDING_HANDOFF)

        manager.sync_once()
        assert connection.launch_calls == 2  # re-driven, still pending
        assert _handle(parent_state, parent_job_id).handoff_state == int(HandoffState.PENDING_HANDOFF)


# ---------------------------------------------------------------------------
# admission + incremental tombstone
# ---------------------------------------------------------------------------


def test_admit_persists_a_queued_handle_and_is_idempotent(tmp_path, log_client):
    with ExitStack() as stack:
        _parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        store = ControllerFederationStore(parent_state._db)
        parent_job_id = JobName.root(_USER, "fed-job")
        spec = HandoffSpec(
            local_job_id=parent_job_id,
            peer_id="cw",
            owner_principal=_USER,
            submitting_user=_USER,
            request=make_direct_job_request("fed-job", replicas=1, priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE),
        )

        # Admission parks the job in the controller-side queue; the control tick promotes
        # it later (this is the only entry point now — the old synchronous handoff is gone).
        assert store.admit_and_persist_queued(spec) is HandoffAdmission.ADMITTED
        handle = _handle(parent_state, parent_job_id)
        assert handle is not None
        assert handle.handoff_state == int(HandoffState.QUEUED_HANDOFF)

        # A re-submit of the same job is idempotent — no second handle, no error.
        assert store.admit_and_persist_queued(spec) is HandoffAdmission.ALREADY_EXISTS


def test_peer_admission_dedups_a_redrive_and_rejects_a_collision(tmp_path, log_client):
    """Peer-side handoff admission for a job id that already exists: a received handoff
    is idempotent when re-driven from the SAME requester (returns the job, no duplicate
    tasks), but is rejected with ``ALREADY_EXISTS`` when the existing job is local or
    was received from a different requester."""
    with ExitStack() as stack:
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)

        # First receipt from requester "parent": the peer materializes it locally as
        # an ordinary job with a RECEIVED handle recording the requester.
        with identity_scope(_PEER_IDENTITY):
            first = peer_service.launch_job(_received_handoff_request("fed-job", "parent"), _WIRE_CTX)
        job_id = JobName.from_wire(first.job_id)
        assert len(query_tasks_for_job(peer_state, job_id)) == 1

        # (a) A re-drive from the SAME requester is idempotent: same job, no dup tasks
        # (the boot-recovery / retry path).
        with identity_scope(_PEER_IDENTITY):
            again = peer_service.launch_job(_received_handoff_request("fed-job", "parent"), _WIRE_CTX)
        assert again.job_id == first.job_id
        assert len(query_tasks_for_job(peer_state, job_id)) == 1

        # (b) A handoff for the same id from a DIFFERENT requester is a genuine
        # collision the parent must see — rejected, not silently bound to the wrong job.
        with identity_scope(_PEER_IDENTITY):
            with pytest.raises(ConnectError) as exc:
                peer_service.launch_job(_received_handoff_request("fed-job", "other-parent"), _WIRE_CTX)
        assert exc.value.code == Code.ALREADY_EXISTS

        # (c) A handoff colliding with a purely LOCAL job (no RECEIVED handle) is
        # rejected too.
        peer_service.launch_job(make_direct_job_request("local-job", replicas=1), None)
        with identity_scope(_PEER_IDENTITY):
            with pytest.raises(ConnectError) as exc:
                peer_service.launch_job(_received_handoff_request("local-job", "parent"), _WIRE_CTX)
        assert exc.value.code == Code.ALREADY_EXISTS


def test_resubmit_of_a_failed_federated_job_replaces_and_reruns_on_the_peer(tmp_path, log_client):
    """Resubmitting a job id whose previous handoff already failed on the peer must
    re-run it there, exactly like a local resubmission replaces a finished job.

    Regression: a peer that answers the fresh delivery with the old terminal job
    as an "idempotent replay" emits no changelog row, and the parent's new handle
    sits in "Handed off; awaiting first status report" forever (the old deltas
    are already behind its sync cursor).
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        # First incarnation: handed off, fails on the peer, failure mirrors back.
        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)
        first_nonce = _handle(parent_state, job_id).handoff_nonce
        _run_peer_task_to_failure(peer_state, job_id)
        manager.sync_once()
        assert query_job(parent_state, job_id).state == job_pb2.JOB_STATE_FAILED

        # Resubmit the same id: the parent replaces its finished job with a fresh
        # handle carrying a NEW nonce, and delivery replaces the peer's finished
        # run instead of replaying it.
        parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        promote_queued_federation(manager, parent_state)
        handle = _handle(parent_state, job_id)
        assert handle.handoff_state == int(HandoffState.HANDED_OFF)
        assert handle.handoff_nonce != first_nonce
        assert query_job(peer_state, job_id).state == job_pb2.JOB_STATE_PENDING  # re-running, not the old FAILED row

        # The fresh run's creation reaches the parent on the next sync: the mirror
        # leaves "awaiting first status report" instead of hanging there forever.
        manager.sync_once()
        assert _peer_status_of(parent_service, job_id) == job_pb2.PEER_STATUS_SYNCED
        assert query_job(parent_state, job_id).state == job_pb2.JOB_STATE_PENDING

        _run_peer_task_to_success(peer_state, job_id)
        manager.sync_once()
        assert query_job(parent_state, job_id).state == job_pb2.JOB_STATE_SUCCEEDED


def test_replayed_handoff_rereports_current_state(tmp_path, log_client):
    """A replay of the SAME incarnation (re-drive after a lost ack) returns the
    existing job AND writes a changelog row, so a parent whose cursor is already
    past the job's deltas still converges on the next sync."""
    with ExitStack() as stack:
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)

        with identity_scope(_PEER_IDENTITY):
            first = peer_service.launch_job(_received_handoff_request("fed-job", "parent", "nonce-1"), _WIRE_CTX)
        job_id = JobName.from_wire(first.job_id)
        with peer_state._db.read_snapshot() as tx:
            consumed = reads.changelog_max_seq(tx)

        with identity_scope(_PEER_IDENTITY):
            again = peer_service.launch_job(_received_handoff_request("fed-job", "parent", "nonce-1"), _WIRE_CTX)
        assert again.job_id == first.job_id
        assert len(query_tasks_for_job(peer_state, job_id)) == 1  # replay, no duplicate

        # The replay re-reported the job past the already-consumed cursor.
        with identity_scope(_PEER_IDENTITY):
            sync = peer_service.federation_sync(
                controller_pb2.Controller.FederationSyncRequest(requester_id="parent", cursor=str(consumed)), None
            )
        assert [d.job_id for d in sync.deltas] == [job_id.to_wire()]
        assert not sync.deltas[0].tombstone


def test_new_incarnation_of_a_live_job_is_a_collision(tmp_path, log_client):
    """A new incarnation (different nonce) whose previous run is still live on the
    peer is a genuine collision under the default policy — rejected so the parent
    terminalizes the handle with the peer's message, never silently bound to the
    old run."""
    with ExitStack() as stack:
        peer_service, _peer_state = _make_service(stack, "peer", tmp_path, log_client)

        with identity_scope(_PEER_IDENTITY):
            peer_service.launch_job(_received_handoff_request("fed-job", "parent", "nonce-1"), _WIRE_CTX)
        with identity_scope(_PEER_IDENTITY):
            with pytest.raises(ConnectError) as exc:
                peer_service.launch_job(_received_handoff_request("fed-job", "parent", "nonce-2"), _WIRE_CTX)
        assert exc.value.code == Code.ALREADY_EXISTS


def test_routed_cancel_of_an_already_terminal_job_converges_the_parent(tmp_path, log_client):
    """A routed cancel for a job already terminal on the peer changes nothing
    there, but must still converge the parent: the peer re-reports the job's
    state, the mirror terminalizes, and the cancel re-drive stops.

    Regression: without the re-report, a parent whose cursor already consumed
    the job's terminal deltas re-drives TerminateJob every sync tick forever
    while its mirror sits in PENDING.
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)
        _run_peer_task_to_failure(peer_state, job_id)

        # Wedge the parent: its cursor is past the peer's terminal deltas but its
        # mirror never saw them (as after a handle replacement or state restore).
        with peer_state._db.read_snapshot() as tx:
            peer_max = reads.changelog_max_seq(tx)
        with parent_state._db.transaction() as cur:
            writes.upsert_sync_cursor(cur, "cw", str(peer_max))
        manager.sync_once()
        assert query_job(parent_state, job_id).state == job_pb2.JOB_STATE_PENDING

        # The user's stop: the routed cancel is a no-op on the terminal peer job,
        # but forces a re-report that the next sync mirrors — the job terminalizes
        # and drops out of the cancel re-drive queue.
        parent_service.terminate_job(controller_pb2.Controller.TerminateJobRequest(job_id=job_id.to_wire()), None)
        manager.sync_once()
        assert query_job(parent_state, job_id).state == job_pb2.JOB_STATE_FAILED
        store = ControllerFederationStore(parent_state._db)
        assert store.pending_cancels() == []


def test_recreation_after_a_tombstone_in_one_window_reports_state_not_tombstone(tmp_path, log_client):
    """A tombstone followed by a re-creation of the same job id within one sync
    window means the job was pruned and immediately re-handed: the parent must
    mirror the fresh run, not drop its live handle on the stale tombstone."""
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()  # cursor caught up

        # Prune and re-receive before the parent's next pull: both events land in
        # the same sync window, in changelog order.
        with peer_state._db.transaction() as cur:
            writes.delete_job(cur, job_id)
        with identity_scope(_PEER_IDENTITY):
            peer_service.launch_job(_received_handoff_request("fed-job", "parent", "fresh"), _WIRE_CTX)
        manager.sync_once()

        assert _handle(parent_state, job_id) is not None
        assert query_job(parent_state, job_id) is not None
        assert query_job(parent_state, job_id).state == job_pb2.JOB_STATE_PENDING


def test_incremental_sync_delivers_a_tombstone_and_drops_the_handle(tmp_path, log_client):
    """A prune's tombstone reaches the parent on the INCREMENTAL path (cursor already
    advanced), not only via a full resync: each changelog row carries its requester,
    so the tombstone is attributable after the received job (and its row) is gone.
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("fed-job"), None)
        parent_job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()  # advance the parent's cursor past the peer's current max seq
        assert query_job(parent_state, parent_job_id) is not None

        # Prune on the peer AFTER the parent is caught up, so only the incremental
        # tombstone (not a first-contact full resync) can reclaim the handle.
        with peer_state._db.transaction() as cur:
            writes.delete_job(cur, parent_job_id)
        manager.sync_once()

        assert _handle(parent_state, parent_job_id) is None
        assert query_job(parent_state, parent_job_id) is None


def _spawn_child_on_peer(peer_service: ControllerServiceImpl, root: JobName, name: str) -> JobName:
    """Submit ``name`` as a child of a received root, the way a coordinator job on
    the peer spawns its trainer sub-job against its own local controller."""
    request = make_direct_job_request(name, replicas=1)
    request.name = root.child(name).to_wire()
    response = peer_service.launch_job(request, None)
    return JobName.from_wire(response.job_id)


def test_sync_mirrors_a_childs_resources_from_the_peer(tmp_path, log_client):
    """The parent authored no request for a peer-spawned child, so the sync summary is
    the only place its resource spec can come from. Without it the child renders as a
    job asking for nothing.
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, _ = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("coord"), None)
        root = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)

        request = make_direct_job_request("trainer", replicas=1)
        request.name = root.child("trainer").to_wire()
        request.resources.CopyFrom(job_pb2.ResourceSpecProto(cpu_millicores=8000, memory_bytes=64 * 1024**3))
        child = JobName.from_wire(peer_service.launch_job(request, None).job_id)
        manager.sync_once()

        mirrored = query_job(parent_state, child)
        assert mirrored.res_cpu_millicores == 8000
        assert mirrored.res_memory_bytes == 64 * 1024**3


def test_full_resync_reports_the_whole_subtree_under_a_received_root(tmp_path, log_client):
    """A stale cursor resyncs from the peer's full active set, which must include the
    children under a received root — not just the roots.

    The resync advances the parent's cursor to the peer's max seq, so a child left out
    of that set is not merely late: its creation event is consumed and it never appears
    unless it happens to change again.
    """
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("coord"), None)
        root = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)

        # The child is born and reaches its terminal state entirely inside the window
        # the parent's cursor skips, so only the full set can carry it across.
        child = _spawn_child_on_peer(peer_service, root, "trainer")
        _run_peer_task_to_success(peer_state, child)
        with parent_state._db.transaction() as cur:
            writes.upsert_sync_cursor(cur, "cw", "")
        manager.sync_once()

        mirrored = query_job(parent_state, child)
        assert mirrored is not None, "full resync dropped the child under a received root"
        assert mirrored.state == job_pb2.JOB_STATE_SUCCEEDED


def test_direct_dispatch_promotion_mirrors_assigned_state_before_pod_poll(tmp_path, log_client):
    """Promoting a federated task for direct Kubernetes dispatch records a
    federation changelog entry so the hub mirrors ASSIGNED / attempt 0 on the
    next incremental sync instead of staying on PENDING / attempt -1 until a
    later pod poll commits."""
    with ExitStack() as stack:
        parent_service, parent_state = _make_service(stack, "parent", tmp_path, log_client)
        peer_service, peer_state = _make_service(stack, "peer", tmp_path, log_client)
        manager = _attach_federation(parent_service, _InProcessPeerConnection(peer_service))

        response = parent_service.launch_job(_cluster_pinned_request("direct-promoted"), None)
        job_id = JobName.from_wire(response.job_id)
        promote_queued_federation(manager, parent_state)
        manager.sync_once()

        mirrored_before = query_task(parent_state, job_id.task(0))
        assert mirrored_before.state == job_pb2.TASK_STATE_PENDING
        assert mirrored_before.current_attempt_id == -1

        with peer_state._db.transaction() as cur:
            batch = dispatch.drain_for_dispatch(cur)
        assert len(batch.tasks_to_run) == 1

        manager.sync_once()

        mirrored_after = query_task(parent_state, job_id.task(0))
        assert mirrored_after.state == job_pb2.TASK_STATE_ASSIGNED
        assert mirrored_after.current_attempt_id == 0
