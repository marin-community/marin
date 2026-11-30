# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import threading
import uuid
from wsgiref.simple_server import make_server

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.client.remote_client import RemoteClusterClient
from iris.cluster.config import PeerConfig
from iris.cluster.controller import writes
from iris.cluster.federation.peer import FederationPeer, _PeerRpcConnection
from iris.cluster.types import JobName
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.controller_connect import ControllerServiceWSGIApplication
from iris.testing.controller import make_direct_job_request
from iris.version import client_revision_date
from rigging.server_auth import VerifiedIdentity, identity_scope

SUBMIT_ENDPOINT = "/iris.cluster.ControllerService/SubmitJob"


def rpc_peer(address):
    return FederationPeer("peer", PeerConfig(controller_address=address), _PeerRpcConnection(address, []))


@pytest.mark.parametrize("binding", ["client", "federation"])
def test_lost_admission_reply_retries_the_durable_rpc(controller_service, binding):
    app = ControllerServiceWSGIApplication(controller_service)
    paths = []

    def lose_first_reply(environ, start_response):
        paths.append(environ["PATH_INFO"])
        captured = []
        result = app(environ, lambda status, headers, exc_info=None: captured.append((status, headers)))
        payload = b"".join(result)
        if len(paths) == 1:
            assert captured[0][0].startswith("200")
            start_response("503 Service Unavailable", [("Content-Type", "application/json")])
            return [b'{"code":"unavailable","message":"admitted response lost"}']
        start_response(*captured[0])
        return [payload]

    server = make_server("127.0.0.1", 0, lose_first_reply)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    submitted = make_direct_job_request("lost-reply", replicas=1)
    submitted.submission_id = uuid.uuid4().hex
    submitted.client_revision_date = client_revision_date()
    submitted.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_ERROR
    try:
        if binding == "client":
            client = RemoteClusterClient(address)
            try:
                receipt = client.submit_durable(submitted)
                assert receipt == controller_service.submit_job(submitted, None)
                job_id = receipt.job_id
            finally:
                client.shutdown()
        else:
            peer = rpc_peer(address)
            try:
                with pytest.raises(ConnectError) as lost:
                    peer.launch_job(submitted)
                assert lost.value.code == Code.UNAVAILABLE
            finally:
                peer.close()
            # A fresh connection retries after the parent's ambiguous result.
            peer = rpc_peer(address)
            try:
                job_id = peer.launch_job(submitted).job_id
            finally:
                peer.close()
        tasks = controller_service.list_tasks(controller_pb2.Controller.ListTasksRequest(job_id=job_id), None)
        assert len(tasks.tasks) == 1
        assert paths == [SUBMIT_ENDPOINT] * 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("binding", ["client", "federation"])
def test_old_controller_refusal_never_falls_back_to_launch(binding):
    paths = []

    def old_controller(environ, start_response):
        paths.append(environ["PATH_INFO"])
        start_response("501 Not Implemented", [("Content-Type", "application/json")])
        return [b'{"code":"unimplemented","message":"unknown method"}']

    server = make_server("127.0.0.1", 0, old_controller)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    client = RemoteClusterClient(address) if binding == "client" else rpc_peer(address)
    submitted = make_direct_job_request("old-controller", replicas=1)
    submitted.submission_id = uuid.uuid4().hex
    submitted.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_ERROR
    try:
        with pytest.raises(ConnectError) as refused:
            if binding == "client":
                client.submit_durable(submitted)
            else:
                client.launch_job(submitted)
        assert refused.value.code == Code.UNIMPLEMENTED
        assert paths == [SUBMIT_ENDPOINT]
    finally:
        if binding == "client":
            client.shutdown()
        else:
            client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_receipt_bound_status_refuses_same_uuid_and_name_from_another_caller(controller_service, state):
    submitted = make_direct_job_request("incarnation", replicas=1)
    submitted.submission_id = uuid.uuid4().hex
    submitted.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_ERROR
    original = controller_service.submit_job(submitted, None)
    with state._db.transaction() as tx:
        writes.delete_job(tx, JobName.from_wire(original.job_id))
    with identity_scope(VerifiedIdentity(user_id="other-caller", role="admin")):
        replacement = controller_service.submit_job(submitted, None)
    server = make_server("127.0.0.1", 0, ControllerServiceWSGIApplication(controller_service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = RemoteClusterClient(f"http://127.0.0.1:{server.server_port}")
    try:
        with pytest.raises(ConnectError) as absent:
            client.get_admitted_job(original)
        assert absent.value.code == Code.NOT_FOUND
        assert client.get_admitted_job(replacement).job_id == replacement.job_id
    finally:
        client.shutdown()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
