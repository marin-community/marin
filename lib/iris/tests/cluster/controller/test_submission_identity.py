# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import uuid
from contextlib import ExitStack

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.bundle import content_id
from iris.cluster.controller.auth import ControllerAuth
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import FEDERATION_PEER_ROLE
from iris.testing.controller import make_direct_job_request
from iris.testing.federation import make_service
from rigging.server_auth import VerifiedIdentity, identity_scope


def durable_request(name):
    request = make_direct_job_request(name, replicas=1)
    request.submission_id = uuid.uuid4().hex
    request.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_ERROR
    return request


def test_content_references_and_hop_freshness_recover_the_same_receipt(controller_service):
    request = durable_request("content")
    request.entrypoint.workdir_files["runner.py"] = b"print('hello')"
    receipt = controller_service.submit_job(request, None)
    retry = controller_pb2.Controller.LaunchJobRequest()
    retry.CopyFrom(request)
    retry.client_revision_date = "2026-01-01"
    retry.entrypoint.workdir_file_refs["runner.py"] = content_id(retry.entrypoint.workdir_files["runner.py"])
    retry.entrypoint.ClearField("workdir_files")
    assert controller_service.submit_job(retry, None) == receipt
    retry.environment.env_vars["MODE"] = "changed"
    with pytest.raises(ConnectError) as conflict:
        controller_service.submit_job(retry, None)
    assert conflict.value.code == Code.ALREADY_EXISTS


def test_native_callers_can_independently_use_the_same_uuid(controller_service):
    request = durable_request("first")
    with identity_scope(VerifiedIdentity(user_id="alice", role="task", job_id="/alice/first-root")):
        first = controller_service.submit_job(request, None)
    request.name = "/test-user/second"
    with identity_scope(VerifiedIdentity(user_id="alice", role="task", job_id="/alice/second-root")):
        second = controller_service.submit_job(request, None)
        assert controller_service.submit_job(request, None) == second
    assert first.admission_id != second.admission_id


def test_handoff_replay_reauthorizes_and_preserves_original_caller_scope(tmp_path, log_client):
    auth = ControllerAuth(provider="cidr", allowed_submitters=("submitter@example.invalid",))
    with ExitStack() as stack:
        service, _ = make_service(stack, "peer", tmp_path, log_client, auth=auth)
        request = durable_request("received")
        request.federation.requester_id = "parent"
        request.federation.submitting_user = "submitter@example.invalid"
        request.federation.handoff_nonce = uuid.uuid4().hex
        request.federation.submission_scope = "first-root"
        peer = VerifiedIdentity(user_id="parent", role=FEDERATION_PEER_ROLE)
        with identity_scope(peer):
            receipt = service.submit_job(request, None)
        # The scope and payload match, but a normal user cannot replay a peer's receipt.
        with identity_scope(VerifiedIdentity(user_id="parent", role="user")):
            with pytest.raises(ConnectError) as denied:
                service.submit_job(request, None)
            assert denied.value.code == Code.PERMISSION_DENIED
        with identity_scope(peer):
            assert service.submit_job(request, None) == receipt
            request.federation.submission_scope = "second-root"
            request.name = "/test-user/other-received"
            other = service.submit_job(request, None)
        assert other.admission_id != receipt.admission_id
