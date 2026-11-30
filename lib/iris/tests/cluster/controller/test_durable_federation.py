# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import uuid
from contextlib import ExitStack

from iris.cluster.types import JobName
from iris.rpc import controller_pb2, job_pb2
from iris.testing.controller import make_direct_job_request, promote_queued_federation
from iris.testing.federation import (
    PEER_IDENTITY,
    WIRE_CONTEXT,
    InProcessPeerConnection,
    attach_federation,
    cluster_pinned_request,
    make_service,
)
from rigging.server_auth import identity_scope


def test_durable_parent_handoff_uses_peer_admission(tmp_path, log_client):
    with ExitStack() as stack:
        parent, state = make_service(stack, "parent", tmp_path, log_client)
        peer, _ = make_service(stack, "peer", tmp_path, log_client)
        manager = attach_federation(parent, InProcessPeerConnection(peer))
        request = cluster_pinned_request("durable-handoff")
        request.submission_id = uuid.uuid4().hex
        request.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_ERROR
        receipt = parent.submit_job(request, None)
        promote_queued_federation(manager, state)
        manager.sync_once()
        status = peer.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=receipt.job_id), None)
        assert status.request.submission_id == request.submission_id
        assert status.admission_id
        assert parent.submit_job(request, None) == receipt
        assert len(peer.list_tasks(controller_pb2.Controller.ListTasksRequest(job_id=receipt.job_id), None).tasks) == 1
        # The logical name is invariant across controllers; each owns its admission.
        assert JobName.from_wire(status.job.job_id) == JobName.from_wire(receipt.job_id)


def test_durable_handoff_replay_rereports_past_consumed_cursor(tmp_path, log_client):
    with ExitStack() as stack:
        peer, _ = make_service(stack, "peer", tmp_path, log_client)
        request = make_direct_job_request("durable-replay", replicas=1)
        request.submission_id = uuid.uuid4().hex
        request.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_ERROR
        request.federation.requester_id = "parent"
        request.federation.owner_principal = "test-user"
        request.federation.handoff_nonce = uuid.uuid4().hex
        request.federation.submission_scope = "original-caller"
        with identity_scope(PEER_IDENTITY):
            receipt = peer.submit_job(request, WIRE_CONTEXT)
            consumed = peer.federation_sync(controller_pb2.Controller.FederationSyncRequest(requester_id="parent"), None)
            assert peer.submit_job(request, WIRE_CONTEXT) == receipt
            sync = peer.federation_sync(
                controller_pb2.Controller.FederationSyncRequest(requester_id="parent", cursor=consumed.next_cursor), None
            )
        assert [delta.job_id for delta in sync.deltas] == [receipt.job_id]
        assert not sync.deltas[0].tombstone
        assert len(peer.list_tasks(controller_pb2.Controller.ListTasksRequest(job_id=receipt.job_id), None).tasks) == 1
