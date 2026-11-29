# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import uuid

from iris.rpc import controller_pb2, job_pb2
from iris.testing.journeys.federation import PEER_ID, FederationJourney
from iris.testing.journeys.world import JobRef


def frozen_request(name="durable"):
    request = controller_pb2.Controller.LaunchJobRequest(
        name=f"/journey/{name}",
        submission_id=uuid.uuid4().hex,
        existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        replicas=1,
    )
    request.entrypoint.run_command.argv.extend(["python", "-c", "pass"])
    return request


def test_lost_receipt_is_recovered_after_controller_restart_without_duplicate_launch(journey):
    submitted = frozen_request()
    first = journey.submit_durable(submitted)
    job = JobRef(first.job_id, 1)
    journey.settle()
    journey.restart()
    assert journey.submit_durable(submitted) == first
    journey.settle()
    journey.succeed(job[0])
    journey.settle()
    journey.restart()
    assert journey.submit_durable(submitted) == first
    assert journey.job(job).state == job_pb2.JOB_STATE_SUCCEEDED
    assert [(event.task_id, event.attempt_id) for event in journey.backend_events(kind="launched")] == [
        (job[0].wire_id, 0)
    ]


def test_federation_reconstructs_durable_identity_after_parent_restart(tmp_path, monkeypatch):
    federation = FederationJourney(tmp_path, monkeypatch)
    try:
        submitted = frozen_request("forwarded")
        constraint = submitted.constraints.add(key="cluster", op=job_pb2.CONSTRAINT_OP_EQ)
        constraint.value.string_value = PEER_ID
        receipt = federation.parent.submit_durable(submitted)
        job = JobRef(receipt.job_id, 1)
        federation.parent.restart()
        federation.parent.step()
        federation.parent.controller.federation.sync_once()
        stored = federation.peer.controller.get_job_status(receipt.job_id).request
        assert stored.submission_id == submitted.submission_id
        assert federation.parent.submit_durable(submitted) == receipt
        federation.peer.settle()
        federation.parent.restart()
        federation.parent.controller.federation.sync_once()
        federation.peer.settle()
        assert [(event.task_id, event.attempt_id) for event in federation.peer.backend_events(kind="launched")] == [
            (job[0].wire_id, 0)
        ]
        assert federation.parent.submit_durable(submitted) == receipt
    finally:
        federation.close()
