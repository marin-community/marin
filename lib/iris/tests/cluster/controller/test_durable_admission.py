# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.controller import writes
from iris.cluster.types import JobName
from iris.rpc import controller_pb2, job_pb2
from iris.testing.controller import make_direct_job_request
from rigging.server_auth import VerifiedIdentity, identity_scope
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

ADMISSION_FAULT = "disk fault"


def request(name="durable"):
    result = make_direct_job_request(name, replicas=1)
    result.submission_id = uuid.uuid4().hex
    result.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_ERROR
    return result


def test_identical_concurrent_requests_return_one_admission(controller_service):
    submitted = request()
    original = submitted.SerializeToString()
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(lambda _: controller_service.submit_job(submitted, None), range(2)))
    assert receipts[0] == receipts[1]
    assert receipts[0].request_id == submitted.submission_id
    assert submitted.SerializeToString() == original
    tasks = controller_service.list_tasks(controller_pb2.Controller.ListTasksRequest(job_id=receipts[0].job_id), None)
    assert len(tasks.tasks) == 1


def test_pruned_submission_replay_does_not_attach_to_a_replacement(controller_service, state):
    submitted = request()
    receipt = controller_service.submit_job(submitted, None)
    with state._db.transaction() as tx:
        writes.delete_job(tx, JobName.from_wire(receipt.job_id))
    replacement = request()
    replacement.submission_id = submitted.submission_id
    with identity_scope(VerifiedIdentity(user_id="replacement-owner", role="admin")):
        newer = controller_service.submit_job(replacement, None)
    assert newer.admission_id != receipt.admission_id
    assert controller_service.submit_job(submitted, None) == receipt
    current = controller_service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=receipt.job_id), None
    )
    assert current.admission_id == newer.admission_id


def test_conflict_and_caller_scope_do_not_reuse_another_receipt(controller_service):
    submitted = request()
    with identity_scope(VerifiedIdentity(user_id="alice", role="user")):
        receipt = controller_service.submit_job(submitted, None)
        changed = controller_pb2.Controller.LaunchJobRequest()
        changed.CopyFrom(submitted)
        changed.entrypoint.run_command.argv.append("changed")
        with pytest.raises(ConnectError) as conflict:
            controller_service.submit_job(changed, None)
        assert conflict.value.code == Code.ALREADY_EXISTS
    with identity_scope(VerifiedIdentity(user_id="alice", role="admin")):
        assert controller_service.submit_job(submitted, None) == receipt
    with identity_scope(VerifiedIdentity(user_id="bob", role="user")):
        # Same key is independent for another authenticated caller.
        submitted.name = "/bob/durable"
        other = controller_service.submit_job(submitted, None)
    assert other.admission_id != receipt.admission_id


def test_legacy_launch_rejects_a_durable_key(controller_service):
    with pytest.raises(ConnectError) as refused:
        controller_service.launch_job(request(), None)
    assert refused.value.code == Code.INVALID_ARGUMENT


def test_task_insert_failure_rolls_back_both_job_and_receipt(controller_service, state):
    submitted = request()
    with state._db.transaction() as tx:
        tx.execute(
            text(
                "CREATE TRIGGER fail_admission BEFORE INSERT ON tasks BEGIN "
                f"SELECT RAISE(ABORT, '{ADMISSION_FAULT}'); END"
            )
        )
    with pytest.raises(IntegrityError, match=ADMISSION_FAULT):
        controller_service.submit_job(submitted, None)
    with pytest.raises(ConnectError) as absent:
        controller_service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=submitted.name), None)
    assert absent.value.code == Code.NOT_FOUND
    with state._db.transaction() as tx:
        tx.execute(text("DROP TRIGGER fail_admission"))
    # A leaked receipt would return without admitting any job on this retry.
    receipt = controller_service.submit_job(submitted, None)
    tasks = controller_service.list_tasks(controller_pb2.Controller.ListTasksRequest(job_id=receipt.job_id), None)
    assert len(tasks.tasks) == 1


def test_rotated_secret_bytes_conflict_with_the_original_submission(controller_service):
    submitted = request("pinned-secret")
    submitted.environment.secrets["API_KEY"] = "fixture-version-one"
    receipt = controller_service.submit_job(submitted, None)
    submitted.environment.secrets["API_KEY"] = "fixture-version-two"
    with pytest.raises(ConnectError) as conflict:
        controller_service.submit_job(submitted, None)
    assert conflict.value.code == Code.ALREADY_EXISTS
    submitted.environment.secrets["API_KEY"] = "fixture-version-one"
    assert controller_service.submit_job(submitted, None) == receipt
