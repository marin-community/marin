# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for controller RPC service implementation.

These tests verify the RPC contract (input -> output) of the ControllerServiceImpl.
State changes are verified via RPC calls rather than internal state inspection.
"""

import concurrent.futures
import time
from datetime import date, timedelta

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from fsspec.implementations.local import LocalFileSystem
from iris.cluster.bundle import BundleStore
from iris.cluster.constraints import (
    Constraint,
    ConstraintOp,
    WellKnownAttribute,
    device_variant_constraint,
)
from iris.cluster.controller import jobs as jobs_module
from iris.cluster.controller import ops, writes
from iris.cluster.controller.auth import ControllerAuth
from iris.cluster.controller.backend import DirectReconcileRequest
from iris.cluster.controller.endpoint_service import EndpointServiceImpl
from iris.cluster.controller.jobs import FRESHNESS_WINDOW, MAX_LIST_JOBS_OFFSET
from iris.cluster.controller.ops.task import Assignment, finalize
from iris.cluster.controller.reconcile import dispatch
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.controller.reconcile.task import TerminalDecision, TerminalKind
from iris.cluster.controller.schema import jobs_table, task_attempts_table, tasks_table
from iris.cluster.controller.service import ControllerServiceImpl
from iris.cluster.platforms.k8s.types import K8sResource
from iris.cluster.redaction import REDACTED_VALUE, redact_request_env_vars
from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS, JobName, UserBudgetDefaults, WorkerId, tpu_device
from iris.rpc import controller_pb2, job_pb2, worker_pb2
from iris.testing.controller import (
    make_job_request,
    make_test_entrypoint,
    make_worker_metadata,
)
from iris.testing.controller import (
    query_tasks_with_attempts as _query_tasks_with_attempts,
)
from iris.testing.controller_state import ControllerTestState, submit_job_in_tx
from iris.testing.transitions import WorkerTaskUpdates, apply_task_observations, commit_dispatch_updates
from rigging.server_auth import VerifiedIdentity, _verified_identity
from rigging.timing import Duration, Timestamp
from sqlalchemy import func
from sqlalchemy import update as sa_update

# =============================================================================
# Test Helpers
# =============================================================================


def _register_worker(state: ControllerTestState, worker_id: WorkerId) -> None:
    metadata = job_pb2.WorkerMetadata(
        hostname=str(worker_id),
        ip_address="127.0.0.1",
        cpu_count=8,
        memory_bytes=16 * 1024**3,
        disk_bytes=100 * 1024**3,
    )
    with state._db.transaction() as cur:
        ops.worker.register(
            cur,
            worker_id=worker_id,
            address=f"{worker_id}:8080",
            metadata=metadata,
            ts=Timestamp.now(),
            health=state._health,
        )


def _set_job_state(state: ControllerTestState, job_id: JobName, state_value: int) -> None:
    with state._db.transaction() as cur:
        cur.execute(sa_update(jobs_table).where(jobs_table.c.job_id == job_id).values(state=state_value))


def _assign_and_transition(
    state: ControllerTestState,
    task_id: JobName,
    worker_id: WorkerId,
    target_state: int,
    *,
    error: str | None = None,
) -> None:
    with state._db.transaction() as cur:
        ops.task.assign(cur, [Assignment(task_id=task_id, worker_id=worker_id)], health=state._health)
    with state._db.transaction() as cur:
        apply_task_observations(
            cur,
            [
                WorkerTaskUpdates(
                    worker_id=worker_id,
                    updates=[TaskUpdate(task_id=task_id, attempt_id=0, new_state=job_pb2.TASK_STATE_RUNNING)],
                )
            ],
            health=state._health,
            now=Timestamp.now(),
        )
    if target_state != job_pb2.TASK_STATE_RUNNING:
        with state._db.transaction() as cur:
            apply_task_observations(
                cur,
                [
                    WorkerTaskUpdates(
                        worker_id=worker_id,
                        updates=[TaskUpdate(task_id=task_id, attempt_id=0, new_state=target_state, error=error)],
                    )
                ],
                health=state._health,
                now=Timestamp.now(),
            )


@pytest.fixture
def service(controller_service):
    return controller_service


# =============================================================================
# Job Launch Tests
# =============================================================================


def test_launch_job_returns_job_id(service):
    """Verify launch_job returns a job_id and job can be queried via RPC."""
    request = make_job_request("test-job")

    response = service.launch_job(request, None)

    assert response.job_id == JobName.root("test-user", "test-job").to_wire()

    # Verify via get_job_status RPC
    status_response = service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=JobName.root("test-user", "test-job").to_wire()), None
    )
    assert status_response.job.job_id == JobName.root("test-user", "test-job").to_wire()
    assert status_response.job.state == job_pb2.JOB_STATE_PENDING


@pytest.mark.parametrize("completed", [False, True], ids=["pending", "succeeded"])
def test_exec_without_running_task_reports_task_and_attempt_state(service, state, completed):
    job_id = JobName.from_wire(service.launch_job(make_job_request("exec-unavailable"), None).job_id)
    task_id = job_id.task(0)
    if completed:
        worker_id = WorkerId("exec-worker")
        _register_worker(state, worker_id)
        _assign_and_transition(state, task_id, worker_id, job_pb2.TASK_STATE_SUCCEEDED)

    resp = service.exec_in_container(
        controller_pb2.Controller.ExecInContainerRequest(task_id=task_id.to_wire(), command=["echo", "hello"]),
        None,
    )

    assert task_id.to_wire() in resp.error
    if completed:
        assert "task state succeeded" in resp.error
        assert "attempt 0, attempt state succeeded" in resp.error
    else:
        assert "task state pending" in resp.error
        assert "no attempt started" in resp.error


def test_get_job_status_reports_parent_job_id(service):
    """get_job_status surfaces parent_job_id for child jobs (empty for roots).

    The dashboard's child-job view uses this to render a "back to parent job"
    link, so the parent relationship must travel over the RPC, not just the DB.
    """
    parent_name = "/test-user/parent"
    child_name = "/test-user/parent/child"
    service.launch_job(make_job_request("parent"), None)
    service.launch_job(make_job_request(child_name), None)

    child_status = service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=JobName.from_string(child_name).to_wire()), None
    )
    assert child_status.job.parent_job_id == JobName.from_string(parent_name).to_wire()

    parent_status = service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=JobName.from_string(parent_name).to_wire()), None
    )
    assert parent_status.job.parent_job_id == ""
    assert parent_status.job.has_children


@pytest.mark.parametrize("payload", ["bundle", "workdir_file"])
@pytest.mark.parametrize("upload_error", [TimeoutError("upload deadline exceeded"), OSError("storage unavailable")])
def test_launch_job_failed_payload_upload_does_not_create_job(service, monkeypatch, payload, upload_error):
    def fail_upload(*args, **kwargs):
        raise upload_error

    request = make_job_request(name="/test-user/failed-upload")
    if payload == "bundle":
        request.bundle_blob = b"bundle bytes"
    else:
        request.entrypoint.workdir_files["payload"] = b"x" * (jobs_module.WORKDIR_FILE_OFFLOAD_THRESHOLD + 1)

    with monkeypatch.context() as patch:
        patch.setattr(LocalFileSystem, "pipe_file", fail_upload)
        with pytest.raises(ConnectError) as error:
            service.launch_job(request, ctx=None)
        assert error.value.code == Code.UNAVAILABLE

    with pytest.raises(ConnectError) as missing:
        service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=request.name), ctx=None)
    assert missing.value.code == Code.NOT_FOUND
    assert service.launch_job(request, ctx=None).job_id == request.name


def test_launch_job_bundle_blob_rewrites_to_controller_bundle_id(service):
    request = make_job_request("bundle-job")
    request.bundle_blob = b"bundle-bytes"
    service.launch_job(request, None)

    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/bundle-job"), None)
    assert len(status.request.bundle_id) == 64
    assert service.bundle_zip(status.request.bundle_id) == b"bundle-bytes"


def _cap_user_at(state, band: int, user: str = "test-user") -> None:
    with state._db.transaction() as tx:
        writes.set_user_budget(tx, user, 0, band, Timestamp.now())


def test_launch_job_child_inherits_parent_band(service, state):
    """A band-less child reports the parent's band through the job API."""
    _cap_user_at(state, job_pb2.PRIORITY_BAND_PRODUCTION)
    parent = make_job_request("parent-prod")
    parent.priority_band = job_pb2.PRIORITY_BAND_PRODUCTION
    service.launch_job(parent, None)
    service.launch_job(make_job_request("/test-user/parent-prod/child"), None)

    child_id = JobName.from_string("/test-user/parent-prod/child")
    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=child_id.to_wire()), None)
    assert status.request.priority_band == job_pb2.PRIORITY_BAND_PRODUCTION


def test_launch_job_batch_capped_user_can_spawn_children(service, state):
    """A child inheriting a band at the user's cap launches."""
    _cap_user_at(state, job_pb2.PRIORITY_BAND_BATCH)

    parent = make_job_request("parent-batch")
    parent.priority_band = job_pb2.PRIORITY_BAND_BATCH
    service.launch_job(parent, None)

    service.launch_job(make_job_request("/test-user/parent-batch/child"), None)

    status = service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/parent-batch/child"), None
    )
    assert status.request.priority_band == job_pb2.PRIORITY_BAND_BATCH


@pytest.mark.parametrize(
    "cap, expected_band",
    [
        (job_pb2.PRIORITY_BAND_PRODUCTION, job_pb2.PRIORITY_BAND_INTERACTIVE),
        (job_pb2.PRIORITY_BAND_BATCH, job_pb2.PRIORITY_BAND_BATCH),
        (job_pb2.PRIORITY_BAND_SCAVENGER, job_pb2.PRIORITY_BAND_SCAVENGER),
    ],
)
def test_launch_job_root_without_band_runs_at_lower_user_cap(service, state, cap, expected_band):
    """A band-less root job runs at INTERACTIVE, or at the user's cap when the cap is lower."""
    _cap_user_at(state, cap)
    service.launch_job(make_job_request("no-band"), None)

    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/no-band"), None)
    assert status.request.priority_band == expected_band


def test_launch_job_rejects_an_unknown_priority_band(service, state):
    """proto3 enums are open, so an integer naming no band must not be stored as one."""
    request = make_job_request("bogus-band")
    request.priority_band = 99
    with pytest.raises(ConnectError) as exc:
        service.launch_job(request, None)
    assert exc.value.code == Code.INVALID_ARGUMENT


def test_launch_job_rejects_an_unknown_job_category(service, state):
    request = make_job_request("bogus-category")
    request.tags.category = "not-a-category"
    with pytest.raises(ConnectError) as exc:
        service.launch_job(request, None)
    assert exc.value.code == Code.INVALID_ARGUMENT


def test_job_status_returns_the_jobs_description_and_no_tags_when_only_that_is_set(service, state):
    request = make_job_request("described")
    request.description = "made-up description"
    service.launch_job(request, None)

    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/described"), None)
    assert status.request.description == "made-up description"
    assert not status.request.HasField("tags")


def test_launch_job_accepts_a_description_at_the_limit_and_rejects_one_past_it(service, state):
    at_limit = make_job_request("at-limit")
    at_limit.description = "x" * MAX_JOB_DESCRIPTION_CHARS
    service.launch_job(at_limit, None)

    too_long = make_job_request("too-long")
    too_long.description = "x" * (MAX_JOB_DESCRIPTION_CHARS + 1)
    with pytest.raises(ConnectError) as exc:
        service.launch_job(too_long, None)
    assert exc.value.code == Code.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "gh_issue",
    [
        "#1234",
        "https://github.com/marin-community/marin/pull/1",
        "marin-community/marin#1",
        f"https://github.com/marin-community/{'r' * 101}/issues/1",
        f"https://github.com/{'o' * 40}/marin/issues/1",
        "https://github.com/Marin-Community/marin/issues/1",
        "https://github.com/../../issues/1",
        "https://github.com/marin-community/./issues/1",
        "https://github.com/marin-community/marin/issues/1/",
        "https://github.com/marin-community/marin/issues/1#issuecomment-2",
        "https://github.com/marin-community/marin/issues/0",
    ],
    ids=[
        "hash-only",
        "pull-url",
        "short-form",
        "repo-over-100-characters",
        "owner-over-39-characters",
        "mixed-case",
        "dot-segments",
        "dot-repo",
        "trailing-slash",
        "fragment",
        "issue-zero",
    ],
)
def test_launch_job_rejects_a_github_issue_that_is_not_an_issue_url(service, state, gh_issue):
    request = make_job_request("bad-issue")
    request.tags.gh_issue = gh_issue
    with pytest.raises(ConnectError) as exc:
        service.launch_job(request, None)
    assert exc.value.code == Code.INVALID_ARGUMENT


def test_launch_job_rejects_band_above_the_user_cap(service, state):
    """An explicit band above the user's cap is refused."""
    _cap_user_at(state, job_pb2.PRIORITY_BAND_BATCH)

    request = make_job_request("too-high")
    request.priority_band = job_pb2.PRIORITY_BAND_INTERACTIVE
    with pytest.raises(ConnectError) as exc:
        service.launch_job(request, None)
    assert exc.value.code == Code.PERMISSION_DENIED


def test_launch_job_child_cannot_inherit_past_a_lowered_cap(service, state):
    """Omitting the band does not buy a child a band its owner may no longer request.

    The client decides whether to send priority_band, so the cap has to be checked
    against the band the child will inherit. Otherwise a user whose tier was lowered
    could keep spawning PRODUCTION work under an older PRODUCTION parent.
    """
    _cap_user_at(state, job_pb2.PRIORITY_BAND_PRODUCTION)
    parent = make_job_request("parent-prod")
    parent.priority_band = job_pb2.PRIORITY_BAND_PRODUCTION
    service.launch_job(parent, None)

    _cap_user_at(state, job_pb2.PRIORITY_BAND_BATCH)

    with pytest.raises(ConnectError) as exc:
        service.launch_job(make_job_request("/test-user/parent-prod/child"), None)
    assert exc.value.code == Code.PERMISSION_DENIED


def test_launch_job_rejects_coscheduling_without_group_by(service):
    """Coscheduling with an empty group_by is rejected at submit: group_by names the
    topology level to gang on, and an empty one fails differently (and silently) on each
    scheduling path downstream."""
    request = make_job_request("no-group-by")
    request.coscheduling.SetInParent()  # coscheduling present, group_by left empty

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(request, None)

    assert exc_info.value.code == Code.INVALID_ARGUMENT


def test_launch_job_rejects_tpu_chip_count_mismatch(service):
    """A job requesting fewer chips than the variant's chips_per_vm is rejected."""
    request = make_job_request("bad-tpu-chip-count")
    request.resources.device.CopyFrom(tpu_device("v6e-8", count=4))

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(request, None)

    assert exc_info.value.code == Code.INVALID_ARGUMENT
    assert "chip count mismatch" in exc_info.value.message


def test_launch_job_rejects_mixed_vm_shape_alternatives(service):
    """device-variant IN constraint with mismatched chips_per_vm is rejected."""
    request = make_job_request("mixed-tpu-variants")
    request.resources.device.CopyFrom(tpu_device("v6e-4"))
    # User-provided IN constraint that mixes a 4-chip/VM and an 8-chip/VM variant.
    request.constraints.append(device_variant_constraint(["v6e-4", "v6e-8"]).to_proto())

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(request, None)

    assert exc_info.value.code == Code.INVALID_ARGUMENT
    # Mismatched shapes necessarily imply a chip-count mismatch for at least one
    # candidate, so the per-candidate count check fires first.
    assert "chip count mismatch" in exc_info.value.message
    assert "v6e-8" in exc_info.value.message


def test_launch_job_rejects_variant_override_with_smaller_primary(service):
    """Explicit device-variant constraint overrides the primary; chip count must match it.

    Regression for Codex review: primary v6e-4 (chips_per_vm=4) with an explicit
    `device-variant EQ v6e-8` constraint would schedule onto a single v6e-8 VM
    while reserving only 4 of its 8 chips — the exact partial-VM collision we
    want to block. The validator must check chip count against every effective
    candidate, not just the primary.
    """
    request = make_job_request("variant-override-mismatch")
    request.resources.device.CopyFrom(tpu_device("v6e-4"))
    request.constraints.append(device_variant_constraint(["v6e-8"]).to_proto())

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(request, None)

    assert exc_info.value.code == Code.INVALID_ARGUMENT
    assert "chip count mismatch" in exc_info.value.message


def test_launch_job_accepts_same_shape_alternatives(service):
    """Alternatives sharing vm_count/chips_per_vm (e.g. v4-8 + v5p-8) are accepted."""
    request = make_job_request("matched-tpu-variants")
    request.resources.device.CopyFrom(tpu_device("v4-8"))
    request.constraints.append(device_variant_constraint(["v4-8", "v5p-8"]).to_proto())

    response = service.launch_job(request, None)
    assert response.job_id == JobName.root("test-user", "matched-tpu-variants").to_wire()


def test_launch_job_externalizes_large_workdir_files(service):
    request = make_job_request("big-pickle-job")
    large_file = b"x" * (32 * 1024)  # 32KB, above 10KB threshold
    request.entrypoint.workdir_files["_callable.pkl"] = large_file
    service.launch_job(request, None)

    status = service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/big-pickle-job"), None
    )
    assert len(status.request.entrypoint.workdir_file_refs["_callable.pkl"]) == 64


def test_launch_job_rejects_duplicate_name(service):
    """Verify launch_job rejects duplicate job names for running jobs."""
    request = make_job_request("duplicate-job")

    response = service.launch_job(request, None)
    assert response.job_id == JobName.root("test-user", "duplicate-job").to_wire()

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(request, None)

    assert exc_info.value.code == Code.ALREADY_EXISTS
    assert "still running" in exc_info.value.message


def test_launch_job_rejects_exceeding_per_user_task_cap(service, state, monkeypatch):
    """A submission that would push the user past the per-user active-task cap is rejected.

    Only non-terminal tasks count: once the first job's tasks finish, the freed
    budget lets the next submission through.
    """
    monkeypatch.setattr(jobs_module, "MAX_ACTIVE_TASKS_PER_USER", 5)

    # 3 active tasks for test-user: under the cap.
    service.launch_job(make_job_request("job-a", replicas=3), None)

    # 3 more would bring the total to 6 > 5: rejected, and job-b is not created.
    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(make_job_request("job-b", replicas=3), None)
    assert exc_info.value.code == Code.RESOURCE_EXHAUSTED
    with pytest.raises(ConnectError) as missing:
        service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/job-b"), None)
    assert missing.value.code == Code.NOT_FOUND

    # Finishing job-a's tasks frees the budget; the resubmission now succeeds.
    with state._db.transaction() as cur:
        cur.execute(
            sa_update(tasks_table)
            .where(tasks_table.c.job_id == JobName.root("test-user", "job-a"))
            .values(state=job_pb2.TASK_STATE_SUCCEEDED)
        )
    response = service.launch_job(make_job_request("job-b", replicas=3), None)
    assert response.job_id == "/test-user/job-b"


def test_launch_job_user_task_cap_is_per_user(service, monkeypatch):
    """The cap is scoped per user: one user's tasks don't count against another's."""
    monkeypatch.setattr(jobs_module, "MAX_ACTIVE_TASKS_PER_USER", 5)

    service.launch_job(make_job_request("/alice/job", replicas=5), None)

    # Bob is unaffected by Alice's tasks.
    response = service.launch_job(make_job_request("/bob/job", replicas=5), None)
    assert response.job_id == "/bob/job"


@pytest.mark.parametrize(
    "pre_state,policy,expect_replace",
    [
        # Finished job, default policy: replaced.
        pytest.param(
            job_pb2.JOB_STATE_FAILED,
            job_pb2.EXISTING_JOB_POLICY_UNSPECIFIED,
            True,
            id="failed_default_replaces",
        ),
        # Finished job, ERROR policy: rejected.
        pytest.param(
            job_pb2.JOB_STATE_SUCCEEDED,
            job_pb2.EXISTING_JOB_POLICY_ERROR,
            False,
            id="succeeded_error_rejects",
        ),
        # Running job, KEEP policy: existing handle returned, original kept.
        pytest.param(
            job_pb2.JOB_STATE_PENDING,
            job_pb2.EXISTING_JOB_POLICY_KEEP,
            True,
            id="running_keep_preserves",
        ),
        # Running job, RECREATE policy: cancel + replace.
        pytest.param(
            job_pb2.JOB_STATE_PENDING,
            job_pb2.EXISTING_JOB_POLICY_RECREATE,
            True,
            id="running_recreate_replaces",
        ),
        # Running job, ERROR policy: rejected.
        pytest.param(
            job_pb2.JOB_STATE_PENDING,
            job_pb2.EXISTING_JOB_POLICY_ERROR,
            False,
            id="running_error_rejects",
        ),
        # Running job, default policy: rejected (cannot replace a live job).
        pytest.param(
            job_pb2.JOB_STATE_PENDING,
            job_pb2.EXISTING_JOB_POLICY_UNSPECIFIED,
            False,
            id="running_default_rejects",
        ),
    ],
)
def test_existing_job_policy(service, state, pre_state, policy, expect_replace):
    """Re-submission outcome is fully determined by (pre-state, policy)."""
    name = "policy-job"
    job_id = JobName.root("test-user", name)
    service.launch_job(make_job_request(name), None)

    if pre_state != job_pb2.JOB_STATE_PENDING:
        _set_job_state(state, job_id, pre_state)

    resubmit = make_job_request(name)
    resubmit.existing_job_policy = policy

    if not expect_replace:
        with pytest.raises(ConnectError) as exc_info:
            service.launch_job(resubmit, None)
        assert exc_info.value.code == Code.ALREADY_EXISTS
        return

    response = service.launch_job(resubmit, None)
    assert response.job_id == job_id.to_wire()
    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=job_id.to_wire()), None)
    assert status.job.state == job_pb2.JOB_STATE_PENDING


def test_existing_job_policy_keep_drains_unfinalized_child_attempt(service, state, monkeypatch):
    """Production regression (/larry/iris-run-job-20260511-024915).

    A parent job spawned a child training task that was preempted by a higher-
    priority tenant. The producer transition (`preempt_task`) marked the task
    terminal but left the attempt with ``worker_id != NULL, finished_at_ms =
    NULL``: the worker still owned the container and the heartbeat hadn't
    landed the finalization yet. The parent's retry resubmitted the child with
    ``EXISTING_JOB_POLICY_KEEP``; the old service.py raised
    ``FAILED_PRECONDITION`` immediately because the unfinished attempt blocked
    ``remove_finished_job``. After the fix, the resubmit must block on drain
    and succeed once the finalizing heartbeat arrives.
    """
    # Tighten the drain wait so the test fails fast on regression instead
    # of waiting the production 30s.
    monkeypatch.setattr(jobs_module, "_JOB_REPLACEMENT_DRAIN_WAIT", Duration.from_seconds(5))

    child_name = "/test-user/parent/child"
    service.launch_job(make_job_request("parent"), None)
    service.launch_job(make_job_request(child_name), None)
    child_job = JobName.from_string(child_name)

    # Dispatch the child task to a worker, then preempt it with no retry
    # budget. ``preempt_task`` marks the task terminal (PREEMPTED) but leaves
    # the attempt unfinalized — exactly the production state.
    worker = WorkerId("preempting-worker")
    _register_worker(state, worker)
    child_task = _query_tasks_with_attempts(state, child_job)[0]
    _assign_and_transition(state, child_task.task_id, worker, job_pb2.TASK_STATE_RUNNING)
    with state._db.transaction() as cur:
        finalize(
            cur,
            [TerminalDecision(TerminalKind.PREEMPT, child_task.task_id, "evicted by prod tenant")],
            now=Timestamp.now(),
        )

    # Re-submit the child with KEEP. The unfinished attempt should make the
    # service block in the drain wait rather than raise FAILED_PRECONDITION.
    request = make_job_request(child_name)
    request.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_KEEP

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(service.launch_job, request, None)
        # Confirm the call is blocked on drain (didn't immediately raise).
        with pytest.raises(concurrent.futures.TimeoutError):
            fut.result(timeout=0.3)

        # Synthesize the finalizing heartbeat that the production worker would
        # have eventually sent. Stamping finished_at_ms releases the predicate
        # ``_wait_until_job_drained`` polls.
        child_task_after_preempt = _query_tasks_with_attempts(state, child_job)[0]
        with state._db.transaction() as cur:
            # Heartbeat-equivalent stamp: set finished_at_ms (COALESCE preserves
            # any earlier stamp) and final state so the drain predicate fires.
            cur.execute(
                sa_update(task_attempts_table)
                .where(
                    task_attempts_table.c.task_id == child_task_after_preempt.task_id,
                    task_attempts_table.c.attempt_id == child_task_after_preempt.current_attempt_id,
                )
                .values(
                    state=job_pb2.TASK_STATE_PREEMPTED,
                    finished_at_ms=func.coalesce(task_attempts_table.c.finished_at_ms, int(time.time() * 1000)),
                    error="finalized after preemption",
                )
            )

        # The blocked launch should now wake up and succeed within one backoff
        # cycle (max 1s per ExponentialBackoff config).
        response = fut.result(timeout=4.0)

    assert response.job_id == child_job.to_wire()
    # New child is pending (the old PREEMPTED row was replaced).
    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=child_job.to_wire()), None)
    assert status.job.state == job_pb2.JOB_STATE_PENDING


def test_existing_job_policy_keep_replaces_after_drain_wait(service, state, monkeypatch):
    """If a replaced job's worker-bound attempts never finalize, launch_job
    must not block the new submission forever. After the drain wait elapses
    it logs a warning, CASCADE-deletes the predecessor, and proceeds with
    the replacement. (Earlier behavior raised DEADLINE_EXCEEDED.)"""
    monkeypatch.setattr(jobs_module, "_JOB_REPLACEMENT_DRAIN_WAIT", Duration.from_seconds(1))

    child_name = "/test-user/parent/child"
    service.launch_job(make_job_request("parent"), None)
    service.launch_job(make_job_request(child_name), None)
    child_job = JobName.from_string(child_name)

    worker = WorkerId("stuck-worker")
    _register_worker(state, worker)
    child_task = _query_tasks_with_attempts(state, child_job)[0]
    _assign_and_transition(state, child_task.task_id, worker, job_pb2.TASK_STATE_RUNNING)
    with state._db.transaction() as cur:
        finalize(
            cur,
            [TerminalDecision(TerminalKind.PREEMPT, child_task.task_id, "evicted, worker stuck")],
            now=Timestamp.now(),
        )

    request = make_job_request(child_name)
    request.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_KEEP

    response = service.launch_job(request, None)
    assert response.job_id == child_job.to_wire()

    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=child_job.to_wire()), None)
    assert status.job.state == job_pb2.JOB_STATE_PENDING


def test_launch_job_rejects_empty_name(service, state):
    """Verify launch_job rejects empty job names."""
    request = controller_pb2.Controller.LaunchJobRequest(
        name="",
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(),
    )

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(request, None)

    assert exc_info.value.code == Code.INVALID_ARGUMENT


# =============================================================================
# Job Status Tests
# =============================================================================


def test_get_job_status_reports_has_children(service):
    """GetJobStatus sets has_children so the dashboard can render the expand toggle."""
    service.launch_job(make_job_request("parent-job"), None)
    parent_id = JobName.root("test-user", "parent-job")

    child_id = JobName.from_wire(parent_id.to_wire() + "/child")
    service.launch_job(make_job_request(child_id.to_wire()), None)

    parent = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=parent_id.to_wire()), None)
    assert parent.job.has_children is True

    child = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=child_id.to_wire()), None)
    assert child.job.has_children is False


def test_get_job_status_not_found(service):
    """Verify get_job_status raises ConnectError for unknown job."""
    request = controller_pb2.Controller.GetJobStatusRequest(job_id=JobName.root("test-user", "nonexistent").to_wire())

    with pytest.raises(ConnectError) as exc_info:
        service.get_job_status(request, None)

    assert exc_info.value.code == Code.NOT_FOUND
    assert "nonexistent" in exc_info.value.message


def test_redact_request_env_vars_does_not_mutate_original():
    """Verify redact_request_env_vars returns a copy and does not mutate the input."""
    original = controller_pb2.Controller.LaunchJobRequest(
        name="/test-user/job",
        entrypoint=make_test_entrypoint(),
        environment=job_pb2.EnvironmentConfig(
            env_vars={"WANDB_API_KEY": "secret", "SAFE": "ok"}, secrets={"arbitrary": "private"}
        ),
    )
    redacted = redact_request_env_vars(original)

    assert original.environment.env_vars["WANDB_API_KEY"] == "secret"
    assert redacted.environment.env_vars["WANDB_API_KEY"] == REDACTED_VALUE
    assert redacted.environment.env_vars["SAFE"] == "ok"
    assert original.environment.secrets["arbitrary"] == "private"
    assert redacted.environment.secrets["arbitrary"] == REDACTED_VALUE


def test_submit_argv_roundtrips_through_get_job_status(service):
    """submit_argv set on LaunchJob must survive storage and reconstruction."""
    job_name = JobName.root("test-user", "submit-argv-test")
    launch_req = controller_pb2.Controller.LaunchJobRequest(
        name=job_name.to_wire(),
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        submit_argv=["iris", "job", "run", "-e", "LOG_LEVEL", "info", "--", "python", "t.py"],
    )
    service.launch_job(launch_req, None)

    response = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=job_name.to_wire()), None)
    assert list(response.request.submit_argv) == [
        "iris",
        "job",
        "run",
        "-e",
        "LOG_LEVEL",
        "info",
        "--",
        "python",
        "t.py",
    ]


def test_submit_argv_empty_when_omitted(service):
    """Programmatic submissions without submit_argv should reconstruct as empty."""
    job_name = JobName.root("test-user", "submit-argv-empty")
    launch_req = controller_pb2.Controller.LaunchJobRequest(
        name=job_name.to_wire(),
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
    )
    service.launch_job(launch_req, None)

    response = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=job_name.to_wire()), None)
    assert list(response.request.submit_argv) == []


def test_get_job_status_redacts_sensitive_env_vars(service):
    """Verify get_job_status redacts env var values whose keys match sensitive patterns."""
    job_name = JobName.root("test-user", "redact-test")
    launch_req = controller_pb2.Controller.LaunchJobRequest(
        name=job_name.to_wire(),
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(
            env_vars={
                "WANDB_API_KEY": "wk-secret123",
                "HF_TOKEN": "hf_tok456",
                "MY_SECRET": "s3cret",
                "DB_PASSWORD": "hunter2",
                "SAFE_VAR": "visible",
                "NUM_WORKERS": "4",
            }
        ),
    )
    service.launch_job(launch_req, None)

    status_req = controller_pb2.Controller.GetJobStatusRequest(job_id=job_name.to_wire())
    response = service.get_job_status(status_req, None)

    env = dict(response.request.environment.env_vars)
    assert env["WANDB_API_KEY"] == REDACTED_VALUE
    assert env["HF_TOKEN"] == REDACTED_VALUE
    assert env["MY_SECRET"] == REDACTED_VALUE
    assert env["DB_PASSWORD"] == REDACTED_VALUE
    assert env["SAFE_VAR"] == "visible"
    assert env["NUM_WORKERS"] == "4"


def test_get_job_status_omits_per_task_detail(service):
    """GetJobStatus never populates per-task detail (callers use ListTasks)."""
    service.launch_job(make_job_request("task-test"), None)
    job_id = JobName.root("test-user", "task-test")

    request = controller_pb2.Controller.GetJobStatusRequest(job_id=job_id.to_wire())
    response = service.get_job_status(request, None)

    assert response.job.state == job_pb2.JOB_STATE_PENDING
    assert len(response.job.tasks) == 0
    assert response.job.task_count == 1


# =============================================================================
# Job Termination Tests
# =============================================================================


def test_terminate_job_not_found(service):
    """Verify terminate_job raises ConnectError for unknown job."""
    request = controller_pb2.Controller.TerminateJobRequest(job_id=JobName.root("test-user", "nonexistent").to_wire())

    with pytest.raises(ConnectError) as exc_info:
        service.terminate_job(request, None)

    assert exc_info.value.code == Code.NOT_FOUND
    assert "nonexistent" in exc_info.value.message


# =============================================================================
# Authorization Tests
# =============================================================================


def test_terminate_job_allowed_by_owner(service):
    """Job owner can terminate their own job."""
    service.launch_job(make_job_request("/alice/my-job"), None)

    token = _verified_identity.set(VerifiedIdentity(user_id="alice", role="user"))
    try:
        request = controller_pb2.Controller.TerminateJobRequest(job_id="/alice/my-job")
        service.terminate_job(request, None)
    finally:
        _verified_identity.reset(token)

    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/alice/my-job"), None)
    assert status.job.state == job_pb2.JOB_STATE_KILLED


@pytest.mark.parametrize(
    ("rpc_request", "operation"),
    [
        pytest.param(
            controller_pb2.Controller.TerminateJobRequest(job_id="/alice/my-job"),
            ControllerServiceImpl.terminate_job,
            id="terminate",
        ),
        pytest.param(
            controller_pb2.Controller.CompleteJobRequest(job_id="/alice/my-job"),
            ControllerServiceImpl.complete_job,
            id="complete",
        ),
    ],
)
def test_job_finalization_rejected_for_non_owner(
    state,
    mock_controller,
    tmp_path,
    log_client,
    rpc_request,
    operation,
):
    auth_service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "bundles_job_finalization")),
        log_client=log_client,
        db=state._db,
        auth=ControllerAuth(provider="static"),
        endpoint_service=EndpointServiceImpl(db=state._db),
    )

    auth_service.launch_job(make_job_request("/alice/my-job"), None)

    token = _verified_identity.set(VerifiedIdentity(user_id="bob", role="user"))
    try:
        with pytest.raises(ConnectError) as exc_info:
            operation(auth_service, rpc_request, None)
        assert exc_info.value.code == Code.PERMISSION_DENIED
    finally:
        _verified_identity.reset(token)

    status = auth_service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/alice/my-job"), None)
    assert status.job.state == job_pb2.JOB_STATE_PENDING


def test_launch_child_job_rejected_for_non_owner(state, mock_controller, tmp_path, log_client):
    """Cannot submit a child job under another user's hierarchy."""
    auth_service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "bundles_child")),
        log_client=log_client,
        db=state._db,
        auth=ControllerAuth(provider="static"),
        endpoint_service=EndpointServiceImpl(db=state._db),
    )

    auth_service.launch_job(make_job_request("/alice/parent-job"), None)

    token = _verified_identity.set(VerifiedIdentity(user_id="bob", role="user"))
    try:
        with pytest.raises(ConnectError) as exc_info:
            auth_service.launch_job(make_job_request("/alice/parent-job/sneaky-child"), None)
        assert exc_info.value.code == Code.PERMISSION_DENIED
    finally:
        _verified_identity.reset(token)


@pytest.mark.parametrize(
    ("identity", "allowed"),
    [
        pytest.param(VerifiedIdentity(user_id="alice", role="user"), True, id="owner"),
        pytest.param(VerifiedIdentity(user_id="bob", role="user"), False, id="other-user"),
        pytest.param(VerifiedIdentity(user_id="anonymous", role="admin"), True, id="admin"),
    ],
)
def test_exec_in_container_requires_job_owner(state, mock_controller, tmp_path, log_client, identity, allowed):
    mock_controller.worker_health = state._health
    auth_service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "bundles_exec")),
        log_client=log_client,
        db=state._db,
        auth=ControllerAuth(provider="static"),
        endpoint_service=EndpointServiceImpl(db=state._db),
    )
    auth_service.launch_job(make_job_request("/alice/my-job"), None)
    task_id = JobName.from_wire("/alice/my-job").task(0)
    _register_worker(state, WorkerId("w1"))
    _assign_and_transition(state, task_id, WorkerId("w1"), job_pb2.TASK_STATE_RUNNING)
    mock_controller.backend.exec_in_container.return_value = worker_pb2.Worker.ExecInContainerResponse(
        exit_code=0, stdout="ran"
    )
    request = controller_pb2.Controller.ExecInContainerRequest(task_id=task_id.to_wire(), command=["true"])

    token = _verified_identity.set(identity)
    try:
        if allowed:
            assert auth_service.exec_in_container(request, None).stdout == "ran"
        else:
            with pytest.raises(ConnectError) as exc_info:
                auth_service.exec_in_container(request, None)
            assert exc_info.value.code == Code.PERMISSION_DENIED
            mock_controller.backend.exec_in_container.assert_not_called()
    finally:
        _verified_identity.reset(token)


def test_terminate_job_allowed_when_auth_disabled(service):
    """When auth is disabled (no verified user), anyone can terminate."""
    service.launch_job(make_job_request("/alice/my-job"), None)

    # No _verified_identity set => auth disabled
    request = controller_pb2.Controller.TerminateJobRequest(job_id="/alice/my-job")
    service.terminate_job(request, None)

    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/alice/my-job"), None)
    assert status.job.state == job_pb2.JOB_STATE_KILLED


def test_launch_job_rejects_child_of_failed_parent(service, state):
    """Verify launch_job rejects submissions to a failed parent's namespace."""
    # Launch and fail parent
    service.launch_job(make_job_request("failed-parent"), None)
    parent_task = _query_tasks_with_attempts(state, JobName.root("test-user", "failed-parent"))[0]
    worker_id = WorkerId("w-failed-parent")
    _register_worker(state, worker_id)
    _assign_and_transition(
        state,
        parent_task.task_id,
        worker_id,
        job_pb2.TASK_STATE_FAILED,
        error="Parent task failed",
    )

    # Try to submit a child job - should fail
    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(make_job_request("/test-user/failed-parent/new-child"), None)

    assert exc_info.value.code == Code.FAILED_PRECONDITION
    assert "terminated" in exc_info.value.message.lower() or "failed" in exc_info.value.message.lower()


def test_launch_job_rejects_child_of_absent_parent(service):
    """Reject child submissions when the parent row is missing from the DB.

    Simulates a controller restart where the checkpoint did not capture the
    parent row but running processes keep submitting descendants. Previously
    the guard only rejected terminated parents, leaving absent-parent children
    inserted with `parent_job_id = NULL` and an orphaned `depth`.
    """
    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(make_job_request("/test-user/absent-parent/new-child"), None)

    assert exc_info.value.code == Code.FAILED_PRECONDITION
    assert "absent" in exc_info.value.message.lower() or "not found" in exc_info.value.message.lower()


# =============================================================================
# Job List Tests
# =============================================================================


def test_list_jobs_returns_all_jobs(service):
    """Verify list_jobs returns all jobs launched via RPC."""
    service.launch_job(make_job_request("job-1"), None)
    service.launch_job(make_job_request("job-2"), None)
    service.launch_job(make_job_request("job-3"), None)

    # Terminate one to get different state
    service.terminate_job(
        controller_pb2.Controller.TerminateJobRequest(job_id=JobName.root("test-user", "job-3").to_wire()), None
    )

    request = controller_pb2.Controller.ListJobsRequest()
    response = service.list_jobs(request, None)

    assert len(response.jobs) == 3
    job_ids = {j.job_id for j in response.jobs}
    assert job_ids == {
        JobName.root("test-user", "job-1").to_wire(),
        JobName.root("test-user", "job-2").to_wire(),
        JobName.root("test-user", "job-3").to_wire(),
    }

    states_by_id = {j.job_id: j.state for j in response.jobs}
    assert states_by_id[JobName.root("test-user", "job-1").to_wire()] == job_pb2.JOB_STATE_PENDING
    assert states_by_id[JobName.root("test-user", "job-2").to_wire()] == job_pb2.JOB_STATE_PENDING
    assert states_by_id[JobName.root("test-user", "job-3").to_wire()] == job_pb2.JOB_STATE_KILLED


def test_list_jobs_sql_pagination(service):
    """SQL-level pagination returns correct page when sorting by date."""
    for i in range(5):
        service.launch_job(make_job_request(f"job-{i}"), None)

    # Request page of 2
    request = controller_pb2.Controller.ListJobsRequest(query=controller_pb2.Controller.JobQuery(offset=0, limit=2))
    response = service.list_jobs(request, None)

    assert len(response.jobs) == 2
    assert response.total_count == 5
    assert response.has_more is True

    # Second page
    request2 = controller_pb2.Controller.ListJobsRequest(query=controller_pb2.Controller.JobQuery(offset=2, limit=2))
    response2 = service.list_jobs(request2, None)

    assert len(response2.jobs) == 2
    assert response2.total_count == 5
    assert response2.has_more is True

    # No overlap between pages
    page1_ids = {j.job_id for j in response.jobs}
    page2_ids = {j.job_id for j in response2.jobs}
    assert page1_ids.isdisjoint(page2_ids)

    # Last page
    request3 = controller_pb2.Controller.ListJobsRequest(query=controller_pb2.Controller.JobQuery(offset=4, limit=2))
    response3 = service.list_jobs(request3, None)

    assert len(response3.jobs) == 1
    assert response3.has_more is False


def test_list_jobs_rejects_deep_offset(service):
    """Offsets past MAX_LIST_JOBS_OFFSET are rejected to force callers to filter."""
    request = controller_pb2.Controller.ListJobsRequest(
        query=controller_pb2.Controller.JobQuery(offset=MAX_LIST_JOBS_OFFSET + 1, limit=500)
    )
    with pytest.raises(ConnectError) as exc_info:
        service.list_jobs(request, None)
    assert exc_info.value.code == Code.INVALID_ARGUMENT


def test_list_jobs_state_filter(service):
    """SQL pagination respects state_filter."""
    service.launch_job(make_job_request("job-a"), None)
    service.launch_job(make_job_request("job-b"), None)
    service.terminate_job(
        controller_pb2.Controller.TerminateJobRequest(job_id=JobName.root("test-user", "job-b").to_wire()), None
    )

    # Filter to killed only
    request = controller_pb2.Controller.ListJobsRequest(
        query=controller_pb2.Controller.JobQuery(state_filter="killed", limit=10)
    )
    response = service.list_jobs(request, None)

    assert len(response.jobs) == 1
    assert response.jobs[0].state == job_pb2.JOB_STATE_KILLED


@pytest.mark.parametrize(
    "query_kwargs,expected_job_ids",
    [
        # name_filter is a case-insensitive substring on the stored job name.
        pytest.param({"name_filter": "alpha"}, {"/test-user/alpha-job"}, id="name_filter_substring"),
        # job_id_prefix anchors on the full wire-form job_id, so the user
        # segment must be part of the prefix.
        pytest.param(
            {"job_id_prefix": "/test-user/alpha"},
            {"/test-user/alpha-job"},
            id="job_id_prefix_matches_user_and_name",
        ),
        # The bare "%" in a prefix must be treated literally; without escaping
        # this would degenerate into "LIKE '%a%'" and match every job.
        pytest.param({"job_id_prefix": "%a"}, set(), id="job_id_prefix_escapes_sql_wildcards"),
        # A prefix anchored to a path that doesn't exist returns nothing even
        # when the substring appears elsewhere in some id.
        pytest.param({"job_id_prefix": "/test-user/zzz"}, set(), id="job_id_prefix_no_match"),
    ],
)
def test_list_jobs_filter(service, query_kwargs, expected_job_ids):
    """ListJobs supports two distinct filter shapes — verify both end-to-end."""
    service.launch_job(make_job_request("alpha-job"), None)
    service.launch_job(make_job_request("beta-job"), None)

    request = controller_pb2.Controller.ListJobsRequest(
        query=controller_pb2.Controller.JobQuery(**query_kwargs),
    )
    response = service.list_jobs(request, None)

    assert {j.job_id for j in response.jobs} == expected_job_ids


def test_list_jobs_all_scope_includes_descendants(service):
    """Legacy ListJobs behavior returns all jobs, including descendants."""
    service.launch_job(make_job_request("parent-job"), None)
    parent_id = JobName.root("test-user", "parent-job")
    child_id = JobName.from_wire(parent_id.to_wire() + "/child")
    service.launch_job(make_job_request(child_id.to_wire()), None)

    request = controller_pb2.Controller.ListJobsRequest()
    response = service.list_jobs(request, None)

    # Both parent and child should appear; total_count counts all matching jobs.
    job_ids = [j.job_id for j in response.jobs]
    assert parent_id.to_wire() in job_ids
    assert child_id.to_wire() in job_ids
    assert response.total_count == 2


def test_list_jobs_job_query_roots_and_children(service):
    """JobQuery supports roots-only and direct-children scopes."""
    service.launch_job(make_job_request("parent-job"), None)
    parent_id = JobName.root("test-user", "parent-job")
    child_id = JobName.from_wire(parent_id.to_wire() + "/child")
    service.launch_job(make_job_request(child_id.to_wire()), None)

    roots_response = service.list_jobs(
        controller_pb2.Controller.ListJobsRequest(
            query=controller_pb2.Controller.JobQuery(scope=controller_pb2.Controller.JOB_QUERY_SCOPE_ROOTS)
        ),
        None,
    )
    assert [job.job_id for job in roots_response.jobs] == [parent_id.to_wire()]
    assert roots_response.jobs[0].has_children is True

    children_response = service.list_jobs(
        controller_pb2.Controller.ListJobsRequest(
            query=controller_pb2.Controller.JobQuery(
                scope=controller_pb2.Controller.JOB_QUERY_SCOPE_CHILDREN,
                parent_job_id=parent_id.to_wire(),
            )
        ),
        None,
    )
    assert [job.job_id for job in children_response.jobs] == [child_id.to_wire()]


# =============================================================================
# SQL Aggregation Tests
# =============================================================================


def test_get_job_status_reports_task_summary_counts(service):
    """GetJobStatus reports aggregate task counts without per-task detail."""
    # Launch a job with 3 replicas
    service.launch_job(make_job_request("multi-task", replicas=3), None)

    response = service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/multi-task"), None
    )
    assert response.job.task_count == 3
    assert response.job.task_state_counts == {"pending": 3}
    assert response.job.completed_count == 0


# =============================================================================
# Worker Tests
# =============================================================================


def test_list_workers_returns_all(service, state):
    """Verify list_workers returns all registered workers."""
    token = _verified_identity.set(VerifiedIdentity(user_id="system:worker", role="worker"))
    try:
        for i in range(3):
            request = controller_pb2.Controller.RegisterRequest(
                address=f"host{i}:8080",
                metadata=make_worker_metadata(),
                worker_id=f"worker-{i}",
            )
            service.register(request, None)
    finally:
        _verified_identity.reset(token)

    request = controller_pb2.Controller.ListWorkersRequest()
    response = service.list_workers(request, None)

    assert len(response.workers) == 3
    assert response.total_count == 3
    assert response.has_more is False

    # All workers should be healthy after registration
    for w in response.workers:
        assert w.healthy is True


def _register_workers_for_query(service, state, *, count_cpu: int, count_gpu: int) -> None:
    token = _verified_identity.set(VerifiedIdentity(user_id="system:worker", role="worker"))
    try:
        for i in range(count_cpu):
            service.register(
                controller_pb2.Controller.RegisterRequest(
                    address=f"cpu-host{i}:8080",
                    metadata=make_worker_metadata(),
                    worker_id=f"cpu-worker-{i:02d}",
                ),
                None,
            )
        for i in range(count_gpu):
            service.register(
                controller_pb2.Controller.RegisterRequest(
                    address=f"gpu-host{i}:8080",
                    metadata=make_worker_metadata(gpu_count=1, gpu_name="h100"),
                    worker_id=f"gpu-worker-{i:02d}",
                ),
                None,
            )
    finally:
        _verified_identity.reset(token)


def test_list_workers_pagination(service, state):
    """list_workers respects offset/limit and reports total_count + has_more."""
    _register_workers_for_query(service, state, count_cpu=7, count_gpu=0)

    page1 = service.list_workers(
        controller_pb2.Controller.ListWorkersRequest(
            query=controller_pb2.Controller.WorkerQuery(offset=0, limit=3),
        ),
        None,
    )
    assert [w.worker_id for w in page1.workers] == ["cpu-worker-00", "cpu-worker-01", "cpu-worker-02"]
    assert page1.total_count == 7
    assert page1.has_more is True

    page2 = service.list_workers(
        controller_pb2.Controller.ListWorkersRequest(
            query=controller_pb2.Controller.WorkerQuery(offset=3, limit=3),
        ),
        None,
    )
    assert [w.worker_id for w in page2.workers] == ["cpu-worker-03", "cpu-worker-04", "cpu-worker-05"]
    assert page2.has_more is True

    page3 = service.list_workers(
        controller_pb2.Controller.ListWorkersRequest(
            query=controller_pb2.Controller.WorkerQuery(offset=6, limit=3),
        ),
        None,
    )
    assert [w.worker_id for w in page3.workers] == ["cpu-worker-06"]
    assert page3.has_more is False


def test_list_workers_filter_by_contains(service, state):
    """contains matches worker_id substring (case-insensitive) and address."""
    _register_workers_for_query(service, state, count_cpu=2, count_gpu=2)

    by_id = service.list_workers(
        controller_pb2.Controller.ListWorkersRequest(
            query=controller_pb2.Controller.WorkerQuery(contains="GPU-WORKER"),
        ),
        None,
    )
    assert by_id.total_count == 2
    assert all(w.worker_id.startswith("gpu-worker-") for w in by_id.workers)

    by_address = service.list_workers(
        controller_pb2.Controller.ListWorkersRequest(
            query=controller_pb2.Controller.WorkerQuery(contains="cpu-host1"),
        ),
        None,
    )
    assert by_address.total_count == 1
    assert by_address.workers[0].worker_id == "cpu-worker-01"

    # Substring (not just prefix): a token that appears in the middle of
    # worker_id should still match.
    by_substring = service.list_workers(
        controller_pb2.Controller.ListWorkersRequest(
            query=controller_pb2.Controller.WorkerQuery(contains="worker-0"),
        ),
        None,
    )
    assert by_substring.total_count == 4


# =============================================================================
# Constraint Injection Tests
# =============================================================================


def test_launch_job_injects_device_constraints_from_tpu_resource(service):
    """Job with TPU resource spec gets auto-injected device-type and device-variant constraints."""
    request = controller_pb2.Controller.LaunchJobRequest(
        name=JobName.root("test-user", "tpu-job").to_wire(),
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(),
    )
    request.resources.device.CopyFrom(tpu_device("v5litepod-16"))

    service.launch_job(request, None)

    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/tpu-job"), None)
    stored_constraints = [Constraint.from_proto(value) for value in status.request.constraints]
    keys = {c.key for c in stored_constraints}
    assert WellKnownAttribute.DEVICE_TYPE in keys
    assert WellKnownAttribute.DEVICE_VARIANT in keys

    dt = next(c for c in stored_constraints if c.key == WellKnownAttribute.DEVICE_TYPE)
    assert dt.values[0].value == "tpu"
    dv = next(c for c in stored_constraints if c.key == WellKnownAttribute.DEVICE_VARIANT)
    assert dv.values[0].value == "v5litepod-16"


def test_launch_job_user_constraints_override_auto(service):
    """Explicit user constraints for canonical keys replace auto-generated ones."""
    user_variant = device_variant_constraint(["v5litepod-16", "v6e-16"])

    request = controller_pb2.Controller.LaunchJobRequest(
        name=JobName.root("test-user", "multi-variant-job").to_wire(),
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(),
    )
    request.resources.device.CopyFrom(tpu_device("v5litepod-16"))
    request.constraints.append(user_variant.to_proto())

    service.launch_job(request, None)

    status = service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/multi-variant-job"), None
    )
    stored_constraints = [Constraint.from_proto(value) for value in status.request.constraints]

    # device-variant should be the user's IN constraint, not the auto EQ
    dv_constraints = [c for c in stored_constraints if c.key == WellKnownAttribute.DEVICE_VARIANT]
    assert len(dv_constraints) == 1
    assert dv_constraints[0].op == ConstraintOp.IN

    # device-type should still be auto-injected
    dt_constraints = [c for c in stored_constraints if c.key == WellKnownAttribute.DEVICE_TYPE]
    assert len(dt_constraints) == 1
    assert dt_constraints[0].values[0].value == "tpu"


def test_launch_job_cpu_resource_no_constraints_injected(service):
    """CPU-only jobs get no auto-injected device constraints."""
    request = controller_pb2.Controller.LaunchJobRequest(
        name=JobName.root("test-user", "cpu-job").to_wire(),
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(),
    )

    service.launch_job(request, None)

    status = service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id="/test-user/cpu-job"), None)
    assert status.request.constraints == []


# =============================================================================
# Register Role-Gating Tests
# =============================================================================


def test_register_requires_worker_role(state, mock_controller, tmp_path, log_client):
    """Non-worker user gets PERMISSION_DENIED on register()."""
    auth = ControllerAuth(provider="static")
    service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "bundles")),
        log_client=log_client,
        db=state._db,
        auth=auth,
        endpoint_service=EndpointServiceImpl(db=state._db),
    )

    token = _verified_identity.set(VerifiedIdentity(user_id="alice", role="user"))
    try:
        with pytest.raises(ConnectError) as exc_info:
            service.register(
                controller_pb2.Controller.RegisterRequest(
                    worker_id="w-1",
                    address="localhost:8080",
                    metadata=make_worker_metadata(),
                ),
                None,
            )
        assert exc_info.value.code == Code.PERMISSION_DENIED
    finally:
        _verified_identity.reset(token)


def test_register_allows_worker_role(state, mock_controller, tmp_path, log_client):
    """Worker-role user can call register()."""
    auth = ControllerAuth(provider="static")
    service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "bundles")),
        log_client=log_client,
        db=state._db,
        auth=auth,
        endpoint_service=EndpointServiceImpl(db=state._db),
    )

    token = _verified_identity.set(VerifiedIdentity(user_id="system:worker", role="worker"))
    try:
        resp = service.register(
            controller_pb2.Controller.RegisterRequest(
                worker_id="w-1",
                address="localhost:8080",
                metadata=make_worker_metadata(),
            ),
            None,
        )
        assert resp.accepted
    finally:
        _verified_identity.reset(token)


def test_get_scheduler_state_with_running_task(controller_service, state):
    """get_scheduler_state aggregates a running task into a (band, user, worker, job) bucket."""
    email = "alice@example.com"
    # Submit a job and move a task to RUNNING
    job_id = JobName.root("alice", "sched-test")
    request = controller_pb2.Controller.LaunchJobRequest(
        name=job_id.to_wire(),
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(),
        replicas=1,
    )
    with state._db.transaction() as cur:
        submit_job_in_tx(
            cur,
            job_id=job_id,
            request=request,
            ts=Timestamp.now(),
            submitting_user=email,
        )

    w1 = WorkerId("w1")
    with state._db.transaction() as cur:
        ops.worker.register(
            cur,
            worker_id=w1,
            address="w1:8080",
            metadata=job_pb2.WorkerMetadata(
                hostname="w1",
                ip_address="127.0.0.1",
                cpu_count=8,
                memory_bytes=16 * 1024**3,
                disk_bytes=100 * 1024**3,
            ),
            ts=Timestamp.now(),
            health=state._health,
        )
    task_id = job_id.task(0)
    _assign_and_transition(state, task_id, w1, job_pb2.TASK_STATE_RUNNING)

    token = _verified_identity.set(VerifiedIdentity(user_id="alice", role="user"))
    try:
        resp = controller_service.get_scheduler_state(
            controller_pb2.Controller.GetSchedulerStateRequest(),
            None,
        )
        assert resp.total_running == 1
        assert len(resp.running_buckets) == 1
        bucket = resp.running_buckets[0]
        assert bucket.job_id == job_id.to_wire()
        assert bucket.user_id == "alice"
        assert bucket.worker_id == "w1"
        assert bucket.count == 1
        # An active owner without a configured budget gets the default limit.
        alice_budget = next((b for b in resp.user_budgets if b.user_id == "alice"), None)
        assert alice_budget is not None
        assert all(b.user_id != email for b in resp.user_budgets)
        assert alice_budget.budget_spent > 0
        assert alice_budget.budget_limit == UserBudgetDefaults().budget_limit
    finally:
        _verified_identity.reset(token)


# =============================================================================
# Client freshness tests
# =============================================================================


# The controller's own build date, which the floor is measured back from. Chosen
# well in the past so the tests never depend on the wall clock.
CONTROLLER_BUILD = date(2026, 5, 1)


@pytest.fixture
def controller_build(monkeypatch):
    monkeypatch.setattr(jobs_module, "client_revision_date", lambda: CONTROLLER_BUILD.isoformat())


@pytest.mark.parametrize(
    "client_date,expected_code",
    [
        pytest.param(CONTROLLER_BUILD.isoformat(), None, id="same_build_accepted"),
        pytest.param((CONTROLLER_BUILD - FRESHNESS_WINDOW).isoformat(), None, id="window_edge_accepted"),
        pytest.param(
            (CONTROLLER_BUILD - FRESHNESS_WINDOW - timedelta(days=1)).isoformat(),
            Code.FAILED_PRECONDITION,
            id="over_window_rejected",
        ),
        pytest.param((CONTROLLER_BUILD + timedelta(days=30)).isoformat(), None, id="newer_than_controller_accepted"),
        pytest.param("", None, id="unidentifiable_client_accepted"),
        pytest.param("not-a-date", Code.INVALID_ARGUMENT, id="malformed_rejected"),
    ],
)
def test_launch_job_client_revision_date_enforces_freshness_window(
    service, controller_build, client_date, expected_code
):
    request = make_job_request("client-freshness")
    request.client_revision_date = client_date

    if expected_code is None:
        response = service.launch_job(request, object())
        assert response.job_id == JobName.root("test-user", "client-freshness").to_wire()
        return

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(request, object())
    assert exc_info.value.code == expected_code
    assert service.list_jobs(controller_pb2.Controller.ListJobsRequest(), None).jobs == []


def test_rejection_names_both_builds_and_the_remedy_for_each_install(service, controller_build):
    """The operator has to be able to act on this without reading the source.

    Naming only the floor leaves "too old than what?" unanswered, and `uv sync` is
    the wrong remedy for the case that actually strands people: a checkout whose
    date comes from its own git history, where merging is the fix.
    """
    request = make_job_request("stale-client")
    request.client_revision_date = "2026-04-01"

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(request, object())

    assert exc_info.value.message == (
        "marin-iris client is too old: your build is 2026-04-01, this controller runs "
        "2026-05-01, and the oldest client accepted is 2026-04-17 (14 days). A build date "
        "is the last commit touching lib/iris. From a checkout, merge or rebase onto a "
        "newer main; from an installed marin-iris, upgrade it and re-run `uv sync`."
    )


def test_launch_job_admits_a_client_as_old_as_the_controller_itself(service, monkeypatch):
    """A quiet iris tree must not lock out clients that are current with it.

    A client's date is the last commit touching the iris tree, so a month without
    such a commit leaves every client — and the controller running that same code —
    reporting a month-old date. Measuring back from the controller's own build keeps
    that case admissible, where a floor of ``today - FRESHNESS_WINDOW`` rejected it.
    """
    stale_build = (date.today() - timedelta(days=60)).isoformat()
    monkeypatch.setattr(jobs_module, "client_revision_date", lambda: stale_build)
    request = make_job_request("quiet-tree")
    request.client_revision_date = stale_build

    response = service.launch_job(request, object())
    assert response.job_id == JobName.root("test-user", "quiet-tree").to_wire()


def test_launch_job_measures_from_today_when_the_controller_cannot_identify_its_build(service, monkeypatch):
    """Images predating the build stamp keep the old wall-clock rule.

    Abstaining instead would silently disable the gate on every cluster until its
    controller is rebuilt, which is the window where it is least safe to lose.
    """
    monkeypatch.setattr(jobs_module, "client_revision_date", lambda: "")
    stale = make_job_request("no-controller-build")
    stale.client_revision_date = "2000-01-01"

    with pytest.raises(ConnectError) as exc_info:
        service.launch_job(stale, object())
    assert exc_info.value.code == Code.FAILED_PRECONDITION

    current = make_job_request("current-against-wall-clock")
    current.client_revision_date = date.today().isoformat()
    response = service.launch_job(current, object())
    assert response.job_id == JobName.root("test-user", "current-against-wall-clock").to_wire()


def test_launch_job_received_handoff_is_exempt_from_client_freshness(service, controller_build):
    """A federated handoff carries no client date and must still be admitted.

    The parent rebuilds a handoff from its stored job state, which does not carry the
    submitter's ``client_revision_date``, so every delivered handoff arrives with the
    field empty. The parent already gated the submitter's client at its own LaunchJob.
    """
    request = make_job_request("received-handoff")
    request.federation.requester_id = "parent-cluster"
    request.federation.owner_principal = "test-user"
    assert not request.client_revision_date

    response = service.launch_job(request, object())
    assert response.job_id == JobName.root("test-user", "received-handoff").to_wire()


def test_launch_job_nested_with_stale_client_date_is_exempt(service):
    """Nested submissions bypass the freshness check (parent already running)."""
    service.launch_job(make_job_request("parent-job"), None)
    parent_id = JobName.root("test-user", "parent-job")

    child_id = JobName.from_wire(parent_id.to_wire() + "/child")
    assert not child_id.is_root
    child_req = controller_pb2.Controller.LaunchJobRequest(
        name=child_id.to_wire(),
        entrypoint=make_test_entrypoint(),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(),
    )
    child_req.client_revision_date = "2000-01-01"

    response = service.launch_job(child_req, None)
    assert response.job_id == child_id.to_wire()


@pytest.mark.parametrize("env", [{}, {"CW_KEY_ID": "user-key"}, {"CW_KEY_ID": "user-key", "CW_KEY_SECRET": ""}])
def test_coreweave_launch_with_missing_keys_is_rejected(coreweave_service, monkeypatch, env):
    monkeypatch.setenv("CW_KEY_ID", "operator-key")
    monkeypatch.setenv("CW_KEY_SECRET", "operator-secret")
    request = make_job_request("missing-cw-keys")
    request.environment.secrets.update(env)

    with pytest.raises(ConnectError) as exc:
        coreweave_service.launch_job(request, None)

    assert exc.value.code == Code.INVALID_ARGUMENT
    assert "https://console.coreweave.com/object-storage/access-keys" in str(exc.value)
    with pytest.raises(ConnectError) as missing:
        coreweave_service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=request.name), None)
    assert missing.value.code == Code.NOT_FOUND


def test_coreweave_invalid_replacement_preserves_existing_job(coreweave_service):
    request = make_job_request("existing-cw-job")
    request.environment.secrets.update({"CW_KEY_ID": "user-key", "CW_KEY_SECRET": "user-secret"})
    response = coreweave_service.launch_job(request, None)
    request.environment.secrets.clear()
    request.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_RECREATE

    with pytest.raises(ConnectError) as exc:
        coreweave_service.launch_job(request, None)

    assert exc.value.code == Code.INVALID_ARGUMENT
    status = coreweave_service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=response.job_id), None
    )
    assert status.job.state == job_pb2.JOB_STATE_PENDING


def test_recreate_running_kubernetes_job_preserves_existing_pod(coreweave_service, mock_controller, state):
    request = make_job_request("running-k8s-recreate")
    request.environment.secrets.update({"CW_KEY_ID": "user-key", "CW_KEY_SECRET": "user-secret"})
    response = coreweave_service.launch_job(request, None)

    with state._db.transaction() as cur:
        [run_request] = dispatch.drain_for_dispatch(cur).tasks_to_run
    backend = mock_controller.backend
    backend.sync(DirectReconcileRequest(tasks_to_run=[run_request]))
    pods = backend.kubectl.list_json(K8sResource.PODS)
    assert len(pods) == 1
    backend.kubectl.transition_pod(pods[0]["metadata"]["name"], "Running")
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(
                    task_id=JobName.from_wire(run_request.task_id),
                    attempt_id=run_request.attempt_id,
                    new_state=job_pb2.TASK_STATE_RUNNING,
                )
            ],
            now=Timestamp.now(),
        )

    request.existing_job_policy = job_pb2.EXISTING_JOB_POLICY_RECREATE
    with pytest.raises(ConnectError) as exc:
        coreweave_service.launch_job(request, None)

    assert exc.value.code == Code.FAILED_PRECONDITION
    status = coreweave_service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=response.job_id), None
    )
    assert status.job.state == job_pb2.JOB_STATE_RUNNING
    assert len(backend.kubectl.list_json(K8sResource.PODS)) == 1


@pytest.mark.parametrize("task_state", [job_pb2.TASK_STATE_BUILDING, job_pb2.TASK_STATE_RUNNING])
def test_exec_kubernetes_task_without_live_pod_reports_state(coreweave_service, state, task_state):
    request = make_job_request("exec-no-live-pod")
    request.environment.secrets.update({"CW_KEY_ID": "user-key", "CW_KEY_SECRET": "user-secret"})
    task_id = JobName.from_wire(coreweave_service.launch_job(request, None).job_id).task(0)
    with state._db.transaction() as cur:
        [run_request] = dispatch.drain_for_dispatch(cur).tasks_to_run
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [TaskUpdate(task_id=task_id, attempt_id=run_request.attempt_id, new_state=task_state)],
            now=Timestamp.now(),
        )

    resp = coreweave_service.exec_in_container(
        controller_pb2.Controller.ExecInContainerRequest(task_id=task_id.to_wire(), command=["echo", "hello"]),
        None,
    )

    assert task_id.to_wire() in resp.error
    assert "has no live container" in resp.error
    assert "attempt state " in resp.error
    if task_state == job_pb2.TASK_STATE_BUILDING:
        assert "task state building" in resp.error
    else:
        assert "pod " in resp.error and "missing" in resp.error
        assert "task state running" in resp.error


def test_coreweave_sandbox_does_not_require_storage_keys(coreweave_service):
    request = make_job_request("sandbox-without-storage-keys")
    request.container_profile = job_pb2.CONTAINER_PROFILE_SANDBOX
    assert coreweave_service.launch_job(request, None).job_id == request.name
