# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for KubernetesProvider integration with controller and transitions."""

import json

import pytest
from finelog.rpc import logging_pb2
from iris.cluster.controller import ops
from iris.cluster.controller.backend import (
    AutoscaleRequest,
    AutoscaleResult,
    BackendDescriptor,
    BackendKind,
    BackendObservation,
    BackendObservationRequest,
    BackendRecoveryRequest,
    BackendRecoveryResult,
    JobFeasibilityRequest,
    ProviderUnsupportedError,
    ReconcileObservation,
    ReconcileRequest,
    RemoveCapacityRequest,
    RemoveCapacityResult,
    ScheduleRequest,
    ScheduleResult,
    TaskTarget,
)
from iris.cluster.controller.ops.reconcile import apply_observation
from iris.cluster.controller.reconcile import dispatch
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.controller.schema import task_attempts_table, tasks_table
from iris.cluster.controller.writes import delete_job, set_user_budget
from iris.cluster.types import DEFAULT_BACKEND_ID, AttemptUid, JobName, UserBudgetDefaults
from iris.rpc import controller_pb2, job_pb2, worker_pb2
from iris.testing.controller import (
    make_direct_job_request,
    query_attempt,
    query_task,
    query_tasks_for_job,
    reconcile_once,
    submit_direct_job,
)
from iris.testing.controller_state import ControllerTestState, submit_job_in_tx
from iris.testing.transitions import commit_dispatch_updates, commit_task_observations
from rigging.timing import RateLimiter, Timestamp
from sqlalchemy import func, select
from sqlalchemy import update as sa_update


class FakeDirectProvider:
    """Minimal cluster-view TaskBackend (K8s-like) for testing."""

    def __init__(self):
        self.descriptor = BackendDescriptor(
            backend_id=DEFAULT_BACKEND_ID,
            display_name="kubernetes",
            kind=BackendKind.KUBERNETES,
        )
        self.sync_calls: list[ReconcileRequest] = []
        self.sync_result = ReconcileObservation()
        self.closed = False

    def initialize(self, request: BackendRecoveryRequest) -> BackendRecoveryResult:
        return BackendRecoveryResult()

    def observe(self, request: BackendObservationRequest) -> BackendObservation:
        return BackendObservation()

    def runtime_image(self, requested_image: str) -> str:
        return requested_image

    def reconcile(self, request: ReconcileRequest) -> ReconcileObservation:
        self.sync_calls.append(request)
        return self.sync_result

    def schedule(self, request: ScheduleRequest) -> ScheduleResult:
        return ScheduleResult()

    def autoscale(self, request: AutoscaleRequest) -> AutoscaleResult:
        return AutoscaleResult()

    def remove_capacity(self, request: RemoveCapacityRequest) -> RemoveCapacityResult:
        return RemoveCapacityResult()

    def validate_job(self, request: controller_pb2.Controller.LaunchJobRequest) -> str | None:
        return None

    def job_feasibility(self, request: JobFeasibilityRequest) -> str | None:
        return None

    def get_process_status(self, target: TaskTarget, request):
        raise ProviderUnsupportedError("fake k8s")

    def profile_task(
        self,
        target: TaskTarget,
        request: job_pb2.ProfileTaskRequest,
        timeout_ms: int,
    ) -> job_pb2.ProfileTaskResponse:
        raise ProviderUnsupportedError("fake k8s")

    def exec_in_container(
        self,
        target: TaskTarget,
        request: worker_pb2.Worker.ExecInContainerRequest,
        timeout_seconds: int = 60,
    ) -> worker_pb2.Worker.ExecInContainerResponse:
        raise ProviderUnsupportedError("fake k8s")

    def fetch_live_logs(
        self,
        task_id: str,
        attempt_id: int,
        cursor: int,
        max_lines: int,
    ) -> tuple[list[logging_pb2.LogEntry], int]:
        return [], cursor

    def close(self) -> None:
        self.closed = True


# =============================================================================
# Transition-level tests: drain_for_dispatch
# =============================================================================


def test_drain_pending_creates_attempt_rows(state):
    """Pending tasks are promoted to ASSIGNED with NULL worker_id and an attempt row is created."""
    [task_id] = submit_direct_job(state, "drain-pending")

    task_before = query_task(state, task_id)
    assert task_before.state == job_pb2.TASK_STATE_PENDING

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    assert len(batch.tasks_to_run) == 1
    assert batch.tasks_to_run[0].task_id == task_id.to_wire()
    assert batch.tasks_to_run[0].attempt_id == 0

    task_after = query_task(state, task_id)
    assert task_after.state == job_pb2.TASK_STATE_ASSIGNED
    assert task_after.current_attempt_id == 0

    attempt = query_attempt(state, task_id, 0)
    assert attempt is not None
    assert attempt.worker_id is None
    assert attempt.state == job_pb2.TASK_STATE_ASSIGNED


def test_drain_stamps_attempt_uid(state):
    """The dispatched RunTaskRequest carries the attempt's minted uid, and a
    redrive of the same attempt keeps it — so the K8s backend can label the pod
    and tell this attempt's pod apart from a stale resubmit pod."""
    [task_id] = submit_direct_job(state, "drain-uid")

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    uid = batch.tasks_to_run[0].attempt_uid
    assert uid
    assert uid == query_attempt(state, task_id, 0).attempt_uid

    # Redrive (still ASSIGNED+null-worker) rebuilds the request with the same uid.
    with state._db.transaction() as cur:
        redriven = dispatch.drain_for_dispatch(cur)
    assert redriven.tasks_to_run[0].attempt_uid == uid


def test_drain_propagates_task_image(state):
    """task_image set on the LaunchJobRequest is copied into RunTaskRequest."""
    [task_id] = submit_direct_job(state, "drain-task-image", task_image="custom/swetrace:dev")

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    assert len(batch.tasks_to_run) == 1
    assert batch.tasks_to_run[0].task_id == task_id.to_wire()
    assert batch.tasks_to_run[0].task_image == "custom/swetrace:dev"


def test_drain_default_task_image_is_empty(state):
    """When the LaunchJobRequest omits task_image, the dispatched RunTaskRequest is empty."""
    submit_direct_job(state, "drain-default-image")

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    assert len(batch.tasks_to_run) == 1
    assert batch.tasks_to_run[0].task_image == ""


@pytest.mark.parametrize(
    ("parent_band", "child_band", "expected_band"),
    [
        (
            job_pb2.PRIORITY_BAND_PRODUCTION,
            job_pb2.PRIORITY_BAND_INHERIT,
            job_pb2.PRIORITY_BAND_PRODUCTION,
        ),
        (
            job_pb2.PRIORITY_BAND_BATCH,
            job_pb2.PRIORITY_BAND_INHERIT,
            job_pb2.PRIORITY_BAND_BATCH,
        ),
        (
            job_pb2.PRIORITY_BAND_PRODUCTION,
            job_pb2.PRIORITY_BAND_BATCH,
            job_pb2.PRIORITY_BAND_BATCH,
        ),
        (
            job_pb2.PRIORITY_BAND_INHERIT,
            job_pb2.PRIORITY_BAND_INHERIT,
            job_pb2.PRIORITY_BAND_INTERACTIVE,
        ),
    ],
)
def test_drain_child_priority_uses_explicit_or_inherited_band(state, parent_band, child_band, expected_band):
    """K8s dispatch uses the child's explicit band or its nearest explicit ancestor."""
    parent_id = JobName.root("test-user", "priority-parent")
    child_id = parent_id.child("priority-child")
    parent_req = make_direct_job_request(parent_id.name, priority_band=parent_band)
    child_req = make_direct_job_request(child_id.name, priority_band=child_band)
    # The shared helper constructs root names; this request represents a child.
    child_req.name = child_id.to_wire()

    with state._db.transaction() as cur:
        submit_job_in_tx(cur, job_id=parent_id, request=parent_req, ts=Timestamp.now())
        submit_job_in_tx(cur, job_id=child_id, request=child_req, ts=Timestamp.now())

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    child_task_id = child_id.task(0)
    [child_run_request] = [request for request in batch.tasks_to_run if request.task_id == child_task_id.to_wire()]
    assert child_run_request.priority == expected_band
    assert query_task(state, child_task_id).priority_band == expected_band


# =============================================================================
# Effective-band budget demotion + priority ordering on the K8s dispatch drain
# =============================================================================


def _set_user_budget(state, user_id: str, budget_limit: int) -> None:
    with state._db.transaction() as tx:
        set_user_budget(tx, user_id, budget_limit, job_pb2.PRIORITY_BAND_INTERACTIVE, Timestamp.now())


def _make_test_user_over_budget(state) -> None:
    """Drain a job to ASSIGNED (active spend) then cap ``test-user`` below it."""
    submit_direct_job(state, "budget-spend")
    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur)
    _set_user_budget(state, "test-user", budget_limit=1)


def test_drain_demotes_over_budget_user_to_batch(state):
    """An interactive task promoted for an over-budget user drains at BATCH; the
    dispatched request priority and the stamped tasks.priority_band agree."""
    _make_test_user_over_budget(state)
    [over] = submit_direct_job(state, "over-budget", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    [req] = [r for r in batch.tasks_to_run if r.task_id == over.to_wire()]
    assert req.priority == job_pb2.PRIORITY_BAND_BATCH
    assert query_task(state, over).priority_band == job_pb2.PRIORITY_BAND_BATCH


def test_drain_demotes_via_default_budget_for_unlisted_user(state):
    """An unlisted user is demoted by ``UserBudgetDefaults.budget_limit`` (the
    controller-wide fallback), not only by a per-user budget row."""
    submit_direct_job(state, "default-spend")
    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur)  # active spend, no user_budgets row
    [over] = submit_direct_job(state, "default-over", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur, defaults=UserBudgetDefaults(budget_limit=1))

    [req] = [r for r in batch.tasks_to_run if r.task_id == over.to_wire()]
    assert req.priority == job_pb2.PRIORITY_BAND_BATCH


def test_drain_production_immune_to_budget_demotion(state):
    """PRODUCTION work is never demoted, even for an over-budget user."""
    _make_test_user_over_budget(state)
    [prod] = submit_direct_job(state, "prod", priority_band=job_pb2.PRIORITY_BAND_PRODUCTION)

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    [req] = [r for r in batch.tasks_to_run if r.task_id == prod.to_wire()]
    assert req.priority == job_pb2.PRIORITY_BAND_PRODUCTION
    assert query_task(state, prod).priority_band == job_pb2.PRIORITY_BAND_PRODUCTION


def test_drain_ranks_effective_band_before_cap(state):
    """Under a tight promotion cap, the higher-band task is promoted first even
    when the lower-band task was submitted earlier."""
    [batch_task] = submit_direct_job(state, "band-batch", priority_band=job_pb2.PRIORITY_BAND_BATCH)
    [prod_task] = submit_direct_job(state, "band-prod", priority_band=job_pb2.PRIORITY_BAND_PRODUCTION)

    with state._db.transaction() as cur:
        drained = dispatch.drain_for_dispatch(cur, max_promotions=1)

    assert [r.task_id for r in drained.tasks_to_run] == [prod_task.to_wire()]
    assert query_task(state, batch_task).state == job_pb2.TASK_STATE_PENDING


def test_drain_redrive_reuses_demoted_band(state):
    """A redrive reuses the band fixed at promotion even after the budget is
    lifted, so a demoted attempt does not silently re-promote to a higher band."""
    _make_test_user_over_budget(state)
    [over] = submit_direct_job(state, "redrive-demote", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur)
    assert query_task(state, over).priority_band == job_pb2.PRIORITY_BAND_BATCH

    _set_user_budget(state, "test-user", budget_limit=0)  # unlimited; would no longer demote
    with state._db.transaction() as cur:
        redriven = dispatch.drain_for_dispatch(cur)

    [req] = [r for r in redriven.tasks_to_run if r.task_id == over.to_wire()]
    assert req.priority == job_pb2.PRIORITY_BAND_BATCH
    assert query_task(state, over).priority_band == job_pb2.PRIORITY_BAND_BATCH


def test_drain_deferred_gang_does_not_invert_lower_band(state):
    """A higher-band gang that fits the cap but not the remaining budget defers
    whole; a lower-band unit must not leapfrog it (no cross-band inversion)."""
    [system] = submit_direct_job(state, "no-inv-system", priority_band=job_pb2.PRIORITY_BAND_SYSTEM)
    _jid, gang = _submit_cosched(state, "no-inv-gang", replicas=3, band=job_pb2.PRIORITY_BAND_SYSTEM)
    [production] = submit_direct_job(state, "no-inv-production", priority_band=job_pb2.PRIORITY_BAND_PRODUCTION)

    # Cap = 3: the SYSTEM single promotes (remaining 2); the SYSTEM gang of 3
    # fits the cap but not the remaining budget, so it defers and blocks the
    # lower PRODUCTION single.
    with state._db.transaction() as cur:
        drained = dispatch.drain_for_dispatch(cur, max_promotions=3)

    assert [r.task_id for r in drained.tasks_to_run] == [system.to_wire()]
    assert all(query_task(state, t).state == job_pb2.TASK_STATE_PENDING for t in gang)
    assert query_task(state, production).state == job_pb2.TASK_STATE_PENDING


def test_drain_deferred_gang_still_fills_same_band(state):
    """A deferred gang blocks only worse bands: a same-band singleton behind it
    still fills the remaining budget (the barrier is band-aware, not a full stop)."""
    [prod] = submit_direct_job(state, "fill-prod", priority_band=job_pb2.PRIORITY_BAND_PRODUCTION)
    _jid, gang = _submit_cosched(state, "fill-gang", replicas=3, band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    [single] = submit_direct_job(state, "fill-single", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)

    # Cap = 3: PRODUCTION single promotes (remaining 2); the INTERACTIVE gang of 3
    # cannot fit and defers, but the INTERACTIVE single behind it still fits.
    with state._db.transaction() as cur:
        drained = dispatch.drain_for_dispatch(cur, max_promotions=3)

    assert {r.task_id for r in drained.tasks_to_run} == {prod.to_wire(), single.to_wire()}
    assert all(query_task(state, t).state == job_pb2.TASK_STATE_PENDING for t in gang)


def _submit_job_for_user(
    state, user: str, name: str, *, priority_band: int = 0, submitting_user: str | None = None
) -> JobName:
    """Submit a single-task direct job owned by ``user`` and return its task id."""
    jid = JobName.root(user, name)
    req = make_direct_job_request(name, priority_band=priority_band)
    req.name = jid.to_wire()  # make_direct_job_request roots names at test-user
    with state._db.transaction() as cur:
        submit_job_in_tx(cur, job_id=jid, request=req, ts=Timestamp.now(), submitting_user=submitting_user)
    return jid.task(0)


def test_drain_uses_job_owner_budget(state):
    email = "russell.power@openathena.ai"
    _submit_job_for_user(
        state,
        "power",
        "spend",
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        submitting_user=email,
    )
    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur)
        set_user_budget(cur, "power", 1, job_pb2.PRIORITY_BAND_INTERACTIVE, Timestamp.now())

    pending = _submit_job_for_user(
        state,
        "power",
        "pending",
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        submitting_user=email,
    )
    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    [request] = [request for request in batch.tasks_to_run if request.task_id == pending.to_wire()]
    assert request.priority == job_pb2.PRIORITY_BAND_BATCH


def test_drain_interleaves_users_within_band(state):
    """Within a band the drain round-robins across users, so a tight cap promotes
    one task per user rather than draining one user's backlog first."""
    a1 = _submit_job_for_user(state, "user-a", "a1", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    _submit_job_for_user(state, "user-a", "a2", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    b1 = _submit_job_for_user(state, "user-b", "b1", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    _submit_job_for_user(state, "user-b", "b2", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)

    with state._db.transaction() as cur:
        drained = dispatch.drain_for_dispatch(cur, max_promotions=2)

    assert {r.task_id for r in drained.tasks_to_run} == {a1.to_wire(), b1.to_wire()}


def test_drain_orders_same_band_by_submission(state):
    """Same user and band: the earlier submission wins the single promotion slot,
    confirming the hierarchy/submission sort key is wired into ranking."""
    [first] = submit_direct_job(state, "order-first", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    submit_direct_job(state, "order-second", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)

    with state._db.transaction() as cur:
        drained = dispatch.drain_for_dispatch(cur, max_promotions=1)

    assert [r.task_id for r in drained.tasks_to_run] == [first.to_wire()]


def test_drain_includes_workdir_files(state):
    """Workdir files stored in job_workdir_files are included in the RunTaskRequest."""

    job_name = JobName.from_wire("/test-user/drain-workdir")
    entrypoint = job_pb2.RuntimeEntrypoint()
    entrypoint.run_command.argv[:] = ["python", "_callable_runner.py"]
    entrypoint.workdir_files["_callable_runner.py"] = b"print('hello')"
    req = controller_pb2.Controller.LaunchJobRequest(
        name=job_name.to_wire(),
        entrypoint=entrypoint,
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(),
        replicas=1,
    )
    with state._db.transaction() as cur:
        submit_job_in_tx(cur, job_id=job_name, request=req, ts=Timestamp.now())

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    assert len(batch.tasks_to_run) == 1
    run_req = batch.tasks_to_run[0]
    assert "_callable_runner.py" in run_req.entrypoint.workdir_files
    assert run_req.entrypoint.workdir_files["_callable_runner.py"] == b"print('hello')"


def test_drain_redrives_assigned_null_worker(state):
    """ASSIGNED+null-worker rows are redriven into ``tasks_to_run`` on each
    cycle (idempotent ``kubectl apply``), so a controller crash between the
    promote-commit and the pod-apply still recovers. They are *also* in
    ``running_tasks`` so the same-cycle poll observes the freshly-applied
    pod's phase and transitions the row out of ASSIGNED."""
    [task_id] = submit_direct_job(state, "drain-redrive")

    # First drain promotes PENDING -> ASSIGNED, builds a RunTaskRequest, and
    # also includes the row in running_tasks so the post-apply poll picks up
    # the new pod's phase on the same cycle.
    with state._db.transaction() as cur:
        batch1 = dispatch.drain_for_dispatch(cur)
    assert len(batch1.tasks_to_run) == 1
    assert batch1.tasks_to_run[0].task_id == task_id.to_wire()
    assert batch1.tasks_to_run[0].attempt_id == 0
    assert [(e.task_id, e.attempt_id) for e in batch1.running_tasks] == [(task_id, 0)]
    assert batch1.running_tasks[0].state == job_pb2.TASK_STATE_ASSIGNED

    # Second drain (simulates a crash between assign-commit and provider.sync,
    # or a transient apply failure): task is still ASSIGNED+null-worker, so it
    # is redriven in tasks_to_run with the same attempt_id and stays in
    # running_tasks.
    with state._db.transaction() as cur:
        batch2 = dispatch.drain_for_dispatch(cur)
    assert len(batch2.tasks_to_run) == 1
    assert batch2.tasks_to_run[0].task_id == task_id.to_wire()
    assert batch2.tasks_to_run[0].attempt_id == 0
    assert [(e.task_id, e.attempt_id) for e in batch2.running_tasks] == [(task_id, 0)]
    assert batch2.running_tasks[0].state == job_pb2.TASK_STATE_ASSIGNED


def test_drain_executing_goes_to_running_tasks(state):
    """BUILDING/RUNNING rows with null worker land in running_tasks (poll set),
    not tasks_to_run."""
    [task_id] = submit_direct_job(state, "drain-running")

    with state._db.transaction() as cur:
        batch1 = dispatch.drain_for_dispatch(cur)
    attempt_id = batch1.tasks_to_run[0].attempt_id

    # Provider reports the pod has reached RUNNING.
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [TaskUpdate(task_id=task_id, attempt_id=attempt_id, new_state=job_pb2.TASK_STATE_RUNNING)],
            now=Timestamp.now(),
        )
    assert query_task(state, task_id).state == job_pb2.TASK_STATE_RUNNING

    with state._db.transaction() as cur:
        batch2 = dispatch.drain_for_dispatch(cur)

    assert len(batch2.tasks_to_run) == 0
    assert len(batch2.running_tasks) == 1
    assert batch2.running_tasks[0].task_id == task_id
    assert batch2.running_tasks[0].attempt_id == attempt_id
    assert batch2.running_tasks[0].state == job_pb2.TASK_STATE_RUNNING


def _count_pending(state: ControllerTestState) -> int:
    with state._db.read_snapshot() as q:
        row = q.execute(
            select(func.count().label("c"))
            .select_from(tasks_table)
            .where(tasks_table.c.state == job_pb2.TASK_STATE_PENDING)
        ).first()
    return int(row.c)


def test_drain_caps_promotions_per_cycle(state):
    """``max_promotions`` caps how many PENDING rows are promoted per cycle.
    Redrives of already-ASSIGNED rows do not count against the cap."""
    submit_direct_job(state, "big-job", replicas=250)
    assert _count_pending(state) == 250

    with state._db.transaction() as cur:
        batch1 = dispatch.drain_for_dispatch(cur, max_promotions=100)
    assert len(batch1.tasks_to_run) == 100
    assert _count_pending(state) == 150

    with state._db.transaction() as cur:
        batch2 = dispatch.drain_for_dispatch(cur, max_promotions=100)
    assert len(batch2.tasks_to_run) == 200
    assert _count_pending(state) == 50

    with state._db.transaction() as cur:
        batch3 = dispatch.drain_for_dispatch(cur, max_promotions=100)
    assert len(batch3.tasks_to_run) == 250
    assert _count_pending(state) == 0


# =============================================================================
# Transition-level tests: apply_reconcile_updates
# =============================================================================


def test_apply_failed_directly_from_assigned(state):
    """ASSIGNED -> FAILED without going through RUNNING (e.g. ConfigMap too large)."""
    [task_id] = submit_direct_job(state, "fail-on-apply")
    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    attempt_id = batch.tasks_to_run[0].attempt_id

    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    new_state=job_pb2.TASK_STATE_FAILED,
                    error="kubectl apply failed: RequestEntityTooLarge",
                ),
            ],
            now=Timestamp.now(),
        )

    task = query_task(state, task_id)
    assert task.state == job_pb2.TASK_STATE_FAILED
    assert task.failure_count == 1


def test_terminal_update_persists_first_task_output_result(state):
    [task_id] = submit_direct_job(state, "attempt-output")
    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    attempt_id = batch.tasks_to_run[0].attempt_id
    archive = job_pb2.TaskOutputArchive(
        state=job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_STATE_UPLOADED,
        uri="gs://bucket/tmp/ttl=7d/outputs.tar.zst",
        size_bytes=123,
        sha256="abc",
        retention=job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_RETENTION_TTL,
        ttl_days=7,
    )

    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    new_state=job_pb2.TASK_STATE_SUCCEEDED,
                    output_archive=archive,
                )
            ],
            now=Timestamp.now(),
        )
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(
                    task_id=task_id,
                    attempt_id=attempt_id,
                    new_state=job_pb2.TASK_STATE_SUCCEEDED,
                    output_archive=job_pb2.TaskOutputArchive(
                        state=job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_STATE_FAILED,
                        error="late replay",
                    ),
                )
            ],
            now=Timestamp.now(),
        )

    row = query_attempt(state, task_id, attempt_id)
    persisted = json.loads(row.output_archive_json)
    assert persisted["uri"] == archive.uri
    assert persisted["state"] == job_pb2.TaskOutputArchive.TASK_OUTPUT_ARCHIVE_STATE_UPLOADED


def test_apply_worker_failed_from_assigned(state):
    """WORKER_FAILED from ASSIGNED returns to PENDING without incrementing preemption_count."""
    [task_id] = submit_direct_job(state, "wf-assigned")
    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    attempt_id = batch.tasks_to_run[0].attempt_id

    # Task is ASSIGNED after drain (not yet RUNNING).
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(task_id=task_id, attempt_id=attempt_id, new_state=job_pb2.TASK_STATE_WORKER_FAILED),
            ],
            now=Timestamp.now(),
        )

    task = query_task(state, task_id)
    assert task.state == job_pb2.TASK_STATE_PENDING
    assert task.preemption_count == 0


def _run_tasks(state: ControllerTestState, task_ids: list[JobName]) -> None:
    """Drain and transition attempt 0 of each task to RUNNING."""
    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur)
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [TaskUpdate(task_id=t, attempt_id=0, new_state=job_pb2.TASK_STATE_RUNNING) for t in task_ids],
            now=Timestamp.now(),
        )


def test_apply_failed_with_retry(state):
    """FAILED with retries remaining returns task to PENDING."""
    [task_id] = submit_direct_job(state, "fail-retry", max_retries_failure=1, max_task_failures=1)
    _run_tasks(state, [task_id])

    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(task_id=task_id, attempt_id=0, new_state=job_pb2.TASK_STATE_FAILED, error="boom"),
            ],
            now=Timestamp.now(),
        )

    assert query_task(state, task_id).state == job_pb2.TASK_STATE_PENDING

    # The dead attempt 0 must have finished_at_ms stamped even though the task
    # itself rolled back to PENDING. Otherwise the row is indistinguishable from
    # a still-assigned attempt. Regression guard for the terminal_ms conflation.
    with state._db.read_snapshot() as tx:
        attempts = tx.execute(
            select(task_attempts_table.c.state, task_attempts_table.c.finished_at_ms)
            .where(task_attempts_table.c.task_id == task_id)
            .order_by(task_attempts_table.c.attempt_id.asc())
        ).all()
    assert len(attempts) == 1
    assert attempts[0].state == job_pb2.TASK_STATE_FAILED
    assert attempts[0].finished_at_ms is not None

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    assert len(batch.tasks_to_run) == 1
    assert batch.tasks_to_run[0].attempt_id == 1


def test_apply_failed_no_retry(state):
    """FAILED from RUNNING with no retries remaining leaves task in FAILED terminal state."""
    [task_id] = submit_direct_job(state, "fail-no-retry")
    _run_tasks(state, [task_id])

    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(task_id=task_id, attempt_id=0, new_state=job_pb2.TASK_STATE_FAILED, error="boom"),
            ],
            now=Timestamp.now(),
        )

    task = query_task(state, task_id)
    assert task.state == job_pb2.TASK_STATE_FAILED
    assert task.failure_count == 1
    assert task.finished_at_ms is not None


def test_apply_worker_failed_from_running(state):
    """WORKER_FAILED on a RUNNING task increments preemption_count and retries if allowed."""
    [task_id] = submit_direct_job(state, "wf-running", max_retries_preemption=1)
    _run_tasks(state, [task_id])

    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(task_id=task_id, attempt_id=0, new_state=job_pb2.TASK_STATE_WORKER_FAILED, error="node died"),
            ],
            now=Timestamp.now(),
        )

    task = query_task(state, task_id)
    assert task.state == job_pb2.TASK_STATE_PENDING
    assert task.preemption_count == 1


def test_cancel_job_kills_dispatch_tasks(state):
    """cancel_job moves NULL-worker_id (direct-provider) tasks to KILLED."""
    task_ids = submit_direct_job(state, "cancel-direct", replicas=2)
    _run_tasks(state, task_ids)

    with state._db.transaction() as cur:
        ops.job.cancel(cur, job_id=JobName.root("test-user", "cancel-direct"), reason="test cancel")

    for tid in task_ids:
        assert query_task(state, tid).state == job_pb2.TASK_STATE_KILLED


def test_max_failures_kills_dispatch_tasks(state):
    """When a failed task exhausts the job's failure budget, its direct-provider siblings are killed."""
    task_ids = submit_direct_job(state, "max-failures", replicas=2)
    _run_tasks(state, task_ids)

    with state._db.transaction() as cur:
        result = commit_dispatch_updates(
            cur,
            [TaskUpdate(task_id=task_ids[0], attempt_id=0, new_state=job_pb2.TASK_STATE_FAILED, error="boom")],
            now=Timestamp.now(),
        )

    killed_task_ids = {tid for tid, delta in result.tasks.items() if delta.state == job_pb2.TASK_STATE_KILLED}
    assert task_ids[1] in killed_task_ids


# =============================================================================
# Controller-level tests
# =============================================================================


def test_k8s_pending_task_not_timed_out_before_admission(make_controller):
    """K8s admission waits do not consume the execution timeout (#7431)."""
    ctrl = make_controller(provider=FakeDirectProvider(), remote_state_dir="file:///tmp/iris-7431-pending")
    state = ControllerTestState(ctrl._db)

    jid = JobName.root("test-user", "gang-pending")
    req = make_direct_job_request("gang-pending", replicas=1)
    req.timeout.milliseconds = 1000
    with state._db.transaction() as cur:
        submit_job_in_tx(cur, job_id=jid, request=req, ts=Timestamp.now())
    [task_id] = [t.task_id for t in query_tasks_for_job(state, jid)]

    # K8s reports Pending/SchedulingGated pods as BUILDING.
    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    attempt_id = batch.tasks_to_run[0].attempt_id
    long_ago = Timestamp.from_ms(Timestamp.now().epoch_ms() - 2 * 3600 * 1000)
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [TaskUpdate(task_id=task_id, attempt_id=attempt_id, new_state=job_pb2.TASK_STATE_BUILDING)],
            now=long_ago,
        )
    assert query_task(state, task_id).state == job_pb2.TASK_STATE_BUILDING
    assert query_attempt(state, task_id, attempt_id).started_at_ms is None

    ctrl._timeout_rate_limiter = RateLimiter(interval_seconds=0.0)
    reconcile_once(ctrl)

    assert query_task(state, task_id).state == job_pb2.TASK_STATE_BUILDING


def test_drain_multiple_tasks(state):
    """Multiple pending tasks are all promoted in a single drain call."""
    task_ids = submit_direct_job(state, "multi-task", replicas=3)
    assert len(task_ids) == 3

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    assert len(batch.tasks_to_run) == 3

    promoted_ids = {req.task_id for req in batch.tasks_to_run}
    expected_ids = {tid.to_wire() for tid in task_ids}
    assert promoted_ids == expected_ids


def test_apply_ignores_stale_attempt(state):
    """Updates with a mismatched attempt_id are silently skipped."""
    [task_id] = submit_direct_job(state, "stale-attempt")
    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    attempt_id = batch.tasks_to_run[0].attempt_id

    # Apply with wrong attempt_id.
    with state._db.transaction() as cur:
        commit_task_observations(
            cur,
            [
                TaskUpdate(
                    attempt_uid=AttemptUid(batch.tasks_to_run[0].attempt_uid),
                    task_id=task_id,
                    attempt_id=attempt_id + 99,
                    new_state=job_pb2.TASK_STATE_RUNNING,
                ),
            ],
            now=Timestamp.now(),
        )

    task = query_task(state, task_id)
    # Should still be ASSIGNED (the update was skipped).
    assert task.state == job_pb2.TASK_STATE_ASSIGNED


def test_apply_observation_reprojects_after_concurrent_cancellation(state, monkeypatch):
    [task_id] = submit_direct_job(state, "canceled-before-observation")
    with state._db.transaction() as cur:
        (attempt,) = dispatch.drain_for_dispatch(cur).tasks_to_run
    observation = ReconcileObservation(
        task_updates=[
            TaskUpdate(
                task_id=task_id,
                attempt_id=attempt.attempt_id,
                attempt_uid=AttemptUid(attempt.attempt_uid),
                new_state=job_pb2.TASK_STATE_RUNNING,
            )
        ]
    )

    real_transaction = state._db.transaction
    cancelled = False

    def cancel_before_commit():
        nonlocal cancelled
        if not cancelled:
            cancelled = True
            with real_transaction() as cancel_cur:
                ops.job.cancel(cancel_cur, job_id=task_id.require_task()[0], reason="Terminated by user")
        return real_transaction()

    monkeypatch.setattr(state._db, "transaction", cancel_before_commit)
    result = apply_observation(state._db, observation, state._health)

    assert result.effects.is_empty
    assert query_task(state, task_id).state == job_pb2.TASK_STATE_KILLED
    assert query_attempt(state, task_id, attempt.attempt_id).state == job_pb2.TASK_STATE_KILLED


def test_apply_observation_is_idempotent_without_write_transaction(state, monkeypatch):
    [task_id] = submit_direct_job(state, "idempotent-observation")
    with state._db.transaction() as cur:
        (attempt,) = dispatch.drain_for_dispatch(cur).tasks_to_run
    observation = ReconcileObservation(
        task_updates=[
            TaskUpdate(
                task_id=task_id,
                attempt_id=attempt.attempt_id,
                attempt_uid=AttemptUid(attempt.attempt_uid),
                new_state=job_pb2.TASK_STATE_RUNNING,
            )
        ]
    )

    first = apply_observation(state._db, observation, state._health)
    assert not first.effects.is_empty
    assert query_task(state, task_id).state == job_pb2.TASK_STATE_RUNNING

    write_tx_calls = 0
    real_transaction = state._db.transaction

    def count_transactions():
        nonlocal write_tx_calls
        write_tx_calls += 1
        return real_transaction()

    monkeypatch.setattr(state._db, "transaction", count_transactions)
    second = apply_observation(state._db, observation, state._health)

    assert second.effects.is_empty
    assert write_tx_calls == 0
    assert query_task(state, task_id).state == job_pb2.TASK_STATE_RUNNING


def test_apply_ignores_observation_from_recreated_job(state):
    [task_id] = submit_direct_job(state, "recreated-attempt")
    with state._db.transaction() as cur:
        original = dispatch.drain_for_dispatch(cur).tasks_to_run[0]

    job_id = task_id.parent
    assert job_id is not None
    with state._db.transaction() as cur:
        delete_job(cur, job_id, record_tombstone=False)
    [replacement_task_id] = submit_direct_job(state, "recreated-attempt")
    assert replacement_task_id == task_id
    with state._db.transaction() as cur:
        replacement = dispatch.drain_for_dispatch(cur).tasks_to_run[0]
    assert replacement.attempt_uid != original.attempt_uid

    with state._db.transaction() as cur:
        commit_task_observations(
            cur,
            [
                TaskUpdate(
                    attempt_uid=AttemptUid(original.attempt_uid),
                    task_id=task_id,
                    attempt_id=0,
                    new_state=job_pb2.TASK_STATE_SUCCEEDED,
                )
            ],
            now=Timestamp.now(),
        )

    assert query_task(state, task_id).state == job_pb2.TASK_STATE_ASSIGNED


# =============================================================================
# Gang-atomic promotion (Kueue coscheduled jobs)
# =============================================================================

_GROUP = "tpu-name"


def _submit_cosched(state, name, replicas, *, max_retries_preemption=0, band=0):
    """Submit a coscheduled direct job and return its task ids."""
    jid = JobName.root("test-user", name)
    req = make_direct_job_request(name, replicas=replicas, coscheduling_group_by=_GROUP, priority_band=band)
    req.max_retries_preemption = max_retries_preemption
    with state._db.transaction() as cur:
        submit_job_in_tx(cur, job_id=jid, request=req, ts=Timestamp.now())
    return jid, [t.task_id for t in query_tasks_for_job(state, jid)]


def _states(state, task_ids):
    return [query_task(state, t).state for t in task_ids]


def test_drain_promotes_coscheduled_gang_atomically(state):
    """A coscheduled gang is promoted whole in one drain; every RunTaskRequest carries
    the same attempt_id (the pod-group generation) and the coscheduling + priority fields."""
    _jid, task_ids = _submit_cosched(state, "gang", replicas=4, band=job_pb2.PRIORITY_BAND_BATCH)

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    assert len(batch.tasks_to_run) == 4
    assert {r.task_id for r in batch.tasks_to_run} == {t.to_wire() for t in task_ids}
    assert {r.attempt_id for r in batch.tasks_to_run} == {0}, "siblings must share the generation"
    for r in batch.tasks_to_run:
        assert r.HasField("coscheduling")
        assert r.coscheduling.group_by == _GROUP
        assert r.priority == job_pb2.PRIORITY_BAND_BATCH
    assert all(s == job_pb2.TASK_STATE_ASSIGNED for s in _states(state, task_ids))


def test_drain_unprioritized_gang_defaults_to_interactive(state):
    """A coscheduled gang submitted without an explicit priority drains at the EFFECTIVE
    INTERACTIVE band. UNSPECIFIED is normalized to INTERACTIVE at submit and persisted in
    tasks.priority_band (the column the dispatch query reads), so the Kueue path can stamp a
    real WorkloadPriorityClass instead of dropping to Kueue's cluster default."""
    _submit_cosched(state, "gang-default-prio", replicas=3)  # band defaults to UNSPECIFIED

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    assert len(batch.tasks_to_run) == 3
    assert {r.priority for r in batch.tasks_to_run} == {job_pb2.PRIORITY_BAND_INTERACTIVE}


def test_drain_oversized_gang_promoted_whole_despite_cap(state):
    """A gang larger than the per-cycle cap is still promoted whole (the cap only bounds
    API-server pressure; a partial gang would deadlock Kueue)."""
    _jid, task_ids = _submit_cosched(state, "big-gang", replicas=5)

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur, max_promotions=2)

    assert len(batch.tasks_to_run) == 5
    assert all(s == job_pb2.TASK_STATE_ASSIGNED for s in _states(state, task_ids))


def test_drain_defers_gang_over_remaining_budget(state):
    """When a gang fits the per-cycle cap but not the remaining budget, it is deferred whole
    rather than split. The next cycle promotes it."""
    _a, a_tasks = _submit_cosched(state, "gang-a", replicas=3)
    _b, b_tasks = _submit_cosched(state, "gang-b", replicas=3)

    # Cap = 4: one gang of 3 fits, the second (3 > remaining 1, 3 <= 4 cap) is deferred.
    with state._db.transaction() as cur:
        batch1 = dispatch.drain_for_dispatch(cur, max_promotions=4)
    assert len(batch1.tasks_to_run) == 3

    all_states = _states(state, a_tasks) + _states(state, b_tasks)
    assert all_states.count(job_pb2.TASK_STATE_ASSIGNED) == 3
    assert all_states.count(job_pb2.TASK_STATE_PENDING) == 3

    # Next cycle: deferred gang promoted (the already-ASSIGNED gang is redriven, not re-promoted).
    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur, max_promotions=4)
    after = _states(state, a_tasks) + _states(state, b_tasks)
    assert all(s == job_pb2.TASK_STATE_ASSIGNED for s in after)


def test_drain_does_not_promote_partial_gang(state):
    """A gang is promoted only when every sibling is PENDING together; a lone PENDING
    sibling (siblings still in flight) is held until the gang reconverges."""
    _jid, task_ids = _submit_cosched(state, "partial", replicas=3)
    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur)  # all -> ASSIGNED @0

    # Force a partial state: one sibling back to PENDING, two still ASSIGNED.
    with state._db.transaction() as cur:
        cur.execute(
            sa_update(tasks_table).where(tasks_table.c.task_id == task_ids[0]).values(state=job_pb2.TASK_STATE_PENDING)
        )

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    # The lone PENDING sibling must NOT be promoted (still attempt 0, still PENDING).
    promoted_to_attempt1 = [r for r in batch.tasks_to_run if r.attempt_id == 1]
    assert promoted_to_attempt1 == []
    assert query_task(state, task_ids[0]).state == job_pb2.TASK_STATE_PENDING
    assert query_task(state, task_ids[0]).current_attempt_id == 0


def test_gang_requeue_bounces_assigned_sibling_off_old_generation(state):
    """A still-ASSIGNED (pod not yet landed / redrive-pending) sibling is bounced to
    PENDING when another sibling fails, so the next drain re-promotes the WHOLE gang on
    one new attempt_id.

    Guards against a mixed-generation gang: if the ASSIGNED sibling stayed on attempt 0
    (redriven on the old pod-group-name) while its siblings advanced to attempt 1, Kueue
    would see two partial Workloads and never admit either. The fix hinges on ASSIGNED
    being an active state, so the requeue cascade catches the not-yet-running sibling.
    """
    _jid, task_ids = _submit_cosched(state, "assigned-bounce", replicas=3, max_retries_preemption=5)

    with state._db.transaction() as cur:
        dispatch.drain_for_dispatch(cur)  # all -> ASSIGNED @0
    assert all(s == job_pb2.TASK_STATE_ASSIGNED for s in _states(state, task_ids))

    # Two siblings reach RUNNING; task_ids[0] stays ASSIGNED+null-worker (its pod has
    # not landed yet — it is a redrive candidate this whole time).
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [TaskUpdate(task_id=t, attempt_id=0, new_state=job_pb2.TASK_STATE_RUNNING) for t in task_ids[1:]],
            now=Timestamp.now(),
        )
    assert query_task(state, task_ids[0]).state == job_pb2.TASK_STATE_ASSIGNED

    # A running sibling hits a transient failure -> the whole gang, including the
    # still-ASSIGNED sibling, must bounce to PENDING.
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [TaskUpdate(task_id=task_ids[1], attempt_id=0, new_state=job_pb2.TASK_STATE_WORKER_FAILED)],
            now=Timestamp.now(),
        )
    assert all(
        s == job_pb2.TASK_STATE_PENDING for s in _states(state, task_ids)
    ), "the ASSIGNED sibling must not be stranded on the old generation"

    # Re-drain: every sibling re-promotes to attempt 1 together; nothing is redriven on
    # attempt 0 (which would mean a split pod-group generation).
    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    assert {r.task_id for r in batch.tasks_to_run} == {t.to_wire() for t in task_ids}
    assert {r.attempt_id for r in batch.tasks_to_run} == {1}, "no sibling left on the old pod-group generation"


def test_drain_gang_and_noncoscheduled_coexist(state):
    """A coscheduled gang promotes whole; non-coscheduled tasks fill the remaining budget."""
    _jid, gang_tasks = _submit_cosched(state, "mixed-gang", replicas=2)
    single = submit_direct_job(state, "mixed-single")

    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)

    promoted = {r.task_id for r in batch.tasks_to_run}
    assert {t.to_wire() for t in gang_tasks} <= promoted
    assert single[0].to_wire() in promoted


def test_apply_ignores_finished_task(state):
    """Updates to already-finished tasks are silently skipped."""
    [task_id] = submit_direct_job(state, "finished-task")
    with state._db.transaction() as cur:
        batch = dispatch.drain_for_dispatch(cur)
    attempt_id = batch.tasks_to_run[0].attempt_id

    # Move to SUCCEEDED.
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(task_id=task_id, attempt_id=attempt_id, new_state=job_pb2.TASK_STATE_RUNNING),
            ],
            now=Timestamp.now(),
        )
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(task_id=task_id, attempt_id=attempt_id, new_state=job_pb2.TASK_STATE_SUCCEEDED),
            ],
            now=Timestamp.now(),
        )
    succeeded = query_task(state, task_id)
    assert succeeded.exit_code == 0
    assert succeeded.finished_at_ms is not None

    # Try to move to FAILED after already succeeded.
    with state._db.transaction() as cur:
        commit_dispatch_updates(
            cur,
            [
                TaskUpdate(task_id=task_id, attempt_id=attempt_id, new_state=job_pb2.TASK_STATE_FAILED),
            ],
            now=Timestamp.now(),
        )

    task = query_task(state, task_id)
    assert task.state == job_pb2.TASK_STATE_SUCCEEDED
