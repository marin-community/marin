# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import pytest
from iris.cluster.controller.backend import AutoscaleRequest
from iris.cluster.types import WorkerId
from iris.rpc import job_pb2
from iris.testing.journeys import intercept_reconcile_commit
from iris.testing.journeys.worker import WorkerJob, WorkerJourney


@pytest.fixture
def worker_journey(tmp_path, monkeypatch):
    world = WorkerJourney(tmp_path, monkeypatch)
    try:
        yield world
    finally:
        world.close()


def test_running_worker_disappearance_releases_capacity_for_replacement_attempt(worker_journey):
    journey = worker_journey
    old = journey.add_worker("worker-a", "worker-a:8080")
    job = journey.submit("worker-loss")
    journey.run_until_task_state(job, job_pb2.TASK_STATE_RUNNING)

    old.reachable = False
    journey.advance(1)
    journey.run_until_worker_releases_task("worker-a", job)

    released = journey.task(job)
    assert released.state == job_pb2.TASK_STATE_PENDING
    assert released.worker_id == ""
    assert "worker-a" not in journey.worker_ids()

    journey.add_worker("worker-b", "worker-b:8080")
    journey.run_until_task_state(job, job_pb2.TASK_STATE_RUNNING)

    replacement = journey.task(job)
    assert replacement.worker_id == "worker-b"
    assert [(attempt.attempt_id, attempt.state) for attempt in replacement.attempts] == [
        (0, job_pb2.TASK_STATE_WORKER_FAILED),
        (1, job_pb2.TASK_STATE_RUNNING),
    ]


def test_recycled_worker_address_fences_prior_incarnation_and_stale_observation(worker_journey):
    journey = worker_journey
    address = "recycled:8080"
    journey.add_worker("worker-a", address)
    job = journey.submit("recycled-address")
    journey.run_until_task_state(job, job_pb2.TASK_STATE_RUNNING)
    old_attempt_uid = journey.task(job).attempts[0].attempt_uid

    replacement = journey.replace_daemon(address, "worker-b")
    journey.advance(1)
    journey.run_until_worker_releases_task("worker-a", job)

    assert journey.task(job).state == job_pb2.TASK_STATE_PENDING
    assert "worker-a" not in journey.worker_ids()

    replacement.queue_observation(old_attempt_uid, job_pb2.TASK_STATE_SUCCEEDED)
    journey.add_worker("worker-b", address)
    journey.run_until_task_state(job, job_pb2.TASK_STATE_RUNNING)

    task = journey.task(job)
    assert old_attempt_uid in replacement.delivered_observation_uids
    assert task.worker_id == "worker-b"
    assert [(attempt.attempt_id, attempt.state) for attempt in task.attempts] == [
        (0, job_pb2.TASK_STATE_WORKER_FAILED),
        (1, job_pb2.TASK_STATE_RUNNING),
    ]


def test_degraded_worker_is_not_scheduled_but_recovers_through_reconcile(worker_journey):
    journey = worker_journey
    degraded = journey.add_worker("worker-a", "worker-a:8080")
    journey.add_worker("worker-b", "worker-b:8080")

    degraded.fail_next_reconciles(1)
    journey.step()
    assert journey.worker("worker-a").consecutive_failures == 1

    job = journey.submit("avoid-degraded")
    journey.run_until_task_state(job, job_pb2.TASK_STATE_RUNNING)

    assert journey.task(job).worker_id == "worker-b"
    assert journey.worker("worker-a").healthy
    assert journey.worker("worker-a").consecutive_failures == 0


def test_preempted_attempt_holds_capacity_until_worker_reports_exact_terminal_state(worker_journey):
    journey = worker_journey
    daemon = journey.add_worker("worker-a", "worker-a:8080")
    low = journey.submit("batch", priority_band=job_pb2.PRIORITY_BAND_BATCH)
    journey.run_until_task_state(low, job_pb2.TASK_STATE_RUNNING)

    daemon.acknowledge_stops = False
    journey.preempt(low)
    journey.step()
    journey.run_until_task_state(low, job_pb2.TASK_STATE_PENDING)
    high = journey.submit("interactive", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    journey.step()

    low_before_ack = journey.task(low)
    assert not low_before_ack.attempts[0].HasField("finished_at")
    assert journey.task(high).state == job_pb2.TASK_STATE_PENDING

    daemon.acknowledge_stops = True
    journey.step()
    assert journey.task(high).state == job_pb2.TASK_STATE_PENDING
    assert journey.task(low).attempts[0].HasField("finished_at")

    journey.run_until_task_state(high, job_pb2.TASK_STATE_RUNNING)
    assert journey.task(high).worker_id == "worker-a"


def test_parent_failure_keeps_preempted_child_capacity_until_worker_confirmation(worker_journey):
    journey = worker_journey
    daemon = journey.add_worker("worker-a", "worker-a:8080", cpu_millicores=2000)
    parent = journey.submit("parent")
    journey.run_until_task_state(parent, job_pb2.TASK_STATE_RUNNING)
    child = journey.submit("child", parent=parent)
    journey.run_until_task_state(child, job_pb2.TASK_STATE_RUNNING)

    daemon.acknowledge_stops = False
    journey.preempt(child)
    journey.run_until_task_state(child, job_pb2.TASK_STATE_PENDING)
    daemon.queue_observation(journey.task(parent).attempts[0].attempt_uid, job_pb2.TASK_STATE_FAILED)
    journey.run_until_task_state(parent, job_pb2.TASK_STATE_FAILED)

    assert journey.task(child).state == job_pb2.TASK_STATE_KILLED
    assert not journey.task(child).attempts[0].HasField("finished_at")

    replacement = journey.submit("replacement", cpu_millicores=2000)
    journey.step()
    assert journey.task(replacement).state == job_pb2.TASK_STATE_PENDING

    daemon.acknowledge_stops = True
    journey.run_until_task_state(replacement, job_pb2.TASK_STATE_RUNNING)
    assert journey.task(child).attempts[0].HasField("finished_at")
    assert journey.task(replacement).worker_id == "worker-a"


@pytest.mark.parametrize("preemption_retries", [0, 1])
def test_worker_success_in_preemption_tick_keeps_task_succeeded(worker_journey, preemption_retries):
    journey = worker_journey
    daemon = journey.add_worker("worker-a", "worker-a:8080")
    batch = journey.submit(
        "batch",
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        preemption_retries=preemption_retries,
    )
    journey.run_until_task_state(batch, job_pb2.TASK_STATE_RUNNING)

    attempt_uid = journey.task(batch).attempts[0].attempt_uid
    daemon.queue_observation(attempt_uid, job_pb2.TASK_STATE_SUCCEEDED)
    interactive = journey.submit(
        "interactive",
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
    )
    journey.step()

    batch_task = journey.task(batch)
    assert batch_task.state == job_pb2.TASK_STATE_SUCCEEDED
    assert [(attempt.attempt_id, attempt.state) for attempt in batch_task.attempts] == [
        (0, job_pb2.TASK_STATE_SUCCEEDED),
    ]
    journey.run_until_task_state(interactive, job_pb2.TASK_STATE_RUNNING)
    assert journey.task(interactive).worker_id == "worker-a"


def _resubmit_during_autoscale(
    journey: WorkerJourney, monkeypatch: pytest.MonkeyPatch, submit: Callable[[], WorkerJob]
) -> tuple[WorkerJob, AutoscaleRequest]:
    autoscale = journey.backend.autoscale
    submissions = []

    def resubmit(request: AutoscaleRequest):
        submissions.append((submit(), request))
        return autoscale(request)

    with monkeypatch.context() as patch:
        patch.setattr(journey.backend, "autoscale", resubmit)
        journey.step()
    (submission,) = submissions
    return submission


def test_replacement_waits_for_a_worker_that_fits_its_own_request(worker_journey, monkeypatch):
    journey = worker_journey
    daemon = journey.add_worker("worker-a", "worker-a:8080")
    replicas = 3
    job = journey.submit("train", tasks=replicas)
    journey.run_until_task_state(job, job_pb2.TASK_STATE_RUNNING)

    # One pending replica fits on worker-b. The other needs new capacity.
    journey.add_worker("worker-b", "worker-b:8080")
    daemon.queue_observation(journey.task(job).attempts[0].attempt_uid, job_pb2.TASK_STATE_FAILED)
    cpu_per_replica = 2000
    replacement, request = _resubmit_during_autoscale(
        journey, monkeypatch, lambda: journey.submit("train", tasks=replicas, cpu_millicores=cpu_per_replica)
    )
    assert not request.residual_demand
    tasks = journey.controller.list_tasks(replacement.job_id).tasks
    assert [task.state for task in tasks] == [job_pb2.TASK_STATE_PENDING] * replicas
    assert all(not task.attempts for task in tasks)

    journey.add_worker("worker-c", "worker-c:8080", cpu_millicores=replicas * cpu_per_replica)
    journey.run_until_task_state(replacement, job_pb2.TASK_STATE_RUNNING)
    assert {task.worker_id for task in journey.controller.list_tasks(replacement.job_id).tasks} == {"worker-c"}


def test_replacement_does_not_inherit_execution_timeout(worker_journey, monkeypatch):
    journey = worker_journey
    daemon = journey.add_worker("worker-a", "worker-a:8080", cpu_millicores=2000)
    job = journey.submit("train", execution_timeout=1)
    journey.run_until_task_state(job, job_pb2.TASK_STATE_RUNNING)

    journey.advance(2)
    daemon.queue_observation(journey.task(job).attempts[0].attempt_uid, job_pb2.TASK_STATE_SUCCEEDED)
    other = journey.submit("other")
    replacement, _ = _resubmit_during_autoscale(journey, monkeypatch, lambda: journey.submit("train"))

    assert journey.task(other).state == job_pb2.TASK_STATE_ASSIGNED
    assert journey.task(replacement).state == job_pb2.TASK_STATE_PENDING
    journey.run_until_task_state(replacement, job_pb2.TASK_STATE_RUNNING)


def test_finished_preemptor_leaves_unrelated_task_running(worker_journey):
    journey = worker_journey
    daemon = journey.add_worker("worker-a", "worker-a:8080", cpu_millicores=2000)
    parent = journey.submit("parent", priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    batch = journey.submit("batch")
    journey.run_until_task_state(batch, job_pb2.TASK_STATE_RUNNING)

    child = journey.submit("child", parent=parent, priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE)
    daemon.queue_observation(journey.task(parent).attempts[0].attempt_uid, job_pb2.TASK_STATE_SUCCEEDED)
    journey.step()

    assert journey.task(child).state == job_pb2.TASK_STATE_KILLED
    assert journey.task(batch).state == job_pb2.TASK_STATE_RUNNING


def test_cancelled_failed_launch_counts_transport_failure_without_build_failure(worker_journey, monkeypatch):
    journey = worker_journey
    daemon = journey.add_worker("worker-a", "worker-a:8080")
    job = journey.submit("cancelled-launch")
    journey.step()
    assert journey.task(job).state == job_pb2.TASK_STATE_ASSIGNED

    daemon.fail_next_reconciles(1)
    with intercept_reconcile_commit(
        journey.controller, monkeypatch, lambda: journey.controller.terminate_job(job.job_id)
    ) as triggered:
        journey.step()

    assert triggered
    assert journey.task(job).state == job_pb2.TASK_STATE_KILLED
    liveness = journey.controller.worker_health.liveness(WorkerId("worker-a"))
    assert liveness.consecutive_failures == 1
    assert liveness.build_failures == 0
