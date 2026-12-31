# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from connectrpc.errors import ConnectError
from iris.rpc import job_pb2
from iris.testing.journeys import intercept_reconcile_commit


def test_root_cancellation_terminates_only_live_descendants(journey):
    root = journey.submit("root")
    journey.settle()
    finished_child = journey.submit_child(root, "finished")
    journey.settle()
    journey.succeed(finished_child[0])
    journey.settle()
    child = journey.submit_child(root, "child", tasks=2)
    journey.settle()
    unrelated = journey.submit("unrelated")
    journey.settle()

    journey.cancel(root)
    journey.settle()

    assert journey.job(root).state == job_pb2.JOB_STATE_KILLED
    child_status = journey.job(child)
    child_tasks = journey.tasks(child)
    assert child_status.state == job_pb2.JOB_STATE_KILLED
    assert child_status.error == "Parent job terminated"
    assert [task.state for task in child_tasks] == [job_pb2.TASK_STATE_KILLED] * 2
    assert [task.error for task in child_tasks] == [child_status.error] * 2
    assert journey.job(finished_child).state == job_pb2.JOB_STATE_SUCCEEDED
    assert journey.job(unrelated).state == job_pb2.JOB_STATE_RUNNING


def test_parent_cancel_during_reconcile_keeps_child_attempt_killed(journey, monkeypatch):
    parent = journey.submit("coordinator")
    journey.settle()
    child = journey.submit_child(parent, "workers")

    with intercept_reconcile_commit(journey.controller, monkeypatch, lambda: journey.cancel(parent)) as triggered:
        journey.step()
    journey.settle()

    assert triggered
    assert journey.job(child).state == job_pb2.JOB_STATE_KILLED
    task = journey.task(child[0])
    assert task.state == job_pb2.TASK_STATE_KILLED
    assert [attempt.state for attempt in task.attempts] == [job_pb2.TASK_STATE_KILLED]
    assert (child[0].wire_id, task.current_attempt_id) in {
        (event.task_id, event.attempt_id) for event in journey.backend_events(kind="stopped")
    }


def test_child_submitted_before_parent_success_commit_has_monotonic_finish_time(journey, monkeypatch):
    parent = journey.submit("parent")
    journey.settle()
    journey.succeed(parent[0])
    children = []

    def submit_late_child():
        journey.clock.advance(5)
        children.append(journey.submit_child(parent, "late-child"))

    with intercept_reconcile_commit(journey.controller, monkeypatch, submit_late_child) as triggered:
        journey.step()

    assert triggered
    assert len(children) == 1
    child = journey.job(children[0])
    assert child.state == job_pb2.JOB_STATE_KILLED
    assert child.finished_at.epoch_ms >= child.submitted_at.epoch_ms


def test_parent_failure_marks_child_as_parent_terminated(journey):
    root = journey.submit("failed-root")
    journey.settle()
    child = journey.submit_child(root, "child")
    journey.settle()

    journey.fail(root[0])
    journey.settle()

    root_status = journey.job(root)
    child_status = journey.job(child)
    assert root_status.state == job_pb2.JOB_STATE_FAILED
    assert "max_task_failures" in root_status.error
    assert "failures=1" in root_status.error
    assert "limit=0" in root_status.error
    assert "application failure" in root_status.error
    assert child_status.state == job_pb2.JOB_STATE_KILLED
    assert child_status.error == "Parent job terminated"
    assert [task.error for task in journey.tasks(child)] == [child_status.error]


def test_child_cancellation_preserves_its_parent_and_sibling(journey):
    root = journey.submit("selective-cancel")
    journey.settle()
    child = journey.submit_child(root, "target")
    sibling = journey.submit_child(root, "sibling")
    journey.settle()

    journey.cancel(child)
    journey.settle()

    assert journey.job(child).state == job_pb2.JOB_STATE_KILLED
    assert journey.job(sibling).state == job_pb2.JOB_STATE_RUNNING
    assert journey.job(root).state == job_pb2.JOB_STATE_RUNNING


def test_finished_parent_refuses_a_new_child(journey):
    root = journey.submit("finished-parent")
    journey.settle()
    journey.succeed(root[0])
    journey.settle()

    with pytest.raises(ConnectError, match="has terminated"):
        journey.submit_child(root, "late-child")
