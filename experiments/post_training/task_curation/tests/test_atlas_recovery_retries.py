# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.controller.worker_health import WorkerHealthTracker
from iris.cluster.types import JobName, WorkerId
from iris.rpc import job_pb2
from iris.testing.controller import (
    assign_task,
    make_controller_state,
    make_worker_metadata,
    query_job,
    query_task,
    register_worker,
    submit_job,
)
from iris.testing.transitions import WorkerTaskUpdates, apply_task_observations
from rigging.timing import Timestamp

from experiments.post_training.task_curation.atlas_dispatch import launch_request
from experiments.post_training.task_curation.atlas_recovery.bootstrap import bootstrap_request
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, JobKind, jobs
from experiments.post_training.task_curation.atlas_recovery.subjects import start_request


@pytest.mark.parametrize("kind", [JobKind.CONTROL, JobKind.WORKLOAD])
def test_native_controller_allows_one_failure_then_runs_the_configured_retry(gate_manifest, tmp_path, kind):
    root_job = next(job for job in jobs() if job.kind == JobKind.CONTROL)
    root_request = bootstrap_request(
        gate_manifest,
        root_job,
        manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest",
        workspace_bytes=b"code fixture",
        secrets={},
        now=gate_manifest.started_at,
    )
    request = root_request
    if kind == JobKind.WORKLOAD:
        plan = start_request(
            gate_manifest,
            Case.APPLICATION_FAILURE,
            manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/manifest",
        ).dispatch
        request = launch_request(plan, tmp_path, gate_manifest.runtime_image, {})
    health = WorkerHealthTracker()
    worker = WorkerId("recovery-fixture-worker")
    with make_controller_state(health=health) as state:
        register_worker(state, worker, "127.0.0.1:8080", make_worker_metadata(cpu=4, memory_bytes=8 * 1024**3))
        root_tasks = submit_job(state, root_request.name, root_request)
        task = root_tasks[0] if kind == JobKind.CONTROL else submit_job(state, request.name, request)[0]
        job_id = JobName.from_wire(request.name)
        for attempt in range(2):
            assign_task(state, query_task(state, task.task_id), worker)
            current = query_task(state, task.task_id)
            with state._db.transaction() as cursor:
                apply_task_observations(
                    cursor,
                    [
                        WorkerTaskUpdates(
                            worker_id=worker,
                            updates=[
                                TaskUpdate(
                                    task_id=task.task_id,
                                    attempt_id=current.current_attempt_id,
                                    new_state=job_pb2.TASK_STATE_FAILED,
                                    error="synthetic recovery application failure",
                                    exit_code=1,
                                )
                            ],
                        )
                    ],
                    health=health,
                    now=Timestamp.now(),
                )
            if attempt == 0:
                assert query_task(state, task.task_id).state == job_pb2.TASK_STATE_PENDING
                assert query_job(state, job_id).state != job_pb2.JOB_STATE_FAILED
        assert query_job(state, job_id).state == job_pb2.JOB_STATE_FAILED
