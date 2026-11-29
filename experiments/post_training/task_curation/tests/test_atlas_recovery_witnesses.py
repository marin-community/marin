# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.client import IrisClient
from iris.cluster.client import ClusterClient
from iris.cluster.types import JobName, ResourceSpec
from iris.rpc import controller_pb2, job_pb2
from iris.time_proto import timestamp_to_proto
from rigging.timing import Timestamp

from experiments.post_training.task_curation.atlas_recovery.control import install_controls
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, JobKind, jobs
from experiments.post_training.task_curation.atlas_recovery.root import sample_infrastructure_metering
from experiments.post_training.task_curation.atlas_recovery.verification import CheckOutcome, verify_refused_job


def test_provider_absence_requires_explicit_not_found_and_never_an_unavailable_transport():
    transport = Mock(spec=ClusterClient)
    client = IrisClient(transport)
    transport.get_job_status.side_effect = ConnectError(Code.NOT_FOUND, "absent fixture job")
    assert verify_refused_job(client).outcome == CheckOutcome.PASSED
    transport.get_job_status.side_effect = ConnectError(Code.UNAVAILABLE, "fixture outage")
    with pytest.raises(ConnectError) as error:
        verify_refused_job(client)
    assert error.value.code == Code.UNAVAILABLE
    transport.get_job_status.side_effect = None
    job = next(job for job in jobs() if job.case == Case.BUDGET_REFUSAL)
    transport.get_job_status.return_value = job_pb2.JobStatus(job_id=job.name, state=job_pb2.JOB_STATE_PENDING)
    check = verify_refused_job(client)
    assert (check.outcome, check.observed_count, check.expected_count) == (CheckOutcome.FAILED, 1, 0)


@pytest.mark.docker
def test_live_infrastructure_cpu_samples_keep_both_roots_unfinished_and_unsettled(recovery_engine, gate_manifest):
    engine = recovery_engine
    with engine.begin() as connection:
        install_controls(connection, gate_manifest)
    transport = Mock(spec=ClusterClient)

    def describe(task):
        job = next(job for job in jobs() if str(task) == str(JobName.from_wire(job.name).task(0)))
        attempt = job_pb2.TaskAttempt(
            attempt_id=0,
            attempt_uid="fixture-" + job.kind.value,
            state=job_pb2.TASK_STATE_RUNNING,
            started_at=timestamp_to_proto(Timestamp.from_ms(1000)),
        )
        return controller_pb2.Controller.GetTaskStatusResponse(
            task=job_pb2.TaskStatus(task_id=str(task), state=job_pb2.TASK_STATE_RUNNING, attempts=[attempt]),
            job_resources=ResourceSpec(
                cpu=job.cpu_millicores / 1000, memory=job.memory_bytes, disk=job.disk_bytes
            ).to_proto(),
        )

    transport.get_task_description.side_effect = describe
    sample_infrastructure_metering(engine, IrisClient(transport))
    with engine.connect() as connection:
        rows = connection.exec_driver_sql(
            "SELECT job_name,finished_at,cpu_millicores " "FROM atlas_recovery.cpu_observation ORDER BY job_name"
        ).all()
        expected = sorted(job.name for job in jobs() if job.kind in (JobKind.POSTGRES, JobKind.CONTROL))
        assert [row.job_name for row in rows] == expected
        assert all(row.finished_at is None and row.cpu_millicores == 2000 for row in rows)
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_recovery.terminal").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.budget_settlement").scalar_one() == 0
