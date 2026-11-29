# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from datetime import UTC, datetime

import pytest
from iris.client.workload_codec import task_description_from_proto
from iris.cluster.types import ResourceSpec
from iris.rpc import controller_pb2, job_pb2
from iris.time_proto import timestamp_to_proto
from rigging.timing import Timestamp

from experiments.post_training.task_curation.atlas_recovery.metering import MeteringState, observed_metering

JOB = "/fixture/recovery-case"


def description(state, *, closed: bool, attempt_uid: str):
    attempt = job_pb2.TaskAttempt(
        attempt_id=0,
        attempt_uid=attempt_uid,
        state=state,
        started_at=timestamp_to_proto(Timestamp.from_ms(1000)),
    )
    if closed:
        attempt.finished_at.CopyFrom(timestamp_to_proto(Timestamp.from_ms(2500)))
    return task_description_from_proto(
        controller_pb2.Controller.GetTaskStatusResponse(
            task=job_pb2.TaskStatus(task_id=JOB + "/0", state=state, attempts=[attempt]),
            job_resources=ResourceSpec(cpu=2, memory=1024**3, disk=1024**3).to_proto(),
        )
    )


@pytest.mark.parametrize(
    "state,closed,uid,expected",
    [
        (job_pb2.TASK_STATE_SUCCEEDED, True, "native-attempt", MeteringState.COMPLETE),
        (job_pb2.TASK_STATE_RUNNING, False, "native-attempt", MeteringState.PARTIAL),
        (job_pb2.TASK_STATE_FAILED, False, "native-attempt", MeteringState.PARTIAL),
        (job_pb2.TASK_STATE_FAILED, True, "", MeteringState.UNAVAILABLE),
    ],
)
def test_observed_cpu_time_keeps_incomplete_or_unidentified_attempts_unknown(state, closed, uid, expected):
    metering = observed_metering(
        description(state, closed=closed, attempt_uid=uid),
        job_name=JOB,
        cpu_millicores=2000,
        observed_at=datetime.fromtimestamp(3, UTC),
    )
    assert metering.state == expected
    if expected == MeteringState.COMPLETE:
        assert metering.allocated_cpu_milliseconds == 3000
        assert metering.attempts[0].attempt_uid == "native-attempt"
    else:
        assert metering.allocated_cpu_milliseconds is None


@pytest.mark.parametrize("job,cpu", [("/fixture/another-job", 2000), (JOB, 4000)])
def test_wrong_subject_or_resource_allocation_is_not_accepted_as_gate_metering(job, cpu):
    with pytest.raises(ValueError, match="subject or resource"):
        observed_metering(
            description(job_pb2.TASK_STATE_SUCCEEDED, closed=True, attempt_uid="native-attempt"),
            job_name=job,
            cpu_millicores=cpu,
            observed_at=datetime.fromtimestamp(3, UTC),
        )


def test_absolute_deadline_interrupts_blocked_io_in_a_fresh_root_process(tmp_path):
    target = tmp_path / "unreached"
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os\nfrom datetime import UTC, datetime, timedelta\nfrom pathlib import Path\n"
                "from experiments.post_training.task_curation.atlas_recovery.deadline import absolute_deadline\n"
                "read_end, write_end = os.pipe()\n"
                "with absolute_deadline(datetime.now(UTC) + timedelta(milliseconds=100)):\n"
                " os.read(read_end, 1)\n"
                f"Path({str(target)!r}).touch()\n"
            ),
        ],
        capture_output=True,
        timeout=10,
    )
    assert child.returncode != 0
    assert b"TimeoutError" in child.stderr
    assert not target.exists()
