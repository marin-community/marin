# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Substitute only native Iris I/O; build preparation and HTTP storage remain real."""

import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from iris.client import IrisClient
from iris.cluster.types import JobName
from iris.resources.state import JobState, TaskState
from rigging.timing import Timestamp

from experiments.post_training.task_curation.atlas_recovery import desktop, launcher
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    CLUSTER,
    PRIOR_BUILD_ATTEMPT_UID,
    PRIOR_BUILD_ROOT,
)


class PriorBuildReader:
    def __init__(self):
        job = JobName.from_wire(PRIOR_BUILD_ROOT)
        self.status = SimpleNamespace(
            job_id=job,
            state=JobState.FAILED,
            resources=SimpleNamespace(cpu_millicores=1000),
            submitted_at=Timestamp.from_ms(1_700_000_000_000),
            finished_at=Timestamp.from_ms(
                1_700_000_000_000 + 1000 * int(os.environ.get("ATLAS_TEST_HISTORY_WINDOW_SECONDS", "60"))
            ),
        )
        self.attempt = SimpleNamespace(
            attempt_uid=PRIOR_BUILD_ATTEMPT_UID,
            state=TaskState.FAILED,
            started_at=None,
            finished_at=self.status.finished_at,
            terminal_reason="Init:Error stage-workdir: synthetic transport fixture",
        )
        self.tasks = [SimpleNamespace(task_id=job.task(0), state=TaskState.FAILED, attempts=[self.attempt])]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def job_status(self, job_id):
        assert job_id == self.status.job_id
        return self.status

    def list_tasks(self, job_id):
        assert job_id == self.status.job_id
        return self.tasks


@contextmanager
def controller_endpoint(*, cluster_name):
    assert cluster_name == CLUSTER
    yield SimpleNamespace(url="http://example.invalid", config=SimpleNamespace(name=CLUSTER), credentials=object())


def main():
    with (
        patch.object(desktop, "connect_controller", controller_endpoint),
        patch.object(IrisClient, "remote", return_value=PriorBuildReader()),
    ):
        launcher.main()


if __name__ == "__main__":
    main()
