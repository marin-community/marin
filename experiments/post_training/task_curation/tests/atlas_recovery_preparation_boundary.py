# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Substitute only native Iris I/O; build preparation and HTTP storage remain real."""

import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rigging.filesystem.cluster_config as cluster_config
from iris.client import IrisClient
from iris.cluster.types import JobName
from iris.resources.state import JobState, TaskState
from rigging.timing import Timestamp

from experiments.post_training.task_curation.atlas_recovery import desktop, launcher, preparation
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    CLUSTER,
    COMPLETED_BUILD_CHILD,
    COMPLETED_BUILD_ROOT,
    COMPLETED_CHILD_UID,
    COMPLETED_ROOT_UID,
    PRIOR_BUILD_ATTEMPT_UID,
    PRIOR_BUILD_ROOT,
)
from experiments.post_training.task_curation.tests.atlas_recovery_fixtures import history_fixture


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
        self.completed = {}
        for name, uid, cpu in (
            (COMPLETED_BUILD_ROOT, COMPLETED_ROOT_UID, 1000),
            (COMPLETED_BUILD_CHILD, COMPLETED_CHILD_UID, 2000),
        ):
            job_id = JobName.from_wire(name)
            resources = SimpleNamespace(cpu_millicores=cpu)
            attempt = SimpleNamespace(
                attempt_uid=uid,
                state=TaskState.FAILED,
                started_at=Timestamp.from_ms(1_700_000_000_000),
                finished_at=Timestamp.from_ms(
                    1_700_000_000_000 + 1000 * int(os.environ.get("ATLAS_TEST_COMPLETED_BUILD_SECONDS", "1"))
                ),
            )
            self.completed[name] = SimpleNamespace(
                status=SimpleNamespace(task_id=job_id.task(0), state=TaskState.FAILED, attempts=[attempt]),
                resources=resources,
            )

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

    def list_jobs(self, *, prefix):
        assert prefix == COMPLETED_BUILD_ROOT
        return [SimpleNamespace(job_id=JobName.from_wire(name), state=JobState.FAILED) for name in self.completed]

    def describe_task(self, task_id):
        return self.completed[str(task_id).rsplit("/", 1)[0]]


@contextmanager
def controller_endpoint(*, cluster_name):
    assert cluster_name == CLUSTER
    yield SimpleNamespace(url="http://example.invalid", config=SimpleNamespace(name=CLUSTER), credentials=object())


def main():
    with (
        patch.object(
            cluster_config,
            "MARIN_CLUSTER_CONFIG_DIRS",
            (str(Path(__file__).resolve().parents[4] / "config"),),
        ),
        patch.object(desktop, "connect_controller", controller_endpoint),
        patch.object(IrisClient, "remote", return_value=PriorBuildReader()),
        patch.object(preparation, "capture_recovery_history", side_effect=lambda: history_fixture(datetime.now(UTC))),
    ):
        cluster_config.reset_data_config_cache()
        launcher.main()


if __name__ == "__main__":
    main()
