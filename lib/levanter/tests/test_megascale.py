# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from iris.actor.resolver import ResolvedEndpoint, ResolveResult
from iris.cluster.client.job_info import JobInfo, set_job_info
from iris.cluster.types import JobName
from levanter import megascale

# A gang whose tasks all start assembles within a few polls. The timeout only bounds one that never does.
_POLL_INTERVAL = 0.01
_GANG_TIMEOUT = 30.0


class _RootNamespace:
    """Endpoints of every job under one Iris root job.

    Iris prefixes endpoint names with the root job, so sibling jobs register and
    resolve names in one space.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._endpoints: dict[str, list[ResolvedEndpoint]] = {}

    def register(self, name: str, address: str) -> str:
        with self._lock:
            self._endpoints.setdefault(name, []).append(ResolvedEndpoint(url=address, actor_id=address))
        return address

    def unregister(self, endpoint_id: str) -> None:
        pass

    def resolve(self, name: str) -> ResolveResult:
        with self._lock:
            return ResolveResult(name=name, endpoints=list(self._endpoints.get(name, [])))


@pytest.fixture(autouse=True)
def root_namespace(monkeypatch) -> None:
    """Run every task of a test under one Iris root job."""
    namespace = _RootNamespace()
    monkeypatch.setattr(megascale, "iris_ctx", lambda: SimpleNamespace(registry=namespace, resolver=namespace))


def _task(job: str, task_index: int, num_tasks: int) -> JobInfo:
    job_name = JobName.from_string(job)
    return JobInfo(
        task_id=job_name.task(task_index),
        num_tasks=num_tasks,
        advertise_host=f"{job_name.name}-{task_index}",
    )


@contextmanager
def _running_as(task: JobInfo) -> Iterator[None]:
    """Make ``task`` the Iris task of the current thread."""
    set_job_info(task)
    try:
        yield
    finally:
        set_job_info(None)


def _megascale_env(task: JobInfo, *, tasks_per_slice: int = 1, timeout: float = _GANG_TIMEOUT) -> dict[str, str]:
    """Return the Megascale env that ``task`` of a 2-slice job computes."""
    with _running_as(task):
        return megascale.megascale_env_for_iris_task(
            slice_count=2,
            tasks_per_slice=tasks_per_slice,
            timeout=timeout,
            poll_interval=_POLL_INTERVAL,
        )


def _start_gang(job: str) -> list[str]:
    """Start both tasks of a 2-slice job together; return the coordinator address each task gets."""
    tasks = [_task(job, task_index, num_tasks=2) for task_index in range(2)]
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        envs = list(pool.map(_megascale_env, tasks))
    return [env[megascale.MEGASCALE_COORDINATOR_ADDRESS] for env in envs]


def test_configure_megascale_maps_iris_slice_topology_to_megascale_env(monkeypatch):
    monkeypatch.setenv(megascale.IRIS_SLICE_COUNT, "2")
    monkeypatch.setenv(megascale.IRIS_TASKS_PER_SLICE, "4")
    monkeypatch.setenv(megascale.LEVANTER_MEGASCALE_TIMEOUT, str(_GANG_TIMEOUT))
    monkeypatch.setenv(megascale.LEVANTER_MEGASCALE_POLL_INTERVAL, str(_POLL_INTERVAL))
    peers = [_task("/testuser/train", task_index, num_tasks=8) for task_index in range(8) if task_index != 5]

    with ThreadPoolExecutor(max_workers=len(peers)) as pool:
        peer_envs = [pool.submit(_megascale_env, peer, tasks_per_slice=4) for peer in peers]
        with _running_as(_task("/testuser/train", 5, num_tasks=8)):
            env = megascale.configure_megascale_from_iris()
        for peer_env in peer_envs:
            peer_env.result()

    assert env == {
        "MEGASCALE_COORDINATOR_ADDRESS": "train-0:8081",
        "MEGASCALE_NUM_SLICES": "2",
        "MEGASCALE_PORT": "8081",
        "MEGASCALE_SLICE_ID": "1",
    }
    assert all(os.environ[key] == value for key, value in env.items())


def test_megascale_env_sibling_jobs_under_one_root_join_their_own_coordinators():
    first = _start_gang("/testuser/sweep/train-a")
    second = _start_gang("/testuser/sweep/train-b")

    assert first == ["train-a-0:8081", "train-a-0:8081"]
    assert second == ["train-b-0:8081", "train-b-0:8081"]


def test_megascale_ready_barrier_waits_for_its_own_job_tasks():
    _start_gang("/testuser/sweep/train-a")

    # train-a's tasks are all ready; train-b's task 1 has not started.
    with pytest.raises(TimeoutError):
        _megascale_env(_task("/testuser/sweep/train-b", 0, num_tasks=2), timeout=0)


def test_megascale_env_rejects_wrong_task_count():
    with pytest.raises(ValueError, match="Megascale expects 4"):
        _megascale_env(_task("/testuser/train", 0, num_tasks=3), tasks_per_slice=2)
