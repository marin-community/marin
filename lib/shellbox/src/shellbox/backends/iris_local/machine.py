# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve LOCAL task machines from the rollout process, or from Iris CPU tasks spawned on demand.

One factory owns both acquisition paths. A machine runs locally, in the calling process's
bubblewrap runtime, while that process supports the task and the in-process budget has room; once
the budget is exhausted the factory spawns an Iris CPU task that hosts further machines behind a
machine service, caps how many tasks are in flight, and watches each spawned task's status so a
dead task stops receiving machines. Closing the factory closes every machine and terminates every
spawned task, so a rollout that tears its factories down leaves nothing running.
"""

import asyncio
import logging
import os
import platform
import time
import uuid
from dataclasses import dataclass, field

from iris.actor.resolver import FixedResolver
from iris.cli.connect import connect_controller
from iris.client import IrisClient
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from iris.cluster.constraints import any_region_constraint
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.resources.state import TaskState
from iris.rpc import job_pb2
from pydantic import BaseModel, ConfigDict, Field
from rigging.secrets import COREWEAVE_SECRET_NAMES
from rigging.timing import Duration

from shellbox.backends.iris.local_images import LocalMachineSettings, local_machine_factory
from shellbox.backends.iris.machine_service import RemoteMachineFactory
from shellbox.backends.iris_local.service import serve_iris_local_machines
from shellbox.backends.local.machine import LocalMachineFactory, local_process_capabilities
from shellbox.image import RegistryImage
from shellbox.machine import (
    Backend,
    CommandSemantics,
    ExecutionRequirements,
    FactoryLifecycle,
    HostImage,
    Machine,
    MachineSpec,
    NetworkPolicy,
    PackageSpec,
    UnsupportedMachineSpec,
    check_execution_requirements,
    process_opener,
)

LOCAL_CAPABILITIES = frozenset({"shell", "filesystem", "python", "process", "network", "git_repository"})
"""The capabilities a LOCAL machine serves, in this process or a spawned task. Widened by
`local_process_capabilities` when the path hosting the machine has a delegated cgroup."""

DEFAULT_STARTUP_TIMEOUT = 600.0
DEFAULT_RPC_TIMEOUT = 120.0
DEFAULT_TASK_DISK_MB = 20480
DEFAULT_TASK_LIFETIME_SECONDS = 7 * 24 * 3600
"""A spawned task's lifetime when the settings do not name one."""

logger = logging.getLogger(__name__)

_MONITOR_INTERVAL_SECONDS = 30.0


class IrisLocalSettings(BaseModel):
    """Where LOCAL task machines run: the calling process first, then spawned Iris tasks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    local: LocalMachineSettings = LocalMachineSettings()
    """Worker placement and the prepared regional images both acquisition paths serve."""
    local_machines: int = Field(default=4, gt=0)
    """Machines the calling process may host before the factory spawns a task."""
    task_machines: int = Field(default=4, gt=0)
    """Machines one spawned Iris task serves."""
    task_cpus: int = Field(default=4, gt=0)
    task_memory_mb: int = Field(default=32768, gt=0)
    max_tasks: int = Field(default=4, gt=0)
    cluster: str | None = None
    """The Iris cluster whose controller spawns the tasks; the run's controller when absent."""
    controller_url: str | None = None
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT
    rpc_timeout: float = DEFAULT_RPC_TIMEOUT
    lifetime_seconds: float = DEFAULT_TASK_LIFETIME_SECONDS


@dataclass
class _SpawnedTask:
    """One spawned Iris task hosting a machine service, and the client factory bound to it."""

    job_name: str
    remote: RemoteMachineFactory
    capacity: int
    job: object = field(compare=False)
    monitor: asyncio.Task | None = field(default=None, compare=False)


class IrisLocalMachineFactory(FactoryLifecycle):
    """Serve LOCAL machines locally, or from Iris CPU tasks spawned and monitored on demand."""

    backend: Backend = Backend.LOCAL

    def __init__(self, settings: IrisLocalSettings):
        self.settings = settings
        self._local: LocalMachineFactory | None = None
        self._local_live: set[Machine] = set()
        self._spawned: dict[str, _SpawnedTask] = {}
        self._closing = False
        self._lock = asyncio.Lock()
        if self._process_eligible(settings.local):
            self._local = local_machine_factory(settings.local)

    def _process_eligible(self, local_settings: LocalMachineSettings) -> bool:
        """Whether the calling process can host LOCAL machines for this configuration."""
        if platform.machine() != "x86_64":
            return False
        if local_settings.image_mirrors or local_settings.region is not None:
            info = _current_job_info()
            if info is None or info.worker_region is None:
                return False
            if local_settings.region is not None and info.worker_region.casefold() != local_settings.region.casefold():
                return False
        return True

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        """Admit the task on the same terms either acquisition path applies."""
        if requirements.command_semantics not in (None, CommandSemantics.LINUX_PROCESS):
            raise UnsupportedMachineSpec("Iris-local machines run native Linux process tasks")
        if spec.gpus:
            raise UnsupportedMachineSpec("Iris-local machines do not provide GPU allocation")
        if spec.network is not NetworkPolicy.DENY:
            raise UnsupportedMachineSpec("Iris-local machines run with a denied sandbox network")
        if not isinstance(spec.source, HostImage | PackageSpec | RegistryImage):
            raise UnsupportedMachineSpec("Iris-local machines serve declared software or a registry image")
        image = spec.source.reference if isinstance(spec.source, RegistryImage) else None
        mirrored = {mirror.image for mirror in self.settings.local.image_mirrors}
        if requirements.docker_image is not None and image not in mirrored:
            raise UnsupportedMachineSpec("Iris-local machines serve the run's prepared regional image mirrors")
        check_execution_requirements(
            requirements,
            spec,
            semantics=CommandSemantics.LINUX_PROCESS,
            capabilities=self._admitted_capabilities(),
            image_reference=image,
        )

    def _admitted_capabilities(self) -> frozenset[str]:
        """LOCAL capabilities, widened when either acquisition path can host process scope.

        Admission runs before any machine exists, so the factory cannot wait for a spawned
        service to advertise; it takes the union of what the local path supports here and
        what any spawned privileged task supports. Each created machine still passes its own
        factory's admission on the serving side, so a task is never served beyond it.
        """
        cgroup = self._local.cgroup_parent if self._local is not None else None
        return local_process_capabilities(cgroup) if cgroup is not None else LOCAL_CAPABILITIES

    async def create(self, spec: MachineSpec) -> Machine:
        async with self._lock:
            if self._closing:
                raise UnsupportedMachineSpec("The iris-local factory is closed")
            if self._local is not None and len(self._local_live) < self.settings.local_machines:
                machine = await self._local.create(spec)
                self._local_live.add(machine)
                return _BudgetedMachine(machine, self)
            # Prefer a spawned task with a free slot; queue on the first one only once the cap
            # is reached, so every new machine lands on capacity that actually has room.
            for task in self._spawned.values():
                if task.remote.usage().machines < task.capacity:
                    return await task.remote.create(spec)
            if len(self._spawned) < self.settings.max_tasks:
                # The lock stays held so concurrent creations spawn exactly one task.
                task = await self._spawn_service_task()
                self._spawned[task.job_name] = task
                self._monitor(task)
                return await task.remote.create(spec)
        return await next(iter(self._spawned.values())).remote.create(spec)

    def _monitor(self, task: _SpawnedTask) -> None:
        """Watch one spawned task's status; a terminal task stops receiving machines."""

        async def watch() -> None:
            while not self._closing and task.job_name in self._spawned:
                await asyncio.sleep(_MONITOR_INTERVAL_SECONDS)
                try:
                    status = await asyncio.to_thread(task.job.task(0).status)
                except Exception as error:  # a lost probe is retried; a persistent one is logged
                    logger.bind(job=task.job_name, error=str(error)).warning(
                        "Spawned LOCAL machine service status probe failed"
                    )
                    continue
                if status.state not in (TaskState.PENDING, TaskState.BUILDING, TaskState.ASSIGNED, TaskState.RUNNING):
                    async with self._lock:
                        dead = self._spawned.pop(task.job_name, None)
                    if dead is not None:
                        logger.bind(job=task.job_name, state=status.state.value).error(
                            "Spawned LOCAL machine service terminated; its machines fail on their next operation"
                        )
                    return

        task.monitor = asyncio.ensure_future(watch())

    async def _spawn_service_task(self) -> _SpawnedTask:
        """Spawn one Iris CPU task hosting the machine service, and wait for its private endpoint."""
        settings = self.settings
        endpoint = connect_controller(cluster_name=settings.cluster, controller_url=settings.controller_url)
        client = IrisClient.remote(endpoint.url, workspace=None, credentials=endpoint.credentials)
        local_name = f"{uuid.uuid4().hex}-machines"
        job_name = f"shellbox-iris-local-{uuid.uuid4().hex}"
        entrypoint = Entrypoint.from_callable(
            serve_iris_local_machines,
            args=(settings.local, local_name, settings.task_machines, settings.task_cpus, settings.task_memory_mb),
        )
        job = client.submit(
            entrypoint=entrypoint,
            name=job_name,
            environment=EnvironmentSpec(env_vars=_forwarded_coreweave_env()),
            resources=ResourceSpec(
                cpu=settings.task_cpus,
                memory=settings.task_memory_mb * 1024 * 1024,
                disk=DEFAULT_TASK_DISK_MB * 1024 * 1024,
            ),
            # CPU pools lack region labels: clear the GPU parent's region pin so the
            # child schedules on the single-region controller's CPU workers.
            constraints=[any_region_constraint()],
            container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
            egress_policy=job_pb2.EGRESS_POLICY_INTERNET,
            scheduling_timeout=Duration.from_seconds(settings.startup_timeout),
            timeout=Duration.from_seconds(settings.lifetime_seconds),
            max_retries_failure=0,
            max_retries_preemption=0,
        )
        try:
            remote = await asyncio.to_thread(_wait_for_remote, local_name, settings)
        except BaseException:
            # The task never entered _spawned, so close() cannot see it; a leaked
            # privileged task would otherwise run out its full lifetime.
            await asyncio.to_thread(job.cancel)
            raise
        return _SpawnedTask(job_name=job_name, remote=remote, capacity=settings.task_machines, job=job)

    async def close(self) -> None:
        """Close every machine, spawned service and Iris task the factory owns. Idempotent."""
        async with self._lock:
            if self._closing:
                return
            self._closing = True
        failures: list[Exception] = []
        if self._local is not None:
            try:
                await self._local.close()
            except Exception as error:
                failures.append(error)
            self._local = None
        self._local_live.clear()
        for task in self._spawned.values():
            if task.monitor is not None:
                task.monitor.cancel()
            try:
                await task.remote.close()
            except Exception as error:
                failures.append(error)
            try:
                await asyncio.to_thread(task.job.cancel)
            except Exception as error:
                failures.append(error)
        self._spawned.clear()
        if failures:
            raise ExceptionGroup("Iris-local factory cleanup failed", failures)


@dataclass
class _BudgetedMachine:
    """A locally created machine that returns its budget slot to the factory on close."""

    machine: Machine
    factory: "IrisLocalMachineFactory"

    async def run(self, command):
        return await self.machine.run(command)

    async def upload(self, source, target: str) -> None:
        await self.machine.upload(source, target)

    async def download(self, source: str, target) -> None:
        await self.machine.download(source, target)

    async def open_process(self, command):
        return await process_opener(self.machine)(command)

    async def reset(self) -> None:
        reset = getattr(self.machine, "reset", None)
        if reset is None:
            raise UnsupportedMachineSpec("The selected machine cannot reset between uses")
        await reset()

    async def close(self) -> None:
        try:
            await self.machine.close()
        finally:
            self.factory._local_live.discard(self.machine)


def _forwarded_coreweave_env() -> dict[str, str]:
    """Forward the parent's CoreWeave storage credentials to the spawned service."""
    return {name: value for name in COREWEAVE_SECRET_NAMES if (value := os.environ.get(name))}


def _wait_for_remote(local_name: str, settings: IrisLocalSettings) -> RemoteMachineFactory:
    """Wait for the spawned service to register its actor endpoint and bind a verified client."""
    actor_name = f"{iris_ctx().namespace}/{local_name}"
    deadline = time.monotonic() + settings.startup_timeout
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Spawned LOCAL service did not register within {settings.startup_timeout} seconds")
        endpoints = iris_ctx().client.list_endpoint_instances(actor_name)
        if endpoints:
            remote = RemoteMachineFactory(
                FixedResolver({actor_name: endpoints[0].address}), actor_name, rpc_timeout=settings.rpc_timeout
            )
            contract = remote.contract
            expected = tuple(mirror.image for mirror in settings.local.image_mirrors)
            if contract.backend is not Backend.LOCAL or contract.architecture != "x86_64":
                raise RuntimeError("Spawned LOCAL service advertises the wrong backend or architecture")
            if contract.region.casefold() != (settings.local.region or "").casefold() or contract.images != expected:
                raise RuntimeError("Spawned LOCAL service region or prepared images differ from the run settings")
            return remote
        time.sleep(2)


def _current_job_info():
    return get_job_info()
