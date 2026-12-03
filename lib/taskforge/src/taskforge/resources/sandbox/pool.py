# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reuse clean resettable sandboxes across author and adversary visits within a workpiece."""

import asyncio
import logging
import os
from contextlib import AsyncExitStack

from rolloutengine.models import MachineRuntimeSpec
from shellbox.image import RegistryImage
from shellbox.machine import (
    CommandOutcomeUnknown,
    ExecSetupFailed,
    Machine,
    MachineCancelled,
    MachineFactory,
    MachineSpec,
    MachineTerminated,
    ResettableMachine,
)
from taskcompendium.models import EnvironmentRequirements, TaskResource
from taskcompendium.runtime.environment import prepare_machine_spec

from taskforge.effects.events import digest
from taskforge.effects.issues import Restart, Transient
from taskforge.resources.env import ShellboxEnv, machine_issue
from taskforge.resources.execution import Notify, close_resource
from taskforge.resources.sandbox.factories import DEFAULT_WORKDIR


class EnvMachinePool:
    """Workpiece-owned pool of idle resettable sandboxes for clean base images.

    Only pools environments using an explicitly admitted clean image with no setup commands,
    package specs, build contexts, custom execution user, or pre-setup resources, so source-task
    containers with mutable repositories or setup side effects are never pooled.
    """

    def __init__(
        self, cleanup_timeout: float, poolable_images: frozenset[str], notify: Notify = logging.warning
    ) -> None:
        self.cleanup_timeout = cleanup_timeout
        self.poolable_images = poolable_images
        self.notify = notify
        self._idle: dict[str, list[Machine]] = {}
        self._closed = False

    def is_poolable(
        self, requirements: EnvironmentRequirements, runtime: MachineRuntimeSpec, resources: tuple[TaskResource, ...]
    ) -> bool:
        return (
            not self._closed
            and runtime.user is None
            and requirements.docker_image in self.poolable_images
            and not requirements.setup_commands
            and requirements.package_spec is None
            and requirements.packages_lock is None
            and requirements.docker_build is None
            and not resources
        )

    async def acquire(
        self, factory: MachineFactory, runtime: MachineRuntimeSpec, requirements: EnvironmentRequirements
    ) -> ShellboxEnv:
        image_ref = requirements.docker_image
        if image_ref is None:
            raise ValueError("Pooled environments require a container image")
        workdir = requirements.working_directory or DEFAULT_WORKDIR
        spec = MachineSpec(
            source=RegistryImage(image_ref),
            workdir=workdir,
            network=runtime.network,
            memory_mb=runtime.memory_mb,
            cpus=runtime.cpus,
            storage_mb=runtime.storage_mb,
            gpus=runtime.gpus,
            startup_timeout=runtime.startup_timeout,
        )
        prepared = await asyncio.to_thread(prepare_machine_spec, requirements, factory, spec, dict(os.environ))
        key = digest((runtime.backend, prepared))
        machine = await self._checkout_idle(key)
        if machine is None:
            machine = await self._create_fresh(factory, prepared)
        owned = AsyncExitStack()
        env = ShellboxEnv(machine, digest((requirements, runtime)), self.notify, owned, workdir)

        async def release() -> None:
            if not env.poisoned and not self._closed and isinstance(machine, ResettableMachine):
                self._idle.setdefault(key, []).append(machine)
            else:
                await close_resource(machine.close, self.notify, timeout=self.cleanup_timeout)

        owned.push_async_callback(release)
        return env

    async def _checkout_idle(self, key: str) -> Machine | None:
        idle = self._idle.get(key)
        while idle:
            candidate = idle.pop()
            if not isinstance(candidate, ResettableMachine):
                await close_resource(candidate.close, self.notify, timeout=self.cleanup_timeout)
                continue
            try:
                await candidate.reset()
            except (
                MachineTerminated,
                ExecSetupFailed,
                MachineCancelled,
                CommandOutcomeUnknown,
                TimeoutError,
                ConnectionError,
            ):
                await close_resource(candidate.close, self.notify, timeout=self.cleanup_timeout)
                continue
            return candidate
        return None

    async def _create_fresh(self, factory: MachineFactory, prepared: MachineSpec) -> Machine:
        try:
            machine = await factory.create(prepared)
        except (MachineTerminated, ExecSetupFailed, MachineCancelled) as error:
            raise machine_issue(error) from error
        except (TimeoutError, ConnectionError) as error:
            raise Transient("Environment startup did not resolve") from error
        if isinstance(machine, ResettableMachine):
            try:
                await machine.reset()
            except (MachineTerminated, ExecSetupFailed, MachineCancelled) as error:
                await close_resource(machine.close, self.notify, timeout=self.cleanup_timeout)
                raise machine_issue(error) from error
            except (TimeoutError, ConnectionError) as error:
                await close_resource(machine.close, self.notify, timeout=self.cleanup_timeout)
                raise Restart("Environment baseline reset did not resolve") from error
        return machine

    async def close(self) -> None:
        self._closed = True
        machines = [machine for bucket in self._idle.values() for machine in bucket]
        self._idle.clear()
        for machine in machines:
            await close_resource(machine.close, self.notify, timeout=self.cleanup_timeout)
