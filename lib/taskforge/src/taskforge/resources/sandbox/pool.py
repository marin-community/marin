# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reuse resettable base-image sandboxes across visits within a workpiece."""

import inspect
import logging
from contextlib import AsyncExitStack

from rolloutengine.machines import MachineSetupError, prepare_machine
from rolloutengine.models import MachineRuntimeSpec
from shellbox.machine import (
    CommandOutcomeUnknown,
    ExecSetupFailed,
    GuestHelperFailed,
    Machine,
    MachineCancelled,
    MachineFactory,
    MachineTerminated,
    ResettableMachine,
)
from taskcompendium.models import EnvironmentRequirements, TaskResource

from taskforge.effects.events import Note, digest
from taskforge.effects.issues import EnvironmentSetupFailed, Hold, Transient, describe_exception
from taskforge.resources.env import ShellboxEnv, machine_issue
from taskforge.resources.execution import Notify, close_resource
from taskforge.resources.sandbox.factories import DEFAULT_WORKDIR


class EnvMachinePool:
    """Workpiece-owned pool of idle resettable sandboxes for admitted base images.

    Only pools environments using an explicitly admitted base image with no setup commands,
    package specs, build contexts, custom execution user, or pre-setup resources, so source-task
    containers with mutable repositories or setup side effects are never pooled.

    Reuse relies on ``ResettableMachine.reset()``, which kills post-baseline processes and clears
    task roots (``/app``, ``/workspace``, ``/tests``, ``/tmp``, the workdir, and new top-level
    entries). ``ShellboxEnv`` poisons itself whenever a file is written outside those reset roots
    or an operation fails unexpectedly, so only unpoisoned machines return to the pool.
    """

    def __init__(
        self,
        cleanup_timeout: float,
        poolable_images: frozenset[str],
        *,
        max_idle_per_key: int = 1,
        notify: Notify = logging.warning,
    ) -> None:
        if max_idle_per_key < 1:
            raise ValueError("max_idle_per_key must be positive")
        self.cleanup_timeout = cleanup_timeout
        self.poolable_images = poolable_images
        self.max_idle_per_key = max_idle_per_key
        self.notify = notify
        self._idle: dict[str, list[tuple[Machine, AsyncExitStack]]] = {}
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
        workdir = requirements.working_directory or DEFAULT_WORKDIR
        key = digest((runtime, requirements))
        checked_out = await self._checkout_idle(key)
        if checked_out is None:
            machine, machine_owned = await self._create_fresh(factory, runtime, requirements)
        else:
            machine, machine_owned = checked_out
        lease_owned = AsyncExitStack()
        env = ShellboxEnv(machine, digest((requirements, runtime)), self.notify, lease_owned, workdir)

        async def release() -> None:
            idle = self._idle.get(key)
            has_capacity = idle is None or len(idle) < self.max_idle_per_key
            if not env.poisoned and not self._closed and has_capacity and isinstance(machine, ResettableMachine):
                self._idle.setdefault(key, []).append((machine, machine_owned))
            else:
                await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)

        lease_owned.push_async_callback(release)
        return env

    async def _note(self, message: str) -> None:
        logging.warning(message)
        recorded = self.notify(Note(message))
        if inspect.isawaitable(recorded):
            await recorded

    async def _checkout_idle(self, key: str) -> tuple[Machine, AsyncExitStack] | None:
        idle = self._idle.get(key)
        while idle:
            candidate, candidate_owned = idle.pop()
            if not isinstance(candidate, ResettableMachine):
                await close_resource(candidate_owned.aclose, self.notify, timeout=self.cleanup_timeout)
                continue
            try:
                await candidate.reset()
            except (
                MachineTerminated,
                ExecSetupFailed,
                MachineCancelled,
                CommandOutcomeUnknown,
                GuestHelperFailed,
                TimeoutError,
                ConnectionError,
            ) as error:
                await self._note(f"Discarding pooled sandbox after reset failed: {describe_exception(error)}")
                await close_resource(candidate_owned.aclose, self.notify, timeout=self.cleanup_timeout)
                continue
            return candidate, candidate_owned
        return None

    async def _create_fresh(
        self, factory: MachineFactory, runtime: MachineRuntimeSpec, requirements: EnvironmentRequirements
    ) -> tuple[Machine, AsyncExitStack]:
        machine_owned = AsyncExitStack()
        try:
            machine = await machine_owned.enter_async_context(
                prepare_machine(requirements, (), factory, runtime, cleanup_timeout=self.cleanup_timeout)
            )
            if isinstance(machine, ResettableMachine):
                await machine.reset()
        except (MachineTerminated, ExecSetupFailed, MachineCancelled) as error:
            await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)
            raise machine_issue(error) from error
        except GuestHelperFailed as error:
            await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)
            raise Hold(f"environment helper failed: {describe_exception(error)}") from error
        except (TimeoutError, ConnectionError) as error:
            await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)
            raise Transient("Environment startup did not resolve") from error
        except MachineSetupError as error:
            await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)
            raise EnvironmentSetupFailed(str(error)) from error
        except BaseException:
            await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)
            raise
        return machine, machine_owned

    async def drain(self) -> None:
        """Close all currently idle machines while keeping the pool usable for subsequent workpieces."""
        entries = [entry for bucket in self._idle.values() for entry in bucket]
        self._idle.clear()
        for _, machine_owned in entries:
            await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)

    async def close(self) -> None:
        self._closed = True
        await self.drain()
