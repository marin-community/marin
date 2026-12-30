# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reuse resettable base-image sandboxes across visits within a workpiece."""

import inspect
import logging
from contextlib import AsyncExitStack

from rolloutengine.machines import MachineSetupError, prepare_machine
from shellbox.context import ShellboxContext
from shellbox.image import TaskResource
from shellbox.machine import (
    DEFAULT_MACHINE_WORKDIR,
    ExecSetupFailed,
    GuestHelperFailed,
    Machine,
    MachineCancelled,
    MachineTerminated,
)
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.models import EnvironmentRequirements

from taskforge.effects.events import Note, digest
from taskforge.effects.issues import EnvironmentSetupFailed, Hold, Transient, describe_exception
from taskforge.resources.env import ShellboxEnv, is_reset_safe_workdir, machine_issue
from taskforge.resources.execution import Notify, close_resource

_RECOVERABLE_RESET_ERRORS = (
    MachineTerminated,
    ExecSetupFailed,
    MachineCancelled,
    GuestHelperFailed,
    TimeoutError,
    ConnectionError,
)


class EnvMachinePool:
    """Workpiece-owned pool of idle resettable sandboxes for admitted base images.

    Only pools environments using an explicitly admitted base image with a reset-safe workspace
    directory under ``/app``, ``/workspace``, ``/tests``, or ``/tmp`` (excluding ``/tmp/.shellbox*``),
    and no setup commands, package specs, build contexts, custom execution user, or pre-setup resources.

    Reuse relies on ``Machine.reset()``, which kills post-baseline processes and clears task roots
    (``/app``, ``/workspace``, ``/tests``, ``/tmp`` except ``/tmp/.shellbox*``, the workdir, and new
    top-level entries). ``ShellboxEnv`` marks the machine for disposal on writes through ``write`` or
    ``write_many`` targeting outside those roots (including symlink escapes and ``/tmp/.shellbox*``)
    and on unexpected operation failures. Shell commands can still leave changes in existing
    directories outside the reset roots, and idle machines are reset on the next checkout.
    """

    def __init__(
        self,
        cleanup_timeout: float,
        poolable_images: frozenset[str],
        *,
        max_idle_per_key: int = 1,
        max_idle_total: int = 4,
        notify: Notify = logging.warning,
    ) -> None:
        if max_idle_per_key < 1 or max_idle_total < 1:
            raise ValueError("max_idle_per_key and max_idle_total must be positive")
        self.cleanup_timeout = cleanup_timeout
        self.poolable_images = poolable_images
        self.max_idle_per_key = max_idle_per_key
        self.max_idle_total = max_idle_total
        self.notify = notify
        self._idle: dict[str, list[tuple[Machine, AsyncExitStack]]] = {}
        self._closed = False

    def is_poolable(
        self, requirements: EnvironmentRequirements, runtime: MachineRuntimeSpec, resources: tuple[TaskResource, ...]
    ) -> bool:
        workdir = requirements.working_directory or DEFAULT_MACHINE_WORKDIR
        return (
            not self._closed
            and requirements.execution_user is None
            and requirements.docker_image in self.poolable_images
            and is_reset_safe_workdir(workdir)
            and not requirements.setup_commands
            and not requirements.services
            and requirements.readiness is None
            and not requirements.offline_after_setup
            and requirements.package_spec is None
            and requirements.packages_lock is None
            and requirements.docker_build is None
            and not resources
        )

    def _idle_count(self) -> int:
        return sum(len(bucket) for bucket in self._idle.values())

    def _pop_oldest_idle(self) -> AsyncExitStack | None:
        for bucket_key, bucket in list(self._idle.items()):
            if bucket:
                _, owned = bucket.pop(0)
                if not bucket:
                    self._idle.pop(bucket_key, None)
                return owned
        return None

    async def acquire(
        self,
        machines: ShellboxContext,
        runtime: MachineRuntimeSpec,
        requirements: EnvironmentRequirements,
        *,
        role: str,
    ) -> ShellboxEnv:
        workdir = requirements.working_directory or DEFAULT_MACHINE_WORKDIR
        key = digest((role, runtime, requirements))
        checked_out = await self._checkout_idle(key)
        if checked_out is None:
            machine, machine_owned, resettable = await self._create_fresh(machines, runtime, requirements)
        else:
            machine, machine_owned = checked_out
            resettable = True
        lease_owned = AsyncExitStack()
        env = ShellboxEnv(machine, digest((requirements, runtime)), self.notify, lease_owned, workdir, pooled=resettable)

        async def release() -> None:
            idle = self._idle.get(key)
            has_key_capacity = idle is None or len(idle) < self.max_idle_per_key
            if resettable and not env.poisoned and not self._closed and has_key_capacity:
                evicted = self._pop_oldest_idle() if self._idle_count() >= self.max_idle_total else None
                self._idle.setdefault(key, []).append((machine, machine_owned))
                if evicted is not None:
                    await close_resource(evicted.aclose, self.notify, timeout=self.cleanup_timeout)
            else:
                await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)

        lease_owned.push_async_callback(release)
        return env

    async def _note(self, message: str) -> None:
        if self.notify is not logging.warning:
            logging.warning(message)
        recorded = self.notify(Note(message))
        if inspect.isawaitable(recorded):
            await recorded

    async def _checkout_idle(self, key: str) -> tuple[Machine, AsyncExitStack] | None:
        idle = self._idle.get(key)
        while idle:
            candidate, candidate_owned = idle.pop()
            if not idle:
                self._idle.pop(key, None)
            try:
                resettable = await candidate.reset()
            except _RECOVERABLE_RESET_ERRORS as error:
                await self._note(f"Discarding pooled sandbox after reset failed: {describe_exception(error)}")
                await close_resource(candidate_owned.aclose, self.notify, timeout=self.cleanup_timeout)
                continue
            except BaseException:
                await close_resource(candidate_owned.aclose, self.notify, timeout=self.cleanup_timeout)
                raise
            if not resettable:
                await close_resource(candidate_owned.aclose, self.notify, timeout=self.cleanup_timeout)
                continue
            return candidate, candidate_owned
        return None

    async def _create_fresh(
        self, machines: ShellboxContext, runtime: MachineRuntimeSpec, requirements: EnvironmentRequirements
    ) -> tuple[Machine, AsyncExitStack, bool]:
        machine_owned = AsyncExitStack()
        try:
            machine = await machine_owned.enter_async_context(
                prepare_machine(requirements, (), machines, runtime, cleanup_timeout=self.cleanup_timeout)
            )
            resettable = await machine.reset()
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
        return machine, machine_owned, resettable

    async def close(self) -> None:
        self._closed = True
        entries = [entry for bucket in self._idle.values() for entry in bucket]
        self._idle.clear()
        for _, machine_owned in entries:
            await close_resource(machine_owned.aclose, self.notify, timeout=self.cleanup_timeout)
