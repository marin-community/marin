# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path, PurePosixPath
from typing import override

import pytest
from rolloutengine.models import MachineRuntimeSpec
from shellbox.machine import (
    Backend,
    Command,
    ExecutionRequirements,
    ExitReason,
    Machine,
    MachineFactory,
    MachineSpec,
    MachineTerminated,
    NetworkPolicy,
    Result,
)
from taskcompendium.models import CommandSemantics, EnvironmentRequirements
from taskcompendium.runtime.resources import inline_resource

from taskforge.effects.events import Event, Note
from taskforge.effects.issues import Restart
from taskforge.lowering import lowering_settings, machine_backend
from taskforge.policy import GRADER_BASE_IMAGE, load_policy
from taskforge.policy.defaults import DEFAULTS_DIR
from taskforge.resources.sandbox.pool import EnvMachinePool
from taskforge.wiring import Environments


class FakeResettableMachine:
    def __init__(self, spec: MachineSpec, *, fail_cmd: bool = False, fail_reset_on: int | None = None) -> None:
        self.spec = spec
        self.fail_cmd = fail_cmd
        self.fail_reset_on = fail_reset_on
        self.resets = 0
        self.closed = False

    async def reset(self) -> None:
        self.resets += 1
        if self.fail_reset_on is not None and self.resets == self.fail_reset_on:
            raise MachineTerminated("reset failed")

    async def run(self, command: Command) -> Result:
        if self.fail_cmd:
            raise MachineTerminated("sandbox died")
        return Result(
            exit_code=0,
            stdout=b"ok",
            stderr=b"",
            stdout_truncated=False,
            stderr_truncated=False,
            reason=ExitReason.EXITED,
        )

    async def upload(self, source: Path, target: str) -> None:
        pass

    async def download(self, source: str, target: Path) -> None:
        target.write_bytes(b"")

    async def close(self) -> None:
        self.closed = True


class FakeMachineFactory(MachineFactory):
    def __init__(
        self,
        *,
        fail_first_cmd: bool = False,
        fail_first_second_reset: bool = False,
        create_gate: asyncio.Event | None = None,
    ) -> None:
        self.created: list[FakeResettableMachine] = []
        self.fail_first_cmd = fail_first_cmd
        self.fail_first_second_reset = fail_first_second_reset
        self.create_gate = create_gate
        self.create_started = asyncio.Event()

    @property
    @override
    def backend(self) -> Backend:
        return Backend.GVISOR

    @override
    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        pass

    @override
    async def create(self, spec: MachineSpec) -> Machine:
        self.create_started.set()
        if self.create_gate is not None:
            await self.create_gate.wait()
        first = not self.created
        machine = FakeResettableMachine(
            spec,
            fail_cmd=self.fail_first_cmd and first,
            fail_reset_on=2 if (self.fail_first_second_reset and first) else None,
        )
        self.created.append(machine)
        return machine


def _clean_requirements(image: str = GRADER_BASE_IMAGE, setup: tuple[str, ...] = ()) -> EnvironmentRequirements:
    return EnvironmentRequirements(
        capabilities=("shell", "filesystem"),
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=image,
        working_directory="/workspace",
        setup_commands=setup,
    )


def _runtime() -> MachineRuntimeSpec:
    return MachineRuntimeSpec(
        backend=Backend.GVISOR.value,
        network=NetworkPolicy.DENY,
        cpus=1,
        memory_mb=4096,
        storage_mb=None,
        gpus=0,
        user=None,
        startup_timeout=300.0,
        cleanup_timeout=30.0,
    )


async def test_pool_resets_reused_machines_and_closes_them_on_shutdown() -> None:
    factory = FakeMachineFactory()
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(factory, rt, reqs)
    assert len(factory.created) == 1
    assert factory.created[0].resets == 1
    await env1.close()
    assert not factory.created[0].closed

    env2 = await pool.acquire(factory, rt, reqs)
    assert len(factory.created) == 1
    assert factory.created[0].resets == 2
    await env2.close()
    assert not factory.created[0].closed

    await pool.close()
    assert factory.created[0].closed


async def test_pool_discards_poisoned_machine_on_error_and_outside_reset_root_write() -> None:
    factory = FakeMachineFactory(fail_first_cmd=True)
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(factory, rt, reqs)
    with pytest.raises(Restart):
        await env1.run("echo hi", timeout=5.0)
    await env1.close()
    assert factory.created[0].closed

    env2 = await pool.acquire(factory, rt, reqs)
    assert len(factory.created) == 2
    await env2.write(PurePosixPath("/etc/app.conf"), b"leak")
    await env2.close()
    assert factory.created[1].closed

    env3 = await pool.acquire(factory, rt, reqs)
    assert len(factory.created) == 3
    await env3.close()
    await pool.close()
    assert factory.created[2].closed


async def test_pool_discards_failed_idle_reset_and_notifies() -> None:
    notes: list[Event[None]] = []
    factory = FakeMachineFactory(fail_first_second_reset=True)
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}), notify=notes.append)
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(factory, rt, reqs)
    await env1.close()

    env2 = await pool.acquire(factory, rt, reqs)
    assert len(factory.created) == 2
    assert factory.created[0].closed
    assert any(isinstance(event, Note) and "reset failed" in event.msg for event in notes)
    await env2.close()
    await pool.close()


async def test_pool_caps_idle_machines_and_closes_releases_after_close() -> None:
    factory = FakeMachineFactory()
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}), max_idle_per_key=1)
    reqs = _clean_requirements()
    rt = _runtime()

    env1, env2 = await asyncio.gather(pool.acquire(factory, rt, reqs), pool.acquire(factory, rt, reqs))
    assert len(factory.created) == 2
    await env1.close()
    await env2.close()
    assert not factory.created[0].closed
    assert factory.created[1].closed

    env3 = await pool.acquire(factory, rt, reqs)
    await pool.close()
    await env3.close()
    assert factory.created[0].closed


async def test_pool_closes_late_machine_when_acquire_is_cancelled() -> None:
    gate = asyncio.Event()
    factory = FakeMachineFactory(create_gate=gate)
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    task = asyncio.create_task(pool.acquire(factory, rt, reqs))
    await factory.create_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.set()
    for _ in range(20):
        if factory.created and factory.created[0].closed:
            break
        await asyncio.sleep(0)
    assert len(factory.created) == 1
    assert factory.created[0].closed


async def test_environments_pools_clean_grader_image_and_falls_back_otherwise() -> None:
    factory = FakeMachineFactory()
    settings = lowering_settings(load_policy(DEFAULTS_DIR))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    envs = Environments({machine_backend(_clean_requirements()).value: factory}, settings, pool)

    env1 = await envs.create(_clean_requirements(), role="author")
    await env1.close()
    env2 = await envs.create(_clean_requirements(), role="author")
    await env2.close()
    assert len(factory.created) == 1

    # Distinct roles do not share pooled containers.
    adv_env = await envs.create(_clean_requirements(), role="adversary:adversary")
    await adv_env.close()
    assert len(factory.created) == 2

    other_image = "docker.io/library/python@sha256:" + "0" * 64
    source_env = await envs.create(_clean_requirements(image=other_image), role="author")
    await source_env.close()
    assert len(factory.created) == 3
    assert factory.created[2].closed

    resourced_env = await envs.create(_clean_requirements(), (inline_resource("a.txt", b"x"),), role="author")
    await resourced_env.close()
    assert len(factory.created) == 4
    assert factory.created[3].closed

    await pool.close()
    assert factory.created[0].closed
    assert factory.created[1].closed
