# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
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

from taskforge.effects.issues import Restart
from taskforge.policy import GRADER_BASE_IMAGE
from taskforge.resources.sandbox.pool import EnvMachinePool


class FakeResettableMachine:
    def __init__(self, spec: MachineSpec, *, fail_cmd: bool = False) -> None:
        self.spec = spec
        self.fail_cmd = fail_cmd
        self.resets = 0
        self.closed = False

    async def reset(self) -> None:
        self.resets += 1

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
    def __init__(self, *, fail_first_cmd: bool = False) -> None:
        self.created: list[FakeResettableMachine] = []
        self.fail_first_cmd = fail_first_cmd

    @property
    @override
    def backend(self) -> Backend:
        return Backend.GVISOR

    @override
    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        pass

    @override
    async def create(self, spec: MachineSpec) -> Machine:
        machine = FakeResettableMachine(spec, fail_cmd=self.fail_first_cmd and not self.created)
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


async def test_pool_reuses_and_resets_clean_grader_image() -> None:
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


async def test_pool_discards_poisoned_machine_on_close() -> None:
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
    await env2.close()
    await pool.close()
    assert factory.created[1].closed


def test_pool_rejects_source_images_setup_and_resources() -> None:
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    rt = _runtime()
    assert pool.is_poolable(_clean_requirements(), rt, ())
    other_image = "docker.io/library/python@sha256:" + "0" * 64
    assert not pool.is_poolable(_clean_requirements(image=other_image), rt, ())
    assert not pool.is_poolable(_clean_requirements(setup=("pip install foo",)), rt, ())
    assert not pool.is_poolable(_clean_requirements(), rt, (inline_resource("a.txt", b"x"),))
