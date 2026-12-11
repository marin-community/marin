# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import errno
import os
import posixpath
import shutil
from pathlib import Path, PurePosixPath
from typing import override

import pytest
from rolloutengine.models import MachineRuntimeSpec
from shellbox.machine import (
    Backend,
    Command,
    ExecutionRequirements,
    ExitReason,
    GuestPathError,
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
    def __init__(
        self,
        spec: MachineSpec,
        *,
        fail_cmd: bool = False,
        fail_reset_on: int | None = None,
        reset_error: BaseException | None = None,
        reset_gate: asyncio.Event | None = None,
        reset_started: asyncio.Event | None = None,
    ) -> None:
        self.spec = spec
        self.fail_cmd = fail_cmd
        self.fail_reset_on = fail_reset_on
        self.reset_error = reset_error
        self.reset_gate = reset_gate
        self.reset_started = reset_started
        self.resets = 0
        self.closed = False

    async def reset(self) -> None:
        self.resets += 1
        if self.fail_reset_on is not None and self.resets == self.fail_reset_on:
            if self.reset_started is not None:
                self.reset_started.set()
            if self.reset_gate is not None:
                await self.reset_gate.wait()
            raise self.reset_error or MachineTerminated("reset failed")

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


class LocalFsResettableMachine:
    """Resettable fake backed by a real temp filesystem mirroring Iris reset roots and symlink resolution."""

    def __init__(self, spec: MachineSpec, root: Path) -> None:
        self.spec = spec
        self.root = root
        self.resets = 0
        self.closed = False
        for directory in ("app", "workspace", "tests", "tmp", "usr/local/lib"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)

    def _host_path(self, guest_path: str) -> Path:
        normalized = posixpath.normpath(guest_path)
        return self.root / normalized.lstrip("/")

    def _resolve_guest(self, guest_path: str) -> str:
        # Resolve symlinks relative to the simulated container root without escaping ``self.root``.
        parts = PurePosixPath(posixpath.normpath(guest_path)).parts[1:]
        current = self.root
        for part in parts:
            candidate = current / part
            if candidate.is_symlink():
                target = os.readlink(candidate)
                if target.startswith("/"):
                    current = self.root / posixpath.normpath(target).lstrip("/")
                else:
                    current = (current / target).resolve()
            else:
                current = candidate
        rel = os.path.relpath(current, self.root)
        return "/" if rel == "." else "/" + rel.replace(os.sep, "/")

    async def reset(self) -> None:
        self.resets += 1
        if self.spec.workdir == "/":
            raise MachineTerminated("Cannot reset the filesystem root as a task workdir")
        for name in ("app", "workspace", "tests", "tmp"):
            root_dir = self.root / name
            if not root_dir.exists():
                root_dir.mkdir(parents=True, exist_ok=True)
                continue
            for entry in list(root_dir.iterdir()):
                if name == "tmp" and entry.name.startswith(".shellbox"):
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink(missing_ok=True)

    async def run(self, command: Command) -> Result:
        argv = command.argv
        if len(argv) >= 4 and argv[3] == "forge-resolve":
            lines: list[str] = []
            for guest in argv[4:]:
                host = self._host_path(guest)
                if host.is_symlink():
                    lines.append("SYMLINK")
                    continue
                resolved = self._resolve_guest(guest)
                lines.append(resolved)
            return Result(0, ("\n".join(lines) + "\n").encode(), b"", False, False, ExitReason.EXITED)
        cmd = argv[2] if len(argv) >= 3 else ""
        if cmd.startswith("ln -s "):
            _, _, spec = cmd.partition("ln -s ")
            target, link_path = spec.split()
            link = self._host_path(link_path)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target)
            return Result(0, b"", b"", False, False, ExitReason.EXITED)
        return Result(0, b"ok", b"", False, False, ExitReason.EXITED)

    async def upload(self, source: Path, target: str) -> None:
        resolved = self._resolve_guest(target)
        host = self.root / resolved.lstrip("/")
        host.parent.mkdir(parents=True, exist_ok=True)
        host.write_bytes(source.read_bytes())

    async def download(self, source: str, target: Path) -> None:
        resolved = self._resolve_guest(source)
        host = self.root / resolved.lstrip("/")
        if not host.exists():
            raise GuestPathError(errno.ENOENT, "No such file", source)
        target.write_bytes(host.read_bytes())

    async def close(self) -> None:
        self.closed = True


class LocalFsMachineFactory(MachineFactory):
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.created: list[LocalFsResettableMachine] = []

    @property
    @override
    def backend(self) -> Backend:
        return Backend.GVISOR

    @override
    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        pass

    @override
    async def create(self, spec: MachineSpec) -> Machine:
        root = self.tmp_path / f"machine-{len(self.created)}"
        machine = LocalFsResettableMachine(spec, root)
        self.created.append(machine)
        return machine


class FakeMachineFactory(MachineFactory):
    def __init__(
        self,
        *,
        fail_first_cmd: bool = False,
        fail_first_second_reset: bool = False,
        reset_error: BaseException | None = None,
        reset_gate: asyncio.Event | None = None,
        reset_started: asyncio.Event | None = None,
        create_gate: asyncio.Event | None = None,
    ) -> None:
        self.created: list[FakeResettableMachine] = []
        self.fail_first_cmd = fail_first_cmd
        self.fail_first_second_reset = fail_first_second_reset
        self.reset_error = reset_error
        self.reset_gate = reset_gate
        self.reset_started = reset_started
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
            reset_error=self.reset_error if first else None,
            reset_gate=self.reset_gate if first else None,
            reset_started=self.reset_started if first else None,
        )
        self.created.append(machine)
        return machine


def _clean_requirements(
    image: str = GRADER_BASE_IMAGE, setup: tuple[str, ...] = (), workdir: str = "/workspace"
) -> EnvironmentRequirements:
    return EnvironmentRequirements(
        capabilities=("shell", "filesystem"),
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=image,
        working_directory=workdir,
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

    env1 = await pool.acquire(factory, rt, reqs, role="author")
    assert len(factory.created) == 1
    assert factory.created[0].resets == 1
    await env1.close()
    assert not factory.created[0].closed

    env2 = await pool.acquire(factory, rt, reqs, role="author")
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

    env1 = await pool.acquire(factory, rt, reqs, role="author")
    with pytest.raises(Restart):
        await env1.run("echo hi", timeout=5.0)
    await env1.close()
    assert factory.created[0].closed

    env2 = await pool.acquire(factory, rt, reqs, role="author")
    assert len(factory.created) == 2
    await env2.write(PurePosixPath("/etc/app.conf"), b"leak")
    await env2.close()
    assert factory.created[1].closed

    env3 = await pool.acquire(factory, rt, reqs, role="author")
    assert len(factory.created) == 3
    await env3.close()
    await pool.close()
    assert factory.created[2].closed


@pytest.mark.parametrize("reset_error", [MachineTerminated("reset failed"), RuntimeError("disk full")])
async def test_pool_discards_failed_idle_reset_and_notifies(reset_error: BaseException) -> None:
    notes: list[Event[None]] = []
    factory = FakeMachineFactory(fail_first_second_reset=True, reset_error=reset_error)
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}), notify=notes.append)
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(factory, rt, reqs, role="author")
    await env1.close()

    env2 = await pool.acquire(factory, rt, reqs, role="author")
    assert len(factory.created) == 2
    assert factory.created[0].closed
    assert any(isinstance(event, Note) and "reset failed" in event.msg for event in notes)
    await env2.close()
    await pool.close()


async def test_pool_closes_idle_machine_when_checkout_reset_is_cancelled() -> None:
    reset_gate = asyncio.Event()
    reset_started = asyncio.Event()
    factory = FakeMachineFactory(fail_first_second_reset=True, reset_gate=reset_gate, reset_started=reset_started)
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(factory, rt, reqs, role="author")
    await env1.close()

    task = asyncio.create_task(pool.acquire(factory, rt, reqs, role="author"))
    await reset_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert factory.created[0].closed
    await pool.close()


async def test_pool_caps_idle_machines_per_key_and_globally_and_closes_after_shutdown() -> None:
    factory = FakeMachineFactory()
    pool = EnvMachinePool(
        cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}), max_idle_per_key=1, max_idle_total=2
    )
    reqs = _clean_requirements()
    rt = _runtime()

    env1, env2 = await asyncio.gather(
        pool.acquire(factory, rt, reqs, role="author"), pool.acquire(factory, rt, reqs, role="author")
    )
    assert len(factory.created) == 2
    await env1.close()
    await env2.close()
    assert not factory.created[0].closed
    assert factory.created[1].closed

    # Exceeding global idle cap evicts the oldest idle machine across roles.
    adv1 = await pool.acquire(factory, rt, reqs, role="adversary:a")
    await adv1.close()
    adv2 = await pool.acquire(factory, rt, reqs, role="adversary:b")
    await adv2.close()
    assert factory.created[0].closed
    assert not factory.created[2].closed and not factory.created[3].closed

    env3 = await pool.acquire(factory, rt, reqs, role="adversary:a")
    await pool.close()
    await env3.close()
    assert factory.created[2].closed
    assert factory.created[3].closed


async def test_pool_closes_late_machine_when_acquire_is_cancelled() -> None:
    gate = asyncio.Event()
    factory = FakeMachineFactory(create_gate=gate)
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    task = asyncio.create_task(pool.acquire(factory, rt, reqs, role="author"))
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


async def test_pool_isolation_blocks_symlink_escapes_and_preserved_tmp_writes(tmp_path: Path) -> None:
    factory = LocalFsMachineFactory(tmp_path)
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    # Normal write after run() stays unpoisoned, is reused, and reset clears prior bytes.
    env1 = await pool.acquire(factory, rt, reqs, role="author")
    await env1.run("echo ok", timeout=5.0)
    await env1.write(PurePosixPath("/workspace/draft.txt"), b"first")
    with pytest.raises(FileNotFoundError):
        await env1.read(PurePosixPath("/workspace/missing.txt"))
    await env1.close()
    assert len(factory.created) == 1 and not factory.created[0].closed

    env2 = await pool.acquire(factory, rt, reqs, role="author")
    assert len(factory.created) == 1
    with pytest.raises(FileNotFoundError):
        await env2.read(PurePosixPath("/workspace/draft.txt"))

    # Writing to /tmp/.shellbox* (preserved by Iris reset) poisons the machine so bytes do not survive to env3.
    await env2.write(PurePosixPath("/tmp/.shellbox-cache"), b"secret")
    await env2.close()
    assert factory.created[0].closed

    env3 = await pool.acquire(factory, rt, reqs, role="author")
    assert len(factory.created) == 2
    with pytest.raises(FileNotFoundError):
        await env3.read(PurePosixPath("/tmp/.shellbox-cache"))

    # Writing through a symlink under /workspace pointing outside reset roots poisons the machine.
    await env3.run("ln -s /usr/local/lib /workspace/link", timeout=5.0)
    await env3.write(PurePosixPath("/workspace/link/leak.py"), b"leaked = True")
    await env3.close()
    assert factory.created[1].closed

    env4 = await pool.acquire(factory, rt, reqs, role="author")
    assert len(factory.created) == 3
    with pytest.raises(FileNotFoundError):
        await env4.read(PurePosixPath("/usr/local/lib/leak.py"))
    await env4.close()
    await pool.close()
    assert factory.created[2].closed


@pytest.mark.parametrize("role", ["author", "adversary:adversary"])
@pytest.mark.parametrize("workdir", ["/", "/etc", "/tmp/.shellbox-work"])
async def test_environments_routes_non_resettable_workdirs_unpooled(role: str, workdir: str) -> None:
    factory = FakeMachineFactory()
    settings = lowering_settings(load_policy(DEFAULTS_DIR))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    envs = Environments({machine_backend(_clean_requirements()).value: factory}, settings, pool)

    env = await envs.create(_clean_requirements(workdir=workdir), role=role)
    await env.close()
    assert len(factory.created) == 1
    assert factory.created[0].resets == 0
    assert factory.created[0].closed
    await pool.close()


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
