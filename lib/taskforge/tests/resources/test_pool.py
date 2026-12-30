# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import errno
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import override

import pytest
from shellbox.context import ShellboxContext
from shellbox.machine import (
    Backend,
    Command,
    CommandSemantics,
    ExitReason,
    GuestPathError,
    Machine,
    MachineSpec,
    MachineTerminated,
    MachineUnavailable,
    NetworkPolicy,
    Result,
)
from shellbox.requirements import MachineRuntimeSpec
from shellbox.task import MachineFactory
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.runtime.resources import inline_resource

from taskforge.effects.events import Event, Note
from taskforge.effects.issues import Hold, Restart
from taskforge.lowering import lowering_settings
from taskforge.policy import GRADER_BASE_IMAGE, load_policy
from taskforge.policy.defaults import DEFAULTS_DIR
from taskforge.resources.env import ShellboxEnvFactory
from taskforge.resources.sandbox.pool import EnvMachinePool
from taskforge.wiring import Environments


class FakeResettableMachine(Machine):
    def __init__(
        self,
        spec: MachineSpec,
        *,
        fail_cmd: bool = False,
        fail_reset_on: int | None = None,
        reset_error: BaseException | None = None,
        reset_gate: asyncio.Event | None = None,
        reset_started: asyncio.Event | None = None,
        resettable: bool = True,
    ) -> None:
        self.spec = spec
        self.fail_cmd = fail_cmd
        self.fail_reset_on = fail_reset_on
        self.reset_error = reset_error
        self.reset_gate = reset_gate
        self.reset_started = reset_started
        self.resettable = resettable
        self.resets = 0
        self.closed = False

    @override
    async def reset(self) -> bool:
        self.resets += 1
        if self.fail_reset_on is not None and self.resets == self.fail_reset_on:
            if self.reset_started is not None:
                self.reset_started.set()
            if self.reset_gate is not None:
                await self.reset_gate.wait()
            raise self.reset_error or MachineTerminated("reset failed")
        return self.resettable

    @override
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

    @override
    async def upload(self, source: Path, target: str) -> None:
        pass

    @override
    async def upload_files(self, files: Sequence[tuple[str, bytes]]) -> None:
        pass

    @override
    async def download(self, source: str, target: Path) -> None:
        target.write_bytes(b"")

    @override
    async def download_file(self, source: str, target: Path) -> None:
        target.write_bytes(b"")

    @override
    async def close(self) -> None:
        self.closed = True


class LocalFsResettableMachine(Machine):
    """Resettable fake backed by a real temp filesystem that executes the real resolver script."""

    def __init__(self, spec: MachineSpec, root: Path, *, has_python3: bool = True) -> None:
        self.spec = spec
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()
        self.root_prefix = str(self.root)
        self.has_python3 = has_python3
        self.resets = 0
        self.closed = False
        for directory in ("app", "workspace", "tests", "tmp", "usr/local/lib"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)

    def _raw_host_path(self, guest_path: str) -> str:
        # Preserve raw ``..`` segments so the OS and resolver traverse symlinks identically to production.
        return f"{self.root_prefix}/{guest_path.lstrip('/')}"

    def _to_guest_path(self, host_path: str) -> str:
        if host_path == self.root_prefix:
            return "/"
        if host_path.startswith(self.root_prefix + "/"):
            return host_path.removeprefix(self.root_prefix)
        return host_path

    @override
    async def reset(self) -> bool:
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
        return True

    @override
    async def run(self, command: Command) -> Result:
        argv = command.argv
        if len(argv) >= 3 and argv[0] == "python3" and argv[1] == "-c":
            if not self.has_python3:
                return Result(127, b"", b"python3: not found", False, False, ExitReason.EXITED)
            mapped = [self._raw_host_path(arg) if arg.startswith("/") else arg for arg in argv[3:]]
            proc = subprocess.run([sys.executable, "-c", argv[2], *mapped], capture_output=True, check=False)
            stdout = proc.stdout
            if proc.returncode == 0:
                resolved = json.loads(stdout.decode())
                stdout = (json.dumps([self._to_guest_path(p) for p in resolved]) + "\n").encode()
            return Result(proc.returncode, stdout, proc.stderr, False, False, ExitReason.EXITED)
        cmd = argv[2] if len(argv) >= 3 else ""
        if cmd.startswith("ln -s "):
            _, _, spec = cmd.partition("ln -s ")
            target, link_path = spec.split()
            mapped_target = self._raw_host_path(target) if target.startswith("/") else target
            link = Path(self._raw_host_path(link_path))
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(mapped_target)
            return Result(0, b"", b"", False, False, ExitReason.EXITED)
        return Result(0, b"ok", b"", False, False, ExitReason.EXITED)

    @override
    async def upload(self, source: Path, target: str) -> None:
        host = Path(self._raw_host_path(target))
        host.parent.mkdir(parents=True, exist_ok=True)
        host.write_bytes(source.read_bytes())

    @override
    async def upload_files(self, files: Sequence[tuple[str, bytes]]) -> None:
        for target, data in files:
            host = Path(self._raw_host_path(target))
            host.parent.mkdir(parents=True, exist_ok=True)
            host.write_bytes(data)

    @override
    async def download(self, source: str, target: Path) -> None:
        host = Path(self._raw_host_path(source))
        if not host.exists():
            raise GuestPathError(errno.ENOENT, "No such file", source)
        target.write_bytes(host.read_bytes())

    @override
    async def download_file(self, source: str, target: Path) -> None:
        await self.download(source, target)

    @override
    async def close(self) -> None:
        self.closed = True


class LocalFsMachineFactory(MachineFactory):
    def __init__(self, tmp_path: Path, *, has_python3: bool = True) -> None:
        self.tmp_path = tmp_path
        self.has_python3 = has_python3
        self.created: list[LocalFsResettableMachine] = []

    @property
    @override
    def backend(self) -> Backend:
        return Backend.IRIS

    @override
    def matches(self, spec: MachineSpec) -> bool:
        return True

    @override
    async def create(self, spec: MachineSpec) -> Machine:
        root = self.tmp_path / f"machine-{len(self.created)}"
        machine = LocalFsResettableMachine(spec, root, has_python3=self.has_python3)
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
        return Backend.IRIS

    @override
    def matches(self, spec: MachineSpec) -> bool:
        return True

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
        network=NetworkPolicy.DENY,
        cpus=1,
        memory_mb=4096,
        storage_mb=None,
        gpus=0,
        startup_timeout=300.0,
        cleanup_timeout=30.0,
    )


async def test_pool_resets_reused_machines_and_closes_them_on_shutdown() -> None:
    factory = FakeMachineFactory()
    machines = ShellboxContext((factory,))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 1
    assert factory.created[0].resets == 1
    await env1.close()
    assert not factory.created[0].closed

    env2 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 1
    assert factory.created[0].resets == 2
    await env2.close()
    assert not factory.created[0].closed

    await pool.close()
    assert factory.created[0].closed


async def test_pool_discards_poisoned_machine_on_error_and_outside_reset_root_write() -> None:
    factory = FakeMachineFactory(fail_first_cmd=True)
    machines = ShellboxContext((factory,))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(machines, rt, reqs, role="author")
    with pytest.raises(Restart):
        await env1.run("echo hi", timeout=5.0)
    await env1.close()
    assert factory.created[0].closed

    env2 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 2
    await env2.write(PurePosixPath("/etc/app.conf"), b"leak")
    await env2.close()
    assert factory.created[1].closed

    env3 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 3
    await env3.close()
    await pool.close()
    assert factory.created[2].closed


@pytest.mark.parametrize(
    "reset_error",
    [MachineTerminated("reset failed"), MachineUnavailable("controller lost"), TimeoutError("reset timed out")],
)
async def test_pool_discards_failed_idle_reset_and_notifies(reset_error: BaseException) -> None:
    notes: list[Event[None]] = []
    factory = FakeMachineFactory(fail_first_second_reset=True, reset_error=reset_error)
    machines = ShellboxContext((factory,))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}), notify=notes.append)
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(machines, rt, reqs, role="author")
    await env1.close()

    env2 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 2
    assert factory.created[0].closed
    assert any(isinstance(event, Note) and "reset failed" in event.msg for event in notes)
    await env2.close()
    await pool.close()


async def test_pool_propagates_unexpected_idle_reset_error_after_closing() -> None:
    bug = RuntimeError("unexpected reset bug")
    factory = FakeMachineFactory(fail_first_second_reset=True, reset_error=bug)
    machines = ShellboxContext((factory,))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(machines, rt, reqs, role="author")
    await env1.close()

    with pytest.raises(RuntimeError) as caught:
        await pool.acquire(machines, rt, reqs, role="author")
    assert caught.value is bug
    assert len(factory.created) == 1
    assert factory.created[0].closed
    await pool.close()


async def test_pool_closes_idle_machine_when_checkout_reset_is_cancelled() -> None:
    reset_gate = asyncio.Event()
    reset_started = asyncio.Event()
    factory = FakeMachineFactory(fail_first_second_reset=True, reset_gate=reset_gate, reset_started=reset_started)
    machines = ShellboxContext((factory,))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    env1 = await pool.acquire(machines, rt, reqs, role="author")
    await env1.close()

    task = asyncio.create_task(pool.acquire(machines, rt, reqs, role="author"))
    await reset_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert factory.created[0].closed
    await pool.close()


async def test_pool_caps_idle_machines_per_key_and_globally_and_closes_after_shutdown() -> None:
    factory = FakeMachineFactory()
    machines = ShellboxContext((factory,))
    pool = EnvMachinePool(
        cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}), max_idle_per_key=1, max_idle_total=2
    )
    reqs = _clean_requirements()
    rt = _runtime()

    env1, env2 = await asyncio.gather(
        pool.acquire(machines, rt, reqs, role="author"), pool.acquire(machines, rt, reqs, role="author")
    )
    assert len(factory.created) == 2
    await env1.close()
    await env2.close()
    assert not factory.created[0].closed
    assert factory.created[1].closed

    # Exceeding global idle cap evicts the oldest idle machine across roles.
    adv1 = await pool.acquire(machines, rt, reqs, role="adversary:a")
    await adv1.close()
    adv2 = await pool.acquire(machines, rt, reqs, role="adversary:b")
    await adv2.close()
    assert factory.created[0].closed
    assert not factory.created[2].closed and not factory.created[3].closed

    env3 = await pool.acquire(machines, rt, reqs, role="adversary:a")
    await pool.close()
    await env3.close()
    assert factory.created[2].closed
    assert factory.created[3].closed


async def test_pool_closes_late_machine_when_acquire_is_cancelled() -> None:
    gate = asyncio.Event()
    factory = FakeMachineFactory(create_gate=gate)
    machines = ShellboxContext((factory,))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    task = asyncio.create_task(pool.acquire(machines, rt, reqs, role="author"))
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
    machines = ShellboxContext((factory,))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    reqs = _clean_requirements()
    rt = _runtime()

    # Normal write after run() stays unpoisoned, is reused, and reset clears prior bytes.
    env1 = await pool.acquire(machines, rt, reqs, role="author")
    await env1.run("echo ok", timeout=5.0)
    await env1.write(PurePosixPath("/workspace/draft.txt"), b"first")
    with pytest.raises(FileNotFoundError):
        await env1.read(PurePosixPath("/workspace/missing.txt"))
    await env1.close()
    assert len(factory.created) == 1 and not factory.created[0].closed

    env2 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 1
    with pytest.raises(FileNotFoundError):
        await env2.read(PurePosixPath("/workspace/draft.txt"))

    # Writing to /tmp/.shellbox* (preserved by Iris reset) poisons the machine so bytes do not survive to env3.
    await env2.write(PurePosixPath("/tmp/.shellbox-cache"), b"secret")
    await env2.close()
    assert factory.created[0].closed

    env3 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 2
    with pytest.raises(FileNotFoundError):
        await env3.read(PurePosixPath("/tmp/.shellbox-cache"))

    # Writing through a symlink under /workspace pointing outside reset roots poisons the machine.
    await env3.run("ln -s /usr/local/lib /workspace/link", timeout=5.0)
    await env3.write(PurePosixPath("/workspace/link/leak.py"), b"leaked = True")
    await env3.close()
    assert factory.created[1].closed

    env4 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 3
    with pytest.raises(FileNotFoundError):
        await env4.read(PurePosixPath("/usr/local/lib/leak.py"))

    # Traversing ``..`` through a symlink (/workspace/link/../pollution.py -> /usr/local/pollution.py) poisons.
    await env4.run("ln -s /usr/local/lib /workspace/link", timeout=5.0)
    await env4.write(PurePosixPath("/workspace/link/../pollution.py"), b"polluted = True")
    await env4.close()
    assert factory.created[2].closed

    env5 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 4
    with pytest.raises(FileNotFoundError):
        await env5.read(PurePosixPath("/usr/local/pollution.py"))

    # Writing a nonexistent /tmp/.shellbox* file through a symlink to /tmp poisons the machine.
    await env5.run("ln -s /tmp /workspace/tmplink", timeout=5.0)
    await env5.write(PurePosixPath("/workspace/tmplink/.shellbox-cache"), b"persisted")
    await env5.close()
    assert factory.created[3].closed

    env6 = await pool.acquire(machines, rt, reqs, role="author")
    assert len(factory.created) == 5
    with pytest.raises(FileNotFoundError):
        await env6.read(PurePosixPath("/tmp/.shellbox-cache"))

    # A symlink loop along the path fails closed and poisons the machine.
    await env6.run("ln -s /workspace/b /workspace/a", timeout=5.0)
    await env6.run("ln -s /workspace/a /workspace/b", timeout=5.0)
    with pytest.raises(Hold):
        await env6.write(PurePosixPath("/workspace/a/sub.txt"), b"loop")
    await env6.close()
    assert factory.created[4].closed

    await pool.close()


async def test_unpooled_shellbox_env_writes_without_python3_helper(tmp_path: Path) -> None:
    factory = LocalFsMachineFactory(tmp_path, has_python3=False)
    env = await ShellboxEnvFactory(ShellboxContext((factory,)), _runtime(), 30.0, lambda _: None).create(
        _clean_requirements(), role="author"
    )
    try:
        await env.run("echo ok", timeout=5.0)
        await env.write(PurePosixPath("/workspace/draft.txt"), b"ok")
        assert await env.read(PurePosixPath("/workspace/draft.txt")) == b"ok"
    finally:
        await env.close()
    assert factory.created[0].closed


@pytest.mark.parametrize("role", ["author", "adversary:adversary"])
@pytest.mark.parametrize("workdir", ["/", "/etc", "/tmp/.shellbox-work"])
async def test_environments_routes_non_resettable_workdirs_unpooled(role: str, workdir: str) -> None:
    factory = FakeMachineFactory()
    settings = lowering_settings(load_policy(DEFAULTS_DIR))
    pool = EnvMachinePool(cleanup_timeout=30.0, poolable_images=frozenset({GRADER_BASE_IMAGE}))
    envs = Environments(ShellboxContext((factory,)), settings, pool)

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
    envs = Environments(ShellboxContext((factory,)), settings, pool)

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
