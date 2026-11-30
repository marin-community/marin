# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import errno
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import override

import pytest
from rigging.timing import ExponentialBackoff
from rolloutengine.test_support import machine_runtime
from shellbox.backends.iris import machine as iris_backend
from shellbox.machine import (
    Command,
    CommandOutcomeUnknown,
    ExecSetupFailed,
    ExitReason,
    GuestHelperFailed,
    GuestPathError,
    Machine,
    MachineCancelled,
    MachineOutputLimitExceeded,
    MachineResourceExhausted,
    MachineTerminated,
    MachineUnavailable,
    PackageSpec,
    Result,
)
from shellsim import SimulationError
from taskcompendium.models import CommandSemantics, EnvironmentRequirements

from taskforge.effects.events import Event, Retrying
from taskforge.effects.issues import Hold, OutputBudgetExhausted, Restart, Transient
from taskforge.lowering import shellsim_factory
from taskforge.resources import env as env_module
from taskforge.resources.env import (
    CommandResult,
    Env,
    ReadFile,
    RunCommand,
    ShellboxEnv,
    ShellboxEnvFactory,
    WriteFile,
    WriteFiles,
    read_file,
    run_command,
    write_file,
    write_files,
)
from taskforge.test_support import FakeCommand, FakeEnv, Fault, Injection, LocalController, local_iris_machine

COMMAND = "printf changed > /workspace/output; printf hello; printf err >&2; exit 7"
OUTPUT = PurePosixPath("/workspace/output")
VALUE = CommandResult(7, "hello", "err", 0.1, False)
FILES = tuple((PurePosixPath(f"dir/f{i}.txt"), f"payload {i}\n".encode()) for i in range(4))


class _MemoryMachine(Machine):
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.closed = False
        self.failure: Exception | None = None
        self.calls = 0

    @override
    async def run(self, command: Command) -> Result:
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        if self.closed:
            raise MachineTerminated("closed")
        self.files[str(OUTPUT)] = b"changed"
        return Result(7, b"hello", b"err", False, False, ExitReason.EXITED)

    @override
    async def upload(self, source: Path, target: str) -> None:
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        self.files[target] = source.read_bytes()

    @override
    async def download(self, source: str, target: Path) -> None:
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        target.write_bytes(self.files[source])

    @override
    async def close(self) -> None:
        self.closed = True


def _noop(_event: Event[None]) -> None:
    return None


@pytest.fixture(params=["fake", "shellbox-memory", "shellsim"])
async def create_env(request: pytest.FixtureRequest) -> AsyncIterator[Callable[[], Awaitable[Env]]]:
    envs: list[Env] = []

    async def create() -> Env:
        if request.param == "fake":
            env: Env = FakeEnv("test-image", {COMMAND: FakeCommand(VALUE, {OUTPUT: b"changed"})}, _noop)
        elif request.param == "shellbox-memory":
            machine = _MemoryMachine()
            owned = AsyncExitStack()
            owned.push_async_callback(machine.close)
            env = ShellboxEnv(machine, "test-image", _noop, owned)
        else:
            reqs = EnvironmentRequirements(
                command_semantics=CommandSemantics.SHELL_SIMULATOR, package_spec=PackageSpec()
            )
            env = await ShellboxEnvFactory(shellsim_factory(), machine_runtime(backend="shellsim"), 5, _noop).create(
                reqs
            )
        envs.append(env)
        return env

    yield create
    for env in envs:
        await env.close()


def _iris_env(tmp_path: Path, controller: LocalController, workdir: str | None = None) -> ShellboxEnv:
    return ShellboxEnv(
        local_iris_machine(tmp_path, controller), "image", _noop, AsyncExitStack(), workdir or "/workspace"
    )


def _injected(names: Sequence[str]) -> list[Injection]:
    return [(s, Fault(f), r == "ran") for s, f, r in (name.split(":") for name in names)]


async def test_environment_writes_reads_ranges_and_fingerprints_history(
    create_env: Callable[[], Awaitable[Env]],
) -> None:
    env = await create_env()
    initial = env.fingerprint()
    path = PurePosixPath("/workspace/binary")
    await env.write(path, b"\x00\xff\nquoted ' bytes")
    after_write = env.fingerprint()
    assert after_write != initial and await env.read(path) == b"\x00\xff\nquoted ' bytes"
    await env.write(OUTPUT, b"0123456789")
    assert await read_file(ReadFile(OUTPUT, offset=3, limit=4), env, notify=_noop) == b"3456"
    assert await read_file(ReadFile(OUTPUT, limit=0), env, notify=_noop) == b""
    result = await env.run(COMMAND, timeout=5)
    assert (result.exit_code, result.stdout, result.stderr) == (7, "hello", "err")
    assert await env.read(OUTPUT) == b"changed" and env.fingerprint() != after_write
    await env.close()
    with pytest.raises(Restart):
        await env.run(COMMAND, timeout=5)


@pytest.mark.parametrize(
    "failure,decision",
    [
        (MachineTerminated("gone"), Restart),
        (MachineOutputLimitExceeded("output_limit_exceeded"), OutputBudgetExhausted),
        (MachineCancelled("terminated"), Transient),
        (MachineResourceExhausted("OOMKilled"), Hold),
        (TimeoutError("busy"), Transient),
        (MachineUnavailable("shutting down"), Transient),
        (CommandOutcomeUnknown("reply lost"), Restart),
    ],
)
async def test_shellbox_failure_classification(failure: RuntimeError | TimeoutError, decision: type[Exception]) -> None:
    machine = _MemoryMachine()
    machine.failure = failure
    env = ShellboxEnv(machine, "image", _noop, AsyncExitStack())
    before = env.fingerprint()
    with pytest.raises(decision):
        await env.run(COMMAND, timeout=5)
    assert env.fingerprint() == before


async def test_shellbox_path_normalization_relative_paths_and_host_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = _MemoryMachine()
    env = ShellboxEnv(machine, "image", _noop, AsyncExitStack(), "/custom/work")
    await env.write(PurePosixPath("notes.py"), b"notes")
    assert machine.files == {"/custom/work/notes.py": b"notes"} and await env.read(PurePosixPath("notes.py")) == b"notes"

    for code in (errno.ENOENT, errno.EISDIR, errno.ELOOP):
        for simulated in (False, True):
            machine.failure = (
                SimulationError(f"{os.strerror(code)}: /remote")
                if simulated
                else GuestPathError(code, os.strerror(code), "/remote")
            )
            with pytest.raises(type(OSError(code, os.strerror(code)))) as caught:
                await read_file(ReadFile(OUTPUT), env, notify=_noop)
            assert caught.value.filename == str(OUTPUT)

    machine.failure = ExecSetupFailed("handshake refused")
    machine.calls = 0
    with pytest.raises(Restart, match="exhausted its retry budget"):
        await run_command(RunCommand(COMMAND, 5), env, notify=_noop)
    assert machine.calls == 3

    machine.failure = None
    monkeypatch.setattr(
        Path, "write_bytes", lambda self, _d: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full", str(self)))
    )
    with pytest.raises(Hold, match="full"):
        await write_file(WriteFile(OUTPUT, b"data"), env, notify=_noop)

    @asynccontextmanager
    async def failed_start(*_a: object, **_kw: object) -> AsyncIterator[Machine]:
        raise ExecSetupFailed("handshake refused")
        yield _MemoryMachine()

    monkeypatch.setattr(env_module, "prepare_machine", failed_start)
    factory = ShellboxEnvFactory(shellsim_factory(), machine_runtime(backend="shellsim"), 5, _noop)
    with pytest.raises(Transient):
        await factory.create(EnvironmentRequirements(command_semantics=CommandSemantics.SHELL_SIMULATOR))


@pytest.mark.parametrize(
    "faults,outcome",
    [
        (("command:lose-reply:ran",), "restart"),
        (("command:setup-failed:ran",), "restart"),
        (("cleanup:lose-reply:ran",), "result"),
        (("command:connect-refused:unsent",), "retried"),
        (("command:admission-refused:unsent",), "admitted"),
    ],
)
async def test_iris_command_faults_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, faults: tuple[str, ...], outcome: str
) -> None:
    monkeypatch.setattr(iris_backend, "EXEC_SHED_BACKOFF", ExponentialBackoff(initial=0.001, maximum=0.001))
    controller = LocalController(_injected(faults))
    events: list[Event[None]] = []
    cmd = RunCommand(f"echo ran >> {tmp_path / 'counter'}; printf done; printf oops >&2", 5)
    if outcome == "restart":
        with pytest.raises(Restart, match="outcome unknown"):
            await run_command(cmd, _iris_env(tmp_path, controller), notify=events.append)
    else:
        res = await run_command(cmd, _iris_env(tmp_path, controller), notify=events.append)
        assert (res.exit_code, res.stdout, res.stderr) == (0, "done", "oops")
    assert len((tmp_path / "counter").read_text().splitlines()) == 1
    assert sum(isinstance(e, Retrying) for e in events) == (outcome == "retried")


async def test_iris_timeout_helper_failures_and_safe_write_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(iris_backend, "EXEC_SHED_BACKOFF", ExponentialBackoff(initial=0.001, maximum=0.001))
    env = _iris_env(tmp_path, LocalController())
    slow = await env.run("printf partial; sleep 30", timeout=0.2)
    assert (slow.exit_code, slow.stdout) == (124, "partial")

    broken = _iris_env(tmp_path, LocalController(prelude="wc() { echo 'wc: not found' >&2; return 127; }; "))
    with pytest.raises(Hold, match="wc: not found") as caught:
        await run_command(RunCommand("printf ok", 5), broken, notify=_noop)
    assert isinstance(caught.value.__cause__, GuestHelperFailed)

    for op, fault, resent in (
        ("write", "append:setup-failed-late:ran", False),
        ("hydrate-4", "append:setup-failed-late:ran", True),
        ("write", "append:connect-refused:unsent", True),
    ):
        root = tmp_path / f"{op}-{resent}"
        root.mkdir()
        ctrl = LocalController(_injected([fault]))
        sandbox = _iris_env(root, ctrl, str(root))
        action: Awaitable[object] = (
            write_files(WriteFiles(FILES), sandbox, notify=_noop)
            if op == "hydrate-4"
            else write_file(WriteFile(*FILES[0]), sandbox, notify=_noop)
        )
        try:
            if not resent:
                with pytest.raises(Restart):
                    await action
            else:
                await action
        finally:
            for script in ctrl.scripts:
                for archive in re.findall(r"/tmp/forge-hydration-\w+\.tar", script):
                    Path(archive).unlink(missing_ok=True)
