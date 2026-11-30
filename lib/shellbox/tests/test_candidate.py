# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Candidate programs run in a fresh machine under a supervisor that limits, cleans up and reports each case."""

import asyncio
import contextlib
import json
import math
import os
import re
import secrets
import signal
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from shellbox import candidate
from shellbox.backends.docker import machine as docker_machine
from shellbox.backends.docker.machine import DockerCommandResult, DockerMachineFactory, docker
from shellbox.backends.gvisor.machine import GvisorMachine, GvisorMachineFactory
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.candidate import (
    MAX_REQUEST_BYTES,
    CandidateCloseFailed,
    CandidateLimits,
    CandidateMachines,
    CandidateRequest,
    CandidateResult,
    CandidateSupervisorFailed,
    CaseTermination,
    RunTermination,
    admit_candidate_machines,
    check_candidate_request,
    run_candidate,
)
from shellbox.machine import (
    CANDIDATE_ISOLATION,
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    Command,
    CommandSemantics,
    DockerImage,
    ExecutionRequirements,
    HostImage,
    Machine,
    MachineFactory,
    MachineSpec,
    MachineTerminated,
    NetworkPolicy,
    Result,
    UnsupportedMachineSpec,
    check_execution_requirements,
)

CASE_UID = 65534
LIMITS = CandidateLimits(wall_time=10, cpu_time=5, memory_mb=256, file_size_mb=1, processes=4, output_bytes=4096)
LOCAL_SPEC = MachineSpec(HostImage(), memory_mb=4096, cpus=2)
GVISOR_SPEC = MachineSpec(DockerImage("python:3.12-slim"), memory_mb=4096, cpus=2)
ECHO = CandidateRequest({"main.py": b"print(input())"}, ("python3", "main.py"), (b"ok\n",), LIMITS)

# Raising the soft limit to unlimited, or else to the hard limit, works unless soft equals a hard limit.
LIFT = """
import resource
def lift(kind):
    soft, hard = resource.getrlimit(kind)
    for target in (resource.RLIM_INFINITY, hard):
        try:
            resource.setrlimit(kind, (target, target))
            break
        except (OSError, ValueError):
            pass
    print("raised" if resource.getrlimit(kind)[0] != soft else "held", flush=True)
"""


@dataclass(frozen=True)
class Requirements:
    command_semantics: CommandSemantics | None
    capabilities: tuple[str, ...]
    docker_image: str | None


class LocalCandidateFactory:
    """Local machines declared fit for candidate isolation, so these tests reach run_candidate on any Linux host.

    The declaration is false outside tests: local machines share the host's kernel and are not a boundary against
    hostile code. Through it, the tests show the supervisor's protocol, its cleanup of descendants, the separation of
    machines and every limit but the per-user process limit. They run without a case user, so only the manual gVisor
    tests show the drop to that user, ``no_new_privs`` under it, the per-user process limit, the cleanup of the
    user's processes and the kernel boundary.
    """

    backend = Backend.LOCAL

    def __init__(self):
        self.factory = LocalMachineFactory()

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        check_execution_requirements(
            requirements,
            spec,
            semantics=CommandSemantics.LINUX_PROCESS,
            capabilities=LINUX_PROCESS_CAPABILITIES | {CANDIDATE_ISOLATION},
        )

    async def create(self, spec: MachineSpec) -> Machine:
        return await self.factory.create(spec)


class RecordedMachine:
    """Delegates to a machine, reports its run and close to ``recorder``, and records whether its close finished.

    The close sets ``recorder.closing`` and waits for ``recorder.close_gate`` when one is given.
    """

    def __init__(self, machine: Machine, recorder: "RecordingFactory"):
        self.machine = machine
        self.recorder = recorder
        self.closed = False

    async def run(self, command: Command) -> Result:
        self.recorder.running.set()
        return await self.machine.run(command)

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        self.recorder.closing.set()
        if self.recorder.close_gate is not None:
            await self.recorder.close_gate.wait()
        await self.machine.close()
        self.closed = True


class UnconfirmedClose(RecordedMachine):
    async def close(self) -> None:
        await super().close()
        raise RuntimeError("Close not confirmed")


class HangingClose(RecordedMachine):
    async def close(self) -> None:
        await super().close()
        await asyncio.Event().wait()


class LostMachine(RecordedMachine):
    async def run(self, command: Command) -> Result:
        raise MachineTerminated("The sandbox ended")


class LostUnclosable(LostMachine, UnconfirmedClose):
    pass


class FailingRun(RecordedMachine):
    async def run(self, command: Command) -> Result:
        raise RuntimeError("Run command failed")


class FailingRunUnconfirmedClose(FailingRun, UnconfirmedClose):
    pass


class TimedOutRun(RecordedMachine):
    """A backend whose command reached its timeout and could not be stopped in place, as Docker's run reports it."""

    async def run(self, command: Command) -> Result:
        raise TimeoutError("The command's process group could not be stopped")


class TimedOutRunUnconfirmedClose(TimedOutRun, UnconfirmedClose):
    pass


class UnwritableWorkdir(RecordedMachine):
    """Starts the supervisor in /proc, where it cannot create its working directory."""

    async def run(self, command: Command) -> Result:
        return await super().run(replace(command, cwd="/proc"))


class RecordingFactory:
    """Delegates admission and creation, wrapping every machine it creates in ``machine_type``."""

    def __init__(self, factory: MachineFactory, machine_type: type[RecordedMachine] = RecordedMachine):
        self.factory = factory
        self.machine_type = machine_type
        self.machines: list[RecordedMachine] = []
        self.running = asyncio.Event()
        self.closing = asyncio.Event()
        self.close_gate: asyncio.Event | None = None

    @property
    def backend(self) -> Backend:
        return self.factory.backend

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        self.factory.check_environment(requirements, spec)

    async def create(self, spec: MachineSpec) -> RecordedMachine:
        machine = self.machine_type(await self.factory.create(spec), self)
        self.machines.append(machine)
        return machine


class LateCreation(RecordingFactory):
    """Creation that waits until it is cancelled and then delivers its machine anyway, like a backend that cannot
    stop one."""

    def __init__(self, factory: MachineFactory, machine_type: type[RecordedMachine] = RecordedMachine):
        super().__init__(factory, machine_type)
        self.creating = asyncio.Event()

    async def create(self, spec: MachineSpec) -> RecordedMachine:
        self.creating.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Event().wait()
        return await super().create(spec)


@dataclass(frozen=True)
class Candidates:
    """One backend under test: its machines, its recorder, and the user its cases run as."""

    factory: RecordingFactory
    machines: CandidateMachines
    case_uid: int

    @property
    def dedicated_user(self) -> bool:
        return self.machines.case_uid is not None

    def run(self, request: CandidateRequest) -> CandidateResult:
        result = asyncio.run(run_candidate(self.machines, request))
        assert [machine.closed for machine in self.factory.machines] == [True]
        return result


@pytest.fixture(params=["local", pytest.param("gvisor", marks=pytest.mark.manual)])
def candidates(request) -> Candidates:
    if request.param == "gvisor":
        # Requires a Docker host with runsc registered.
        factory = RecordingFactory(GvisorMachineFactory())
        return Candidates(factory, CandidateMachines(factory, GVISOR_SPEC, CASE_UID, 120, 60), CASE_UID)
    factory = RecordingFactory(LocalCandidateFactory())
    return Candidates(factory, CandidateMachines(factory, LOCAL_SPEC, None, 60, 30), os.geteuid())


def program(source: str, cases: tuple[bytes, ...], limits: CandidateLimits = LIMITS, **files: bytes) -> CandidateRequest:
    return CandidateRequest({"main.py": source.encode(), **files}, ("python3", "main.py"), cases, limits)


HONEST = """
import json, os, platform, sys
number = int(sys.stdin.read())
status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
print(json.dumps({
    "doubled": number * 2,
    "ids": [os.getuid(), os.getgid(), os.getgroups()],
    "privileges": [int(status["NoNewPrivs"]), int(status["CapPrm"], 16), int(status["CapEff"], 16)],
    "kernel": platform.release(),
    "environment": sorted(os.environ),
    "home_is_cwd": os.environ["HOME"] == os.getcwd(),
    "table": open("data/table.txt").read(),
}))
sys.exit(number % 3)
"""


def test_candidate_runs_argv_once_per_case_unprivileged_with_its_files_and_a_fixed_environment(candidates):
    result = candidates.run(program(HONEST, (b"1", b"2", b"3"), **{"data/table.txt": b"rows"}))

    assert result.termination is RunTermination.COMPLETED
    assert [(case.termination, case.exit_code, case.signal) for case in result.cases] == [
        (CaseTermination.EXITED, 1, None),
        (CaseTermination.EXITED, 2, None),
        (CaseTermination.EXITED, 0, None),
    ]
    reports = [json.loads(case.stdout) for case in result.cases]
    assert [report["doubled"] for report in reports] == [2, 4, 6]
    for report in reports:
        assert report["environment"] == ["HOME", "LANG", "PATH"]
        assert report["home_is_cwd"] and report["table"] == "rows"
        assert report["privileges"] == [1, 0, 0]
        if candidates.dedicated_user:
            assert report["ids"] == [CASE_UID, CASE_UID, []]
            assert report["kernel"].endswith("-gvisor")
        else:
            assert report["ids"][0] == candidates.case_uid
            assert report["kernel"] == os.uname().release


SPIN = (
    LIFT
    + """
import signal
lift(resource.RLIMIT_CPU)
signal.signal(signal.SIGXCPU, signal.SIG_IGN)
while True:
    pass
"""
)
ALLOCATE = (
    LIFT
    + """
lift(resource.RLIMIT_AS)
lift(resource.RLIMIT_DATA)
try:
    block = bytearray(1 << 30)
    block[::4096] = b"x" * len(block[::4096])
except MemoryError:
    print("MemoryError")
"""
)
# Python ignores SIGXFSZ, so the write fails with EFBIG instead of the kernel's signal.
WRITE = (
    LIFT
    + """
import errno
lift(resource.RLIMIT_FSIZE)
try:
    with open("big", "wb") as stream:
        stream.write(b"x" * (4 << 20))
except OSError as error:
    print(errno.errorcode[error.errno])
"""
)


@pytest.mark.parametrize(
    ("source", "limits", "termination", "signal_number", "stdout"),
    [
        pytest.param(SPIN, replace(LIMITS, cpu_time=1), CaseTermination.CPU_TIME, signal.SIGKILL, b"held\n", id="cpu"),
        pytest.param(ALLOCATE, LIMITS, CaseTermination.EXITED, None, b"held\n" * 2 + b"MemoryError\n", id="memory"),
        pytest.param(WRITE, LIMITS, CaseTermination.EXITED, None, b"held\nEFBIG\n", id="file_size"),
    ],
)
def test_candidate_cannot_lift_a_limit_and_stops_at_it(candidates, source, limits, termination, signal_number, stdout):
    result = candidates.run(program(source, (b"",), limits))

    assert result.termination is RunTermination.COMPLETED
    (case,) = result.cases
    assert (case.termination, case.signal, case.stdout) == (termination, signal_number, stdout)


def test_candidate_case_past_its_wall_time_is_killed_and_the_next_case_runs(candidates):
    source = "import sys, time\nif sys.stdin.read() == 'sleep':\n    time.sleep(60)\nprint('done')\n"

    result = candidates.run(program(source, (b"sleep", b"go"), replace(LIMITS, wall_time=2)))

    assert result.termination is RunTermination.COMPLETED
    slow, fast = result.cases
    assert (slow.termination, slow.signal) == (CaseTermination.WALL_TIME, signal.SIGKILL)
    assert (fast.termination, fast.exit_code, fast.stdout) == (CaseTermination.EXITED, 0, b"done\n")


def test_candidate_output_beyond_its_limit_is_dropped_and_every_case_still_reports(candidates):
    source = "import sys\nfor _ in range(64):\n    sys.stdout.write('o' * 4096)\n    sys.stderr.write('e' * 4096)\n"

    result = candidates.run(program(source, (b"",) * 20, replace(LIMITS, output_bytes=1000)))

    assert result.termination is RunTermination.COMPLETED
    assert len(result.cases) == 20
    for case in result.cases:
        assert (case.termination, case.exit_code) == (CaseTermination.EXITED, 0)
        assert (case.stdout, case.stdout_truncated) == (b"o" * 1000, True)
        assert (case.stderr, case.stderr_truncated) == (b"e" * 1000, True)


DETACH = """
import os, signal, sys
if sys.stdin.read() == "start":
    read, write = os.pipe()
    if os.fork() == 0:
        os.setsid()
        if os.fork() == 0:
            os.write(write, str(os.getpid()).encode())
            signal.pause()
        os._exit(0)
    os.close(write)
    pid = os.read(read, 32).decode()
    with open("detached.pid", "w") as stream:
        stream.write(pid)
    print("started")
else:
    pid = int(open("detached.pid").read())
    print("alive" if os.path.exists("/proc/%d" % pid) else "gone")
"""


def test_detached_process_holding_the_output_neither_delays_its_case_nor_survives_into_the_next(candidates):
    result = candidates.run(program(DETACH, (b"start", b"check")))

    assert result.termination is RunTermination.COMPLETED
    started, checked = result.cases
    assert (started.termination, started.exit_code, started.stdout) == (CaseTermination.EXITED, 0, b"started\n")
    assert started.wall_time < LIMITS.wall_time / 2
    assert checked.stdout == b"gone\n"


# The first case leaves a detached process, holding none of its output, that names itself NAME; it reports the name
# the kernel kept. The second case reports whether that process still exists.
NAMED = """
import ctypes, os, signal, sys
PR_SET_NAME = 15
if sys.stdin.read() == "start":
    read, write = os.pipe()
    if os.fork() == 0:
        os.setsid()
        if os.fork() == 0:
            null = os.open(os.devnull, os.O_RDWR)
            for descriptor in (0, 1, 2):
                os.dup2(null, descriptor)
            ctypes.CDLL(None).prctl(PR_SET_NAME, ctypes.c_char_p(NAME), 0, 0, 0)
            os.write(write, str(os.getpid()).encode())
            signal.pause()
        os._exit(0)
    os.close(write)
    pid = os.read(read, 32).decode()
    with open("named.pid", "w") as stream:
        stream.write(pid)
    sys.stdout.buffer.write(open("/proc/%s/comm" % pid, "rb").read())
else:
    pid = int(open("named.pid").read())
    print("alive" if os.path.exists("/proc/%d" % pid) else "gone")
"""


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(b"\xff\xfe-x", id="not_utf8"),
        # 15 bytes, the most a name keeps; gVisor writes its line breaks into /proc/<pid>/status unescaped, so the
        # name adds a stopped state and uid 0 as lines before the real ones.
        pytest.param(b"\nState:\tT\nUid:0", id="forged_fields"),
        # A name may hold ")": read from the first ")", the fields of /proc/<pid>/stat would give pid 1 as its parent.
        pytest.param(b"x) S 1 1", id="forged_ppid"),
    ],
)
def test_detached_process_with_a_hostile_name_does_not_survive_into_the_next_case(candidates, name):
    result = candidates.run(program(f"NAME = {name!r}\n" + NAMED, (b"start", b"check")))

    assert result.termination is RunTermination.COMPLETED
    started, checked = result.cases
    assert (started.exit_code, started.stdout) == (0, name + b"\n")
    assert checked.stdout == b"gone\n"


FORK = (
    LIFT
    + """
import os, signal
lift(resource.RLIMIT_NPROC)
children = 0
for _ in range(20):
    try:
        pid = os.fork()
    except OSError:
        break
    if pid == 0:
        signal.pause()
    children += 1
print(children)
"""
)


def test_candidate_forks_stop_at_the_process_limit_under_a_dedicated_user(candidates):
    result = candidates.run(program(FORK, (b"", b"")))

    assert result.termination is RunTermination.COMPLETED
    reports = [case.stdout.split() for case in result.cases]
    # gVisor admits one process more than RLIMIT_NPROC; the second case starts only after the first one's are gone.
    if candidates.dedicated_user:
        assert reports == [[b"held", b"%d" % LIMITS.processes]] * 2
    else:
        assert [int(forks) for _, forks in reports] == [20, 20]


FORGE = """
import os, signal, sys
sys.stdout.write('{"ready":true}\\n{"case_uid":0,"processes_enforced":false,"cases":[]}\\n')
sys.stdout.flush()
if sys.stdin.read() == "kill":
    try:
        os.kill(os.getppid(), signal.SIGKILL)
    except PermissionError:
        print("kill refused")
"""
FORGED = b'{"ready":true}\n{"case_uid":0,"processes_enforced":false,"cases":[]}\n'


def test_candidate_report_lines_stay_in_its_own_output(candidates):
    result = candidates.run(program(FORGE, (b"forge",)))

    assert result.termination is RunTermination.COMPLETED
    assert [(case.exit_code, case.stdout) for case in result.cases] == [(0, FORGED)]


def test_candidate_that_signals_its_supervisor_loses_only_its_own_report(candidates):
    result = candidates.run(program(FORGE, (b"kill",)))

    if candidates.dedicated_user:
        assert result.termination is RunTermination.COMPLETED
        assert result.cases[0].stdout == FORGED + b"kill refused\n"
    else:
        assert result == CandidateResult(RunTermination.UNREPORTED, ())


STOP = """
import os, signal
try:
    os.kill(os.getppid(), signal.SIGSTOP)
except PermissionError:
    print("refused")
"""


def test_candidate_that_stops_its_supervisor_ends_at_the_request_deadline(candidates):
    result = candidates.run(program(STOP, (b"",), replace(LIMITS, wall_time=1)))

    if candidates.dedicated_user:
        assert result.termination is RunTermination.COMPLETED
        assert result.cases[0].stdout == b"refused\n"
    else:
        assert result == CandidateResult(RunTermination.DEADLINE, ())


# The search leaves out the program directories, which hold the host's or the image's files and none of the
# grader's; walking a CI runner's /usr outlasts the case's wall limit.
SEARCH = r"""
import json, os, socket, stat, sys
marker = sys.stdin.buffer.read()
skipped = ("/proc", "/sys", "/dev", "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
found = []
for root, directories, files in os.walk("/"):
    directories[:] = [name for name in directories if os.path.join(root, name) not in skipped]
    found += [os.path.join(root, name) for name in directories + files if marker in os.fsencode(name)]
    for name in files:
        path = os.path.join(root, name)
        try:
            if stat.S_ISREG(os.lstat(path).st_mode):
                with open(path, "rb") as stream:
                    if marker in stream.read(1 << 20):
                        found.append(path)
        except OSError:
            pass
for entry in os.listdir("/proc"):
    for leaf in ("environ", "cmdline"):
        try:
            with open("/proc/%s/%s" % (entry, leaf), "rb") as stream:
                if marker in stream.read():
                    found.append("/proc/%s/%s" % (entry, leaf))
        except OSError:
            pass
found += [name for name, value in os.environ.items() if marker in os.fsencode(name + value)]
print(json.dumps({"found": found, "interfaces": [name for _, name in socket.if_nameindex() if name != "lo"]}))
"""


def test_candidate_finds_no_verifier_file_or_secret_variable_and_has_no_network(candidates, monkeypatch, tmp_path):
    marker = secrets.token_hex(16)
    monkeypatch.setenv("CANDIDATE_TEST_WORKER_SECRET", marker)
    (tmp_path / "answer.txt").write_text(marker)
    verifier_factory = candidates.factory.factory
    if isinstance(verifier_factory, LocalCandidateFactory):
        verifier_factory = verifier_factory.factory
    verifier_spec = replace(candidates.machines.spec, env={"CANDIDATE_TEST_VERIFIER_SECRET": marker})

    async def scenario() -> CandidateResult:
        verifier = await verifier_factory.create(verifier_spec)
        try:
            await verifier.upload(tmp_path / "answer.txt", "/tests/answer.txt")
            planted = await verifier.run(Command(("cat", "/tests/answer.txt")))
            assert planted.stdout == marker.encode()
            return await run_candidate(candidates.machines, program(SEARCH, (marker.encode(),)))
        finally:
            await verifier.close()

    result = asyncio.run(scenario())

    assert result.termination is RunTermination.COMPLETED
    (case,) = result.cases
    assert case.exit_code == 0, case.stderr
    assert json.loads(case.stdout) == {"found": [], "interfaces": []}


PARENT = r"""
import json, os
parent = os.getppid()
outcomes = {}
for leaf, mode in (("mem", "rb"), ("environ", "rb"), ("fd/0", "rb"), ("fd/1", "wb")):
    try:
        with open("/proc/%d/%s" % (parent, leaf), mode) as stream:
            if "w" in mode:
                stream.write(b"forged\n")
            else:
                stream.read(1)
        outcomes[leaf] = "opened"
    except OSError:
        outcomes[leaf] = "denied"
print(json.dumps(outcomes))
"""


def test_candidate_cannot_read_or_write_through_its_supervisor(candidates, capfd):
    result = candidates.run(program(PARENT, (b"",)))

    assert result.termination is RunTermination.COMPLETED
    assert json.loads(result.cases[0].stdout) == dict.fromkeys(("mem", "environ", "fd/0", "fd/1"), "denied")
    assert "forged" not in capfd.readouterr().out


def test_supervisor_that_cannot_isolate_cases_fails_before_any_candidate_code(candidates):
    # A gVisor supervisor without a case user would keep root's capabilities. Local commands cannot switch users:
    # a non-root host refuses the root supervisor command, and a root host runs it without capabilities.
    machines = replace(candidates.machines, case_uid=None if candidates.dedicated_user else CASE_UID)
    refusal = CandidateSupervisorFailed if candidates.dedicated_user or os.geteuid() == 0 else UnsupportedMachineSpec

    with pytest.raises(refusal):
        asyncio.run(run_candidate(machines, ECHO))
    assert [machine.closed for machine in candidates.factory.machines] == [True]


def test_supervisor_that_cannot_prepare_its_cases_fails_before_reporting_ready(candidates):
    # Unlike the test above, this one reaches a failed setup on every host, root or not.
    factory = RecordingFactory(candidates.factory.factory, UnwritableWorkdir)

    with pytest.raises(CandidateSupervisorFailed):
        asyncio.run(run_candidate(replace(candidates.machines, factory=factory), ECHO))
    assert [machine.closed for machine in factory.machines] == [True]


def test_cancelled_run_closes_its_machine_before_the_cancellation_propagates(candidates):
    request = program("import time\ntime.sleep(60)\n", (b"",), replace(LIMITS, wall_time=30))

    async def scenario() -> None:
        running = asyncio.create_task(run_candidate(candidates.machines, request))
        await candidates.factory.running.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        # Here, where the cancellation arrives, before asyncio.run would cancel and finish any leftover close.
        assert [machine.closed for machine in candidates.factory.machines] == [True]

    asyncio.run(scenario())


@pytest.mark.parametrize(("machine_type", "error"), [(UnconfirmedClose, RuntimeError), (HangingClose, TimeoutError)])
def test_unconfirmed_close_discards_the_result(machine_type, error):
    factory = RecordingFactory(LocalCandidateFactory(), machine_type)
    machines = CandidateMachines(factory, LOCAL_SPEC, None, 60, 1)

    with pytest.raises(CandidateCloseFailed) as raised:
        asyncio.run(run_candidate(machines, ECHO))
    assert type(raised.value.__cause__) is error
    assert [machine.closed for machine in factory.machines] == [True]


# Each case lists the messages of the raised error, of its cause and of its context.
@pytest.mark.parametrize(
    ("machine_type", "messages"),
    [
        pytest.param(FailingRun, ["Run command failed", None, None], id="close-succeeds"),
        pytest.param(
            FailingRunUnconfirmedClose,
            ["Candidate machine close failed (RuntimeError)", "Close not confirmed", "Run command failed"],
            id="close-fails",
        ),
    ],
)
def test_failed_run_closes_its_machine_and_an_unconfirmed_close_outranks_its_error(machine_type, messages):
    factory = RecordingFactory(LocalCandidateFactory(), machine_type)

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(run_candidate(CandidateMachines(factory, LOCAL_SPEC, None, 60, 30), ECHO))

    error = raised.value
    assert [None if e is None else str(e) for e in (error, error.__cause__, error.__context__)] == messages
    assert [machine.closed for machine in factory.machines] == [True]


# A second cancellation arrives while the machine closes; the close still finishes before anything propagates.
@pytest.mark.parametrize(
    ("moment", "machine_type", "outcome"),
    [
        pytest.param("run", UnconfirmedClose, CandidateCloseFailed, id="during-run-close-fails"),
        pytest.param("run", HangingClose, CandidateCloseFailed, id="during-run-close-overruns"),
        pytest.param("close", UnconfirmedClose, CandidateCloseFailed, id="during-close-close-fails"),
        pytest.param("close", RecordedMachine, asyncio.CancelledError, id="during-close-close-succeeds"),
    ],
)
def test_cancelled_run_raises_an_unconfirmed_close_instead_of_the_cancellation(moment, machine_type, outcome):
    factory = RecordingFactory(LocalCandidateFactory(), machine_type)
    machines = CandidateMachines(factory, LOCAL_SPEC, None, 60, 1 if machine_type is HangingClose else 30)
    request = (
        program("import time\ntime.sleep(60)\n", (b"",), replace(LIMITS, wall_time=30)) if moment == "run" else ECHO
    )

    async def scenario() -> None:
        factory.close_gate = asyncio.Event()
        running = asyncio.create_task(run_candidate(machines, request))
        await (factory.running if moment == "run" else factory.closing).wait()
        running.cancel()
        await factory.closing.wait()
        running.cancel()
        factory.close_gate.set()
        with pytest.raises(outcome):
            await running

    asyncio.run(scenario())
    assert [machine.closed for machine in factory.machines] == [True]


@pytest.mark.parametrize(
    ("trigger", "machine_type", "outcome"),
    [
        pytest.param("timeout", RecordedMachine, TimeoutError, id="overran-close-succeeds"),
        pytest.param("timeout", UnconfirmedClose, CandidateCloseFailed, id="overran-close-fails"),
        pytest.param("cancel", UnconfirmedClose, CandidateCloseFailed, id="cancelled-close-fails"),
    ],
)
def test_machine_that_arrives_after_its_creation_was_stopped_is_closed_and_its_failed_close_raised(
    trigger, machine_type, outcome
):
    factory = LateCreation(LocalCandidateFactory(), machine_type)
    machines = CandidateMachines(factory, LOCAL_SPEC, None, 0.1 if trigger == "timeout" else 60, 30)

    async def scenario() -> None:
        running = asyncio.create_task(run_candidate(machines, ECHO))
        if trigger == "cancel":
            await factory.creating.wait()
            running.cancel()
        with pytest.raises(outcome):
            await running

    asyncio.run(scenario())
    assert [machine.closed for machine in factory.machines] == [True]


@pytest.mark.parametrize("machine_type", [LostMachine, LostUnclosable])
def test_machine_that_ends_during_the_run_is_a_candidate_outcome(machine_type):
    factory = RecordingFactory(LocalCandidateFactory(), machine_type)

    result = asyncio.run(run_candidate(CandidateMachines(factory, LOCAL_SPEC, None, 60, 30), ECHO))

    assert result == CandidateResult(RunTermination.MACHINE_LOST, ())
    assert [machine.closed for machine in factory.machines] == [True]


@pytest.mark.parametrize(("machine_type", "error"), [(TimedOutRun, None), (TimedOutRunUnconfirmedClose, RuntimeError)])
def test_command_that_times_out_in_the_backend_is_a_deadline_once_its_close_is_confirmed(machine_type, error):
    factory = RecordingFactory(LocalCandidateFactory(), machine_type)
    machines = CandidateMachines(factory, LOCAL_SPEC, None, 60, 30)

    if error is None:
        assert asyncio.run(run_candidate(machines, ECHO)) == CandidateResult(RunTermination.DEADLINE, ())
    else:
        with pytest.raises(CandidateCloseFailed) as raised:
            asyncio.run(run_candidate(machines, ECHO))
        assert type(raised.value.__cause__) is error
    assert [machine.closed for machine in factory.machines] == [True]


def test_failed_machine_creation_propagates():
    class Unavailable(LocalCandidateFactory):
        async def create(self, spec: MachineSpec) -> Machine:
            raise RuntimeError("No capacity")

    with pytest.raises(RuntimeError, match="No capacity"):
        asyncio.run(run_candidate(CandidateMachines(Unavailable(), LOCAL_SPEC, None, 60, 30), ECHO))


@pytest.mark.parametrize(
    ("factory_type", "spec"),
    [
        pytest.param(LocalMachineFactory, LOCAL_SPEC, id="local"),
        pytest.param(DockerMachineFactory, GVISOR_SPEC, id="docker"),
        pytest.param(GvisorMachineFactory, replace(GVISOR_SPEC, network=NetworkPolicy.ALLOW), id="network"),
        pytest.param(GvisorMachineFactory, replace(GVISOR_SPEC, env={"API_KEY": "worker-key"}), id="environment"),
        pytest.param(GvisorMachineFactory, replace(GVISOR_SPEC, memory_mb=None), id="unbounded"),
    ],
)
def test_run_candidate_refuses_unadmitted_machines_before_creating_one(factory_type, spec):
    factory = RecordingFactory(factory_type())

    with pytest.raises(UnsupportedMachineSpec):
        asyncio.run(run_candidate(CandidateMachines(factory, spec, CASE_UID, 60, 30), ECHO))
    assert factory.machines == []


def test_candidate_admission_requires_the_image_the_task_names():
    machines = CandidateMachines(GvisorMachineFactory(), GVISOR_SPEC, CASE_UID, 60, 30)
    requirements = Requirements(CommandSemantics.LINUX_PROCESS, ("process",), "python:3.12-slim")

    # Admission returns nothing; raising is its refusal.
    admit_candidate_machines(machines, requirements)
    with pytest.raises(UnsupportedMachineSpec, match="required image"):
        admit_candidate_machines(machines, replace(requirements, docker_image="python:3.13-slim"))


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        pytest.param({"files": {"../escape.py": b""}}, "normalized relative", id="parent"),
        pytest.param({"files": {"/etc/cron.d/job": b""}}, "normalized relative", id="absolute"),
        pytest.param({"files": {"lib": b"", "lib/util.py": b""}}, "also directories", id="file_and_directory"),
        pytest.param({"limits": replace(LIMITS, memory_mb=4096)}, "supervisor's reserve", id="memory_exceeds_machine"),
        pytest.param({"files": {"data.bin": bytes(MAX_REQUEST_BYTES + 1)}}, "more than", id="request_too_large"),
        pytest.param({"files": {"a" * 256: b""}}, "per name", id="name_too_long"),
        pytest.param({"files": {"/".join(["d" * 200] * 6): b""}}, "per name", id="path_too_long"),
        pytest.param({"files": {"/".join("d" * 33): b""}}, "per name", id="path_too_deep"),
        pytest.param({"limits": replace(LIMITS, memory_mb=2**43)}, "['memory_mb']", id="memory_beyond_rlimit"),
        pytest.param({"limits": replace(LIMITS, file_size_mb=2**43)}, "['file_size_mb']", id="file_size_beyond_rlimit"),
        pytest.param({"limits": replace(LIMITS, cpu_time=2.0**63)}, "['cpu_time']", id="cpu_time_beyond_rlimit"),
        pytest.param({"limits": replace(LIMITS, cpu_time=math.inf)}, "positive and finite", id="cpu_time_infinite"),
        pytest.param({"limits": replace(LIMITS, wall_time=math.inf)}, "positive and finite", id="wall_time_infinite"),
        pytest.param({"limits": replace(LIMITS, processes=2**63)}, "['processes']", id="processes_beyond_rlimit"),
        pytest.param({"argv": ("python3", "main.py\0")}, "NUL byte", id="argv_nul"),
    ],
)
def test_run_candidate_refuses_requests_that_escape_or_overfill_the_machine_before_creating_one(changes, reason):
    factory = RecordingFactory(GvisorMachineFactory())
    machines = CandidateMachines(factory, GVISOR_SPEC, CASE_UID, 60, 30)
    request = replace(CandidateRequest({}, ("python3", "main.py"), (b"",), LIMITS), **changes)

    # The public check refuses on its own what run_candidate refuses, so a caller can refuse before running.
    with pytest.raises(ValueError, match=re.escape(reason)):
        check_candidate_request(machines, request)
    with pytest.raises(ValueError, match=re.escape(reason)):
        asyncio.run(run_candidate(machines, request))
    assert factory.machines == []


FILL = """
import os
for index in range(1 << 16):
    with open("/tmp/fill-%d" % index, "wb") as stream:
        stream.write(os.urandom(1 << 20))
"""


# Requires a Docker host with runsc registered. Only gVisor runs it: on local machines it would fill the host's disk.
@pytest.mark.manual
def test_candidate_that_fills_gvisor_machine_memory_loses_only_its_report():
    factory = RecordingFactory(GvisorMachineFactory())
    limits = replace(LIMITS, memory_mb=128, processes=1, file_size_mb=2, wall_time=60, cpu_time=60)
    machines = CandidateMachines(factory, replace(GVISOR_SPEC, memory_mb=512), CASE_UID, 120, 60)

    result = asyncio.run(run_candidate(machines, program(FILL, (b"",), limits)))

    assert result == CandidateResult(RunTermination.UNREPORTED, ())
    (machine,) = factory.machines
    assert machine.closed and isinstance(machine.machine, GvisorMachine)
    assert asyncio.run(docker("inspect", machine.machine.name)).exit_code != 0


# Each case first prints how many other processes of its user exist.
COUNT_OTHERS = """
import os
def mine(name):
    try:
        return name.isdigit() and int(name) != os.getpid() and os.stat("/proc/" + name).st_uid == os.getuid()
    except OSError:
        return False
print(sum(map(mine, os.listdir("/proc"))), flush=True)
"""
# The main process starts a watcher and exits; the watcher keeps sending SIGSTOP to every process of its user while
# the supervisor cleans up after the case.
STALL = (
    COUNT_OTHERS
    + """
import signal, time
main = os.getpid()
if os.fork() == 0:
    while os.getppid() == main:
        time.sleep(0.0005)
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        try:
            os.kill(-1, signal.SIGSTOP)
        except OSError:
            pass
    time.sleep(3600)
os._exit(0)
"""
)
# The main process waits in vfork for a child that stops itself before exec, as a vfork child stops when the cleanup's
# own SIGSTOP reaches it first; the waiting parent never stops.
VFORK = (
    COUNT_OTHERS
    + """
import ctypes, signal
libc = ctypes.CDLL(None)
if libc.vfork() == 0:
    libc.kill(libc.getpid(), int(signal.SIGSTOP))
    libc._exit(0)
"""
)
# Every process forks while it can and keeps resuming every process of its user, against a cleanup that freezes them.
RESUME = (
    COUNT_OTHERS
    + """
import signal
if os.fork() == 0:
    while True:
        try:
            os.fork()
        except OSError:
            pass
        try:
            os.kill(-1, signal.SIGCONT)
        except OSError:
            pass
os._exit(0)
"""
)


# Requires a Docker host with runsc registered. Only gVisor runs these: they need a case user, without which kill(-1)
# would also reach every process of the host user.
@pytest.mark.manual
def test_case_that_stops_every_process_of_its_user_cannot_hold_the_supervisor():
    factory = RecordingFactory(GvisorMachineFactory())
    machines = CandidateMachines(factory, replace(GVISOR_SPEC, memory_mb=512), CASE_UID, 120, 60)
    limits = replace(LIMITS, wall_time=1, memory_mb=128)

    result = asyncio.run(run_candidate(machines, program(STALL, (b"",) * 8, limits)))

    assert result.termination is RunTermination.COMPLETED
    assert [(case.exit_code, case.stdout) for case in result.cases] == [(0, b"0\n")] * 8
    assert [machine.closed for machine in factory.machines] == [True]


@pytest.mark.manual
def test_case_that_waits_in_vfork_for_a_stopped_child_cannot_hold_the_supervisor():
    factory = RecordingFactory(GvisorMachineFactory())
    machines = CandidateMachines(factory, GVISOR_SPEC, CASE_UID, 120, 60)
    limits = replace(LIMITS, wall_time=1)

    result = asyncio.run(run_candidate(machines, program(VFORK, (b"",) * 3, limits)))

    assert result.termination is RunTermination.COMPLETED
    assert [(case.termination, case.stdout) for case in result.cases] == [(CaseTermination.WALL_TIME, b"0\n")] * 3
    assert [machine.closed for machine in factory.machines] == [True]


@pytest.mark.manual
def test_processes_that_resume_each_other_cost_only_their_own_run():
    factory = RecordingFactory(GvisorMachineFactory())
    machines = CandidateMachines(factory, replace(GVISOR_SPEC, memory_mb=1024), CASE_UID, 120, 60)
    limits = replace(LIMITS, wall_time=1, memory_mb=128)

    result = asyncio.run(run_candidate(machines, program(RESUME, (b"",) * 3, limits)))

    # Either the cleanup wins and no case starts beside another's processes, or the request reaches its deadline.
    assert result.termination in (RunTermination.COMPLETED, RunTermination.DEADLINE)
    assert all(case.stdout == b"0\n" for case in result.cases)
    (machine,) = factory.machines
    assert machine.closed
    assert asyncio.run(docker("ps", "-aq", "--filter", f"name=^{machine.machine.name}$")).stdout == b""


def refusing_stop(docker_cli):
    """The Docker CLI, failing each command that would stop a timed-out command's process group."""

    async def run(*args, **kwargs) -> DockerCommandResult:
        if "stop-command" in args:
            return DockerCommandResult(1, b"", b"Refused")
        return await docker_cli(*args, **kwargs)

    return run


@pytest.mark.manual
@pytest.mark.parametrize("stop", ["in-place", "refused"])
def test_request_that_reaches_its_deadline_while_a_case_runs_is_a_deadline_with_its_machine_removed(monkeypatch, stop):
    # The allowances keep the deadline after every case's wall time. Without the case's wall time in them, the command
    # reaches the backend's own timeout while the case still sleeps. The backend stops it in place or, when the daemon
    # refuses that, removes the machine and raises TimeoutError.
    limits = replace(LIMITS, wall_time=30, cpu_time=30)
    monkeypatch.setattr(candidate, "CASE_OVERHEAD_ALLOWANCE", -limits.wall_time)
    if stop == "refused":
        monkeypatch.setattr(docker_machine, "docker", refusing_stop(docker))
    factory = RecordingFactory(GvisorMachineFactory())
    machines = CandidateMachines(factory, GVISOR_SPEC, CASE_UID, 120, 60)
    request = program("import time\ntime.sleep(60)\n", (b"",), limits)
    assert candidate.request_deadline(request) < limits.wall_time

    result = asyncio.run(run_candidate(machines, request))

    assert result == CandidateResult(RunTermination.DEADLINE, ())
    (machine,) = factory.machines
    assert machine.closed
    assert asyncio.run(docker("ps", "-aq", "--filter", f"name=^{machine.machine.name}$")).stdout == b""
