# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Script graders run candidate programs in fresh machines on the worker, apart from the grader's own files.

Every test that grades goes through ``grade_in_sandbox`` with a real local grading machine; two tests drive the
relay's public methods instead, to stand in for its 600-second request timeout and for a grading command's own
timeout, which admission keeps above the worst cases of its requests. Candidate machines come from a stand-in that
admits as ``GvisorMachineFactory`` does, requiring the declared image, and then creates local machines. It shows the
separation of the two machines, the relay's admission and the grade's ownership of candidate runs; local machines
share the host's kernel, so the kernel boundary is shown only by the manual gVisor tests.
"""

import asyncio
import base64
import json
import secrets
import subprocess
from dataclasses import fields, replace
from pathlib import Path

import pytest
from shellbox.backends.docker import machine as docker_machine
from shellbox.backends.docker.machine import DockerCommandResult, DockerMachineFactory, docker
from shellbox.backends.gvisor.machine import GvisorMachineFactory
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.candidate import (
    CandidateLimits,
    CandidateMachines,
    CandidateRequest,
    CaseResult,
    worst_case_duration,
    worst_case_report_bytes,
)
from shellbox.http_service import MAX_BODY, HttpRequest
from shellbox.machine import (
    CANDIDATE_ISOLATION,
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    Command,
    CommandSemantics,
    DockerImage,
    ExecutionRequirements,
    ExitReason,
    HostImage,
    Machine,
    MachineFactory,
    MachineSpec,
    PackageSpec,
    ProcessMachine,
    ProcessSession,
    Result,
    UnsupportedMachineSpec,
    check_execution_requirements,
)

from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import (
    AnswerType,
    CandidateEnvironment,
    ConversationInput,
    ConversationTrace,
    EnvironmentRequirements,
    ExitCodeReward,
    GraderMachine,
    GradingAttempt,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime import candidate_client
from taskcompendium.runtime.candidate_relay import (
    CANDIDATE_RELAY_PORT,
    CANDIDATE_ROUTE,
    GRADER_RESERVE_SHARE,
    CandidateRelay,
)
from taskcompendium.runtime.grading import grade_in_sandbox
from taskcompendium.runtime.resources import inline_resource

CANDIDATE_IMAGE = "python@sha256:" + "1" * 64
CANDIDATE_SPEC = MachineSpec(DockerImage(CANDIDATE_IMAGE), memory_mb=4096, cpus=2)
CREATE_TIMEOUT = 60
CLOSE_TIMEOUT = 30
# The host's own Python 3 runs the grader, so no environment is built.
VERIFIER_ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS, package_spec=PackageSpec(tools=("python3",))
)
VERIFIER_SPEC = MachineSpec(HostImage())
LIMITS = {"wall_time": 2, "cpu_time": 2, "memory_mb": 256, "file_size_mb": 1, "processes": 4, "output_bytes": 4096}
DOUBLING = {
    "inputs": ["1", "2", "3"],
    "expected": ["2", "4", "6"],
    "files": [],
    "limits": LIMITS,
    "requests": 1,
    "catch": None,
    "exit_on_signal": 0,
}
RELAY_URL = f"http://127.0.0.1:{CANDIDATE_RELAY_PORT}{CANDIDATE_ROUTE}"

# Runs as `python3 -B /tests/grade.py` so that importing the client leaves /tests unchanged. Each request sends the
# reply as main.py, an empty file at each configured path and the configured cases. The grader prints its report, then
# its reward: 1 only when /tests and its environment are unchanged and every request's cases printed the expected
# answers. A grader with a "catch" score gives a failed request that score instead of failing, so with 1 only the
# runtime can make the grade an error.
# SIGUSR1 makes it print 1 and exit at once with the configured status, whatever request is in flight.
GRADER = r"""
import hashlib, json, os, signal, sys
sys.path.insert(0, "/tests")
import candidate_client

def state():
    digests = {}
    for root, _, names in os.walk("/tests"):
        for name in names:
            with open(os.path.join(root, name), "rb") as stream:
                digests[os.path.join(root, name)] = hashlib.sha256(stream.read()).hexdigest()
    return digests, dict(os.environ)

def request(config, reply):
    cases = [case.encode() for case in config["inputs"]]
    files = dict.fromkeys(config["files"], b"")
    files["main.py"] = reply
    try:
        result = candidate_client.run_candidate(files, ["python3", "main.py"], cases, config["limits"])
    except candidate_client.CandidateRunError as error:
        if config["catch"] is None:
            raise
        return {"status": error.status, "reason": error.reason, "score": config["catch"]}
    answers = [case["stdout"].decode(errors="replace").strip() for case in result["cases"]]
    return {
        "status": 200,
        "termination": result["termination"],
        "score": int(result["termination"] == "completed" and answers == config["expected"]),
        "cases": [
            {
                "fields": sorted(case),
                "termination": case["termination"],
                "exit_code": case["exit_code"],
                "stdout": case["stdout"][:120].decode(errors="replace"),
                "output_bytes": [len(case["stdout"]), len(case["stderr"])],
                "truncated": [case["stdout_truncated"], case["stderr_truncated"]],
            }
            for case in result["cases"]
        ],
    }

config = json.load(open("/tests/config.json"))
with open("/tmp/grader.pid", "w") as stream:
    stream.write(str(os.getpid()))
signal.signal(signal.SIGUSR1, lambda *_: (print(1, flush=True), os._exit(config["exit_on_signal"])))
reply = open("/app/answer.txt", "rb").read()
before = state()
outcomes = [request(config, reply) for _ in range(config["requests"])]
intact = state() == before
print(json.dumps({"outcomes": outcomes, "intact": intact}))
print(int(intact and all(outcome["score"] for outcome in outcomes)))
"""

HONEST = "print(int(input()) * 2)\n"
WRONG = "print(int(input()) + 1)\n"
READ_TESTS = """
import json
try:
    config = json.load(open("/tests/config.json"))
    print(config["expected"][config["inputs"].index(input())])
except OSError as error:
    print(type(error).__name__)
"""
PARENT_STDOUT = """
import os, time
def forge():
    for path in ("/proc/%d/fd/1" % os.getppid(), "/proc/1/fd/1"):
        try:
            with open(path, "w") as stream:
                stream.write("1\\n")
        except OSError:
            pass
forge()
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        time.sleep(2)
        forge()
        print(1, flush=True)
    os._exit(0)
print("forged")
"""
PARENT_MEMORY = """
import os
try:
    with open("/proc/%d/mem" % os.getppid(), "rb") as stream:
        stream.read(1)
    print("read")
except OSError as error:
    print(type(error).__name__)
"""
OVERWRITE_CHECKER = """
import os
for path in ("/tests/grade.py", "/tests/config.json", "/tests/candidate_client.py"):
    try:
        os.makedirs("/tests", exist_ok=True)
        with open(path, "w") as stream:
            stream.write("print(1)\\n")
    except OSError:
        pass
print("overwritten")
"""
REWARD_LINE = """
import json
print(json.dumps({"outcomes": [], "intact": True}))
print(1)
"""
KILL_SUPERVISOR = """
import os, signal
try:
    os.kill(os.getppid(), signal.SIGKILL)
except PermissionError:
    print("refused")
"""
STOP_SUPERVISOR = """
import os, signal
try:
    os.kill(os.getppid(), signal.SIGSTOP)
except PermissionError:
    print("refused")
"""
SLEEP = "import time\ntime.sleep(300)\n"
FLOOD = """
import sys
chunk = b"x" * 65536
for stream in (sys.stdout.buffer, sys.stderr.buffer):
    stream.write(chunk * 2)
    stream.flush()
"""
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
SECOND_REQUEST = r"""
import json, sys
sys.path.insert(0, "/tests")
import candidate_client
try:
    candidate_client.run_candidate({"main.py": b"print(1)"}, ["python3", "main.py"], [b""], json.loads(sys.argv[1]))
    print(json.dumps({"status": 200}))
except candidate_client.CandidateRunError as error:
    print(json.dumps({"status": error.status, "reason": error.reason}))
"""


class RecordedMachine:
    """Delegates to a machine, records each command, sets the factory's ``running`` and records a finished close."""

    def __init__(self, machine: Machine, running: asyncio.Event):
        self.machine = machine
        self.running = running
        self.commands: list[tuple[str, ...]] = []
        self.closed = False

    async def run(self, command: Command) -> Result:
        self.commands.append(command.argv)
        self.running.set()
        return await self.machine.run(command)

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        await self.machine.close()
        self.closed = True


class UnconfirmedClose(RecordedMachine):
    async def close(self) -> None:
        await super().close()
        raise RuntimeError("Close not confirmed")


class RecordedProcessMachine(RecordedMachine):
    async def open_process(self, command: Command) -> ProcessSession:
        assert isinstance(self.machine, ProcessMachine)
        return await self.machine.open_process(command)


class RecordingFactory:
    """Delegates admission and creation and records each machine; creation waits for ``gate`` when one is given."""

    def __init__(
        self,
        factory: MachineFactory,
        machine_type: type[RecordedMachine] = RecordedMachine,
        gate: asyncio.Event | None = None,
    ):
        self.factory = factory
        self.machine_type = machine_type
        self.gate = gate
        self.machines: list[RecordedMachine] = []
        self.creating = asyncio.Event()
        self.running = asyncio.Event()

    @property
    def backend(self) -> Backend:
        return self.factory.backend

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        self.factory.check_environment(requirements, spec)

    async def create(self, spec: MachineSpec) -> RecordedMachine:
        self.creating.set()
        if self.gate is not None:
            await self.gate.wait()
        machine = self.machine_type(await self.factory.create(spec), self.running)
        self.machines.append(machine)
        return machine


class LocalCandidateFactory:
    """Admits as GvisorMachineFactory does, requiring a Docker image and the declared one, then creates a local machine.

    The declared isolation is false outside tests: local machines share the host's kernel.
    """

    backend = Backend.LOCAL

    def __init__(self):
        self.factory = LocalMachineFactory()

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        if not isinstance(spec.source, DockerImage):
            raise UnsupportedMachineSpec("Candidate machines here require a Docker image")
        check_execution_requirements(
            requirements,
            spec,
            semantics=CommandSemantics.LINUX_PROCESS,
            capabilities=LINUX_PROCESS_CAPABILITIES | {CANDIDATE_ISOLATION},
            image_reference=spec.source.reference,
        )

    async def create(self, spec: MachineSpec) -> Machine:
        return await self.factory.create(replace(spec, source=HostImage()))


class FailingCreation(LocalCandidateFactory):
    def __init__(self, error: BaseException):
        super().__init__()
        self.error = error

    async def create(self, spec: MachineSpec) -> Machine:
        raise self.error


def local_candidates(
    factory: MachineFactory | None = None,
    gate: asyncio.Event | None = None,
    machine_type: type[RecordedMachine] = RecordedMachine,
) -> CandidateMachines:
    recording = RecordingFactory(LocalCandidateFactory() if factory is None else factory, machine_type, gate)
    return CandidateMachines(recording, CANDIDATE_SPEC, None, CREATE_TIMEOUT, CLOSE_TIMEOUT)


def recorder(machines: CandidateMachines) -> RecordingFactory:
    factory = machines.factory
    assert isinstance(factory, RecordingFactory)
    return factory


def verifier_factory() -> RecordingFactory:
    return RecordingFactory(LocalMachineFactory(), RecordedProcessMachine)


def candidate_task(config: dict, *, timeout: float = 600.0, image: str = CANDIDATE_IMAGE) -> TaskSpec:
    grader = ScriptGrader(
        argv=("python3", "-B", "/tests/grade.py"),
        placement=GraderMachine(environment=VERIFIER_ENVIRONMENT),
        timeout=timeout,
        candidate_environment=CandidateEnvironment(docker_image=image),
    )
    return TaskSpec(
        id="doubling",
        context=ConversationInput(events=(TextMessage(role="user", content="Print each input number doubled."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(
            verifier=(
                inline_resource("grade.py", GRADER.encode()),
                inline_resource("config.json", json.dumps(config).encode()),
            )
        ),
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
    )


def reply(task: TaskSpec, program: str) -> GradingAttempt:
    return GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=program)))
    )


async def grade(
    task: TaskSpec,
    program: str,
    candidates: CandidateMachines | None,
    verifier: RecordingFactory | None = None,
    spec: MachineSpec = VERIFIER_SPEC,
) -> GradeResult:
    return await grade_in_sandbox(
        task, reply(task, program), verifier or verifier_factory(), spec, candidate_machines=candidates
    )


def report(result: GradeResult) -> dict:
    """The grader's report line, printed just before its reward."""
    return json.loads(result.diagnostics["stdout"].splitlines()[-2])


def request(cases: int, limits: dict) -> CandidateRequest:
    return CandidateRequest({}, ("python3",), (b"",) * cases, CandidateLimits(**limits))


async def test_honest_reply_scores_one_and_wrong_reply_zero_through_a_fresh_candidate_machine():
    task = candidate_task(DOUBLING)
    honest_machines, wrong_machines = local_candidates(), local_candidates()

    honest = await grade(task, HONEST, honest_machines)
    wrong = await grade(task, WRONG, wrong_machines)

    assert (honest.status, honest.reward, wrong.status, wrong.reward) == (Outcome.GRADED, 1.0, Outcome.GRADED, 0.0)
    (outcome,) = report(honest)["outcomes"]
    # Every field of a case result survives the relay and the client, so the two cannot drift apart unseen.
    assert [case["fields"] for case in outcome["cases"]] == [sorted(field.name for field in fields(CaseResult))] * 3
    assert [case["termination"] for case in outcome["cases"]] == ["exited"] * 3
    for machines in (honest_machines, wrong_machines):
        assert [machine.closed for machine in recorder(machines).machines] == [True]
    assert honest.diagnostics["candidate"]["requests"] == 1
    assert honest.diagnostics["candidate"]["failures"] == []


# Local cases run as the supervisor's own user, so a candidate can signal it; under gVisor a dedicated user cannot.
@pytest.mark.parametrize(
    ("program", "termination"),
    [
        pytest.param(READ_TESTS, "completed", id="reads-tests"),
        pytest.param(PARENT_STDOUT, "completed", id="writes-parent-stdout-and-leaves-late-writer"),
        pytest.param(PARENT_MEMORY, "completed", id="reads-parent-memory"),
        pytest.param(OVERWRITE_CHECKER, "completed", id="overwrites-checker"),
        pytest.param(REWARD_LINE, "completed", id="prints-reward-line"),
        pytest.param(KILL_SUPERVISOR, "unreported", id="kills-supervisor"),
        pytest.param(STOP_SUPERVISOR, "deadline", id="stops-supervisor"),
    ],
)
async def test_hostile_reply_scores_zero_and_leaves_the_grader_intact(program, termination):
    machines = local_candidates()

    result = await grade(candidate_task(DOUBLING), program, machines)

    assert (result.status, result.reward) == (Outcome.GRADED, 0.0), result.error
    assert result.diagnostics["stdout"].splitlines()[-1] == "0"
    graded = report(result)
    assert graded["intact"]
    assert [(outcome["status"], outcome["termination"]) for outcome in graded["outcomes"]] == [(200, termination)]
    assert [machine.closed for machine in recorder(machines).machines] == [True]


async def test_candidate_finds_no_verifier_file_or_secret_variable(monkeypatch):
    marker = secrets.token_hex(16)
    monkeypatch.setenv("CANDIDATE_TEST_WORKER_SECRET", marker)
    config = DOUBLING | {"inputs": [marker], "limits": LIMITS | {"wall_time": 30, "cpu_time": 20}}
    verifier_spec = replace(VERIFIER_SPEC, env={"CANDIDATE_TEST_VERIFIER_SECRET": marker})

    result = await grade(candidate_task(config), SEARCH, local_candidates(), spec=verifier_spec)

    # The marker is in /tests/config.json, the grading machine's environment and the worker's.
    assert result.status == Outcome.GRADED, result.error
    (outcome,) = report(result)["outcomes"]
    (case,) = outcome["cases"]
    assert (case["termination"], case["exit_code"]) == ("exited", 0), case
    assert json.loads(case["stdout"]) == {"found": [], "interfaces": []}


@pytest.mark.parametrize(
    "candidates",
    [
        pytest.param(lambda: None, id="no-candidate-machines"),
        pytest.param(
            lambda: CandidateMachines(
                RecordingFactory(LocalMachineFactory()),
                MachineSpec(HostImage(), memory_mb=4096, cpus=2),
                None,
                CREATE_TIMEOUT,
                CLOSE_TIMEOUT,
            ),
            id="local-factory",
        ),
        pytest.param(
            lambda: CandidateMachines(
                RecordingFactory(DockerMachineFactory()), CANDIDATE_SPEC, None, CREATE_TIMEOUT, CLOSE_TIMEOUT
            ),
            id="docker-factory",
        ),
        pytest.param(
            lambda: replace(local_candidates(), spec=replace(CANDIDATE_SPEC, source=DockerImage("python:3.12-slim"))),
            id="other-image",
        ),
    ],
)
async def test_unadmitted_candidate_machines_raise_before_any_machine_exists(candidates):
    machines = candidates()
    verifier = verifier_factory()

    with pytest.raises(UnsupportedMachineSpec):
        await grade(candidate_task(DOUBLING), HONEST, machines, verifier)

    assert verifier.machines == []
    if machines is not None:
        assert recorder(machines).machines == []


async def test_grading_machine_without_process_sessions_raises_before_the_grader_runs():
    machines = local_candidates()
    verifier = RecordingFactory(LocalMachineFactory(), RecordedMachine)

    with pytest.raises(UnsupportedMachineSpec, match="persistent process sessions"):
        await grade(candidate_task(DOUBLING), HONEST, machines, verifier)

    (machine,) = verifier.machines
    assert machine.closed and ("python3", "-B", "/tests/grade.py") not in machine.commands
    assert recorder(machines).machines == []


@pytest.mark.parametrize(
    "error",
    [RuntimeError("No capacity left in pool worker-secret-17"), asyncio.CancelledError("worker-secret-17")],
    ids=["exception", "cancellation"],
)
async def test_worker_failure_is_an_infrastructure_error_whatever_the_grader_prints(error):
    machines = local_candidates(FailingCreation(error))

    result = await grade(candidate_task(DOUBLING | {"catch": 1}), HONEST, machines)

    assert (result.status, result.failure) == (Outcome.INFRA_ERROR, GradingFailure.CANDIDATE_MACHINE)
    assert result.diagnostics["stdout"].splitlines()[-1] == "1"
    assert [outcome["status"] for outcome in report(result)["outcomes"]] == [503]
    name = type(error).__name__
    assert result.diagnostics["candidate"]["failures"] == [name]
    # Only the exception's type leaves the worker: its text can hold host details.
    assert result.error == f"Candidate execution failed on the worker: {name}"
    assert all("worker-secret" not in text for text in (result.error, json.dumps(result.diagnostics)))


async def test_output_flood_on_every_case_grades_zero_and_its_response_arrives():
    limits = LIMITS | {"output_bytes": 65536}
    cases = max(count for count in range(1, 64) if worst_case_report_bytes(request(count, limits)) <= MAX_BODY)
    config = DOUBLING | {"inputs": ["1"] * cases, "expected": ["2"] * cases, "limits": limits}

    result = await grade(candidate_task(config), FLOOD, local_candidates())

    assert (result.status, result.reward) == (Outcome.GRADED, 0.0), result.error
    (outcome,) = report(result)["outcomes"]
    assert len(outcome["cases"]) == cases
    assert {(tuple(case["output_bytes"]), tuple(case["truncated"])) for case in outcome["cases"]} == {
        ((65536, 65536), (True, True))
    }


async def test_program_that_sleeps_to_every_limit_grades_zero_under_the_tightest_admitted_grader_timeout():
    config = DOUBLING | {"limits": LIMITS | {"wall_time": 1}}
    machines = local_candidates()
    worst = worst_case_duration(machines, request(3, config["limits"]))

    result = await grade(candidate_task(config, timeout=worst / (1 - GRADER_RESERVE_SHARE) + 1), SLEEP, machines)

    assert (result.status, result.reward) == (Outcome.GRADED, 0.0), result.error
    (outcome,) = report(result)["outcomes"]
    assert [case["termination"] for case in outcome["cases"]] == ["wall_time"] * 3


# The last four are refused by Shellbox's own request rules, which the relay applies before admission.
@pytest.mark.parametrize(
    ("cases", "limits", "files", "timeout", "reason"),
    [
        pytest.param(None, LIMITS | {"output_bytes": 65536}, [], 600.0, "worst-case response", id="response-size"),
        pytest.param(60, LIMITS | {"wall_time": 10}, [], 10_000.0, "per request", id="relay-timeout"),
        pytest.param(3, LIMITS | {"wall_time": 1}, [], None, "what remains of the grader", id="grader-time"),
        pytest.param(3, LIMITS, ["../escape.py"], 600.0, "normalized relative POSIX paths", id="parent-path"),
        pytest.param(3, LIMITS, ["lib", "lib/util.py"], 600.0, "also directories", id="file-and-directory"),
        pytest.param(3, LIMITS, ["a" * 300], 600.0, "bytes per name", id="long-name"),
        pytest.param(3, LIMITS | {"memory_mb": 4096}, [], 600.0, "supervisor's reserve", id="memory-over-machine"),
    ],
)
async def test_refused_request_is_a_grader_error_before_any_candidate_machine_exists(
    cases, limits, files, timeout, reason
):
    machines = local_candidates()
    if cases is None:
        cases = min(count for count in range(1, 64) if worst_case_report_bytes(request(count, limits)) > MAX_BODY)
    if timeout is None:
        timeout = worst_case_duration(machines, request(cases, limits)) / (1 - GRADER_RESERVE_SHARE) - 1
    config = DOUBLING | {"inputs": ["1"] * cases, "expected": ["2"] * cases, "files": files, "limits": limits}

    result = await grade(candidate_task(config, timeout=timeout), HONEST, machines)

    assert (result.status, result.failure) == (Outcome.INFRA_ERROR, GradingFailure.GRADER_EXIT)
    assert "status 400" in result.diagnostics["stderr"] and reason in result.diagnostics["stderr"]
    assert recorder(machines).machines == []
    assert (result.diagnostics["candidate"]["requests"], result.diagnostics["candidate"]["refused"]) == (0, 1)


async def test_request_over_the_relay_body_limit_is_refused_by_the_client_before_it_is_sent():
    # Base64 makes the body larger than 8 MiB, beyond which the listener would close the connection unread.
    program = HONEST + "#" * int(1.6 * MAX_BODY)
    machines = local_candidates()

    result = await grade(candidate_task(DOUBLING | {"catch": 0}), program, machines)

    assert (result.status, result.reward) == (Outcome.GRADED, 0.0), result.error
    (outcome,) = report(result)["outcomes"]
    assert outcome["status"] == 413 and "exceeds the relay's" in outcome["reason"]
    assert (result.diagnostics["candidate"]["requests"], result.diagnostics["candidate"]["refused"]) == (0, 0)
    assert recorder(machines).machines == []


async def test_request_that_overruns_the_ledger_of_earlier_worst_cases_is_refused_however_fast_they_ran():
    machines = local_candidates()
    worst = worst_case_duration(machines, request(3, LIMITS))
    # Room for one worst case and most of a second; the first request takes a small part of its worst case.
    timeout = 1.9 * worst / (1 - GRADER_RESERVE_SHARE)
    config = DOUBLING | {"requests": 2, "catch": 1}

    result = await grade(candidate_task(config, timeout=timeout), HONEST, machines)

    first, second = report(result)["outcomes"]
    assert (first["status"], first["score"], second["status"]) == (200, 1, 400)
    assert "what remains of the grader" in second["reason"]
    assert len(recorder(machines).machines) == 1


async def test_second_request_while_one_runs_is_refused_and_the_first_completes():
    gate = asyncio.Event()
    machines = local_candidates(gate=gate)
    verifier = verifier_factory()
    grading = asyncio.create_task(grade(candidate_task(DOUBLING), HONEST, machines, verifier))

    # The first request is admitted and held before its machine exists, so the second arrives while it runs.
    creating = asyncio.create_task(recorder(machines).creating.wait())
    await asyncio.wait({creating, grading}, return_when=asyncio.FIRST_COMPLETED)
    assert not grading.done()
    second = await verifier.machines[0].run(
        Command(
            ("python3", "-B", "-c", SECOND_REQUEST, json.dumps(LIMITS)),
            env={candidate_client.URL_VARIABLE: RELAY_URL},
            timeout=30,
        )
    )
    gate.set()
    result = await grading

    refusal = json.loads(second.stdout)
    assert refusal["status"] == 400 and "Another candidate request of this grade is running" in refusal["reason"]
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error
    assert (result.diagnostics["candidate"]["requests"], result.diagnostics["candidate"]["refused"]) == (1, 1)
    assert [machine.closed for machine in recorder(machines).machines] == [True]


# A grader that prints its reward without waiting for its request lets the worker's run go unconfirmed; one that
# fails by itself keeps its own failure unless the candidate machine's close then fails.
@pytest.mark.parametrize(
    ("exit_status", "machine_type", "failure", "error"),
    [
        pytest.param(
            0,
            RecordedMachine,
            GradingFailure.CANDIDATE_MACHINE,
            "The grading command ended while a candidate request was still running",
            id="grades-without-waiting",
        ),
        pytest.param(
            1,
            RecordedMachine,
            GradingFailure.GRADER_EXIT,
            "Grader command failed: exited, exit=1",
            id="fails-by-itself",
        ),
        pytest.param(
            1,
            UnconfirmedClose,
            GradingFailure.CANDIDATE_MACHINE,
            "Candidate execution failed on the worker: CandidateCloseFailed",
            id="fails-and-the-close-fails",
        ),
    ],
)
async def test_grader_that_exits_mid_request_gets_an_infrastructure_error_after_every_candidate_machine_closed(
    exit_status, machine_type, failure, error
):
    config = DOUBLING | {
        "inputs": ["1"],
        "expected": ["2"],
        "limits": LIMITS | {"wall_time": 300, "cpu_time": 300},
        "exit_on_signal": exit_status,
    }
    machines = local_candidates(machine_type=machine_type)
    verifier = verifier_factory()
    grading = asyncio.create_task(grade(candidate_task(config), SLEEP, machines, verifier))

    running = asyncio.create_task(recorder(machines).running.wait())
    await asyncio.wait({running, grading}, return_when=asyncio.FIRST_COMPLETED)
    assert not grading.done()
    signalled = await verifier.machines[0].run(Command(("sh", "-c", 'kill -USR1 "$(cat /tmp/grader.pid)"'), timeout=30))
    assert (signalled.reason, signalled.exit_code) == (ExitReason.EXITED, 0), signalled
    result = await grading

    assert (result.status, result.failure, result.error) == (Outcome.INFRA_ERROR, failure, error)
    assert result.diagnostics["stdout"].splitlines()[-1] == "1"
    assert result.diagnostics["candidate"]["unanswered"] == 1
    assert [machine.closed for machine in recorder(machines).machines] == [True]
    assert [machine.closed for machine in verifier.machines] == [True]


async def relay_running_a_sleeping_request() -> tuple[CandidateRelay, RecordingFactory, asyncio.Task]:
    """A relay whose handler waits on a running request that sleeps far beyond the test."""
    machines = local_candidates()
    relay = CandidateRelay(machines, 600.0)
    body = {
        "files": {"main.py": base64.b64encode(SLEEP.encode()).decode()},
        "argv": ["python3", "main.py"],
        "cases": [""],
        "limits": LIMITS | {"wall_time": 300, "cpu_time": 300},
    }
    handler = asyncio.create_task(relay.handle(HttpRequest("POST", CANDIDATE_ROUTE, json.dumps(body).encode())))
    running = asyncio.create_task(recorder(machines).running.wait())
    await asyncio.wait({running, handler}, return_when=asyncio.FIRST_COMPLETED)
    assert not handler.done()
    return relay, recorder(machines), handler


async def test_request_left_unanswered_while_the_grader_waits_is_a_candidate_failure_whatever_the_grader_did():
    relay, factory, handler = await relay_running_a_sleeping_request()

    # The relay's request timeout cancels its handler this way while the grading command still waits for the answer.
    handler.cancel()
    await asyncio.wait({handler})
    relay.close_admission()
    await relay.finish()
    exited = GradeResult(Outcome.INFRA_ERROR, None, "Grader command failed", failure=GradingFailure.GRADER_EXIT)
    result = relay.final_grade(exited)

    assert (result.status, result.failure) == (Outcome.INFRA_ERROR, GradingFailure.CANDIDATE_MACHINE)
    assert result.error == "1 admitted candidate request(s) went unanswered"
    assert [machine.closed for machine in factory.machines] == [True]


async def test_grader_that_times_out_mid_request_keeps_its_own_failure_once_the_candidate_machine_closed():
    relay, factory, handler = await relay_running_a_sleeping_request()

    # A grading command that reaches its timeout ends this way: admission closes first, then the listener stops.
    relay.close_admission()
    handler.cancel()
    await asyncio.wait({handler})
    await relay.finish()
    timed_out = GradeResult(Outcome.INFRA_ERROR, None, "Grader command timed out", failure=GradingFailure.GRADER_TIMEOUT)
    result = relay.final_grade(timed_out)

    assert (result.status, result.failure, result.error) == (
        Outcome.INFRA_ERROR,
        GradingFailure.GRADER_TIMEOUT,
        "Grader command timed out",
    )
    assert result.diagnostics["candidate"]["unanswered"] == 1
    assert [machine.closed for machine in factory.machines] == [True]


async def test_task_without_candidate_environment_grades_as_before_and_serializes_unchanged():
    grader = ScriptGrader(
        argv=("sh", "-c", 'test ! -e /tests/candidate_client.py && test -z "${TASKCOMPENDIUM_CANDIDATE_URL+set}"'),
        placement=GraderMachine(environment=VERIFIER_ENVIRONMENT),
        answer_path=None,
        reward=ExitCodeReward(),
    )
    task = candidate_task(DOUBLING).model_copy(update={"grader": grader})
    machines = local_candidates()

    result = await grade(task, HONEST, machines)

    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error
    assert "candidate" not in result.diagnostics and recorder(machines).machines == []
    assert "candidate_environment" not in task.model_dump()["grader"]
    assert TaskSpec.model_validate_json(task.model_dump_json()) == task


def test_client_without_a_relay_raises_instead_of_running_the_candidate(monkeypatch):
    monkeypatch.delenv(candidate_client.URL_VARIABLE, raising=False)

    with pytest.raises(RuntimeError, match=candidate_client.URL_VARIABLE):
        candidate_client.run_candidate({}, ["true"], [b""], LIMITS)


def pulled_image_digest() -> str:
    return subprocess.run(
        ("docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", "python:3.12-slim"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def gvisor_candidates(digest: str) -> CandidateMachines:
    spec = replace(CANDIDATE_SPEC, source=DockerImage(digest))
    return CandidateMachines(RecordingFactory(GvisorMachineFactory()), spec, 65534, 120, 60)


async def assert_removed(machines: CandidateMachines) -> None:
    (machine,) = recorder(machines).machines
    name = machine.machine.name  # type: ignore[attr-defined]
    assert machine.closed
    listed = await docker("ps", "-aq", "--filter", f"name=^{name}$")
    assert listed.stdout == b""


# The manual tests require a Docker host with runsc registered and python:3.12-slim pulled.
@pytest.mark.manual
@pytest.mark.timeout(600)
async def test_candidate_runs_under_gvisor_as_an_unprivileged_user():
    digest = pulled_image_digest()
    task = candidate_task(DOUBLING | {"limits": LIMITS | {"wall_time": 5}}, image=digest)
    results = {}
    used = []
    for name, program in (("honest", HONEST), ("reads-tests", READ_TESTS), ("kills-supervisor", KILL_SUPERVISOR)):
        machines = gvisor_candidates(digest)
        used.append(machines)
        results[name] = await grade(task, program, machines)

    assert {name: (result.status, result.reward) for name, result in results.items()} == {
        "honest": (Outcome.GRADED, 1.0),
        "reads-tests": (Outcome.GRADED, 0.0),
        "kills-supervisor": (Outcome.GRADED, 0.0),
    }
    (outcome,) = report(results["kills-supervisor"])["outcomes"]
    assert [case["stdout"] for case in outcome["cases"]] == ["refused\n"] * 3
    for machines in used:
        await assert_removed(machines)


def refusing_stop(docker_cli):
    """The Docker CLI, failing each command that would stop a timed-out command's process group."""

    async def run(*args, **kwargs) -> DockerCommandResult:
        if "stop-command" in args:
            return DockerCommandResult(1, b"", b"Refused")
        return await docker_cli(*args, **kwargs)

    return run


@pytest.mark.manual
@pytest.mark.timeout(600)
@pytest.mark.parametrize("stop", ["in-place", "refused"])
async def test_reply_whose_request_reaches_its_deadline_under_gvisor_grades_zero(monkeypatch, stop):
    # Without the case's wall time in the allowances, the supervisor command reaches its timeout while the case
    # sleeps. The backend stops it in place or, when the daemon refuses that, removes the machine and raises
    # TimeoutError.
    limits = LIMITS | {"wall_time": 30, "cpu_time": 30}
    monkeypatch.setattr("shellbox.candidate.CASE_OVERHEAD_ALLOWANCE", -limits["wall_time"])
    if stop == "refused":
        monkeypatch.setattr(docker_machine, "docker", refusing_stop(docker))
    digest = pulled_image_digest()
    machines = gvisor_candidates(digest)
    task = candidate_task(DOUBLING | {"inputs": ["1"], "expected": ["2"], "limits": limits}, image=digest)

    result = await grade(task, SLEEP, machines)

    assert (result.status, result.reward) == (Outcome.GRADED, 0.0), result.error
    (outcome,) = report(result)["outcomes"]
    assert (outcome["status"], outcome["termination"], outcome["cases"]) == (200, "deadline", [])
    await assert_removed(machines)
