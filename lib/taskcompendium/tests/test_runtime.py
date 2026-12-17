# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Executable task evidence, reset behavior and curation replay."""

import asyncio
import base64
import hashlib
import io
import json
import os
import socket
import sys
import tarfile
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.context import ShellboxContext
from shellbox.http_service import HttpRequest, HttpResponse, serve_http
from shellbox.image import DockerBuildContext
from shellbox.machine import (
    Backend,
    Command,
    CommandSemantics,
    DockerImage,
    ExitReason,
    HostImage,
    MachineSpec,
    Result,
    UnsupportedMachineSpec,
)
from shellbox.machine import Machine as ShellboxMachine
from shellbox.machine import ProcessMachine as ShellboxProcessMachine
from shellbox.process_session import SubprocessSession
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import (
    RUBRIC_LABELS,
    EmptyOutputPolicy,
    ExactSpec,
    JudgeSpec,
    PytestSpec,
    ScriptSpec,
    render_spec,
    spec_from_table,
)

from taskcompendium.convert.tasks import workspace_task
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.importers.evalchemy.code import convert_python
from taskcompendium.importers.nemo_predicted_action import import_row
from taskcompendium.models import (
    AnswerType,
    AssistantToolCalls,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    EnvironmentRequirements,
    ExitCodeReward,
    FileReward,
    FinalAction,
    FunctionDefinition,
    GraderMachine,
    GradingAttempt,
    NoGrader,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.pipeline.dropped_verifier_verdict import (
    REPAIR_ID as VERDICT_REPAIR_ID,
)
from taskcompendium.pipeline.dropped_verifier_verdict import (
    RewardFileObservation,
    detect_dropped_verifier_verdict,
    with_structured_reward,
)
from taskcompendium.pipeline.dropped_verifier_verdict_job import run_dropped_verifier_verdict_repair
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, RawRow
from taskcompendium.pipeline.pytest_missing_submission_import import REPAIR_ID as PYTEST_REPAIR_ID
from taskcompendium.pipeline.pytest_missing_submission_import_job import ReviewedRepair, run_pytest_missing_import_repair
from taskcompendium.pipeline.repair_campaign import SourceRepairPlan, run_repair_source
from taskcompendium.pipeline.repair_records import RepairReceipt, RepairStatus
from taskcompendium.pipeline.task_spec_repair_stages import (
    ROW_KIND,
    dropped_verifier_verdict_stage,
    pytest_missing_import_stage,
    task_spec_repair_identity,
)
from taskcompendium.pipeline.verification import verify_task
from taskcompendium.runtime import grading as grading_runtime
from taskcompendium.runtime.grading import (
    SPEC_PATH,
    STAGING_ARCHIVE,
    _relay_script_judge,
    grade_empty_in_sandbox,
    grade_in_sandbox,
)
from taskcompendium.runtime.models import RuntimeEvidence, grading_attempt
from taskcompendium.runtime.resources import inline_resource
from taskcompendium.runtime.shell import CONTROL_PATH, OUTPUT_PATH
from taskcompendium.runtime.task_grading import grade_task

GRADER_IMAGE = "fixture@sha256:" + "a" * 64
GRADER_ENVIRONMENT = EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=GRADER_IMAGE)
GRADER_MACHINE = MachineSpec(DockerImage(GRADER_IMAGE))
EXITED = Result(0, b"", b"", False, False, ExitReason.EXITED)


@pytest.fixture
def shell_task():
    source = Source(dataset="mock/shell-files", revision="1", row="0", importer_revision="1")
    return TaskSpec(
        id="shell-0",
        source=source,
        context=ConversationInput(
            events=(TextMessage(role="user", content="Read people.csv and save the selected names."),)
        ),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=GRADER_IMAGE,
            capabilities=("shell", "filesystem"),
        ),
        resources=ResourceGroups(
            worker=(inline_resource("workspace/people.csv", b"name,team\nperson-0-0,team-0\nperson-0-1,other\n"),),
            oracle=(inline_resource(CONTROL_PATH.lstrip("/"), b"#!/bin/sh\ntrue\n"),),
        ),
        output_paths=(OUTPUT_PATH,),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=NoGrader(reason="Test overrides the grader where needed"),
    )


def finished(task: TaskSpec) -> ConversationTrace:
    """The conversation of an agent that worked in its machine and then stopped."""
    return ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content="done")))


@dataclass
class FileMachine(ShellboxMachine):
    """External machine boundary with uploaded files and bounded capture reads."""

    files: dict[str, bytes] = field(default_factory=dict)
    closed: bool = False

    async def run(self, command: Command):
        if command.argv[0] == "mkdir":
            return EXITED
        if command.argv[0] == "tar":
            with tarfile.open(fileobj=io.BytesIO(self.files[command.argv[2]])) as archive:
                for member in archive:
                    stream = archive.extractfile(member)
                    assert stream is not None
                    self.files["/" + member.name] = stream.read()
            return EXITED
        if command.argv[:2] == ("rm", "-f"):
            for path in command.argv[2:]:
                self.files.pop(path, None)
            return EXITED
        path = command.argv[4]
        data = self.files.get(path)
        if data is None:
            return Result(44, b"", b"", False, False, ExitReason.EXITED)
        limit = command.output_limit_bytes
        return Result(0, data[:limit], b"", len(data) > limit, False, ExitReason.EXITED)

    async def upload(self, source: Path, target: str):
        self.files[target] = source.read_bytes()

    async def download(self, source: str, target: Path):
        target.write_bytes(self.files[source])

    async def close(self):
        self.closed = True


@dataclass
class FileMachines(DockerMachineFactory):
    backend = Backend.DOCKER
    machines: list[FileMachine] = field(default_factory=list)

    async def create(self, spec):
        machine = FileMachine()
        self.machines.append(machine)
        return machine


class CodePreparationMachine(FileMachine):
    """Model a code grader whose preparation requires the staged answer."""

    async def run(self, command: Command):
        prepares = any("/tests/prepare.py" in argument for argument in command.argv)
        runs = any("/app/program.py" in argument for argument in command.argv)
        if prepares:
            if self.files.get("/app/answer.txt") != b"7":
                return Result(1, b"", b"answer unavailable", False, False, ExitReason.EXITED)
            self.files["/app/program.py"] = b"prepared"
        if runs:
            if "/app/program.py" not in self.files:
                return Result(1, b"", b"program unavailable", False, False, ExitReason.EXITED)
            self.files["/app/reward.json"] = b'{"reward": 1.0}'
        if prepares or runs:
            return EXITED
        return await super().run(command)


class CodePreparationMachines(FileMachines):
    async def create(self, spec):
        machine = CodePreparationMachine()
        self.machines.append(machine)
        return machine


@pytest.mark.asyncio
async def test_python_code_grader_prepares_after_staging_answer():
    source = Source(dataset="fixture", revision="1", row="0", importer_revision="1")
    row = RawRow(
        id="code-0",
        source=source,
        data={
            "evaluation_prompt": "Find the output.",
            "code": "def f(x): return x",
            "input": "7",
            "output": "7",
            "direction": "output",
        },
    )
    task = convert_python(row, ConversionContext(inputs={}, grader_environment=GRADER_ENVIRONMENT), suite="cruxeval")
    conversation = ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content="7")))

    result = await grade_in_sandbox(
        task, GradingAttempt(conversation), ShellboxContext((CodePreparationMachines(),)), GRADER_MACHINE
    )

    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error


def test_resource_upload_preserves_nested_bytes_executable_modes_and_last_write(local_machine_environment):
    _, factory = local_machine_environment
    resources = (
        inline_resource("app/value.txt", b"old"),
        inline_resource("app/value.txt", b"answer\n"),
        inline_resource("app/bin/read.sh", b"#!/bin/sh\ncat /app/value.txt\n").model_copy(update={"mode": "755"}),
        inline_resource("tests/opaque.bin", b"\x00\xff"),
    )

    async def scenario():
        machine = await factory.create(MachineSpec(HostImage()))
        try:
            initialized = await machine.run(Command(("mkdir", "-p", "/app")))
            assert initialized.exit_code == 0
            permissions = await machine.run(Command(("chmod", "700", "/app")))
            assert permissions.exit_code == 0
            for resource in resources:
                await machine.upload_resource(resource)
            result = await machine.run(Command(("/app/bin/read.sh",)))
            assert (result.exit_code, result.stdout) == (0, b"answer\n")
            opaque = await machine.run(Command(("cat", "/tests/opaque.bin")))
            assert (opaque.exit_code, opaque.stdout) == (0, b"\x00\xff")
            mode = await machine.run(Command(("stat", "-c", "%a", "/app")))
            assert (mode.exit_code, mode.stdout) == (0, b"700\n")
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("entrypoint", ["grade", "empty"])
def test_grader_build_rejects_a_machine_not_built_from_its_dockerfile(shell_task, entrypoint):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM mutable:latest"),)),
    )
    task = shell_task.model_copy(
        update={
            "grader": ScriptGrader(argv=("true",), answer_path=None, placement=GraderMachine(environment=environment))
        }
    )
    machines = FileMachines()
    with pytest.raises(UnsupportedMachineSpec):
        if entrypoint == "grade":
            asyncio.run(
                grade_in_sandbox(task, GradingAttempt(finished(task)), ShellboxContext((machines,)), GRADER_MACHINE)
            )
        else:
            asyncio.run(grade_empty_in_sandbox(task, ShellboxContext((machines,)), GRADER_MACHINE))
    assert machines.machines == []


@dataclass(kw_only=True)
class LocalGradingMachine(ShellboxProcessMachine):
    """Run grading commands as host subprocesses under ``root``, translating absolute container paths."""

    root: Path
    workdir: str
    env: dict[str, str] = field(default_factory=dict)
    remove_exit_code: int = 0
    closed: bool = False

    def local(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    def local_arguments(self, arguments) -> list[str]:
        # The program is the host's; absolute paths among its arguments are under the machine root.
        program, *rest = arguments
        return [program, *(str(self.local(value)) if value.startswith("/") else value for value in rest)]

    async def upload(self, source: Path, target: str):
        path = self.local(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source.read_bytes())

    async def download(self, source: str, target: Path):
        target.write_bytes(self.local(source).read_bytes())

    async def close(self):
        self.closed = True

    async def open_process(self, command: Command) -> SubprocessSession:
        process = await asyncio.create_subprocess_exec(
            *self.local_arguments(command.argv),
            cwd=self.local(command.cwd or self.workdir),
            env={**os.environ, **self.env, **command.env},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        async def stop() -> None:
            if process.returncode is None:
                process.kill()
            await process.wait()

        return SubprocessSession(process, stop=stop)

    async def run(self, command: Command):
        program = command.argv[0]
        if command.argv[:2] == ("rm", "-f"):
            if self.remove_exit_code and STAGING_ARCHIVE in command.argv:
                return Result(self.remove_exit_code, b"", b"cleanup failed", False, False, ExitReason.EXITED)
            for path in command.argv[2:]:
                self.local(path).unlink(missing_ok=True)
            return EXITED
        if command.argv[:2] == ("mkdir", "-p"):
            for path in command.argv[2:]:
                self.local(path).mkdir(parents=True, exist_ok=True)
            return EXITED
        if command.argv[:2] == ("tar", "-xf"):
            with tarfile.open(self.local(command.argv[2])) as archive:
                archive.extractall(self.root, filter="data")
            return EXITED
        argv = self.local_arguments(command.argv)
        env = {**os.environ, **self.env, **command.env}
        if program == "python3":
            argv[0] = sys.executable
            env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
            if SPEC_PATH in command.argv:
                spec_path = self.local(SPEC_PATH)
                spec = spec_from_table(tomllib.loads(spec_path.read_text()))
                if isinstance(spec, ScriptSpec):
                    spec_path.write_text(render_spec(replace(spec, workspace=str(self.local("/app")))))
                argv.extend(("--logs-dir", str(self.local("/logs/verifier"))))
        else:
            assert program in {"bash", "sh", "/bin/sh"}, command.argv
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=self.local(command.cwd or self.workdir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        return Result(process.returncode, stdout, stderr, False, False, ExitReason.EXITED)


@dataclass
class LocalGradingMachines(DockerMachineFactory):
    root: Path
    remove_exit_code: int = 0
    machines: list[LocalGradingMachine] = field(default_factory=list)
    backend = Backend.DOCKER

    async def create(self, spec):
        (self.root / spec.workdir.lstrip("/")).mkdir(parents=True, exist_ok=True)
        machine = LocalGradingMachine(
            root=self.root, workdir=spec.workdir, env=dict(spec.env), remove_exit_code=self.remove_exit_code
        )
        self.machines.append(machine)
        return machine


@pytest.fixture
def trusted_bootstrap_task(shell_task):
    script = (
        b"import json, os, subprocess, sys\n"
        b"from pathlib import Path\n"
        b"workspace = Path(os.environ['VERIFYIT_WORKSPACE'])\n"
        b"expected = json.loads((Path(os.environ['VERIFYIT_TESTS_DIR']) / 'config.json').read_text())['expected']\n"
        b"result = subprocess.run([sys.executable, str(workspace / 'numbers.py')], capture_output=True)\n"
        b"reward = float(result.returncode == 0 and result.stdout.strip() == expected.encode())\n"
        b"(Path(os.environ['VERIFYIT_LOGS_DIR']) / 'verdict.json').write_text(\n"
        b"    json.dumps({'status': 'scored', 'reward': reward, 'detail': {}}))\n"
    )
    package = verifyit_package(
        ScriptSpec(path="grader.py", verdict_file="verdict.json", timeout=60),
        (inline_resource("grader.py", script), inline_resource("config.json", b'{"expected": "42"}')),
        placement=GraderMachine(environment=GRADER_ENVIRONMENT),
    )
    task = shell_task.model_copy(
        update={
            "output_paths": ("/app/numbers.py",),
            "grader": package.grader,
            "resources": shell_task.resources.model_copy(update={"verifier": package.resources}),
        }
    )
    return TaskSpec.model_validate_json(task.model_dump_json())


@pytest.mark.parametrize("content", ["", " \n"])
@pytest.mark.parametrize("policy", [EmptyOutputPolicy.GRADE, EmptyOutputPolicy.ZERO])
@pytest.mark.asyncio
async def test_sandbox_verifyit_honors_the_declared_empty_text_policy(tmp_path, content, policy):
    package = verifyit_package(
        ExactSpec(expected=("",), empty_output=policy), placement=GraderMachine(environment=GRADER_ENVIRONMENT)
    )
    task = TaskSpec(
        id="empty-text",
        source=Source(dataset="fixture/empty-text", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Submit an empty answer."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        resources=ResourceGroups(verifier=package.resources),
        grader=package.grader,
    )
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=content)))
    )
    result = await grade_in_sandbox(task, attempt, ShellboxContext((LocalGradingMachines(tmp_path),)), GRADER_MACHINE)
    expected = (Outcome.GRADED, 1.0) if policy is EmptyOutputPolicy.GRADE else (Outcome.SUBMISSION_FAILURE, 0.0)
    assert (result.status, result.reward) == expected


@pytest.mark.parametrize(
    "output_path, candidate_modules, unrelated_import, expected_modules, status",
    [
        pytest.param(
            "/app/calculator.py", ("helpers",), False, ("helpers", "calculator"), Outcome.GRADED, id="declared-module"
        ),
        pytest.param("/app", (), False, (), Outcome.INVALID_TASK, id="workspace-capture"),
        pytest.param("/app", ("calculator",), False, ("calculator",), Outcome.GRADED, id="declared-workspace-module"),
        pytest.param("/app/calculator.py", (), True, ("calculator",), Outcome.INVALID_TASK, id="mixed-missing-imports"),
    ],
)
@pytest.mark.asyncio
async def test_sandbox_pytest_empty_submission_uses_declared_outputs(
    shell_task, tmp_path, output_path, candidate_modules, unrelated_import, expected_modules, status
):
    tests = [
        inline_resource("test_calculator.py", b"from calculator import add\n\ndef test_add(): assert add(2, 3) == 5\n")
    ]
    if unrelated_import:
        tests.append(inline_resource("test_dependency.py", b"import missing_fixture_dependency\n"))
    task = workspace_task(
        RawRow(shell_task.id, shell_task.source, {}),
        instruction="Implement add in calculator.py.",
        spec=PytestSpec(
            paths=tuple(f"../tests/{test.path}" for test in tests),
            python=sys.executable,
            candidate_modules=candidate_modules,
        ),
        environment=GRADER_ENVIRONMENT,
        grader_environment=GRADER_ENVIRONMENT,
        output_paths=(output_path,),
        verifier=tuple(tests),
    )
    task = TaskSpec.model_validate_json(task.model_dump_json())
    assert isinstance(task.grader, VerifyitGrader)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, PytestSpec)
    assert spec.candidate_modules == expected_modules

    empty_machines = ShellboxContext((LocalGradingMachines(tmp_path / "empty"),))
    empty = await grade_empty_in_sandbox(task, empty_machines, GRADER_MACHINE)
    assert (empty.status, empty.reward) == (status, 0.0 if status is Outcome.GRADED else None), empty.error
    if status is Outcome.GRADED:
        attempt = GradingAttempt(finished(task), {"/app/calculator.py": b"def add(a, b): return a + b\n"})
        complete_machines = ShellboxContext((LocalGradingMachines(tmp_path / "complete"),))
        complete = await grade_in_sandbox(task, attempt, complete_machines, GRADER_MACHINE)
        assert (complete.status, complete.reward) == (Outcome.GRADED, 1.0), complete.error


@pytest.mark.asyncio
@pytest.mark.parametrize("positive_control", ["missing", "passing", "failing"])
async def test_pytest_repair_requires_both_controls(shell_task, tmp_path, positive_control):
    task = workspace_task(
        RawRow(shell_task.id, shell_task.source, {}),
        instruction="Create a Python file at /app/calculator.py implementing add.",
        spec=PytestSpec(paths=("../tests/test_calc.py",), python=sys.executable, candidate_modules=("app.calculator",)),
        environment=GRADER_ENVIRONMENT,
        grader_environment=GRADER_ENVIRONMENT,
        output_paths=("/app",),
        verifier=(
            inline_resource("test_calc.py", b"from calculator import add\n\ndef test_add(): assert add(2, 3) == 5\n"),
        ),
    )
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([{"task_spec": task.model_dump_json()}]), source)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(
            {
                "task_id": task.id,
                "status": "invalid_task",
                "error": "pytest tests require modules missing from the grader environment: calculator",
            }
        )
        + "\n"
    )
    code = b"# private-control-fixture\ndef add(a, b): return a + b\n"
    if positive_control == "failing":
        code = code.replace(b"a + b", b"0")
    encoded = base64.b64encode(code)
    review = {}
    if positive_control != "missing":
        review[task.id] = ReviewedRepair(correct_files={"/app/calculator.py": encoded})
    out = tmp_path / "out"
    async with ShellboxContext((LocalGradingMachines(tmp_path / "machines"),)) as machines:
        summary = await run_pytest_missing_import_repair(
            source=str(source),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            cases_path=cases,
            output=out,
            review=review,
            machines=machines,
        )
    audit_text = (out / "repair-audit.jsonl").read_text()
    audit = json.loads(audit_text)
    controls = audit["controls"]
    assert controls["original_empty"]["status"] == "invalid_task"
    assert controls["repaired_empty"]["status"] == "graded"
    assert controls["repaired_empty"]["reward"] == 0.0
    staged = pq.read_table(out / "verified-tasks.parquet").to_pylist()
    if positive_control == "missing":
        assert summary["counts"] == {"needs_correct_control": 1}
        assert controls["repaired_correct"] is None
        assert "receipt" not in audit
        assert not staged
        return

    receipt = RepairReceipt.model_validate(audit["receipt"])
    assert receipt.finding.source == task.source
    assert receipt.finding.input_sha256 == canonical_sha256(task.model_dump(mode="json"))
    assert receipt.evidence_sha256 == canonical_sha256(controls)
    assert encoded.decode() not in audit_text
    assert "private-control-fixture" not in audit_text
    if positive_control == "failing":
        assert summary["counts"] == {"controls_failed": 1}
        assert controls["repaired_correct"]["reward"] == 0.0
        assert receipt.status == RepairStatus.CONTROLS_FAILED
        assert receipt.output_sha256 is None
        assert not staged
    else:
        assert summary["counts"] == {"verified": 1}
        assert controls["repaired_correct"]["status"] == "graded"
        assert controls["repaired_correct"]["reward"] == 1.0
        (row,) = staged
        repaired = TaskSpec.model_validate_json(row["task_spec"])
        assert repaired.resources == task.resources
        assert receipt.status == RepairStatus.VERIFIED
        assert receipt.output_sha256 == row["task_sha256"] == canonical_sha256(repaired.model_dump(mode="json"))
        assert encoded.decode() not in row["task_spec"]
        assert "private-control-fixture" not in row["task_spec"]

        digest = task_spec_repair_identity(task).sha256
        original_empty = GradeResult(Outcome.INVALID_TASK, None, json.loads(cases.read_text())["error"])
        stage = pytest_missing_import_stage(
            {digest: original_empty},
            {digest: review[task.id]},
            machines=ShellboxContext((LocalGradingMachines(tmp_path / "composed"),)),
        )
        plan = SourceRepairPlan(input_sha256="1" * 64, row_kind=ROW_KIND, repairs=(PYTEST_REPAIR_ID,), mode="repair")
        composed = await anext(
            run_repair_source(
                plan,
                input_sha256=plan.input_sha256,
                rows=(task,),
                identify=task_spec_repair_identity,
                stages={PYTEST_REPAIR_ID: stage},
            )
        )
        assert composed.row == repaired
        assert composed.receipts[0].output_sha256 == receipt.output_sha256


@pytest.fixture
def verdict_writing_task(shell_task):
    script = (
        b"import sys\n"
        b"from pathlib import Path\n"
        b"from verifyit.grade import Reward, Status, write_reward\n"
        b"submission = Path(sys.argv[2]).read_bytes()\n"
        b"logs = Path(sys.argv[1])\n"
        b"write_reward(logs, Reward(float(submission == b'correct'), Status.SCORED, {'tests_run': 1}))\n"
        b"if submission == b'legacy-only': (logs / 'verdict.json').unlink()\n"
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py", "/logs/verifier", OUTPUT_PATH),
        placement=GraderMachine(environment=GRADER_ENVIRONMENT),
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
    )
    return shell_task.model_copy(
        update={"grader": grader, "resources": ResourceGroups(verifier=(inline_resource("grade.py", script),))}
    )


@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.asyncio
async def test_detects_verdict_evidence_lost_by_numeric_reward(verdict_writing_task, tmp_path, passed):
    task = verdict_writing_task
    attempt = GradingAttempt(finished(task), {OUTPUT_PATH: b"correct" if passed else b"wrong"})
    legacy_root = tmp_path / "legacy"
    legacy = await grade_in_sandbox(task, attempt, ShellboxContext((LocalGradingMachines(legacy_root),)), GRADER_MACHINE)
    logs = legacy_root / "logs/verifier"
    snapshot = RewardFileObservation(
        canonical_sha256(task.model_dump(mode="json")),
        legacy.diagnostics["exit_code"],
        (logs / "reward.txt").read_bytes(),
        (logs / "verdict.json").read_bytes(),
    )
    finding = detect_dropped_verifier_verdict(task, snapshot)
    assert finding is not None
    assert finding.source == task.source
    assert finding.input_sha256 == snapshot.input_sha256
    assert legacy.detail is None

    structured_task = with_structured_reward(task, finding)
    with pytest.raises(ValueError, match="does not match"):
        with_structured_reward(task.model_copy(update={"id": "new-id"}), finding)
    replay = await grade_in_sandbox(
        structured_task, attempt, ShellboxContext((LocalGradingMachines(tmp_path / "structured"),)), GRADER_MACHINE
    )
    assert (legacy.status, legacy.reward) == (replay.status, replay.reward) == (Outcome.GRADED, float(passed))
    assert replay.detail == {"tests_run": 1}
    assert detect_dropped_verifier_verdict(task, replace(snapshot, exit_code=1)) is None
    assert (
        detect_dropped_verifier_verdict(task, replace(snapshot, numeric_reward=str(float(not passed)).encode())) is None
    )
    assert detect_dropped_verifier_verdict(task, replace(snapshot, structured_verdict=b"")) is None
    assert detect_dropped_verifier_verdict(task, replace(snapshot, input_sha256="0" * 64)) is None
    assert detect_dropped_verifier_verdict(structured_task, snapshot) is None

    if passed:
        wrong = GradingAttempt(finished(task), {OUTPUT_PATH: b"wrong"})
        stage = dropped_verifier_verdict_stage(
            {snapshot.input_sha256: snapshot},
            {snapshot.input_sha256: (attempt, wrong)},
            machines=ShellboxContext((LocalGradingMachines(tmp_path / "composed"),)),
        )
        plan = SourceRepairPlan(input_sha256="1" * 64, row_kind=ROW_KIND, repairs=(VERDICT_REPAIR_ID,), mode="repair")
        composed = await anext(
            run_repair_source(
                plan,
                input_sha256=plan.input_sha256,
                rows=(task,),
                identify=task_spec_repair_identity,
                stages={VERDICT_REPAIR_ID: stage},
            )
        )
        assert composed.row == structured_task
        assert composed.receipts[0].status == RepairStatus.VERIFIED


@pytest.mark.parametrize("incorrect", [b"wrong", b"legacy-only", b"correct"])
@pytest.mark.asyncio
async def test_verdict_repair_stages_only_after_both_controls(verdict_writing_task, tmp_path, incorrect):
    task = verdict_writing_task
    trace = finished(task)
    result = await run_dropped_verifier_verdict_repair(
        task,
        correct=GradingAttempt(trace, {OUTPUT_PATH: b"correct"}),
        incorrect=GradingAttempt(trace, {OUTPUT_PATH: incorrect}),
        machines=ShellboxContext((LocalGradingMachines(tmp_path),)),
    )
    assert result is not None
    if incorrect == b"wrong":
        assert result.receipt.status == RepairStatus.VERIFIED
        assert result.task is not None
        assert result.receipt.output_sha256 == canonical_sha256(result.task.model_dump(mode="json"))
        before, after = task.model_dump(mode="json"), result.task.model_dump(mode="json")
        after["grader"]["reward"]["files"] = before["grader"]["reward"]["files"]
        assert before == after
    else:
        assert result.receipt.status == RepairStatus.CONTROLS_FAILED
        assert result.receipt.output_sha256 is None
        assert result.task is None


@pytest.mark.parametrize("policy", [EmptyOutputPolicy.GRADE, EmptyOutputPolicy.ZERO])
@pytest.mark.asyncio
async def test_script_grader_can_record_metrics_for_empty_answers(tmp_path, shell_task, policy):
    script = (
        b"import json, sys\nfrom pathlib import Path\n"
        b"assert not Path(sys.argv[1]).read_text().strip()\n"
        b"Path(sys.argv[2]).write_text(json.dumps({'status':'scored','reward':0,"
        b"'detail':{'metrics':{'instruction_accuracy':0}}}))\n"
    )
    task = shell_task.model_copy(
        update={
            "answer_type": AnswerType.TEXT,
            "output_paths": (),
            "grader": ScriptGrader(
                argv=("python3", "/tests/grade.py", "/app/answer.txt", "/logs/verifier/verdict.json"),
                placement=GraderMachine(environment=GRADER_ENVIRONMENT),
                empty_output=policy,
                reward=FileReward(
                    files=(RewardFile(path="/logs/verifier/verdict.json", format=RewardFileFormat.VERDICT_JSON),)
                ),
            ),
            "resources": ResourceGroups(verifier=(inline_resource("grade.py", script),)),
        }
    )
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=" \n")))
    )
    result = await grade_in_sandbox(task, attempt, ShellboxContext((LocalGradingMachines(tmp_path),)), GRADER_MACHINE)
    if policy is EmptyOutputPolicy.GRADE:
        assert (result.status, result.reward, result.detail) == (
            Outcome.GRADED,
            0.0,
            {"metrics": {"instruction_accuracy": 0}},
        )
    else:
        assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


@pytest.mark.parametrize(
    "status,exit_code,expected",
    [
        ("infra_error", 0, Outcome.INFRA_ERROR),
        ("invalid_task", 0, Outcome.INVALID_TASK),
        ("scored", 1, Outcome.INFRA_ERROR),
    ],
)
@pytest.mark.asyncio
async def test_script_verdict_retains_unscored_failures(tmp_path, script_grading_task, status, exit_code, expected):
    script = (
        b"import json, sys\nfrom pathlib import Path\n"
        b"Path(sys.argv[1]).write_text(json.dumps({'status':sys.argv[2],'reward':0,"
        b"'detail':{'error':'unavailable dependency','metrics':{}}}))\n"
        b"raise SystemExit(int(sys.argv[3]))\n"
    )
    task = script_grading_task.model_copy(
        update={
            "grader": script_grading_task.grader.model_copy(
                update={
                    "argv": ("python3", "/tests/grade.py", "/logs/verifier/verdict.json", status, str(exit_code)),
                    "reward": FileReward(
                        files=(RewardFile(path="/logs/verifier/verdict.json", format=RewardFileFormat.VERDICT_JSON),)
                    ),
                }
            ),
            "resources": ResourceGroups(verifier=(inline_resource("grade.py", script),)),
        }
    )
    result = await grade_in_sandbox(
        task, GradingAttempt(finished(task)), ShellboxContext((LocalGradingMachines(tmp_path),)), GRADER_MACHINE
    )
    assert (result.status, result.reward) == (expected, None)
    if not exit_code:
        assert result.error == "unavailable dependency"


def test_script_judge_receives_explicit_connection_without_serializing_credentials(tmp_path, shell_task, judge_server):
    script = (
        b"import json, sys\nfrom dataclasses import asdict\nfrom pathlib import Path\n"
        b"from verifyit.spec import parse_spec\n"
        b"from verifyit.modes.grade_judge import grade_judge_candidate\n"
        b"spec = parse_spec((Path(__file__).parent / 'judge.toml').read_text())\n"
        b"result = grade_judge_candidate(spec, Path(sys.argv[1]).read_text())\n"
        b"Path(sys.argv[2]).write_text(json.dumps(asdict(result)))\n"
    )
    task = shell_task.model_copy(
        update={
            "answer_type": AnswerType.TEXT,
            "output_paths": (),
            "resources": ResourceGroups(verifier=(inline_resource("grade.py", script),)),
            "grader": ScriptGrader(
                argv=("python3", "/tests/grade.py", "/app/answer.txt", "/logs/verifier/verdict.json"),
                placement=GraderMachine(environment=GRADER_ENVIRONMENT),
                reward=FileReward(
                    files=(RewardFile(path="/logs/verifier/verdict.json", format=RewardFileFormat.VERDICT_JSON),)
                ),
                judge=JudgeSpec(
                    references=("12",),
                    rubric=RUBRIC_LABELS,
                    exact_gate=False,
                    prompt_template="Reference: {reference}\nCandidate: {candidate}",
                    label_scores={"PASS": 1.0, "FAIL": 0.0},
                ),
            ),
        }
    )
    task = TaskSpec.model_validate_json(task.model_dump_json())
    connection = JudgeConnection(
        f"http://127.0.0.1:{judge_server.server_port}/v1", "runtime-private-key", default_model="pinned-judge"
    )
    result = grade_task(
        task,
        GradingAttempt(
            ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content="twelve")))
        ),
        machines=ShellboxContext((LocalGradingMachines(tmp_path),)),
        request=GRADER_MACHINE,
        judge_connection=connection,
    )
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result
    [request] = judge_server.requests
    assert request["model"] == "pinned-judge"
    assert request["messages"][-1]["content"] == "Reference: 12\nCandidate: twelve"
    assert "runtime-private-key" not in task.model_dump_json()


@pytest.mark.asyncio
async def test_daytona_script_judge_uses_a_host_credential(tmp_path, script_grading_task, judge_server, monkeypatch):
    class DaytonaGradingMachines(LocalGradingMachines):
        backend = Backend.DAYTONA

    handle_request = httpx.AsyncHTTPTransport.handle_async_request

    async def check_judge_timeout(transport, request):
        assert request.extensions["timeout"]["read"] == 240
        return await handle_request(transport, request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", check_judge_timeout)
    script = b"""
import json, os, urllib.error, urllib.request

url = os.environ['VERIFYIT_JUDGE_BASE_URL']
body = json.dumps({'model': os.environ['VERIFYIT_JUDGE_MODEL'], 'top_k': 20}).encode()
try:
    urllib.request.urlopen(urllib.request.Request(url + '/files', data=body))
except urllib.error.HTTPError as error:
    assert error.code == 404
else:
    raise AssertionError('An undeclared route was accepted')
request = urllib.request.Request(url + '/chat/completions', data=body, headers={'Authorization': 'Bearer guest-key'})
with urllib.request.urlopen(request) as response:
    print(float(json.load(response)['choices'][0]['message']['content'] == 'PASS'))
"""
    task = script_grading_task.model_copy(
        update={
            "grader": ScriptGrader(
                argv=("python3", "/tests/grade.py"),
                placement=GraderMachine(environment=GRADER_ENVIRONMENT),
                answer_path=None,
                judge=JudgeSpec(references=("PASS",), request_timeout=240),
            ),
            "resources": ResourceGroups(verifier=(inline_resource("grade.py", script),)),
        }
    )
    machines = DaytonaGradingMachines(tmp_path)
    connection = JudgeConnection(
        f"http://127.0.0.1:{judge_server.server_port}/v1", "host-only-key", default_model="pinned-judge"
    )
    result = await grade_in_sandbox(
        task,
        GradingAttempt(finished(task)),
        ShellboxContext((machines,)),
        GRADER_MACHINE,
        judge_connection=connection,
    )

    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result
    assert judge_server.requests == [{"model": "pinned-judge", "top_k": 20}]
    assert judge_server.authorization == ["Bearer host-only-key"]
    [machine] = machines.machines
    assert "host-only-key" not in machine.env.values()
    assert machine.closed
    assert "host-only-key" not in json.dumps(result.diagnostics)
    assert all(b"host-only-key" not in path.read_bytes() for path in (tmp_path / "tests").rglob("*") if path.is_file())


@pytest.mark.parametrize("candidate,expected", [(b"print(42)\n", 1.0), (b"raise RuntimeError('candidate')\n", 0.0)])
@pytest.mark.asyncio
async def test_trusted_grader_bootstrap_excludes_submitted_stdlib_names(
    tmp_path, trusted_bootstrap_task, candidate, expected
):
    task = trusted_bootstrap_task
    attempt = GradingAttempt(finished(task), {"/app/numbers.py": candidate})
    result = await grade_in_sandbox(task, attempt, ShellboxContext((LocalGradingMachines(tmp_path),)), GRADER_MACHINE)
    assert (result.status, result.reward) == (Outcome.GRADED, expected), result.error


@pytest.mark.parametrize("remove_exit_code", [0, 1])
@pytest.mark.asyncio
async def test_private_fixture_archive_removed_before_grading_or_grader_never_runs(
    tmp_path, trusted_bootstrap_task, remove_exit_code
):
    machines = LocalGradingMachines(tmp_path, remove_exit_code=remove_exit_code)
    attempt = GradingAttempt(finished(trusted_bootstrap_task), {"/app/numbers.py": b"print(42)\n"})
    result = await grade_in_sandbox(trusted_bootstrap_task, attempt, ShellboxContext((machines,)), GRADER_MACHINE)
    archive = tmp_path / STAGING_ARCHIVE.lstrip("/")
    assert (tmp_path / "tests/config.json").is_file()
    assert machines.machines[0].closed
    if remove_exit_code:
        assert (result.status, result.reward, result.failure) == (Outcome.INFRA_ERROR, None, GradingFailure.EXECUTION)
        assert archive.is_file()
        assert not (tmp_path / "logs/verifier/verdict.json").exists()
    else:
        assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error
        assert not archive.exists()


SCRIPT_GRADER = (
    b"#!/bin/bash\n"
    b"if [ -f numbers.py ]; then\n"
    b'  if [ "$(python3 numbers.py 2>/dev/null)" = 42 ]; then reward=1; else reward=0; fi\n'
    b'elif [ -f state.json ] && python3 -c \'import json; assert json.load(open("state.json")) == {"ready": True}\'\n'
    b"then reward=1\n"
    b"else reward=0\n"
    b"fi\n"
    b"printf '%s\\n' \"$reward\" > ../logs/verifier/reward.txt\n"
)


@pytest.fixture
def script_grading_task(trusted_bootstrap_task):
    grader = ScriptGrader(
        argv=("bash", "/tests/test.sh"),
        placement=GraderMachine(environment=GRADER_ENVIRONMENT),
        answer_path=None,
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        timeout=30,
    )
    task = trusted_bootstrap_task.model_copy(
        update={
            "grader": grader,
            "resources": trusted_bootstrap_task.resources.model_copy(
                update={"verifier": (inline_resource("test.sh", SCRIPT_GRADER),)}
            ),
        }
    )
    return TaskSpec.model_validate_json(task.model_dump_json())


@pytest.mark.parametrize("candidate,reward", [(b"print(42)\n", 1.0), (b"print(0)\n", 0.0)])
def test_script_grader_scores_captured_files_in_sandbox_and_task_grading(
    tmp_path, script_grading_task, candidate, reward
):
    factory = LocalGradingMachines(tmp_path)
    attempt = grading_attempt(finished(script_grading_task), RuntimeEvidence({"/app/numbers.py": candidate}, "{}"))
    sandbox = asyncio.run(grade_in_sandbox(script_grading_task, attempt, ShellboxContext((factory,)), GRADER_MACHINE))
    runtime = grade_task(script_grading_task, attempt, machines=ShellboxContext((factory,)), request=GRADER_MACHINE)
    assert (sandbox.status, sandbox.reward) == (Outcome.GRADED, reward)
    assert (runtime.status, runtime.reward) == (Outcome.GRADED, reward)
    assert (tmp_path / "tests/test.sh").read_bytes() == SCRIPT_GRADER
    assert all(machine.closed for machine in factory.machines)


def test_native_action_judge_exact_gate_receives_the_semantic_action(shell_task):
    candidate = '{"arguments":{"index":3},"name":"lookup","type":"function_call"}'
    package = verifyit_package(
        JudgeSpec(
            references=("Use the lookup function.",),
            rubric=RUBRIC_LABELS,
            system_prompt="Grade the proposed action.",
            prompt_template="Reference: {reference}\nCandidate: {candidate}",
            label_scores={"PASS": 1.0, "FAIL": 0.0},
            exact_gate_answers=(candidate,),
            exact_gate_label="PASS",
        ),
        placement=GraderMachine(environment=GRADER_ENVIRONMENT),
    )
    task = shell_task.model_copy(
        update={
            "context": ConversationInput(events=(TextMessage(role="user", content="Look up index 3."),)),
            "final_tools": (FunctionDefinition(name="lookup", parameters={"type": "object"}),),
            "answer_type": AnswerType.NATIVE_ACTION,
            "answer_format": FinalAction(require_call=True, max_calls=1),
            "grader": package.grader,
            "resources": ResourceGroups(verifier=package.resources),
            "output_paths": (),
        }
    )
    action = AssistantToolCalls(
        calls=(ConversationToolCall(call_id="transport-only", name="lookup", arguments={"index": 3}),)
    )
    attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, action)))

    result = grade_task(
        task,
        attempt,
    )

    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error


@pytest.mark.parametrize("state,reward", [('{"ready":true}', 1.0), ('{"ready":false}', 0.0)])
def test_script_grader_reads_captured_state(tmp_path, script_grading_task, state, reward):
    task = script_grading_task.model_copy(update={"answer_type": AnswerType.STATE, "output_paths": ()})
    result = grade_task(
        task,
        grading_attempt(finished(task), RuntimeEvidence({}, state)),
        machines=ShellboxContext((LocalGradingMachines(tmp_path),)),
        request=GRADER_MACHINE,
    )
    assert (result.status, result.reward) == (Outcome.GRADED, reward)


class UnavailableMachines(DockerMachineFactory):
    backend = Backend.DOCKER

    async def create(self, spec):
        raise OSError("machine unavailable")


def test_grading_machine_failure_is_infrastructure_error(script_grading_task):
    attempt = GradingAttempt(finished(script_grading_task), {"/app/numbers.py": b"print(42)\n"})
    result = grade_task(
        script_grading_task, attempt, machines=ShellboxContext((UnavailableMachines(),)), request=GRADER_MACHINE
    )
    assert (result.status, result.reward) == (Outcome.INFRA_ERROR, None)


def test_no_grader_task_is_unavailable_without_a_grading_machine(shell_task):
    grader = shell_task.grader
    assert isinstance(grader, NoGrader)
    machines = FileMachines()
    attempt = GradingAttempt(finished(shell_task), {OUTPUT_PATH: b"person-0-0\n"})
    result = grade_task(shell_task, attempt, machines=ShellboxContext((machines,)), request=GRADER_MACHINE)
    assert (result.status, result.reward, result.error) == (Outcome.UNAVAILABLE, None, grader.reason)
    assert not machines.machines


@pytest.mark.asyncio
async def test_grader_setup_uses_prepared_cwd_before_explicit_grader_command(shell_task, tmp_path):
    grader = ScriptGrader(
        argv=("sh", "-c", 'test -f ../setup/prepared.csv && test "${PWD##*/}" = grading'),
        cwd="/grading",
        answer_path=None,
        reward=ExitCodeReward(),
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image=GRADER_IMAGE,
                working_directory="/setup",
                setup_commands=("cp ../workspace/people.csv prepared.csv",),
            )
        ),
    )
    task = shell_task.model_copy(update={"grader": grader, "output_paths": ()})
    result = await grade_in_sandbox(
        task, GradingAttempt(finished(task)), ShellboxContext((LocalGradingMachines(tmp_path),)), GRADER_MACHINE
    )
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error


@pytest.mark.asyncio
async def test_local_script_grader_stages_inputs_and_runs_setup_as_host_user(shell_task, local_machine_environment):
    environment, factory = local_machine_environment
    grader = ScriptGrader(
        argv=(
            "sh",
            "-c",
            f'test "$(id -u)" = {os.geteuid()} && test -f /setup/prepared.csv && test ! -e {STAGING_ARCHIVE}',
        ),
        cwd="/grading",
        answer_path=None,
        reward=ExitCodeReward(),
        placement=GraderMachine(
            environment=environment.model_copy(
                update={"working_directory": "/setup", "setup_commands": ("cp /workspace/people.csv prepared.csv",)}
            )
        ),
    )
    task = shell_task.model_copy(update={"grader": grader, "output_paths": ()})

    result = await grade_in_sandbox(
        task, GradingAttempt(finished(task)), ShellboxContext((factory,)), MachineSpec(HostImage())
    )

    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error


def test_nemo_import_accepts_untyped_source_messages_and_checks_actions():
    path = Path(__file__).parent / "fixtures/nemo/predicted-action.json"
    data = json.loads(path.read_text())
    for item in data["responses_create_params"]["input"]:
        if item.get("type") == "message" and item["role"] in {"system", "user"}:
            del item["type"]
    task = import_row(data, expected_sha256=canonical_sha256(data))
    assert all(check.status == CheckStatus.PASS for check in verify_task(task))
    assert task.context.events[-1].content == data["responses_create_params"]["input"][-1]["content"]


@pytest.mark.asyncio
async def test_grader_setup_cannot_overwrite_captured_candidate_files(shell_task, tmp_path):
    grader = ScriptGrader(
        argv=("sh", "-c", 'test "$(cat solution.txt)" = solved'),
        cwd="/app",
        answer_path=None,
        reward=ExitCodeReward(),
        placement=GraderMachine(
            environment=GRADER_ENVIRONMENT.model_copy(
                update={
                    "working_directory": "/app",
                    "setup_commands": ("test ! -e solution.txt && echo initial > solution.txt",),
                }
            )
        ),
    )
    task = shell_task.model_copy(update={"grader": grader, "output_paths": ("/app/solution.txt",)})
    result = await grade_in_sandbox(
        task,
        GradingAttempt(finished(task), files={"/app/solution.txt": b"solved\n"}),
        ShellboxContext((LocalGradingMachines(tmp_path),)),
        GRADER_MACHINE,
    )
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error


@pytest.mark.asyncio
async def test_script_judge_relay_rewrites_reasoning_effort_for_chat_and_responses(tmp_path, monkeypatch):
    def free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    upstream_port = free_port()
    received: list[tuple[str, dict]] = []

    async def upstream(request: HttpRequest) -> HttpResponse:
        received.append((request.path, json.loads(request.body)))
        return HttpResponse(200, b'{"ok":true}')

    machine = LocalGradingMachine(root=tmp_path, workdir="/")
    async with (
        asyncio.TaskGroup() as services,
        serve_http(machine, upstream, task_group=services, port=upstream_port) as upstream_url,
    ):
        relay_port = free_port()
        monkeypatch.setattr(grading_runtime, "JUDGE_RELAY_PORT", relay_port)
        connection = JudgeConnection(
            upstream_url + "/v1",
            "secret-key",
            extra_body={"provider": {"only": ["fireworks"], "allow_fallbacks": False}, "reasoning_effort": "low"},
        )
        async with (
            _relay_script_judge(machine, connection, request_timeout=10),
            httpx.AsyncClient(trust_env=False) as client,
        ):
            relay_url = f"http://127.0.0.1:{relay_port}/v1"
            chat = await client.post(
                f"{relay_url}/chat/completions",
                json={
                    "model": "meta/muse-spark-open",
                    "reasoning_effort": "high",
                    "reasoning": {"max_tokens": 2000},
                    "messages": [],
                },
            )
            responses = await client.post(
                f"{relay_url}/responses",
                json={
                    "model": "meta/muse-spark-open",
                    "reasoning": {"effort": "high", "max_tokens": 2000, "summary": "auto"},
                    "input": "grade this",
                },
            )
            assert (chat.status_code, responses.status_code) == (200, 200)

    assert received == [
        (
            "/v1/chat/completions",
            {
                "model": "meta/muse-spark-open",
                "reasoning_effort": "low",
                "messages": [],
                "provider": {"only": ["fireworks"], "allow_fallbacks": False},
            },
        ),
        (
            "/v1/responses",
            {
                "model": "meta/muse-spark-open",
                "reasoning": {"effort": "low", "summary": "auto"},
                "input": "grade this",
                "provider": {"only": ["fireworks"], "allow_fallbacks": False},
            },
        ),
    ]
