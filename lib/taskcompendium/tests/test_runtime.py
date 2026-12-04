# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Executable task evidence, reset behavior and curation replay."""

import asyncio
import io
import json
import os
import shutil
import subprocess
import tarfile
import urllib.error
import urllib.request
import venv
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
import tomli_w
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import (
    Backend,
    Command,
    DockerImage,
    ExitReason,
    HostImage,
    MachineSpec,
    PackageSpec,
    Result,
    UnsupportedMachineSpec,
)
from verifyit.modes.grade_judge import JudgeConnection, JudgeEndpointLocation
from verifyit.spec import (
    RUBRIC_LABELS,
    EmptyOutputPolicy,
    ExactSpec,
    JudgeSpec,
    ScriptSpec,
)

from taskcompendium.ejection import mark_unsolvable
from taskcompendium.examples.ejection import ejection_examples
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradingFailure, Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.importers.evalchemy.code import convert_python
from taskcompendium.importers.nemo_predicted_action import import_row
from taskcompendium.models import (
    AnswerCall,
    AnswerType,
    AssistantToolCalls,
    CommandSemantics,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    DockerBuildContext,
    EnvironmentRequirements,
    ExitCodeReward,
    FileReward,
    FinalAction,
    FunctionCall,
    FunctionDefinition,
    GradingAttempt,
    NoGrader,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    ShellToolBinding,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.controls import _oracle_attempt
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, OracleCommand, RawRow
from taskcompendium.pipeline.verification import verify_task
from taskcompendium.runtime.episode import ScriptedActor, run_episode
from taskcompendium.runtime.grading import STAGING_ARCHIVE, grade_empty_in_sandbox, grade_in_sandbox
from taskcompendium.runtime.models import RuntimeEvidence, Termination, grading_attempt
from taskcompendium.runtime.resources import inline_resource
from taskcompendium.runtime.shell import (
    CONTROL_PATH,
    OUTPUT_PATH,
    ShellFactory,
    ShellToolConfig,
    upload_resources,
)
from taskcompendium.runtime.task_grading import grade_task
from taskcompendium.runtime.verifyit_runtime import ENTRY_PATH, RUNTIME_ROOT

from .grading_machines import EXITED, LocalGradingMachine, LocalGradingMachines

GRADER_IMAGE = "fixture@sha256:" + "a" * 64
GRADER_ENVIRONMENT = EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=GRADER_IMAGE)
GRADER_MACHINE = MachineSpec(DockerImage(GRADER_IMAGE))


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
class FileMachine:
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

    result = await grade_in_sandbox(task, GradingAttempt(conversation), CodePreparationMachines(), GRADER_MACHINE)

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
            await upload_resources(machine, resources, 10, user=None)
            result = await machine.run(Command(("/app/bin/read.sh",)))
            assert (result.exit_code, result.stdout) == (0, b"answer\n")
            opaque = await machine.run(Command(("cat", "/tests/opaque.bin")))
            assert (opaque.exit_code, opaque.stdout) == (0, b"\x00\xff")
            mode = await machine.run(Command(("stat", "-c", "%a", "/app")))
            assert (mode.exit_code, mode.stdout) == (0, b"700\n")
            remaining = await machine.run(
                Command(("find", "/tmp", "-maxdepth", "1", "-name", "taskcompendium-resources-*.tar"))
            )
            assert remaining.exit_code == 0
            assert remaining.stdout == b""
        finally:
            await machine.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("entrypoint", ["factory", "episode"])
def test_unresolved_actor_build_never_creates_a_machine(shell_task, entrypoint):
    requirements = shell_task.environment_requirements.model_copy(
        update={"docker_build": DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM mutable:latest"),))}
    )
    task = shell_task.model_copy(update={"environment_requirements": requirements})
    machines = FileMachines()
    factory = ShellFactory(machines, GRADER_MACHINE, {}, 10, 1024)
    with pytest.raises(UnsupportedMachineSpec):
        if entrypoint == "factory":
            asyncio.run(factory.create(task))
        else:
            asyncio.run(run_episode(task, ScriptedActor(()), factory, max_steps=1, control="fixture"))
    assert machines.machines == []


@pytest.mark.parametrize("entrypoint", ["grade", "empty", "no_machine_spec"])
def test_unresolved_grader_build_never_creates_a_machine(shell_task, entrypoint):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM mutable:latest"),)),
    )
    task = shell_task.model_copy(
        update={"grader": ScriptGrader(argv=("true",), answer_path=None, environment=environment)}
    )
    machines = FileMachines()
    with pytest.raises(UnsupportedMachineSpec):
        if entrypoint == "grade":
            asyncio.run(grade_in_sandbox(task, GradingAttempt(finished(task)), machines, GRADER_MACHINE))
        elif entrypoint == "empty":
            asyncio.run(grade_empty_in_sandbox(task, machines, GRADER_MACHINE))
        else:
            grade_task(task, GradingAttempt(finished(task)))
    assert machines.machines == []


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
        environment=GRADER_ENVIRONMENT,
    )
    task = shell_task.model_copy(
        update={
            "output_paths": ("/app/numbers.py",),
            "grader": package.grader,
            "resources": shell_task.resources.model_copy(update={"verifier": package.resources}),
        }
    )
    return TaskSpec.model_validate_json(task.model_dump_json())


@pytest.fixture
def bare_grader_python(tmp_path):
    environment = tmp_path / "image-python"
    venv.EnvBuilder(with_pip=False).create(environment)
    python = environment / "bin/python3"
    site_packages = subprocess.check_output(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
    ).strip()
    shutil.copytree(Path(tomli_w.__file__).parent, Path(site_packages) / "tomli_w")
    probe = subprocess.run([str(python), "-I", "-c", "import verifyit"], capture_output=True)
    assert probe.returncode != 0 and b"ModuleNotFoundError" in probe.stderr
    return python


@pytest.mark.parametrize("candidate,expected", [(b"42", 1.0), (b"41", 0.0)])
@pytest.mark.asyncio
async def test_sandbox_provisions_verifyit_without_changing_source_child_environment(
    tmp_path, shell_task, bare_grader_python, candidate, expected
):
    script = (
        b"import importlib.util, json, os\nfrom pathlib import Path\n"
        b"assert importlib.util.find_spec('verifyit') is None\n"
        b"assert os.environ['SOURCE_SENTINEL'] == 'original'\n"
        b"assert os.environ['PYTHONPATH'] == 'source-pythonpath'\n"
        b"assert os.environ['PATH'] == os.environ['SOURCE_PATH']\n"
        b"reward = float((Path(os.environ['VERIFYIT_WORKSPACE']) / 'answer.txt').read_text() == '42')\n"
        b"(Path(os.environ['VERIFYIT_LOGS_DIR']) / 'source-verdict.json').write_text(\n"
        b"json.dumps({'status':'scored','reward':reward,'detail':{'source':'unchanged'}}))\n"
    )
    path = f"{bare_grader_python.parent}:{os.environ['PATH']}"
    environment = GRADER_ENVIRONMENT.model_copy(
        update={
            "environment_variables": {
                "PATH": path,
                "SOURCE_PATH": path,
                "SOURCE_SENTINEL": "original",
                "PYTHONPATH": "source-pythonpath",
            }
        }
    )
    package = verifyit_package(
        ScriptSpec(path="source.py", verdict_file="source-verdict.json", timeout=60),
        (inline_resource("source.py", script),),
        environment=environment,
    )
    task = shell_task.model_copy(
        update={
            "output_paths": ("/app/answer.txt",),
            "grader": package.grader,
            "resources": ResourceGroups(verifier=package.resources),
        }
    )
    original = task.model_dump_json()
    result = await grade_in_sandbox(
        task,
        GradingAttempt(finished(task), {"/app/answer.txt": candidate}),
        LocalGradingMachines(tmp_path / "sandbox", python=str(bare_grader_python)),
        GRADER_MACHINE,
    )
    assert (result.status, result.reward) == (Outcome.GRADED, expected), result
    assert result.detail["source"] == "unchanged"
    assert task.model_dump_json() == original


@pytest.mark.asyncio
async def test_sandbox_corrupted_verifyit_runtime_remains_unscored(tmp_path, trusted_bootstrap_task, bare_grader_python):
    class CorruptMachine(LocalGradingMachine):
        async def run(self, command):
            if ENTRY_PATH in command.argv:
                self.local(f"{RUNTIME_ROOT}/verifyit/grade.py").write_text("raise RuntimeError('corrupted')")
            return await super().run(command)

    class CorruptFactory(DockerMachineFactory):
        async def create(self, spec):
            return CorruptMachine(
                root=tmp_path / "sandbox", workdir=spec.workdir, env=dict(spec.env), python=str(bare_grader_python)
            )

    task = trusted_bootstrap_task
    result = await grade_in_sandbox(
        task, GradingAttempt(finished(task), {"/app/numbers.py": b"print(42)"}), CorruptFactory(), GRADER_MACHINE
    )
    assert result.status == Outcome.INFRA_ERROR
    assert result.failure == GradingFailure.EXECUTION
    assert not (tmp_path / "sandbox/logs/verifier/verdict.json").exists()


@pytest.mark.parametrize("content", ["", " \n"])
@pytest.mark.parametrize("policy", [EmptyOutputPolicy.GRADE, EmptyOutputPolicy.ZERO])
@pytest.mark.asyncio
async def test_sandbox_verifyit_honors_the_declared_empty_text_policy(tmp_path, content, policy):
    package = verifyit_package(ExactSpec(expected=("",), empty_output=policy), environment=GRADER_ENVIRONMENT)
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
    result = await grade_in_sandbox(task, attempt, LocalGradingMachines(tmp_path), GRADER_MACHINE)
    expected = (Outcome.GRADED, 1.0) if policy is EmptyOutputPolicy.GRADE else (Outcome.SUBMISSION_FAILURE, 0.0)
    assert (result.status, result.reward) == expected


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
                environment=GRADER_ENVIRONMENT,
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
    result = await grade_in_sandbox(task, attempt, LocalGradingMachines(tmp_path), GRADER_MACHINE)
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
    result = await grade_in_sandbox(task, GradingAttempt(finished(task)), LocalGradingMachines(tmp_path), GRADER_MACHINE)
    assert (result.status, result.reward) == (expected, None)
    if not exit_code:
        assert result.error == "unavailable dependency"


@pytest.mark.parametrize(
    "script,output_paths,working_directory,expected_status,expected_reward,expected_error",
    [
        (
            b"from leetcode_harness import harness_reward\n",
            (),
            None,
            Outcome.INVALID_TASK,
            None,
            "The task's grading environment does not provide module 'leetcode_harness'",
        ),
        (
            b"import solution\n",
            ("/workspace/solution.py",),
            "/workspace",
            Outcome.SUBMISSION_FAILURE,
            0.0,
            "The submission did not deliver module 'solution'",
        ),
        (
            b"raise RuntimeError('grader setup failed')\n",
            (),
            None,
            Outcome.INFRA_ERROR,
            None,
            "Grader command failed: exited, exit=1",
        ),
    ],
)
@pytest.mark.asyncio
async def test_script_grader_missing_module_classifies_defect_by_provenance(
    tmp_path, script_grading_task, script, output_paths, working_directory, expected_status, expected_reward, expected_error
):
    requirements = script_grading_task.environment_requirements
    if working_directory is not None:
        requirements = requirements.model_copy(update={"working_directory": working_directory})
    task = script_grading_task.model_copy(
        update={
            "grader": script_grading_task.grader.model_copy(
                update={
                    "argv": ("python3", "/tests/grade.py"),
                    "reward": FileReward(
                        files=(RewardFile(path="/logs/verifier/verdict.json", format=RewardFileFormat.VERDICT_JSON),)
                    ),
                }
            ),
            "resources": ResourceGroups(verifier=(inline_resource("grade.py", script),)),
            "output_paths": output_paths,
            "environment_requirements": requirements,
        }
    )
    result = await grade_in_sandbox(task, GradingAttempt(finished(task)), LocalGradingMachines(tmp_path), GRADER_MACHINE)
    assert (result.status, result.reward) == (expected_status, expected_reward), result.error
    assert result.error == expected_error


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
                environment=GRADER_ENVIRONMENT,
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
        machine_factory=LocalGradingMachines(tmp_path),
        machine_spec=GRADER_MACHINE,
        judge_connection=connection,
    )
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result
    [request] = judge_server.requests
    assert request["model"] == "pinned-judge"
    assert request["messages"][-1]["content"] == "Reference: 12\nCandidate: twelve"
    assert "runtime-private-key" not in task.model_dump_json()
    assert "runtime-private-key" not in json.dumps(result.diagnostics)
    assert all(
        b"runtime-private-key" not in path.read_bytes() for path in (tmp_path / "tests").rglob("*") if path.is_file()
    )


@pytest.mark.parametrize("candidate,expected", [(b"print(42)\n", 1.0), (b"raise RuntimeError('candidate')\n", 0.0)])
@pytest.mark.asyncio
async def test_trusted_grader_bootstrap_excludes_submitted_stdlib_names(
    tmp_path, trusted_bootstrap_task, candidate, expected
):
    task = trusted_bootstrap_task
    attempt = GradingAttempt(finished(task), {"/app/numbers.py": candidate})
    result = await grade_in_sandbox(task, attempt, LocalGradingMachines(tmp_path), GRADER_MACHINE)
    assert (result.status, result.reward) == (Outcome.GRADED, expected), result.error


@pytest.mark.parametrize("remove_exit_code", [0, 1])
@pytest.mark.asyncio
async def test_private_fixture_archive_removed_before_grading_or_grader_never_runs(
    tmp_path, trusted_bootstrap_task, remove_exit_code
):
    machines = LocalGradingMachines(tmp_path, remove_exit_code=remove_exit_code)
    attempt = GradingAttempt(finished(trusted_bootstrap_task), {"/app/numbers.py": b"print(42)\n"})
    result = await grade_in_sandbox(trusted_bootstrap_task, attempt, machines, GRADER_MACHINE)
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
        environment=GRADER_ENVIRONMENT,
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
    sandbox = asyncio.run(grade_in_sandbox(script_grading_task, attempt, factory, GRADER_MACHINE))
    runtime = grade_task(script_grading_task, attempt, machine_factory=factory, machine_spec=GRADER_MACHINE)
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
        environment=GRADER_ENVIRONMENT,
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
        machine_factory=LocalGradingMachines(tmp_path),
        machine_spec=GRADER_MACHINE,
    )
    assert (result.status, result.reward) == (Outcome.GRADED, reward)


class UnavailableMachines(DockerMachineFactory):
    backend = Backend.DOCKER

    async def create(self, spec):
        raise OSError("machine unavailable")


def test_grading_machine_failure_is_infrastructure_error(script_grading_task):
    attempt = GradingAttempt(finished(script_grading_task), {"/app/numbers.py": b"print(42)\n"})
    result = grade_task(script_grading_task, attempt, machine_factory=UnavailableMachines(), machine_spec=GRADER_MACHINE)
    assert (result.status, result.reward) == (Outcome.INFRA_ERROR, None)


def test_no_grader_task_is_unavailable_without_a_grading_machine(shell_task):
    grader = shell_task.grader
    assert isinstance(grader, NoGrader)
    machines = FileMachines()
    attempt = GradingAttempt(finished(shell_task), {OUTPUT_PATH: b"person-0-0\n"})
    result = grade_task(shell_task, attempt, machine_factory=machines, machine_spec=GRADER_MACHINE)
    assert (result.status, result.reward, result.error) == (Outcome.UNAVAILABLE, None, grader.reason)
    assert not machines.machines


@pytest.mark.asyncio
async def test_shell_uploads_public_files_without_oracle_and_captures_submission(shell_task):
    task = shell_task.model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.SHELL_SIMULATOR, capabilities=("shell", "filesystem")
            )
        }
    )
    factory = ShellFactory(ShellSimMachineFactory(), MachineSpec(PackageSpec()), {}, 1, 1024)
    env = await factory.create(task)
    try:
        public = await env.machine.run(Command(("cat", "/workspace/people.csv")))
        assert b"person-0-0" in public.stdout
        oracle = await env.machine.run(Command(("test", "-e", CONTROL_PATH)))
        assert oracle.exit_code == 1
        assert (await env.evidence()).files == {}
        written = await env.step(FunctionCall(name="shell", arguments={"command": f"echo person-0-0 > {OUTPUT_PATH}"}))
        assert json.loads(written)["exit_code"] == 0
        assert (await env.evidence()).files[OUTPUT_PATH] == b"person-0-0\n"
    finally:
        await env.close()
    fresh = await factory.create(task)
    try:
        assert (await fresh.evidence()).files == {}
    finally:
        await fresh.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("task_owned", [False, True])
async def test_episode_provides_shell_tool_and_collects_nested_output(shell_task, task_owned):
    binding = ShellToolConfig(name="terminal", command_parameter="cmd")
    name, parameter = ("Bash", "script") if task_owned else (binding.name, binding.command_parameter)
    task = shell_task.model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.SHELL_SIMULATOR, capabilities=("shell", "filesystem")
            ),
            "output_paths": ("/workspace/submission",),
        }
    )
    if task_owned:
        task = task.model_copy(
            update={
                "interaction_tools": (
                    FunctionDefinition(
                        name=name,
                        parameters={
                            "type": "object",
                            "properties": {parameter: {"type": "string"}},
                            "required": [parameter],
                            "additionalProperties": False,
                        },
                    ),
                ),
                "tool_bindings": {name: ShellToolBinding(command_parameter=parameter)},
            }
        )
    actor = ScriptedActor(
        (
            AssistantToolCalls(
                calls=(
                    ConversationToolCall(
                        call_id="write",
                        name=name,
                        arguments={parameter: "mkdir -p submission/nested; printf answer > submission/nested/result"},
                    ),
                )
            ),
        )
    )
    factory = ShellFactory(ShellSimMachineFactory(), MachineSpec(PackageSpec()), {}, 1, 1024, shell_tool=binding)
    rollout = await run_episode(task, actor, factory, max_steps=2, control="fixture")
    assert rollout.termination == Termination.FINAL_MESSAGE
    assert rollout.evidence().files == {"/workspace/submission/nested/result": b"answer"}


@pytest.mark.asyncio
async def test_grader_setup_uses_prepared_cwd_before_explicit_grader_command(shell_task, tmp_path):
    grader = ScriptGrader(
        argv=("sh", "-c", 'test -f ../setup/prepared.csv && test "${PWD##*/}" = grading'),
        cwd="/grading",
        answer_path=None,
        reward=ExitCodeReward(),
        environment=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=GRADER_IMAGE,
            working_directory="/setup",
            setup_commands=("cp ../workspace/people.csv prepared.csv",),
        ),
    )
    task = shell_task.model_copy(update={"grader": grader, "output_paths": ()})
    result = await grade_in_sandbox(task, GradingAttempt(finished(task)), LocalGradingMachines(tmp_path), GRADER_MACHINE)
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
        environment=environment.model_copy(
            update={"working_directory": "/setup", "setup_commands": ("cp /workspace/people.csv prepared.csv",)}
        ),
    )
    task = shell_task.model_copy(update={"grader": grader, "output_paths": ()})

    result = await grade_in_sandbox(task, GradingAttempt(finished(task)), factory, MachineSpec(HostImage()))

    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error


@pytest.mark.asyncio
async def test_local_shell_setup_preserves_host_user_and_task_directory(shell_task, local_machine_environment):
    requirements, machine_factory = local_machine_environment
    task = shell_task.model_copy(
        update={
            "environment_requirements": requirements.model_copy(
                update={
                    "packages_lock": None,
                    "package_spec": PackageSpec(tools=("sh",)),
                    "capabilities": ("shell", "filesystem"),
                    "working_directory": "/task",
                    "setup_commands": ("cp /workspace/people.csv prepared.csv",),
                }
            )
        }
    )
    task = TaskSpec.model_validate_json(task.model_dump_json())
    factory = ShellFactory(machine_factory, MachineSpec(HostImage()), {}, 10, 1024)
    environment = await factory.create(task)
    try:
        result = json.loads(
            await environment.step(
                FunctionCall(name="shell", arguments={"command": "pwd; head -n 1 prepared.csv; id -u"})
            )
        )
        assert result["exit_code"] == 0
        assert result["stdout"] == f"/task\nname,team\n{os.geteuid()}\n"
    finally:
        await environment.close()


@pytest.mark.asyncio
async def test_shell_commands_use_required_directory_and_variables(shell_task, monkeypatch):
    monkeypatch.setenv("TASKCOMPENDIUM_TEST_SETTING", "required")
    task = shell_task.model_copy(
        update={
            "environment_requirements": shell_task.environment_requirements.model_copy(
                update={
                    "docker_image": None,
                    "command_semantics": CommandSemantics.SHELL_SIMULATOR,
                    "package_spec": PackageSpec(),
                    "working_directory": "/task",
                    "setup_commands": ("cp /workspace/people.csv prepared.csv",),
                    "environment_variables": {"SETTING": "${TASKCOMPENDIUM_TEST_SETTING}"},
                }
            )
        }
    )
    task = TaskSpec.model_validate_json(task.model_dump_json())
    factory = ShellFactory(
        ShellSimMachineFactory(),
        MachineSpec(PackageSpec(), workdir="/incoming", env={"SETTING": "incoming", "RETAINED": "kept"}),
        {},
        1,
        1024,
    )
    environment = await factory.create(task)
    try:
        result = json.loads(
            await environment.step(
                FunctionCall(
                    name="shell", arguments={"command": 'pwd; echo "$SETTING:$RETAINED"; head -n 1 prepared.csv'}
                )
            )
        )
        assert result["exit_code"] == 0
        assert result["stdout"] == "/task\nrequired:kept\nname,team\n"
    finally:
        await environment.close()


@dataclass(frozen=True)
class UnavailableFactory:
    @property
    def identity(self):
        return {"backend": "unavailable"}

    async def create(self, task):
        raise RuntimeError("Machine service unavailable")


@pytest.mark.asyncio
async def test_environment_failure_is_recorded_without_reward(script_grading_task):
    rollout = await run_episode(
        script_grading_task, ScriptedActor(()), UnavailableFactory(), max_steps=2, control="failure"
    )
    assert rollout.termination == Termination.INFRA_ERROR
    assert rollout.artifacts == ()
    assert rollout.detail == "Machine service unavailable"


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
async def test_episode_stops_at_ejection_without_executing_or_continuing():
    task = mark_unsolvable(ejection_examples(1, AnswerCall())[0])
    task = task.model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.SHELL_SIMULATOR, capabilities=("shell", "filesystem")
            ),
            "output_paths": ("/workspace/continued",),
        }
    )
    ejection = AssistantToolCalls(
        calls=(ConversationToolCall(call_id="eject", name="eject_button", arguments={"reason": "No solution"}),)
    )
    actor = ScriptedActor(
        (
            ejection,
            AssistantToolCalls(
                calls=(
                    ConversationToolCall(call_id="write", name="shell", arguments={"command": "printf bad > continued"}),
                )
            ),
        )
    )
    factory = ShellFactory(ShellSimMachineFactory(), MachineSpec(PackageSpec()), {}, 1, 1024)
    rollout = await run_episode(task, actor, factory, max_steps=2, control="ejection")
    assert rollout.termination == Termination.FINAL_MESSAGE
    assert rollout.events == (*task.context.events, ejection)
    assert rollout.evidence().files == {}
    result = grade_task(task, grading_attempt(ConversationTrace(events=rollout.events), rollout.evidence()))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error


@pytest.mark.asyncio
async def test_grader_setup_cannot_overwrite_captured_candidate_files(shell_task, tmp_path):
    grader = ScriptGrader(
        argv=("sh", "-c", 'test "$(cat solution.txt)" = solved'),
        cwd="/app",
        answer_path=None,
        reward=ExitCodeReward(),
        environment=GRADER_ENVIRONMENT.model_copy(
            update={"working_directory": "/app", "setup_commands": ("echo initial > solution.txt",)}
        ),
    )
    task = shell_task.model_copy(update={"grader": grader, "output_paths": ("/app/solution.txt",)})
    result = await grade_in_sandbox(
        task,
        GradingAttempt(finished(task), files={"/app/solution.txt": b"solved\n"}),
        LocalGradingMachines(tmp_path),
        GRADER_MACHINE,
    )
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error


@pytest.mark.asyncio
async def test_oracle_preserves_an_images_default_working_directory(shell_task, tmp_path):
    task = shell_task.model_copy(update={"resources": ResourceGroups()})
    machines = LocalGradingMachines(tmp_path)
    attempt = await _oracle_attempt(
        task,
        OracleCommand("printf 7 > answer.txt", answer_file="answer.txt"),
        machines,
        replace(GRADER_MACHINE, workdir=""),
        GRADER_ENVIRONMENT,
    )
    assert attempt.conversation.events[-1].content == "7"
    assert all(machine.closed for machine in machines.machines)


@pytest.mark.asyncio
@pytest.mark.parametrize("location", list(JudgeEndpointLocation))
async def test_native_script_judge_transport(tmp_path, script_grading_task, judge_server, location):
    host_endpoint = location == JudgeEndpointLocation.HOST
    judge_server.rejected_user_agent_prefix = "Python-urllib" if host_endpoint else "reject-no-clients"
    connection_key = "host-only-key" if host_endpoint else "guest-relay-key"
    guest_key = "machine-local-judge-relay" if host_endpoint else connection_key
    body = {"model": "pinned-judge", "messages": [{"role": "user", "content": "frozen native prompt"}], "top_k": 20}
    base_url = f"http://127.0.0.1:{judge_server.server_port}/v1"
    request = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(body).encode())
    if host_endpoint:
        with pytest.raises(urllib.error.HTTPError, match="403"):
            await asyncio.to_thread(urllib.request.urlopen, request)
    script = (
        "import json,os,sys,urllib.request\nfrom pathlib import Path\n"
        f"assert os.environ['VERIFYIT_JUDGE_API_KEY']=={guest_key!r}\n"
        f"body={body!r}\n"
        "request=urllib.request.Request(os.environ['VERIFYIT_JUDGE_BASE_URL']+'/chat/completions',"
        "data=json.dumps(body).encode(),headers={'Content-Type':'application/json',"
        "'Authorization':'Bearer '+os.environ['VERIFYIT_JUDGE_API_KEY']})\n"
        "with urllib.request.urlopen(request) as response: answer=json.load(response)\n"
        "Path(sys.argv[1]).write_text(json.dumps({'status':'scored',"
        "'reward':float(answer['choices'][0]['message']['content']=='PASS'),'detail':{}}))\n"
    ).encode()
    task = script_grading_task.model_copy(
        update={
            "resources": ResourceGroups(verifier=(inline_resource("grade.py", script),)),
            "grader": script_grading_task.grader.model_copy(
                update={
                    "argv": ("python3", "/tests/grade.py", "/logs/verifier/verdict.json"),
                    "judge": JudgeSpec(references=("PASS",), exact_gate=False),
                    "reward": FileReward(
                        files=(RewardFile(path="/logs/verifier/verdict.json", format=RewardFileFormat.VERDICT_JSON),)
                    ),
                }
            ),
        }
    )
    factories = LocalGradingMachines(tmp_path)
    result = await grade_in_sandbox(
        task,
        GradingAttempt(finished(task)),
        factories,
        GRADER_MACHINE,
        judge_connection=JudgeConnection(base_url, connection_key, default_model="pinned-judge", location=location),
    )
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result
    assert judge_server.requests == ([body, body] if host_endpoint else [body])
    assert judge_server.request_headers[-1]["Authorization"] == f"Bearer {connection_key}"
    expected_client = "python-httpx/" if host_endpoint else "Python-urllib"
    assert judge_server.request_headers[-1]["User-Agent"].startswith(expected_client)
    assert all("host-only-key" not in machine.env.values() and machine.closed for machine in factories.machines)
