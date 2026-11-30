# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Control submissions check a grader through the grading path that rollouts use."""

import json
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import (
    Backend,
    Command,
    DockerImage,
    Machine,
    MachineSpec,
    PackageSpec,
    Result,
    UnsupportedMachineSpec,
)
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import SchemaFormat

from taskcompendium.convert.answers import (
    json_schema_task,
    numeric_answer_task,
)
from taskcompendium.harbor.oracle import OracleCommandBinding, write_oracle_command
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    DockerBuildContext,
    EnvironmentRequirements,
    FileReward,
    JsonValueAnswer,
    NoGrader,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline import controls as controls_module
from taskcompendium.pipeline.controls import answer_reply, control_suite, reference_reply
from taskcompendium.pipeline.models import CheckStatus, Controls, OracleCommand, RawRow, Reply, WorkspaceFiles
from taskcompendium.runtime.local import LocalGraderMachines
from taskcompendium.runtime.oracle import read_oracle_answer, run_oracle_command
from taskcompendium.runtime.resources import inline_resource

from .grading_machines import LocalGradingMachine
from .pipeline_stages import (
    GRADER_IMAGE,
    FixtureGradingMachines,
    ShellSimImages,
    UnavailableImages,
    script_graded,
)

PASS, FAIL, DEFECT = CheckStatus.PASS, CheckStatus.FAIL, CheckStatus.DEFECT
ROW = RawRow("task", Source(dataset="fixture", revision="1", row="0", importer_revision="1"), {})
REFERENCE_CONTROLS = Controls(golden=reference_reply)
AGENT_IMAGE = "agent@sha256:" + "a" * 64


@dataclass(eq=False)
class ImageMachine:
    """A ShellSim machine standing in for ``image``; it records the paths uploaded to it."""

    machine: Machine
    image: str
    uploads: list[str] = field(default_factory=list)

    async def run(self, command: Command) -> Result:
        return await self.machine.run(command)

    async def upload(self, source: Path, target: str) -> None:
        if source.suffix == ".tar":
            with tarfile.open(source) as archive:
                self.uploads.extend("/" + member.name for member in archive if member.isfile())
        else:
            self.uploads.append(target)
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        await self.machine.close()


@dataclass
class RecordingImages(DockerMachineFactory):
    """Fresh ShellSim machines, each recording the image it stands in for."""

    backend = Backend.DOCKER
    created: list[ImageMachine] = field(default_factory=list)

    async def create(self, spec: MachineSpec) -> ImageMachine:
        assert isinstance(spec.source, DockerImage)
        machine = ImageMachine(await ShellSimImages().create(spec), spec.source.reference)
        self.created.append(machine)
        return machine


def checks(task: TaskSpec, controls: Controls, machines: FixtureGradingMachines | None = None) -> dict[str, CheckStatus]:
    return {check.check: check.status for check in control_suite(controls, machines).run(task).checks}


def in_process_task(kind: str) -> TaskSpec:
    if kind == "numeric":
        task = numeric_answer_task(ROW, prompt="What is 3 + 4?", answer="7", tolerance_abs=0, tolerance_rel=0)
    else:
        task = json_schema_task(
            ROW, prompt="Return a JSON object.", schema=json.dumps({"type": "object"}), schema_format=SchemaFormat.JSON
        )
    assert isinstance(task, TaskSpec)
    return task


def answer_task() -> TaskSpec:
    """A conversation answer graded in its image by comparing /app/answer.txt with the public input."""
    task = in_process_task("numeric").model_copy(
        update={"resources": ResourceGroups(worker=(inline_resource("data/expected.txt", b"7"),))}
    )
    return script_graded(task, b'test "$(cat answer.txt)" = 7\n')


def file_task() -> TaskSpec:
    """A file answer at /app/solution.txt, with an oracle script that derives it from a worker file."""
    task = in_process_task("numeric").model_copy(
        update={
            "answer_type": AnswerType.FILE,
            "output_paths": ("/app/solution.txt",),
            "resources": ResourceGroups(
                worker=(inline_resource("data/expected.txt", b"7"),),
                oracle=(
                    inline_resource("solution/solve.sh", b"mkdir -p /app; cp /data/expected.txt /app/solution.txt\n"),
                ),
            ),
        }
    )
    return script_graded(task, b'test "$(cat solution.txt)" = 7\n', answer_path=None)


def wrong_reply(task: TaskSpec) -> Reply:
    return answer_reply(task, "__incorrect_answer__")


def test_reference_golden_passes_for_in_process_graders():
    assert checks(in_process_task("numeric"), REFERENCE_CONTROLS) == {"golden": PASS}


def test_golden_fails_when_the_grader_rejects_it():
    assert checks(in_process_task("numeric"), Controls(golden=wrong_reply)) == {"golden": FAIL}


@pytest.mark.parametrize("controls", [Controls(), REFERENCE_CONTROLS], ids=["none", "no_reference"])
def test_task_without_a_golden_is_checked_with_an_empty_submission(controls):
    # A JSON schema grader has no reference instance, so reference_reply also has no golden.
    assert checks(in_process_task("schema"), controls) == {"empty": PASS}


def test_graders_without_offline_grading_have_unsupported_controls():
    task = in_process_task("numeric").model_copy(update={"grader": NoGrader(reason="Source evaluator unavailable")})
    report = control_suite(REFERENCE_CONTROLS, FixtureGradingMachines()).run(task)
    assert [check.status for check in report.checks] == [CheckStatus.UNSUPPORTED]


@pytest.mark.parametrize("role", ["actor", "grader"])
def test_controls_reject_unresolved_build_before_machine_selection_or_oracle_fallback(role):
    task = file_task()
    build = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM mutable:latest"),)),
    )
    if role == "actor":
        task = task.model_copy(update={"environment_requirements": build})
    else:
        task = task.model_copy(update={"grader": task.grader.model_copy(update={"environment": build})})
    # No machine provider is supplied: unresolved recipes must be rejected before
    # providers are required, and must never use the grader image for an oracle.
    suite = control_suite(Controls(golden=lambda _: OracleCommand("bash /solution/solve.sh")), None)
    with pytest.raises(UnsupportedMachineSpec):
        suite.run(task)


@pytest.mark.parametrize(
    "task,golden",
    [
        (answer_task(), lambda task: answer_reply(task, "7")),
        (answer_task(), lambda _: OracleCommand("cp /data/expected.txt answer.out", answer_file="answer.out")),
        (answer_task(), lambda _: OracleCommand("printf 7 > /tmp/answer.out", answer_file="/tmp/answer.out")),
        (file_task(), lambda _: WorkspaceFiles({"/app/solution.txt": b"7"})),
        (file_task(), lambda _: OracleCommand("bash /solution/solve.sh")),
    ],
    ids=["reply", "oracle_relative_answer_file", "oracle_absolute_answer_file", "workspace_files", "oracle_files"],
)
def test_sandbox_golden_is_graded_in_a_fresh_grader_machine(task, golden):
    assert checks(task, Controls(golden=golden), FixtureGradingMachines()) == {"golden": PASS}


@pytest.mark.parametrize(
    "task,oracle",
    [
        (file_task(), OracleCommand("exit 3")),
        (file_task(), OracleCommand("true")),
        (answer_task(), OracleCommand("true", answer_file="answer.out")),
    ],
    ids=["oracle_exits_nonzero", "oracle_writes_no_file", "oracle_writes_no_answer_file"],
)
def test_oracle_without_a_correct_submission_fails_the_golden_control(task, oracle):
    assert checks(task, Controls(golden=lambda _: oracle), FixtureGradingMachines()) == {"golden": FAIL}


@pytest.mark.parametrize(
    "script, status",
    [(b'test "$(cat answer.txt)" = 7\n', PASS), (b"test -f answer.txt && test ! -s answer.txt\n", DEFECT)],
    ids=["grader_rejects_empty_answer", "grader_accepts_only_empty_answer"],
)
def test_empty_control_runs_the_script_grader_on_an_empty_answer_file(script, status):
    # The second grader rewards only an empty /app/answer.txt, so its defect shows the grader ran on one.
    images = RecordingImages()
    task = script_graded(answer_task(), script)
    assert checks(task, Controls(), FixtureGradingMachines(images)) == {"empty": status}
    assert [machine.image for machine in images.created] == [GRADER_IMAGE]


def test_grader_that_rewards_an_empty_submission_marks_the_task_defective():
    task = script_graded(file_task(), b"true\n", answer_path=None)
    assert checks(task, Controls(), FixtureGradingMachines()) == {"empty": DEFECT}


@pytest.mark.parametrize(
    "golden,check",
    [
        (lambda _: WorkspaceFiles({"/app/solution.txt": b"7"}), "golden"),
        (lambda _: OracleCommand("bash /solution/solve.sh"), "golden"),
        (lambda _: None, "empty"),
    ],
    ids=["workspace_files", "oracle", "no_golden"],
)
def test_unavailable_grading_machines_are_infrastructure_errors(golden, check):
    controls = Controls(golden=golden)
    assert checks(file_task(), controls, FixtureGradingMachines(UnavailableImages())) == {check: CheckStatus.INFRA_ERROR}


@pytest.mark.parametrize(
    "agent_image, oracle_image",
    [(AGENT_IMAGE, AGENT_IMAGE), (None, GRADER_IMAGE)],
    ids=["agent_image", "no_agent_image"],
)
def test_oracle_runs_in_the_agent_image_and_otherwise_in_the_grader_image(agent_image, oracle_image):
    task = file_task()
    if agent_image is not None:
        requirements = EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=agent_image
        )
        task = TaskSpec.model_validate(task.model_copy(update={"environment_requirements": requirements}).model_dump())
    images = RecordingImages()
    controls = Controls(golden=lambda _: OracleCommand("bash /solution/solve.sh"))
    assert checks(task, controls, FixtureGradingMachines(images)) == {"golden": PASS}
    oracles = [machine for machine in images.created if "/solution/solve.sh" in machine.uploads]
    assert [machine.image for machine in oracles] == [oracle_image]
    assert {machine.image for machine in images.created if machine not in oracles} == {GRADER_IMAGE}


class OracleMachines(FixtureGradingMachines):
    """Provide image machines and a simulator, leaving lock preparation unsupported."""

    def machine(self, environment: EnvironmentRequirements, memory_mb: int):
        if environment.command_semantics == CommandSemantics.SHELL_SIMULATOR:
            return ShellSimMachineFactory(), MachineSpec(PackageSpec(), memory_mb=memory_mb)
        return self.factory, MachineSpec(DockerImage(environment.docker_image or GRADER_IMAGE), memory_mb=memory_mb)


def test_oracle_uses_simulator_directory_and_setup_before_native_grading(monkeypatch):
    monkeypatch.setenv("ORACLE_READY_NAME", "ready.txt")
    task = answer_task().model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.SHELL_SIMULATOR,
                working_directory="/agent",
                setup_commands=('cp /data/expected.txt "$ANSWER_FILE"',),
                environment_variables={"ANSWER_FILE": "${ORACLE_READY_NAME}"},
            )
        }
    )
    controls = Controls(
        golden=lambda _: OracleCommand('test "$PWD" = /agent && cat ready.txt > answer.out', answer_file="answer.out")
    )
    assert checks(task, controls, OracleMachines()) == {"golden": PASS}


def test_local_oracle_and_grader_setup_run_without_changing_host_user(local_machine_environment):
    environment, _factory = local_machine_environment
    task = answer_task()
    task = task.model_copy(
        update={
            "environment_requirements": environment.model_copy(
                update={"working_directory": "/agent", "setup_commands": ("cp /data/expected.txt ready.txt",)}
            ),
            "grader": task.grader.model_copy(
                update={
                    "environment": environment.model_copy(
                        update={"working_directory": "/app", "setup_commands": ("test -f /data/expected.txt",)}
                    )
                }
            ),
        }
    )
    controls = Controls(golden=lambda _: OracleCommand("cat ready.txt > answer.out", answer_file="answer.out"))

    report = control_suite(controls, LocalGraderMachines()).run(task)

    assert {check.check: check.status for check in report.checks} == {"golden": PASS}


def test_lock_backed_oracle_rejects_image_only_provider_before_acquisition():
    task = file_task().model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="unbuilt/requirements.lock"
            )
        }
    )
    images = RecordingImages()
    suite = control_suite(Controls(golden=lambda _: OracleCommand("bash /solution/solve.sh")), OracleMachines(images))
    with pytest.raises(UnsupportedMachineSpec):
        suite.run(task)
    assert images.created == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_file", ["/app/answer.txt", "results/answer.txt"])
@pytest.mark.parametrize("exit_code", [0, 7])
async def test_original_oracle_creates_declared_answer_parent_and_preserves_cwd_and_exit(
    tmp_path, answer_file, exit_code
):
    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "answer.json").write_bytes(b"[]\n")
    output = tmp_path / answer_file.lstrip("/")
    machine = LocalGradingMachine(
        root=tmp_path,
        workdir="/",
        env={"SOURCE_ROOT": str(tmp_path), "SOURCE_OUTPUT": str(output)},
    )
    original = OracleCommand(
        'set -e\ntest "$PWD" = "$SOURCE_ROOT"\n'
        'cp "$SOURCE_ROOT/solution/answer.json" "$SOURCE_OUTPUT"\n'
        f'printf "original-command\\n"\nexit {exit_code}',
        answer_file=answer_file,
    )
    result = await run_oracle_command(machine, original, cwd="/", timeout=10, output_limit_bytes=1024)
    assert result.exit_code == exit_code
    assert result.stdout == b"original-command\n"
    assert await read_oracle_answer(machine, answer_file, cwd="/", timeout=10, output_limit_bytes=1024) == b"[]\n"


def test_the_oracle_command_binding_delivers_number_and_json_replies(tmp_path):
    """A reply-graded machine task's answer file becomes the final assistant message.

    Text, number and json answers all grade the reply the answer file carries, so the
    declared command binding accepts each of them; a workspace-graded answer still
    refuses, because its submission is the collected workspace rather than a reply.
    """

    def reply_task(answer_type: AnswerType) -> TaskSpec:
        requirements = EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=AGENT_IMAGE,
            working_directory="/app",
        )
        return TaskSpec(
            id="graded-reply",
            source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
            context=ConversationInput(events=(TextMessage(role="user", content="Answer."),)),
            answer_type=answer_type,
            answer_format=JsonValueAnswer() if answer_type is AnswerType.JSON else PlainText(),
            environment_requirements=requirements,
            grader=ScriptGrader(
                argv=("cat", "/app/answer.txt"),
                environment=requirements,
                answer_path="/app/answer.txt",
                reward=FileReward(files=(RewardFile(path="/app/reward.txt", format=RewardFileFormat.NUMBER),)),
            ),
            resources=ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"true\n"),)),
        )

    def golden(task: TaskSpec) -> OracleCommand:
        return OracleCommand(command="bash /solution/solve.sh", answer_file="/solution/answer.txt")

    for answer_type in (AnswerType.TEXT, AnswerType.NUMBER, AnswerType.JSON):
        directory = tmp_path / answer_type.value
        directory.mkdir()
        assert write_oracle_command(
            reply_task(answer_type), {"machine": "fixture"}, golden, directory, source_revision="a" * 40
        )
        binding = OracleCommandBinding.model_validate_json((directory / "oracle-command.json").read_text())
        assert binding.submission.answer_file == "/solution/answer.txt"
        binding.require_task(reply_task(answer_type))

    workspace_requirements = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=AGENT_IMAGE,
        working_directory="/app",
    )
    workspace = TaskSpec(
        id="graded-workspace",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Answer."),)),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        environment_requirements=workspace_requirements,
        grader=ScriptGrader(
            argv=("cat", "/app/state.txt"),
            environment=workspace_requirements,
            answer_path=None,
            reward=FileReward(files=(RewardFile(path="/app/reward.txt", format=RewardFileFormat.NUMBER),)),
        ),
        resources=ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"true\n"),)),
    )
    with pytest.raises(ValueError, match="requires a reply-graded answer"):
        binding.require_task(workspace)


JUDGE_CONNECTION = JudgeConnection("https://judge.invalid/v1", "credential")


def patch_judged_grade(monkeypatch, result: GradeResult) -> None:
    """Grade every control locally with ``result`` on a task the gate treats as judge-graded."""
    monkeypatch.setattr(controls_module, "grades_with_judge", lambda grader: True)
    monkeypatch.setattr(
        controls_module, "grade_task", lambda task, attempt, judge_connection=None: result
    )


def judged_checks(task: TaskSpec, controls: Controls, monkeypatch, result: GradeResult) -> list:
    patch_judged_grade(monkeypatch, result)
    return control_suite(controls, None, JUDGE_CONNECTION).run(task).checks


def test_a_judged_empty_arm_passes_on_its_local_zero(monkeypatch):
    # Coordinator ruling 2026-11-30: an empty reply scored 0 locally IS the noop
    # arm's fail-closed proof — a judge grades nothing on an empty candidate.
    checks = judged_checks(in_process_task("numeric"), Controls(), monkeypatch, GradeResult(Outcome.GRADED, 0.0))
    assert [(check.check, check.status) for check in checks] == [("empty", PASS)]


def test_a_judged_empty_arm_passes_on_a_rejected_submission(monkeypatch):
    checks = judged_checks(
        in_process_task("numeric"), Controls(), monkeypatch, GradeResult(Outcome.SUBMISSION_FAILURE, 0.0)
    )
    assert [(check.check, check.status) for check in checks] == [("empty", PASS)]


def test_a_judged_nonempty_reply_still_needs_a_remote_verdict(monkeypatch):
    # A real reply's local-gate zero is never a judge verdict: it refuses.
    controls = Controls(golden=lambda task: Reply(TextMessage(role="assistant", content="a real reply")))
    checks = judged_checks(in_process_task("numeric"), controls, monkeypatch, GradeResult(Outcome.GRADED, 0.0))
    assert [(check.check, check.status) for check in checks] == [("golden", FAIL)]
    assert "local gate" in checks[0].detail


def test_a_judged_empty_arm_with_a_nonzero_local_score_refuses(monkeypatch):
    # A nonzero local score on the empty arm is not a fail-closed zero: it refuses.
    checks = judged_checks(in_process_task("numeric"), Controls(), monkeypatch, GradeResult(Outcome.GRADED, 0.7))
    assert [(check.check, check.status) for check in checks] == [("empty", FAIL)]
    assert "local gate" in checks[0].detail
