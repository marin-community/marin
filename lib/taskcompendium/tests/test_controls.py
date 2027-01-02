# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Control submissions check a grader through the grading path that rollouts use."""

import json
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.image import RegistryImage
from shellbox.machine import (
    Backend,
    Command,
    CommandSemantics,
    DockerImage,
    Machine,
    MachineSpec,
    NetworkPolicy,
    Result,
    UnsupportedMachineSpec,
)
from shellbox.machine import Machine as ShellboxMachine
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import RUBRIC_CHECKLIST, Constraint, JudgeSpec, SchemaFormat

from taskcompendium.convert.answers import (
    json_schema_task,
    numeric_answer_task,
)
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    ExitCodeReward,
    GraderMachine,
    NoGrader,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifierCommand,
)
from taskcompendium.pipeline.controls import (
    answer_reply,
    control_machine_spec,
    controls_identity,
    reference_reply,
    run_controls,
)
from taskcompendium.pipeline.models import CheckStatus, Controls, OracleCommand, RawRow, Reply, WorkspaceFiles
from taskcompendium.runtime.resources import inline_resource

from .pipeline_stages import (
    GRADER_IMAGE,
    ShellSimImages,
    UnavailableImages,
    script_graded,
)

PASS, FAIL, DEFECT = CheckStatus.PASS, CheckStatus.FAIL, CheckStatus.DEFECT
ROW = RawRow("task", Source(dataset="fixture", revision="1", row="0", importer_revision="1"), {})
REFERENCE_CONTROLS = Controls(golden=reference_reply)
AGENT_IMAGE = "agent@sha256:" + "a" * 64
CONTROL_DISK_MB = 2048
AGENT_DISK_MB = 4096
SERVICE_CONF = "/etc/service.conf"


@dataclass(eq=False)
class ImageMachine(ShellboxMachine):
    """A ShellSim machine standing in for ``image``; it records the paths uploaded to it."""

    machine: Machine
    image: str
    storage_mb: int | None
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
        assert isinstance(spec.source, DockerImage | RegistryImage)
        machine = ImageMachine(await ShellSimImages().create(spec), spec.source.reference, spec.storage_mb)
        self.created.append(machine)
        return machine


def checks(task: TaskSpec, controls: Controls, machines: ShellboxContext | None = None) -> dict[str, CheckStatus]:
    return {check.check: check.status for check in run_controls(task, controls=controls, machines=machines).checks}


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
    report = run_controls(task, controls=REFERENCE_CONTROLS, machines=ShellboxContext((ShellSimImages(),)))
    assert [check.status for check in report.checks] == [CheckStatus.UNSUPPORTED]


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
    assert checks(task, Controls(golden=golden), ShellboxContext((ShellSimImages(),))) == {"golden": PASS}


def test_control_identity_preserves_unsized_sources_and_distinguishes_disk_sizes():
    assert "storage_mb" not in controls_identity(Controls())
    assert controls_identity(Controls(storage_mb=1024)) != controls_identity(Controls(storage_mb=CONTROL_DISK_MB))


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
    assert checks(task, Controls(golden=lambda _: oracle), ShellboxContext((ShellSimImages(),))) == {"golden": FAIL}


@pytest.mark.parametrize(
    "script, status",
    [(b'test "$(cat answer.txt)" = 7\n', PASS), (b"test -f answer.txt && test ! -s answer.txt\n", DEFECT)],
    ids=["grader_rejects_empty_answer", "grader_accepts_only_empty_answer"],
)
def test_empty_control_runs_the_script_grader_on_an_empty_answer_file(script, status):
    # The second grader rewards only an empty /app/answer.txt, so its defect shows the grader ran on one.
    images = RecordingImages()
    task = script_graded(answer_task(), script)
    grader = task.grader
    assert isinstance(grader, ScriptGrader)
    assert isinstance(grader.placement, GraderMachine)
    environment = grader.placement.environment.model_copy(
        update={"setup_commands": ("test -f /app/answer.txt && test ! -s /app/answer.txt",)}
    )
    task = task.model_copy(
        update={"grader": grader.model_copy(update={"placement": GraderMachine(environment=environment)})}
    )
    assert checks(task, Controls(), ShellboxContext((images,))) == {"empty": status}
    assert [machine.image for machine in images.created] == [GRADER_IMAGE]


def test_grader_that_rewards_an_empty_submission_marks_the_task_defective():
    task = script_graded(file_task(), b"true\n", answer_path=None)
    assert checks(task, Controls(), ShellboxContext((ShellSimImages(),))) == {"empty": DEFECT}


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
    assert checks(file_task(), controls, ShellboxContext((UnavailableImages(),))) == {check: CheckStatus.INFRA_ERROR}


def test_empty_control_falls_through_startup_refusal_and_reports_the_defect(tmp_path):
    remote = RecordingImages()
    unused = RecordingImages()
    local = LocalMachineFactory(bwrap=tmp_path / "missing-bwrap")

    task = script_graded(answer_task(), b"test -f answer.txt && test ! -s answer.txt\n")
    (check,) = run_controls(task, controls=Controls(), machines=ShellboxContext((local, remote, unused))).checks
    assert (check.check, check.status) == ("empty", DEFECT)
    assert [machine.image for machine in remote.created] == [GRADER_IMAGE]
    assert unused.created == []


@pytest.mark.parametrize(
    "agent_image, oracle_image, oracle_disk",
    [(AGENT_IMAGE, AGENT_IMAGE, AGENT_DISK_MB), (None, GRADER_IMAGE, CONTROL_DISK_MB)],
    ids=["agent_image", "no_agent_image"],
)
def test_oracle_uses_the_agent_environment_or_falls_back_to_the_grader(agent_image, oracle_image, oracle_disk):
    task = file_task()
    if agent_image is not None:
        requirements = EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=agent_image, storage_mb=AGENT_DISK_MB
        )
        task = TaskSpec.model_validate(task.model_copy(update={"environment_requirements": requirements}).model_dump())
    images = RecordingImages()
    controls = Controls(golden=lambda _: OracleCommand("bash /solution/solve.sh"), storage_mb=CONTROL_DISK_MB)
    assert checks(task, controls, ShellboxContext((images,))) == {"golden": PASS}
    oracles = [machine for machine in images.created if "/solution/solve.sh" in machine.uploads]
    graders = [machine for machine in images.created if machine not in oracles]
    assert [(m.image, m.storage_mb) for m in oracles] == [(oracle_image, oracle_disk)]
    assert [(m.image, m.storage_mb) for m in graders] == [(GRADER_IMAGE, CONTROL_DISK_MB)]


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
    assert checks(task, controls, ShellboxContext((ShellSimMachineFactory(), ShellSimImages()))) == {"golden": PASS}


def test_local_oracle_and_grader_setup_run_without_changing_host_user(local_machine_environment):
    environment, factory = local_machine_environment

    task = answer_task()
    task = task.model_copy(
        update={
            "environment_requirements": environment.model_copy(
                update={"working_directory": "/agent", "setup_commands": ("cp /data/expected.txt ready.txt",)}
            ),
            "grader": task.grader.model_copy(
                update={
                    "placement": GraderMachine(
                        environment=environment.model_copy(
                            update={"working_directory": "/app", "setup_commands": ("test -f /data/expected.txt",)}
                        )
                    )
                }
            ),
        }
    )
    controls = Controls(golden=lambda _: OracleCommand("cat ready.txt > answer.out", answer_file="answer.out"))

    report = run_controls(task, controls=controls, machines=ShellboxContext((factory,)))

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
    controls = Controls(golden=lambda _: OracleCommand("bash /solution/solve.sh"))
    with pytest.raises(UnsupportedMachineSpec):
        run_controls(task, controls=controls, machines=ShellboxContext((ShellSimMachineFactory(), images)))
    assert images.created == []


def _collecting_workspace_task(
    *,
    script: bytes = b'test "$(cat /collected/state.txt)" = solved\n',
    setup_commands: tuple[str, ...] = ("cp /data/initial.txt /workspace/state.txt",),
) -> TaskSpec:
    """A workspace task whose separate grader collects a state file generated on the agent machine."""
    agent_env = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=AGENT_IMAGE,
        working_directory="/workspace",
        setup_commands=setup_commands,
    )
    grader_env = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=GRADER_IMAGE,
        working_directory="/app",
    )
    task = in_process_task("numeric").model_copy(
        update={
            "answer_type": AnswerType.WORKSPACE_STATE,
            "output_paths": (),
            "environment_requirements": agent_env,
            "resources": ResourceGroups(
                worker=(inline_resource("data/initial.txt", b"initial"),),
                oracle=(inline_resource("solution/solve.sh", b"printf solved > /workspace/state.txt\n"),),
                verifier=(inline_resource("grade.sh", script),),
            ),
            "grader": ScriptGrader(
                argv=("sh", "/tests/grade.sh"),
                cwd="/app",
                answer_path=None,
                reward=ExitCodeReward(),
                placement=GraderMachine(
                    environment=grader_env,
                    collect=(
                        VerifierCommand(
                            argv=("sh", "-c", "mkdir -p /tmp/collect && cp /workspace/state.txt /tmp/collect/state.txt")
                        ),
                    ),
                    artifacts=(
                        VerifierArtifact(
                            source="/tmp/collect/state.txt", target="/collected/state.txt", kind=ArtifactKind.FILE
                        ),
                    ),
                ),
            ),
        }
    )
    return TaskSpec.model_validate(task.model_dump())


@pytest.mark.parametrize(
    "setup_command, expected",
    [
        ("exit 1", FAIL),
        ("exit 137", CheckStatus.INFRA_ERROR),
    ],
    ids=["task_setup_failure", "signal_exit_is_infra_error"],
)
def test_collecting_empty_control_classifies_task_setup_exits(setup_command, expected):
    task = _collecting_workspace_task(setup_commands=(setup_command,))
    assert checks(task, Controls(), ShellboxContext((RecordingImages(),))) == {"empty": expected}


def _agent_machine_task(
    *,
    script: bytes = f'test "$(cat {SERVICE_CONF})" = ready\n'.encode(),
    setup_commands: tuple[str, ...] = (f"mkdir -p /etc && cp /data/initial.txt {SERVICE_CONF}",),
    answer_path: str | None = None,
) -> TaskSpec:
    agent_env = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=AGENT_IMAGE,
        working_directory="/app",
        setup_commands=setup_commands,
    )
    task = in_process_task("numeric").model_copy(
        update={
            "answer_type": AnswerType.WORKSPACE_STATE if answer_path is None else AnswerType.TEXT,
            "output_paths": (),
            "environment_requirements": agent_env,
            "resources": ResourceGroups(
                worker=(inline_resource("data/initial.txt", b"initial"),),
                oracle=(inline_resource("solution/solve.sh", f"printf ready > {SERVICE_CONF}\n".encode()),),
                verifier=(inline_resource("grade.sh", script),),
            ),
            "grader": ScriptGrader(
                argv=("sh", "/tests/grade.sh"),
                cwd="/app",
                answer_path=answer_path,
                reward=ExitCodeReward(),
                placement=AgentMachine(),
            ),
        }
    )
    return TaskSpec.model_validate(task.model_dump())


@pytest.mark.parametrize(
    "build_task, script, status, expected_images",
    [
        (
            _collecting_workspace_task,
            b'test "$(cat /collected/state.txt)" = solved\n',
            PASS,
            [AGENT_IMAGE, GRADER_IMAGE],
        ),
        (
            _collecting_workspace_task,
            b'test "$(cat /collected/state.txt)" = initial\n',
            DEFECT,
            [AGENT_IMAGE, GRADER_IMAGE],
        ),
        (_agent_machine_task, f'test "$(cat {SERVICE_CONF})" = ready\n'.encode(), PASS, [AGENT_IMAGE]),
        (_agent_machine_task, f'test "$(cat {SERVICE_CONF})" = initial\n'.encode(), DEFECT, [AGENT_IMAGE]),
    ],
    ids=[
        "collecting_grader_rejects_untouched_workspace",
        "collecting_grader_accepts_untouched_workspace",
        "agent_machine_rejects_untouched_machine",
        "agent_machine_accepts_untouched_machine",
    ],
)
def test_empty_control_grades_where_the_grader_reads(build_task, script, status, expected_images):
    images = RecordingImages()
    task = build_task(script=script)
    assert checks(task, Controls(), ShellboxContext((images,))) == {"empty": status}
    assert [machine.image for machine in images.created] == expected_images
    assert "/solution/solve.sh" not in images.created[0].uploads


def test_empty_control_stages_empty_answer_file_for_agent_machine_text_grader():
    task = _agent_machine_task(
        script=b"test -f /app/answer.txt && test ! -s /app/answer.txt\n",
        answer_path="/app/answer.txt",
    )
    assert checks(task, Controls(), ShellboxContext((ShellSimImages(),))) == {"empty": DEFECT}


@pytest.mark.parametrize(
    "build_task, expected_images",
    [
        (_collecting_workspace_task, [AGENT_IMAGE, GRADER_IMAGE]),
        (_agent_machine_task, [AGENT_IMAGE]),
    ],
    ids=["collecting_grader", "agent_machine"],
)
def test_oracle_control_keeps_task_machine_alive_for_grading(build_task, expected_images):
    images = RecordingImages()
    task = build_task()
    controls = Controls(golden=lambda _: OracleCommand("bash /solution/solve.sh"))
    assert checks(task, controls, ShellboxContext((images,))) == {"golden": PASS}
    assert [machine.image for machine in images.created] == expected_images
    assert "/solution/solve.sh" in images.created[0].uploads


@pytest.mark.parametrize(
    "build_task, workspace_file, workspace_content",
    [
        (_collecting_workspace_task, "/workspace/state.txt", b"solved"),
        (_agent_machine_task, SERVICE_CONF, b"ready"),
    ],
    ids=["collecting_grader", "agent_machine"],
)
def test_static_workspace_and_negative_controls_grade_in_task_machine(build_task, workspace_file, workspace_content):
    task = build_task()
    assert checks(
        task,
        Controls(golden=lambda _: WorkspaceFiles({workspace_file: workspace_content})),
        ShellboxContext((ShellSimImages(),)),
    ) == {"golden": PASS}
    assert checks(
        task,
        Controls(negative=lambda _: answer_reply(task, "no-op")),
        ShellboxContext((ShellSimImages(),)),
    ) == {"negative": PASS}


@pytest.mark.parametrize(
    "build_task",
    [_collecting_workspace_task, _agent_machine_task],
    ids=["collecting_grader", "agent_machine"],
)
def test_task_machine_empty_control_reports_setup_failure_and_unavailable_machine(build_task):
    assert checks(build_task(setup_commands=("exit 1",)), Controls(), ShellboxContext((RecordingImages(),))) == {
        "empty": FAIL
    }
    assert checks(build_task(), Controls(), ShellboxContext((UnavailableImages(),))) == {
        "empty": CheckStatus.INFRA_ERROR
    }


def test_controls_run_a_task_that_needs_network_only_for_setup_and_refuse_one_that_stays_online():
    image = {"docker_image": "fixture@sha256:" + "a" * 64, "command_semantics": CommandSemantics.LINUX_PROCESS}
    online = EnvironmentRequirements(**image, network=NetworkPolicy.ALLOW)
    with pytest.raises(UnsupportedMachineSpec, match="network access denied"):
        control_machine_spec(online, Controls())
    setup_only = EnvironmentRequirements(**image, network=NetworkPolicy.ALLOW, offline_after_setup=True)
    spec = control_machine_spec(setup_only, Controls())
    assert spec.offline_after_setup and spec.network is NetworkPolicy.ALLOW


def test_a_judge_constraint_gate_negative_control_passes_without_a_remote_verdict():
    spec = JudgeSpec(
        criteria=("Follows instructions.",),
        rubric=RUBRIC_CHECKLIST,
        constraints=(Constraint("keywords:existence", {"keywords": ["cat"]}),),
        model="fixture",
        request_timeout=1.0,
        transport_attempts=1,
        transport_budget=1.0,
    )
    package = verifyit_package(spec)
    task = TaskSpec(
        id="constraint-task",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Say cat."),)),
        environment_requirements=EnvironmentRequirements(),
        resources=ResourceGroups(verifier=package.resources),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=package.grader,
    )
    report = run_controls(
        task,
        controls=Controls(negative=lambda _: Reply(TextMessage(role="assistant", content="dog"))),
        machines=None,
        judge_connection=JudgeConnection("http://127.0.0.1:9/v1", "fixture"),
    )
    assert [(check.check, check.status) for check in report.checks] == [("negative", PASS)]


def test_a_judge_empty_output_negative_control_is_not_evidence():
    spec = JudgeSpec(
        criteria=("Follows instructions.",),
        rubric=RUBRIC_CHECKLIST,
        model="fixture",
        request_timeout=1.0,
        transport_attempts=1,
        transport_budget=1.0,
    )
    package = verifyit_package(spec)
    task = TaskSpec(
        id="empty-task",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Answer."),)),
        environment_requirements=EnvironmentRequirements(),
        resources=ResourceGroups(verifier=package.resources),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=package.grader,
    )
    report = run_controls(
        task,
        controls=Controls(negative=lambda _: Reply(TextMessage(role="assistant", content=""))),
        machines=None,
        judge_connection=JudgeConnection("http://127.0.0.1:9/v1", "fixture"),
    )
    assert [(check.check, check.status) for check in report.checks] == [("negative", FAIL)]
