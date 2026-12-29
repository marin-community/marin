# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sandbox graders score attempts in fresh ShellSim machines that stand in for a pinned grader image."""

import asyncio
import errno
import json
import os
import re
import shutil
import tarfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pytest
from rigging.task_errors import VERIFIER_RUNTIME_ERROR
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import (
    Backend,
    Command,
    CommandSemantics,
    ExitReason,
    Machine,
    MachineSpec,
    PackageSpec,
    RegistryImage,
    Result,
)
from shellbox.machine import Machine as ShellboxMachine
from verifyit.grade import main as verifyit_main
from verifyit.spec import NumericSpec, StdioSpec, WorkspaceStateSpec, parse_spec, render_spec

import taskcompendium.runtime.grading as grading
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome, grading_failure_identity
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    ConversationInput,
    ConversationTrace,
    EnvironmentRequirements,
    ExitCodeReward,
    FileReward,
    Grader,
    GraderMachine,
    GradingAttempt,
    JsonAnswer,
    MissingArtifactPolicy,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    StdoutReward,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifierCommand,
)
from taskcompendium.runtime.environment import task_shell
from taskcompendium.runtime.grading import grade_in_sandbox
from taskcompendium.runtime.resources import inline_resource

FIXTURE_IMAGE = "fixture@sha256:" + "0" * 64
GRADER_ENVIRONMENT = EnvironmentRequirements(
    docker_image=FIXTURE_IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS
)
GRADER_MACHINE = MachineSpec(RegistryImage(FIXTURE_IMAGE))
VERIFYIT_ENTRYPOINT = ("python3", "-c", "from verifyit.grade import main; raise SystemExit(main())")
REWARD_TXT = "/logs/verifier/reward.txt"
REWARD_JSON = "/logs/verifier/reward.json"


@dataclass
class VerifyitImageMachine(ShellboxMachine):
    """A ShellSim machine whose image provides the verifyit CLI.

    The CLI fake runs on the host against copied inputs; shell fixture graders
    use the simulated filesystem without installing ports.
    """

    machine: Machine

    async def run(self, command: Command) -> Result:
        bundled = command.argv[:3] == ("python3", "-I", "-c")
        if not bundled and command.argv[:3] != VERIFYIT_ENTRYPOINT:
            return await self.machine.run(command)
        spec_path, workspace_flag, workspace = command.argv[4 if bundled else 3 :]
        assert workspace_flag == "--workspace"
        spec = PurePosixPath(spec_path)
        with TemporaryDirectory() as directory:
            local = Path(directory)
            tests, local_workspace, logs = local / "tests", local / "workspace", local / "logs"
            tests.mkdir()
            local_workspace.mkdir()
            await self.machine.download(str(spec.parent), tests)
            if bundled:
                assert (tests / PurePosixPath(grading.VERIFYIT_RUNTIME).name).is_file()
                staged_spec = tests / spec.name
                parsed = parse_spec(staged_spec.read_text())
                assert isinstance(parsed, StdioSpec | WorkspaceStateSpec)
                staged_spec.write_text(render_spec(replace(parsed, workspace=str(local_workspace))))
            await self.machine.download(workspace, local_workspace)
            code = verifyit_main([str(tests / spec.name), "--workspace", str(local_workspace), "--logs-dir", str(logs)])
            await self.machine.upload(logs / "verdict.json", "/logs/verifier/verdict.json")
        return Result(code, b"", b"", False, False, ExitReason.EXITED)

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        await self.machine.close()


class FixtureImageFactory(DockerMachineFactory):
    """Start the pinned fixture image as ShellSim built-ins."""

    backend = Backend.DOCKER

    async def create(self, spec: MachineSpec) -> VerifyitImageMachine:
        return VerifyitImageMachine(await ShellSimMachineFactory().create(replace(spec, source=PackageSpec())))


def arithmetic_task(grader: Grader) -> TaskSpec:
    return TaskSpec(
        id="arithmetic",
        context=ConversationInput(events=(TextMessage(role="user", content="What is six plus six?"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.NUMBER,
        answer_format=PlainText(),
        grader=grader,
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
    )


def answered(task: TaskSpec, answer: str) -> GradingAttempt:
    return GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=answer)))
    )


@pytest.fixture
def local_artifact_factory(tmp_path):
    class Machine(ShellboxMachine):
        def __init__(self, root, spec, archive_members, archive_failure):
            self.root = root
            self.spec = spec
            self.archive_members = archive_members
            self.archive_failure = archive_failure
            self.closed = False
            (root / "workspace").mkdir(parents=True)
            (root / "tmp").mkdir()

        def path(self, value):
            assert value == "/" or value.split("/")[1] in {"workspace", "tests", "logs", "tmp"}
            return self.root / value.lstrip("/")

        async def run(self, command):
            if self.archive_failure == "inspect_timeout" and command.argv[:2] == ("sh", "-c"):
                return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
            if command.argv[0] == "tar" and self.archive_failure:
                if self.archive_failure == "tar_timeout":
                    return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
                return Result(
                    2,
                    b"",
                    b"Archive failed",
                    False,
                    False,
                    ExitReason.EXITED,
                )

            def rewrite(value):
                for path in re.findall(r"(?<![\w/%*])/[^\s'\";)}]*", value):
                    self.path(path)
                return re.sub(r"/(workspace|tests|logs|tmp)(?=/|$)", lambda match: str(self.path(match[0])), value)

            process = await asyncio.create_subprocess_exec(
                *(rewrite(value) for value in command.argv),
                cwd=self.path(command.cwd or "/workspace"),
                env={**os.environ, **self.spec.env, **command.env},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(command.stdin), timeout=command.timeout)
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
            limit = command.output_limit_bytes
            return Result(
                process.returncode,
                stdout[:limit],
                stderr[:limit],
                len(stdout) > limit,
                len(stderr) > limit,
                ExitReason.EXITED,
            )

        async def upload(self, source, target):
            destination = self.path(target)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination, follow_symlinks=False)

        async def download(self, source, target):
            origin = self.path(source)
            if source.startswith("/tmp/taskcompendium-artifact-"):
                if self.archive_members:
                    with tarfile.open(origin, "w") as archive:
                        for member in self.archive_members:
                            archive.addfile(member)
            if origin.is_dir():
                shutil.copytree(origin, target, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(origin, target, follow_symlinks=False)

        async def close(self):
            self.closed = True

    class Factory(DockerMachineFactory):
        def __init__(self, prepare_artifacts, *, archive_members=(), archive_failure=None):
            self.machines = []
            self.prepare_artifacts = prepare_artifacts
            self.archive_members = archive_members
            self.archive_failure = archive_failure

        async def create(self, spec):
            machine = Machine(tmp_path / str(len(self.machines)), spec, self.archive_members, self.archive_failure)
            self.machines.append(machine)
            if spec.env.get("ARTIFACT_TASK_MACHINE") == "1":
                self.prepare_artifacts(machine)
            return machine

    return Factory


@pytest.mark.parametrize(
    "artifact_case",
    [
        "directory",
        "file",
        "relative_private",
        "absolute_private",
        "in_tree",
        "hardlink",
        "directory_root",
        "file_root",
        "parent_link",
        "missing",
        "kind_mismatch",
        "excluded_link",
        "oversized_expanded",
        "too_many_members",
        "long_member",
        "conflicting_member",
        "directory_file_conflict",
        "file_directory_conflict",
        "host_enospc",
        "inspect_timeout",
        "tar_timeout",
        "tar_failed",
    ],
)
async def test_artifact_transfer_grades_valid_files_and_rejects_invalid_submissions(
    local_artifact_factory, artifact_case, monkeypatch
):
    def prepare_artifacts(machine):
        if artifact_case == "missing":
            return
        artifacts = machine.path("/logs/artifacts")
        artifacts.mkdir(parents=True)
        answer = artifacts / "answer"
        if artifact_case in {"directory_root", "parent_link"}:
            artifacts.rename(artifacts.with_name("real"))
            artifacts.symlink_to("real", target_is_directory=True)
        if artifact_case in {"relative_private", "absolute_private"}:
            answer.symlink_to("../../tests/expected" if artifact_case == "relative_private" else "/tests/expected")
        elif artifact_case in {"in_tree", "hardlink", "file_root"}:
            submitted = artifacts / "submitted"
            submitted.write_bytes(b"secret")
            if artifact_case == "hardlink":
                os.link(submitted, answer)
            else:
                answer.symlink_to("submitted")
        else:
            answer.write_bytes(b"secret")
        if artifact_case == "excluded_link":
            (artifacts / "cache").mkdir()
            (artifacts / "cache/private").symlink_to("../../../tests/expected")
        if artifact_case == "too_many_members":
            for index in range(5):
                (artifacts / str(index)).touch()

    archive_members = []
    if artifact_case in {"conflicting_member", "file_directory_conflict", "directory_file_conflict"}:
        first = tarfile.TarInfo("file")
        if artifact_case == "directory_file_conflict":
            first.type = tarfile.DIRTYPE
        archive_members.append(first)
        second = tarfile.TarInfo("file/child" if artifact_case == "conflicting_member" else "file")
        if artifact_case == "file_directory_conflict":
            second.type = tarfile.DIRTYPE
        archive_members.append(second)
    elif artifact_case == "long_member":
        archive_members.append(tarfile.TarInfo("x" * 256))
    root = local_artifact_factory(
        prepare_artifacts,
        archive_members=archive_members,
        archive_failure=artifact_case if artifact_case in {"inspect_timeout", "tar_failed", "tar_timeout"} else None,
    )
    if artifact_case == "oversized_expanded":
        monkeypatch.setattr(grading, "MAX_ARTIFACT_EXPANDED_BYTES", 1)
    if artifact_case == "too_many_members":
        monkeypatch.setattr(grading, "MAX_ARTIFACT_MEMBERS", 3)
    is_file = artifact_case in {"file", "file_root", "parent_link"}
    source = "/logs/artifacts/answer" if is_file else "/logs/artifacts"
    artifact = VerifierArtifact(
        source=source,
        target=source,
        kind=ArtifactKind.FILE if is_file or artifact_case == "kind_mismatch" else ArtifactKind.DIRECTORY,
        exclude=("cache",) if artifact_case == "excluded_link" else (),
    )
    grader = ScriptGrader(
        argv=("sh", "-c", "cmp /logs/artifacts/answer /tests/expected"),
        cwd="/workspace",
        placement=GraderMachine(environment=GRADER_ENVIRONMENT, artifacts=(artifact,)),
        answer_path=None,
        reward=ExitCodeReward(),
    )
    task = arithmetic_task(grader).model_copy(
        update={"resources": ResourceGroups(verifier=(inline_resource("expected", b"secret"),))}
    )
    agent = await root.create(MachineSpec(RegistryImage(FIXTURE_IMAGE), env={"ARTIFACT_TASK_MACHINE": "1"}))
    host_errors = {
        "host_enospc": errno.ENOSPC,
    }
    if artifact_case in host_errors:

        def failed_extract(*args, **kwargs):
            raise OSError(host_errors[artifact_case], "Host artifact extraction failed")

        monkeypatch.setattr(tarfile.TarFile, "extract", failed_extract)
    try:
        if artifact_case in host_errors:
            with pytest.raises(OSError) as caught:
                await grade_in_sandbox(
                    task,
                    answered(task, "12"),
                    ShellboxContext((FixtureImageFactory(),)),
                    GRADER_MACHINE,
                    task_machine=agent,
                )
            assert caught.value.errno == host_errors[artifact_case]
            return
        result = await grade_in_sandbox(
            task,
            answered(task, "12"),
            ShellboxContext((FixtureImageFactory(),)),
            GRADER_MACHINE,
            task_machine=agent,
        )
        if artifact_case in {"inspect_timeout", "tar_failed", "tar_timeout"}:
            assert (result.status, result.reward, result.failure) == (
                Outcome.INFRA_ERROR,
                None,
                GradingFailure.EXECUTION if artifact_case == "tar_failed" else GradingFailure.TIMEOUT,
            )
        else:
            valid = artifact_case in {"directory", "file", "excluded_link"}
            assert (result.status, result.reward) == (
                (Outcome.GRADED, 1.0) if valid else (Outcome.SUBMISSION_FAILURE, 0.0)
            ), result.error
        assert not list(agent.path("/tmp").glob("taskcompendium-artifact-*"))
    finally:
        await agent.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong_path", [False, True])
async def test_script_grader_collects_and_copies_task_machine_outputs_before_grading(wrong_path):
    agent = await ShellSimMachineFactory().create(MachineSpec(PackageSpec(), workdir="/app"))
    await agent.run(
        Command(
            ("sh", "-c", "mkdir -p /app/out/nested && printf a > /app/out/a.txt && printf b > /app/out/nested/b.txt")
        )
    )
    report = """test "$(find /grader/out -type f | wc -l)" = 2 || exit 1
missing=false
if test -e /grader/missing; then missing=true; fi
jq -n --arg collected "$(cat /grader/collected.txt)" \
    --arg a "$(cat /grader/out/a.txt)" --arg b "$(cat /grader/out/nested/b.txt)" \
    --argjson missing "$missing" '{reward: 1, detail: {
        collected: $collected, out: {"a.txt": $a, "nested/b.txt": $b}, missing: $missing
    }}' > /logs/verifier/reward.json
"""
    grader = ScriptGrader(
        argv=("sh", "-c", report),
        placement=GraderMachine(
            environment=GRADER_ENVIRONMENT,
            collect=(
                VerifierCommand(
                    argv=(
                        "sh",
                        "-c",
                        "ls /results > /lsroot.txt 2>&1" if wrong_path else "printf collected > /app/collected.txt",
                    )
                ),
            ),
            artifacts=(
                VerifierArtifact(source="/app/collected.txt", target="/grader/collected.txt", kind=ArtifactKind.FILE),
                VerifierArtifact(source="/app/out", target="/grader/out", kind=ArtifactKind.DIRECTORY),
                VerifierArtifact(
                    source="/app/missing",
                    target="/grader/missing",
                    kind=ArtifactKind.AUTO,
                    missing=MissingArtifactPolicy.SKIP,
                ),
            ),
        ),
        reward=FileReward(files=(RewardFile(path=REWARD_JSON, format=RewardFileFormat.JSON),)),
    )
    task = arithmetic_task(grader)

    result = await grade_in_sandbox(
        task,
        answered(task, "12"),
        ShellboxContext((FixtureImageFactory(),)),
        GRADER_MACHINE,
        task_machine=agent,
    )

    if wrong_path:
        assert result.failure is GradingFailure.GRADER_EXIT and result.diagnostics["exit_code"] == 2
        assert result.diagnostics["stderr"] == ""
        assert (await agent.run(Command(("cat", "/app/out/a.txt")))).stdout == b"a"
        await agent.close()
        return
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result.error
    assert result.detail == {
        "collected": "collected",
        "out": {"a.txt": "a", "nested/b.txt": "b"},
        "missing": False,
    }
    collected = await agent.run(Command(("cat", "/app/collected.txt")))
    assert collected.stdout == b"collected"


@dataclass
class SlowHookMachine(ShellboxMachine):
    """An agent machine on which ``hook`` takes ``duration`` seconds and every other command is instant."""

    hook: tuple[str, ...]
    duration: float

    async def run(self, command: Command) -> Result:
        assert command.argv == self.hook
        if command.timeout is not None and self.duration > command.timeout:
            return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
        return Result(0, b"", b"", False, False, ExitReason.EXITED)

    async def upload(self, source: Path, target: str) -> None:
        raise AssertionError("Collecting inputs uploads nothing")

    async def download(self, source: str, target: Path) -> None:
        raise AssertionError("The grader declares no artifacts")

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hook_duration,expected",
    [(30, (Outcome.GRADED, None)), (120, (Outcome.INFRA_ERROR, GradingFailure.TIMEOUT))],
)
async def test_collect_command_runs_within_its_own_timeout_not_the_grader_limit(hook_duration, expected):
    hook = ("sh", "-c", "collect-inputs")
    grader = ScriptGrader(
        argv=("sh", "-c", "exit 0"),
        placement=GraderMachine(environment=GRADER_ENVIRONMENT, collect=(VerifierCommand(argv=hook, timeout=60),)),
        reward=ExitCodeReward(),
        timeout=600,
    )
    task = arithmetic_task(grader)

    result = await grade_in_sandbox(
        task,
        answered(task, "12"),
        ShellboxContext((FixtureImageFactory(),)),
        GRADER_MACHINE,
        task_machine=SlowHookMachine(hook, hook_duration),
    )

    assert (result.status, result.failure) == expected, result.error


@pytest.mark.asyncio
async def test_script_grader_reads_extracted_answer_and_conversation_at_declared_paths():
    report = """jq --arg answer "$(cat /submission/final.txt)" \
    '{reward: 1, detail: {answer: $answer, conversation: .}}' \
    /tests/transcript.json > /logs/verifier/reward.json
"""
    grader = ScriptGrader(
        argv=("sh", "-c", report),
        placement=GraderMachine(
            environment=GRADER_ENVIRONMENT.model_copy(
                update={
                    "setup_commands": ('test "$(cat /submission/final.txt)" = 12 && echo setup > /submission/final.txt',)
                }
            )
        ),
        answer_path="/submission/final.txt",
        conversation_path="/tests/transcript.json",
        reward=FileReward(files=(RewardFile(path=REWARD_JSON, format=RewardFileFormat.JSON),)),
    )
    task = arithmetic_task(grader).model_copy(
        update={"answer_format": JsonAnswer(), "output_paths": ("/submission/final.txt",)}
    )
    final = json.dumps({"answer": "12"})

    attempt = answered(task, final)
    result = await grade_in_sandbox(task, attempt, ShellboxContext((FixtureImageFactory(),)), GRADER_MACHINE)

    assert result.status == Outcome.GRADED, result.error
    assert result.detail == {
        "answer": "12",
        "conversation": [
            {"role": "user", "content": "What is six plus six?"},
            {"role": "assistant", "content": final},
        ],
    }


NUMBER_FILE = (RewardFile(path=REWARD_TXT, format=RewardFileFormat.NUMBER),)
JSON_FILE = (RewardFile(path=REWARD_JSON, format=RewardFileFormat.JSON),)
METRICS_FILE = (RewardFile(path=REWARD_JSON, format=RewardFileFormat.JSON_METRICS),)
DETAIL = {"cases": [{"passed": True}]}


@pytest.mark.parametrize("failure", list(GradingFailure))
def test_grading_failures_have_an_error_identity(failure):
    identity = grading_failure_identity(GradeResult(Outcome.INFRA_ERROR, reward=None, failure=failure))
    assert identity is not None


def test_grader_exit_counts_as_a_verifier_runtime_error():
    grade = GradeResult(Outcome.INFRA_ERROR, reward=None, failure=GradingFailure.GRADER_EXIT)
    identity = grading_failure_identity(grade)
    assert identity is not None and identity.exception_type == VERIFIER_RUNTIME_ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reward,phase,exit_code,expected",
    [
        (ExitCodeReward(), "candidate", None, (Outcome.GRADED, 0.0, None)),
        (StdoutReward(), "candidate", 1, (Outcome.INFRA_ERROR, None, GradingFailure.GRADER_EXIT)),
        (StdoutReward(), "candidate", 137, (Outcome.INFRA_ERROR, None, GradingFailure.EXECUTION)),
        (StdoutReward(), "candidate", -9, (Outcome.INFRA_ERROR, None, GradingFailure.EXECUTION)),
        (StdoutReward(), "candidate", None, (Outcome.INFRA_ERROR, None, GradingFailure.GRADER_TIMEOUT)),
        (FileReward(files=NUMBER_FILE), "candidate", None, (Outcome.INFRA_ERROR, None, GradingFailure.GRADER_TIMEOUT)),
        (ExitCodeReward(), "preparation", None, (Outcome.INFRA_ERROR, None, GradingFailure.TIMEOUT)),
        (ExitCodeReward(), "preparation", 1, (Outcome.INFRA_ERROR, None, GradingFailure.EXECUTION)),
        (StdoutReward(), "collect", 2, (Outcome.INFRA_ERROR, None, GradingFailure.GRADER_EXIT)),
        (StdoutReward(), "collect", 137, (Outcome.INFRA_ERROR, None, GradingFailure.EXECUTION)),
        (StdoutReward(), "collect", -9, (Outcome.INFRA_ERROR, None, GradingFailure.EXECUTION)),
        (StdoutReward(), "collect", None, (Outcome.INFRA_ERROR, None, GradingFailure.TIMEOUT)),
        (StdoutReward(), "collect-unknown", None, (Outcome.INFRA_ERROR, None, GradingFailure.EXECUTION)),
    ],
)
async def test_command_failure_classification_by_phase(
    monkeypatch,
    reward,
    phase,
    exit_code,
    expected,
):
    original_run = VerifyitImageMachine.run
    preparation = task_shell("prepare-tests")
    candidate = ("candidate-tests",)
    collecting = phase.startswith("collect")

    async def run(machine, command):
        if command.argv == (candidate if phase == "candidate" or collecting else preparation):
            reason = ExitReason.TIMED_OUT if exit_code is None and phase != "collect-unknown" else ExitReason.EXITED
            return Result(exit_code, b"command output", b"command failure", False, False, reason)
        if command.argv == preparation:
            return Result(0, b"", b"", False, False, ExitReason.EXITED)
        return await original_run(machine, command)

    monkeypatch.setattr(VerifyitImageMachine, "run", run)
    grader = ScriptGrader(
        argv=candidate,
        reward=reward,
        placement=GraderMachine(
            environment=GRADER_ENVIRONMENT.model_copy(update={"setup_commands": ("prepare-tests",)}),
            collect=(VerifierCommand(argv=candidate),) if collecting else (),
        ),
    )
    task = arithmetic_task(grader)
    agent = await FixtureImageFactory().create(GRADER_MACHINE) if collecting else None
    try:
        result = await grade_in_sandbox(
            task,
            answered(task, "12"),
            ShellboxContext((FixtureImageFactory(),)),
            GRADER_MACHINE,
            task_machine=agent,
        )
    finally:
        if agent is not None:
            await agent.close()
    assert (result.status, result.reward, result.failure) == expected
    assert result.diagnostics["stderr"] == "command failure"
    assert result.diagnostics["stdout"] == "command output"
    if collecting:
        assert result.diagnostics["exit_code"] == exit_code


@pytest.mark.asyncio
@pytest.mark.parametrize("candidate_duration,expected_reward", [(2, 1.0), (4, 0.0)])
async def test_slow_input_staging_preserves_the_candidate_time_limit(monkeypatch, candidate_duration, expected_reward):
    original_run = VerifyitImageMachine.run
    candidate = ("sh", "-c", "exit 0")

    async def run(machine, command):
        # Model a loaded worker: staging takes four seconds, independent of the candidate.
        duration = 4 if command.argv[0] == "tar" else candidate_duration if command.argv == candidate else 0
        if command.timeout is not None and duration > command.timeout:
            return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
        return await original_run(machine, command)

    monkeypatch.setattr(VerifyitImageMachine, "run", run)
    task = arithmetic_task(
        ScriptGrader(
            argv=candidate, reward=ExitCodeReward(), placement=GraderMachine(environment=GRADER_ENVIRONMENT), timeout=3
        )
    )
    result = await grade_in_sandbox(
        task,
        answered(task, "12"),
        ShellboxContext((FixtureImageFactory(),)),
        replace(GRADER_MACHINE, startup_timeout=10),
    )
    assert result.status == Outcome.GRADED, result.error
    assert result.reward == expected_reward


@pytest.mark.parametrize(
    "reward,script,expected",
    [
        pytest.param(StdoutReward(), "echo 0.25", (Outcome.GRADED, 0.25, None, None, None), id="stdout"),
        pytest.param(
            StdoutReward(),
            "echo 'loading scorer'; echo; echo 0.25; echo",
            (Outcome.GRADED, 0.25, None, None, None),
            id="stdout-chatter-before-reward",
        ),
        pytest.param(
            StdoutReward(),
            "echo 0.25; echo done",
            (Outcome.INFRA_ERROR, None, None, None, GradingFailure.INVALID_REWARD),
            id="stdout-chatter-after-reward",
        ),
        pytest.param(
            StdoutReward(),
            "echo high",
            (Outcome.INFRA_ERROR, None, None, None, GradingFailure.INVALID_REWARD),
            id="stdout-text",
        ),
        pytest.param(ExitCodeReward(), "exit 0", (Outcome.GRADED, 1.0, True, None, None), id="exit-success"),
        pytest.param(ExitCodeReward(), "exit 3", (Outcome.GRADED, 0.0, False, None, None), id="exit-failure"),
        pytest.param(
            FileReward(files=NUMBER_FILE, pass_above=0.4),
            f"echo 2.5 > {REWARD_TXT}",
            (Outcome.GRADED, 2.5, True, None, None),
            id="number-file-non-unit",
        ),
        pytest.param(
            FileReward(files=NUMBER_FILE),
            f"echo 0 > {REWARD_TXT}; exit 1",
            (Outcome.GRADED, 0.0, None, None, None),
            id="number-file-after-failed-exit",
        ),
        pytest.param(
            FileReward(files=JSON_FILE),
            f"printf '%s' '{json.dumps({'reward': 0.75, 'detail': DETAIL})}' > {REWARD_JSON}",
            (Outcome.GRADED, 0.75, None, DETAIL, None),
            id="json-file-detail",
        ),
        pytest.param(
            FileReward(files=METRICS_FILE),
            f"printf '%s' '{json.dumps({'reward': 0.5, 'passed': 3, 'failed': 1})}' > {REWARD_JSON}",
            (Outcome.GRADED, 0.5, None, {"passed": 3, "failed": 1}, None),
            id="json-metrics-file",
        ),
        pytest.param(
            FileReward(files=METRICS_FILE),
            f"""printf '%s' '{{"reward": 1, "note": "ok"}}' > {REWARD_JSON}""",
            (Outcome.INFRA_ERROR, None, None, None, GradingFailure.INVALID_REWARD),
            id="json-metrics-non-numeric",
        ),
        pytest.param(
            FileReward(files=(*JSON_FILE, *NUMBER_FILE)),
            f"echo 0.5 > {REWARD_TXT}",
            (Outcome.GRADED, 0.5, None, None, None),
            id="first-existing-file",
        ),
        pytest.param(
            FileReward(files=NUMBER_FILE),
            "exit 2",
            (Outcome.INFRA_ERROR, None, None, None, GradingFailure.MISSING_REWARD),
            id="missing-file",
        ),
        pytest.param(
            FileReward(files=NUMBER_FILE),
            f"printf '' > {REWARD_TXT}",
            (Outcome.INFRA_ERROR, None, None, None, GradingFailure.EMPTY_REWARD),
            id="empty-file",
        ),
        pytest.param(
            FileReward(files=NUMBER_FILE),
            f"printf broken > {REWARD_TXT}",
            (Outcome.INFRA_ERROR, None, None, None, GradingFailure.INVALID_REWARD),
            id="invalid-number",
        ),
        pytest.param(
            FileReward(files=JSON_FILE),
            f"""printf '%s' '{{"reward": "bad"}}' > {REWARD_JSON}""",
            (Outcome.INFRA_ERROR, None, None, None, GradingFailure.INVALID_REWARD),
            id="invalid-json-reward",
        ),
        pytest.param(
            FileReward(files=JSON_FILE),
            f"""printf '%s' '{{"reward": "0.75"}}' > {REWARD_JSON}""",
            (Outcome.INFRA_ERROR, None, None, None, GradingFailure.INVALID_REWARD),
            id="numeric-string-json-reward",
        ),
    ],
)
@pytest.mark.asyncio
async def test_script_grader_reward_kinds(reward, script, expected):
    grader = ScriptGrader(
        argv=("sh", "-c", script), placement=GraderMachine(environment=GRADER_ENVIRONMENT), reward=reward
    )
    task = arithmetic_task(grader)

    result = await grade_in_sandbox(
        task, answered(task, "12"), ShellboxContext((FixtureImageFactory(),)), GRADER_MACHINE
    )

    assert (result.status, result.reward, result.passed, result.detail, result.failure) == expected, result.error


@pytest.mark.parametrize("answer,reward", [("12", 1.0), ("13", 0.0)])
@pytest.mark.asyncio
async def test_verifyit_grader_with_environment_runs_verifyit_cli_in_grading_machine(answer, reward):
    environment = GRADER_ENVIRONMENT.model_copy(
        update={"setup_commands": ("test -s /app/answer.txt && echo setup > /app/answer.txt",)}
    )
    package = verifyit_package(
        NumericSpec("12", tolerance_abs=0, tolerance_rel=0), placement=GraderMachine(environment=environment)
    )
    task = arithmetic_task(package.grader)

    result = await grade_in_sandbox(
        task, answered(task, answer), ShellboxContext((FixtureImageFactory(),)), GRADER_MACHINE
    )

    assert (result.status, result.reward) == (Outcome.GRADED, reward), result.error


@pytest.mark.parametrize("contents, reward", [("done", 1.0), ("wrong", 0.0)])
async def test_verifyit_workspace_mode_grades_artifacts_without_a_reply(
    local_artifact_factory, contents: str, reward: float
):
    def prepare_artifacts(machine):
        root = machine.path("/workspace/result")
        root.mkdir()
        (root / "report").write_text(contents)

    source = local_artifact_factory(prepare_artifacts)
    agent = await source.create(MachineSpec(RegistryImage(FIXTURE_IMAGE), env={"ARTIFACT_TASK_MACHINE": "1"}))
    placement = GraderMachine(
        environment=GRADER_ENVIRONMENT,
        artifacts=(
            VerifierArtifact(source="/workspace/result", target="/workspace/result", kind=ArtifactKind.DIRECTORY),
        ),
    )
    resources = (
        inline_resource(
            "workspace-state.json",
            b'[{"path":"report","kind":"file","reference":"expected"}]',
        ),
        inline_resource("expected", b"done"),
    )
    package = verifyit_package(WorkspaceStateSpec(workspace="/workspace/result"), resources, placement)
    task = arithmetic_task(verifyit_package(NumericSpec("12", 0.0, 0.0)).grader).model_copy(
        update={
            "grader": package.grader,
            "answer_type": AnswerType.WORKSPACE_STATE,
            "resources": ResourceGroups(verifier=package.resources),
        }
    )
    task = TaskSpec.model_validate_json(task.model_dump_json())
    try:
        result = await grade_in_sandbox(
            task,
            answered(task, ""),
            ShellboxContext((FixtureImageFactory(),)),
            GRADER_MACHINE,
            task_machine=agent,
        )
    finally:
        await agent.close()
    assert (result.status, result.reward) == (Outcome.GRADED, reward), result.error


@pytest.mark.parametrize(
    "program,reward",
    [(" ```python\nprint(sum(map(int, input().split())))\n``` ", 1.0), ("print(0)", 0.0)],
)
async def test_verifyit_stdio_grades_code_from_a_chat_reply(program: str, reward: float):
    package = verifyit_package(
        StdioSpec(command="python3 solution.py", submission_path="/app/solution.py"),
        (
            inline_resource("cases/input_1.txt", b"3 4\n"),
            inline_resource("cases/output_1.txt", b"7\n"),
            inline_resource("cases/input_2.txt", b"8 -5\n"),
            inline_resource("cases/output_2.txt", b"3\n"),
        ),
        GraderMachine(environment=GRADER_ENVIRONMENT),
    )
    task = TaskSpec(
        id="add-two-integers",
        context=ConversationInput(events=(TextMessage(role="user", content="Read two integers and print their sum."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=package.grader,
        resources=ResourceGroups(verifier=package.resources),
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
    )
    task = TaskSpec.model_validate_json(task.model_dump_json())

    result = await grade_in_sandbox(
        task, answered(task, program), ShellboxContext((FixtureImageFactory(),)), GRADER_MACHINE
    )

    assert (result.status, result.reward) == (Outcome.GRADED, reward), result.error
