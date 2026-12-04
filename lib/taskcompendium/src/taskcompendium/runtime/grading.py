# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade an attempt in a fresh machine with the verifyit command or a grader script.

Grader inputs cross into the grading machine as one archive: verifier resources under
``/tests``, shared and worker resources, captured agent files, the extracted answer, the captured
state, the conversation, and copied artifacts. The agent's own machine never grades.
"""

import asyncio
import errno
import json
import math
import os
import re
import tarfile
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from shellbox.machine import Command, ExitReason, Machine, MachineFactory, MachineSpec, Result
from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV, MODEL_ENV, JudgeConnection, JudgeEndpointLocation
from verifyit.spec import Spec, render_spec

from taskcompendium.grading import answer_submission, gradeable_empty_text, parse_grade_result, terminal_grade
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    ActionSubmission,
    AnswerType,
    ArtifactKind,
    ConversationTrace,
    EnvironmentRequirements,
    ExitCodeReward,
    FileReward,
    GradingAttempt,
    JsonSubmission,
    MissingArtifactPolicy,
    RewardFileFormat,
    ScriptGrader,
    Submission,
    SubmissionFailure,
    TaskSpec,
    TextMessage,
    TextSubmission,
    VerifierArtifact,
    VerifierCommand,
    VerifyitGrader,
    deliverable_roots,
    grader_workspace,
    judge_spec,
    under_grader_root,
    validate_output_paths,
    verifyit_answer_file,
    verifyit_spec,
)
from taskcompendium.runtime.environment import prepare_machine_spec, resolve_env_vars, setup_user, validate_machine_spec
from taskcompendium.runtime.output_capture import selected_output_files
from taskcompendium.runtime.script_judge_service import (
    SCRIPT_JUDGE_BASE_URL,
    SCRIPT_JUDGE_GUEST_KEY,
    script_judge_service,
)
from taskcompendium.runtime.staging import StagedFile, resource_files, write_archive
from taskcompendium.runtime.verifyit_runtime import ENTRY_PATH, RUNTIME_ROOT, verifyit_runtime_files
from taskcompendium.submission import conversation_messages, native_action_text, require_submission_compatibility

GRADING_TIMEOUT = 600.0
SPEC_PATH = "/tests/verifier.toml"
VERDICT_PATH = "/logs/verifier/verdict.json"
JUDGE_SPEC_PATH = "/tests/judge.toml"
STATE_PATH = "/app/state.json"
STAGING_ARCHIVE = "/tmp/taskcompendium-grading.tar"
DIAGNOSTIC_OUTPUT_BYTES = 16_384
ROOT = "0"
MISSING_CAPTURE_EXIT_CODE = 44
LINKED_ARTIFACT_EXIT = 45
MAX_ARTIFACT_EXPANDED_BYTES = 1024**3
MAX_ARTIFACT_MEMBERS = 100_000
INVALID_ARTIFACT_ERRNOS = {errno.ENAMETOOLONG, errno.ENOTDIR, errno.EISDIR, errno.EEXIST}


class _StepFailed(Exception):
    """A grading step failed; ``result`` reports it."""

    def __init__(self, result: GradeResult):
        super().__init__(result.error)
        self.result = result


def _verifyit_answer_bytes(submission: Submission) -> bytes:
    """A text, JSON or native-action submission as the verifyit spec's answer file."""
    match submission:
        case TextSubmission(value=value):
            return value.encode()
        case ActionSubmission(message=message):
            return native_action_text(message).encode()
        case JsonSubmission(value=value):
            return json.dumps(value, allow_nan=False).encode()
    raise TypeError(f"A {type(submission).__name__} cannot be written as an answer file")


def _script_answer_bytes(submission: Submission) -> bytes:
    """The answer file a script grader reads: a verifyit answer file, or a native action's final message as JSON."""
    if isinstance(submission, ActionSubmission):
        return submission.message.model_dump_json().encode()
    return _verifyit_answer_bytes(submission)


def _captured_files(task: TaskSpec, attempt: GradingAttempt, paths: tuple[str, ...]) -> list[StagedFile]:
    selected = selected_output_files(task.output_paths, attempt.files)
    selected.update({path: attempt.files[path] for path in paths if path in attempt.files})
    for path in selected:
        candidate = PurePosixPath(path)
        if not candidate.is_absolute() or ".." in candidate.parts or under_grader_root(path):
            raise ValueError(f"Captured file cannot be staged for grading: {path}")
    return [StagedFile(path, data) for path, data in selected.items()]


async def _run_checked(machine: Machine, command: Command, failure: str) -> None:
    result = await machine.run(command)
    if result.reason == ExitReason.TIMED_OUT:
        raise _StepFailed(_infra_error(f"{failure}: timed out", GradingFailure.TIMEOUT, _diagnostics(result)))
    if result.exit_code != 0:
        raise _StepFailed(
            _infra_error(f"{failure}: exit={result.exit_code}", GradingFailure.EXECUTION, _diagnostics(result))
        )


async def _download_artifact(machine: Machine, artifact: VerifierArtifact, target: Path, timeout: float | None) -> bool:
    """Download an artifact. Return false only when its missing-file policy permits omission."""
    result = await machine.run(
        Command(
            argv=(
                "sh",
                "-c",
                'path=${1%/}; while [ "$path" ] && [ "$path" != / ]; do '
                f'[ ! -L "$path" ] || exit {LINKED_ARTIFACT_EXIT}; '
                'case "$path" in */*) path=${path%/*};; *) break;; esac; done; '
                'if [ -d "$1" ]; then printf directory; elif [ -f "$1" ]; then printf file; '
                f"else exit {MISSING_CAPTURE_EXIT_CODE}; fi",
                "artifact-kind",
                artifact.source,
            ),
            timeout=timeout,
        )
    )
    if result.reason == ExitReason.TIMED_OUT:
        raise _StepFailed(
            _infra_error(
                f"Cannot inspect grading artifact {artifact.source}: timed out",
                GradingFailure.TIMEOUT,
                _diagnostics(result),
            )
        )
    if result.exit_code == MISSING_CAPTURE_EXIT_CODE and artifact.missing == MissingArtifactPolicy.SKIP:
        return False
    if result.exit_code == MISSING_CAPTURE_EXIT_CODE:
        raise SubmissionFailure(f"Grading artifact is missing: {artifact.source}")
    if result.exit_code == LINKED_ARTIFACT_EXIT:
        raise SubmissionFailure(f"Grading artifact path contains a link: {artifact.source}")
    if result.exit_code != 0 or result.stdout_truncated:
        raise _StepFailed(
            _infra_error(
                f"Cannot inspect grading artifact {artifact.source}: exit={result.exit_code}",
                GradingFailure.EXECUTION,
                _diagnostics(result),
            )
        )
    try:
        kind = ArtifactKind(result.stdout.decode())
    except (UnicodeError, ValueError) as error:
        raise SubmissionFailure(f"Invalid grading artifact kind: {artifact.source}") from error
    if artifact.kind != ArtifactKind.AUTO and artifact.kind != kind:
        raise SubmissionFailure(f"Grading artifact has the wrong kind: {artifact.source}")
    remote_directory = f"/tmp/taskcompendium-artifact-{uuid4().hex}"
    remote_archive = f"{remote_directory}/archive.tar"
    primary_error = None
    try:
        # The agent can write this file, but the root-owned parent prevents pathname replacement.
        await _run_checked(
            machine,
            Command(
                (
                    "sh",
                    "-c",
                    'umask 077; mkdir "$1" && chmod 755 "$1" && : > "$1/archive.tar" && chmod 666 "$1/archive.tar"',
                    "artifact-directory",
                    remote_directory,
                ),
                timeout=timeout,
                user=ROOT,
                env={"PATH": "/usr/bin:/bin"},
            ),
            "Cannot create protected artifact directory",
        )
        await _run_checked(
            machine,
            Command(
                argv=(
                    "tar",
                    "-cf",
                    remote_archive,
                    *(f"--exclude={pattern}" for pattern in artifact.exclude if kind == ArtifactKind.DIRECTORY),
                    "-C",
                    artifact.source if kind == ArtifactKind.DIRECTORY else str(PurePosixPath(artifact.source).parent),
                    "--",
                    "." if kind == ArtifactKind.DIRECTORY else PurePosixPath(artifact.source).name,
                ),
                timeout=timeout,
            ),
            f"Cannot archive grading artifact {artifact.source}",
        )
        archive_path = target.with_suffix(".tar")
        await machine.download(remote_archive, archive_path)
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            await _run_checked(
                machine,
                Command(("rm", "-rf", remote_directory), timeout=timeout, user=ROOT, env={"PATH": "/usr/bin:/bin"}),
                "Cannot remove private artifact archive",
            )
        except Exception as error:
            if primary_error is None:
                raise
            primary_error.add_note(f"Artifact archive cleanup failed: {error!r}")
    extracted = target.with_suffix(".contents")
    extracted.mkdir()
    expanded_bytes = 0
    try:
        with tarfile.open(archive_path, "r:") as archive:
            for count, member in enumerate(archive, start=1):
                if count > MAX_ARTIFACT_MEMBERS:
                    raise SubmissionFailure(f"Grading artifact exceeds the member count limit: {artifact.source}")
                if member.issym() or member.islnk():
                    raise SubmissionFailure(f"Grading artifact contains a link: {member.name}")
                expanded_bytes += member.size
                if expanded_bytes > MAX_ARTIFACT_EXPANDED_BYTES:
                    raise SubmissionFailure(f"Grading artifact exceeds the expanded size limit: {artifact.source}")
                try:
                    archive.extract(member, extracted, filter="data")
                except OSError as error:
                    if error.errno not in INVALID_ARTIFACT_ERRNOS:
                        raise
                    raise SubmissionFailure(f"Invalid grading artifact member: {member.name}") from error
    except tarfile.TarError as error:
        raise SubmissionFailure(f"Invalid grading artifact archive: {artifact.source}") from error
    if kind == ArtifactKind.DIRECTORY:
        extracted.rename(target)
    else:
        file = extracted / PurePosixPath(artifact.source).name
        if not file.is_file():
            raise SubmissionFailure(f"Grading artifact archive has no regular file: {artifact.source}")
        file.rename(target)
    return True


def _diagnostics(result: Result) -> dict[str, Any]:
    return {
        "stdout": result.stdout.decode(errors="replace"),
        "stderr": result.stderr.decode(errors="replace"),
        "exit_code": result.exit_code,
        "stdout_truncated": result.stdout_truncated,
        "stderr_truncated": result.stderr_truncated,
    }


def _infra_error(message: str, failure: GradingFailure, diagnostics: dict[str, Any]) -> GradeResult:
    return GradeResult(Outcome.INFRA_ERROR, None, message, diagnostics=diagnostics, failure=failure)


def _grade_command_failed(
    result: Result, diagnostics: dict[str, Any], deliverable_roots: tuple[str, ...] = ()
) -> GradeResult:
    """Type a failed grader command by the defect its own stderr names.

    A traceback naming a module the task's grading environment does not provide
    (its grade script imports a harness the declared packages never installed)
    is the task's own defect, not fleet infrastructure: the verdict is an
    invalid task so the source is held for repair instead of churning
    grader-infrastructure escalations. A missing module the agent was supposed
    to deliver is the opposite case - a failed submission scored 0 - and any
    other failure stays infrastructure, fail closed.
    """
    stderr = diagnostics.get("stderr")
    text = stderr if isinstance(stderr, str) else ""
    match = re.search(r"^ModuleNotFoundError: No module named '([^']+)'", text, re.MULTILINE)
    if match is not None:
        module = match.group(1)
        expected = PurePosixPath(*Path(*module.split(".")).with_suffix(".py").parts)
        if any(_module_under_root(expected, root) for root in deliverable_roots):
            return GradeResult(
                Outcome.SUBMISSION_FAILURE,
                0.0,
                f"The submission did not deliver module {module!r}",
                diagnostics=diagnostics,
                failure=GradingFailure.EXECUTION,
            )
        message = f"The task's grading environment does not provide module {module!r}"
        return GradeResult(
            Outcome.INVALID_TASK, None, message, diagnostics=diagnostics, failure=GradingFailure.EXECUTION
        )
    return _infra_error(
        f"Grader command failed: {result.reason}, exit={result.exit_code}", GradingFailure.EXECUTION, diagnostics
    )


def _module_under_root(expected: PurePosixPath, root: str) -> bool:
    """Whether a missing module's file resolves under one declared deliverable root."""
    if root == ".":
        return True
    return expected.is_relative_to(PurePosixPath(root))


def _reward_value(data: bytes, file_format: RewardFileFormat, key: str) -> tuple[float, dict | None]:
    detail = None
    if file_format == RewardFileFormat.JSON:
        document = json.loads(data)
        if not isinstance(document, dict):
            raise ValueError("A JSON reward file must hold an object")
        value = document[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("A JSON reward must be a number")
        detail = document.get("detail")
        if detail is not None and not isinstance(detail, dict):
            raise ValueError("A JSON reward detail must be an object")
    else:
        value = data.decode()
    reward = float(value)
    if not math.isfinite(reward):
        raise ValueError("Nonfinite reward")
    return reward, detail


async def _file_reward(
    machine: Machine, reward: FileReward, timeout: float | None, diagnostics: dict[str, Any]
) -> GradeResult:
    for file in reward.files:
        result = await machine.run(
            Command(
                (
                    "sh",
                    "-c",
                    f'if [ -f "$1" ]; then cat "$1"; else exit {MISSING_CAPTURE_EXIT_CODE}; fi',
                    "reward-file",
                    file.path,
                ),
                timeout=timeout,
            )
        )
        if result.exit_code == MISSING_CAPTURE_EXIT_CODE:
            continue
        if result.exit_code != 0 or result.stdout_truncated:
            return _infra_error(f"Cannot read reward file: {file.path}", GradingFailure.EXECUTION, diagnostics)
        if not result.stdout.strip():
            return _infra_error(f"Empty reward file: {file.path}", GradingFailure.EMPTY_REWARD, diagnostics)
        if file.format is RewardFileFormat.VERDICT_JSON:
            verdict = parse_grade_result(None, result.stdout)
            passed = (
                verdict.reward > reward.pass_above
                if verdict.reward is not None and reward.pass_above is not None
                else None
            )
            return replace(verdict, diagnostics=diagnostics, passed=passed)
        try:
            value, detail = _reward_value(result.stdout, file.format, file.key)
        except (UnicodeError, ValueError, TypeError, KeyError) as error:
            return _infra_error(f"Invalid reward file {file.path}: {error}", GradingFailure.INVALID_REWARD, diagnostics)
        passed = None if reward.pass_above is None else value > reward.pass_above
        return GradeResult(Outcome.GRADED, value, detail=detail, passed=passed, diagnostics=diagnostics)
    return _infra_error("Grader did not write a reward file", GradingFailure.MISSING_REWARD, diagnostics)


async def _script_reward(
    machine: Machine,
    grader: ScriptGrader,
    timeout: float | None,
    preparation_timeout: float | None,
    deliverable_roots: tuple[str, ...] = (),
) -> GradeResult:
    if isinstance(grader.reward, FileReward):
        paths = tuple(file.path for file in grader.reward.files)
        directories = tuple(sorted({str(PurePosixPath(path).parent) for path in paths}))
        for argv in (("mkdir", "-p", *directories), ("rm", "-f", *paths)):
            await _run_checked(machine, Command(argv, timeout=preparation_timeout), "Cannot prepare reward files")
    result = await machine.run(
        Command(grader.argv, cwd=grader.cwd, env=grader.env, timeout=timeout, output_limit_bytes=DIAGNOSTIC_OUTPUT_BYTES)
    )
    diagnostics = _diagnostics(result)
    if isinstance(grader.reward, ExitCodeReward):
        passed = result.reason == ExitReason.EXITED and result.exit_code == 0
        return GradeResult(Outcome.GRADED, float(passed), passed=passed, diagnostics=diagnostics)
    if result.reason == ExitReason.TIMED_OUT:
        return _infra_error("Grader command timed out", GradingFailure.TIMEOUT, diagnostics)
    if isinstance(grader.reward, FileReward):
        if result.exit_code != 0 and any(file.format is RewardFileFormat.VERDICT_JSON for file in grader.reward.files):
            return _grade_command_failed(result, diagnostics, deliverable_roots)
        return await _file_reward(machine, grader.reward, timeout, diagnostics)
    if result.exit_code != 0:
        return _grade_command_failed(result, diagnostics, deliverable_roots)
    lines = [line.strip() for line in result.stdout.decode(errors="replace").splitlines() if line.strip()]
    try:
        reward = float(lines[-1])
    except (IndexError, ValueError):
        return _infra_error(
            "The last line of grader stdout must be a finite numeric reward", GradingFailure.INVALID_REWARD, diagnostics
        )
    if not math.isfinite(reward):
        return _infra_error("Grader returned a nonfinite reward", GradingFailure.INVALID_REWARD, diagnostics)
    return GradeResult(Outcome.GRADED, reward, diagnostics=diagnostics)


async def _verifyit_reward(
    machine: Machine, spec: Spec, workspace: str, timeout: float, runtime_sha256: str
) -> GradeResult:
    result = await machine.run(
        Command(
            (
                "python3",
                "-I",
                ENTRY_PATH,
                runtime_sha256,
                SPEC_PATH,
                "--workspace",
                workspace,
            ),
            # Bootstrap trusted imports outside submitted Python modules.
            cwd="/",
            timeout=timeout,
            output_limit_bytes=DIAGNOSTIC_OUTPUT_BYTES,
        )
    )
    diagnostics = _diagnostics(result)
    diagnostics["verifyit_runtime_sha256"] = runtime_sha256
    if result.reason == ExitReason.TIMED_OUT:
        return _infra_error("Verifier command timed out", GradingFailure.TIMEOUT, diagnostics)
    if result.exit_code != 0:
        return _infra_error(
            f"Verifier command failed (exit_code={result.exit_code}): {diagnostics['stderr']}",
            GradingFailure.EXECUTION,
            diagnostics,
        )
    with TemporaryDirectory(prefix="taskcompendium-verdict-") as directory:
        verdict = Path(directory) / "verdict.json"
        await machine.download(VERDICT_PATH, verdict)
        grade = parse_grade_result(spec, verdict.read_bytes())
        return replace(grade, diagnostics={**diagnostics, **grade.diagnostics})


@dataclass(frozen=True)
class _SandboxGrading:
    """A sandbox grader with its spec, image, working directory, time limit, and inputs from the task machine."""

    grader: VerifyitGrader | ScriptGrader
    spec: Spec | None
    environment: EnvironmentRequirements
    workspace: str
    limit: float | None
    collect: tuple[VerifierCommand, ...]
    artifacts: tuple[VerifierArtifact, ...]
    deliverable_roots: tuple[str, ...] = ()


def _sandbox_grading(task: TaskSpec, task_machine: Machine | None, timeout: float | None) -> _SandboxGrading:
    """The task's sandbox grader and the task machine inputs it needs to collect."""
    grader = task.grader
    if isinstance(grader, VerifyitGrader) and grader.environment is not None:
        limit = GRADING_TIMEOUT if timeout is None else timeout
        workspace = (
            task.environment_requirements.working_directory if task.environment_requirements is not None else None
        )
        grading = _SandboxGrading(
            grader,
            verifyit_spec(grader, output_paths=task.output_paths, workspace=workspace),
            grader.environment,
            grader_workspace(grader),
            limit,
            (),
            (),
        )
    elif isinstance(grader, ScriptGrader):
        # A grader whose source declares no verifier deadline carries None and
        # waits unbounded; the caller's outer bound still applies when present.
        if grader.timeout is None:
            limit = timeout
        elif timeout is None:
            limit = grader.timeout
        else:
            limit = min(timeout, grader.timeout)
        workspace = (
            task.environment_requirements.working_directory if task.environment_requirements is not None else None
        )
        grading = _SandboxGrading(
            grader,
            None,
            grader.environment,
            grader.cwd,
            limit,
            grader.collect,
            grader.artifacts,
            deliverable_roots=deliverable_roots(task.output_paths, workspace),
        )
    else:
        raise TypeError(
            f"Sandbox grading requires a verifyit grader with an environment or a script grader, not {grader.kind}"
        )
    if (grading.collect or grading.artifacts) and task_machine is None:
        raise ValueError("Collecting grader inputs requires the task machine")
    validate_output_paths(task.output_paths)
    return grading


def _grading_files(task: TaskSpec, attempt: GradingAttempt, grading: _SandboxGrading) -> list[StagedFile]:
    """Trusted resources and metadata installed before environment setup."""
    files = [
        *resource_files(task.resources.verifier, "/tests"),
        *resource_files(task.resources.all + task.resources.worker, ""),
    ]
    if attempt.state is not None:
        files.append(StagedFile(STATE_PATH, json.dumps(attempt.state.value, allow_nan=False).encode()))
    if grading.spec is not None:
        files.append(StagedFile(SPEC_PATH, render_spec(grading.spec).encode()))
    if isinstance(grading.grader, ScriptGrader):
        messages = conversation_messages(attempt.conversation.events)
        files.append(StagedFile(grading.grader.conversation_path, json.dumps(messages, allow_nan=False).encode()))
        if grading.grader.reply_status_path is not None:
            if attempt.reply_status is None:
                raise ValueError("The script grader requires host-captured reply status")
        if grading.grader.judge is not None:
            files.append(StagedFile(JUDGE_SPEC_PATH, render_spec(grading.grader.judge).encode()))
    return files


async def grade_in_sandbox(
    task: TaskSpec,
    attempt: GradingAttempt,
    factory: MachineFactory,
    machine_spec: MachineSpec,
    *,
    task_machine: Machine | None = None,
    timeout: float | None = None,
    judge_connection: JudgeConnection | None = None,
) -> GradeResult:
    """Grade with a verifyit grader that has an environment, or with a script grader.

    The grading machine comes from ``factory`` with ``machine_spec``, applying the environment's
    working directory and variables. ``task_machine`` is the agent's
    machine; graders that collect inputs or copy artifacts require it. Machine failures propagate.
    Input unpacking and environment setup use ``machine_spec.startup_timeout``. The grader's
    execution limit applies only to the grading command, so slow staging cannot consume its budget.
    """
    grading = _sandbox_grading(task, task_machine, timeout)
    validate_machine_spec(grading.environment, factory, machine_spec)
    answer_file = None if grading.spec is None else verifyit_answer_file(grading.spec)
    submissions = _captured_files(task, attempt, (*task.output_paths, *([answer_file] if answer_file else [])))
    try:
        if grading.spec is not None and task.answer_type in CONVERSATION_ANSWERS:
            require_submission_compatibility(task)
            assert answer_file is not None
            submission = answer_submission(task, attempt)
            terminal = terminal_grade(grading.spec, submission)
            if terminal is not None:
                return terminal
            submissions.append(StagedFile(answer_file, _verifyit_answer_bytes(submission)))
        elif isinstance(grading.grader, ScriptGrader) and grading.grader.answer_path is not None:
            answer = _script_answer_bytes(answer_submission(task, attempt))
            submissions.append(StagedFile(grading.grader.answer_path, answer))
    except SubmissionFailure as error:
        if not gradeable_empty_text(task, attempt, grading.spec):
            return GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, str(error))
        empty_answer_file = grading.grader.answer_path if isinstance(grading.grader, ScriptGrader) else answer_file
        assert empty_answer_file is not None
        submissions.append(StagedFile(empty_answer_file, b""))
    if (
        grading.spec is not None
        and not submissions
        and not (task.answer_type == AnswerType.STATE and attempt.state is not None)
    ):
        return GradeResult(Outcome.GRADED, 0.0, "Missing submission")
    return await _grade_staged(
        task, attempt, grading, submissions, factory, machine_spec, task_machine, dict(os.environ), judge_connection
    )


async def grade_empty_in_sandbox(
    task: TaskSpec,
    factory: MachineFactory,
    machine_spec: MachineSpec,
    *,
    timeout: float | None = None,
    judge_connection: JudgeConnection | None = None,
    task_machine: Machine | None = None,
) -> GradeResult:
    """Grade an agent that submitted nothing, staged in a fresh machine as ``grade_in_sandbox`` stages a rollout.

    The grader receives the task's resources, its conversation ending in an empty assistant reply,
    an empty file where it reads an answer file, and no workspace files. This runs the grader
    regardless of the task's empty-submission policy, so its result shows whether the grader runs
    and what it awards an empty answer. Graders that collect inputs from the task machine need
    that machine: ``task_machine`` carries the prepared workspace whose collect commands and
    artifact copies bridge into grading, exactly as an oracle control's grading collects them.
    Machine failures propagate.
    """
    grading = _sandbox_grading(task, task_machine, timeout)
    validate_machine_spec(grading.environment, factory, machine_spec)
    if isinstance(grading.grader, ScriptGrader):
        answer_file = grading.grader.answer_path
    else:
        assert grading.spec is not None
        answer_file = verifyit_answer_file(grading.spec)
    attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=""))))
    submissions = [] if answer_file is None else [StagedFile(answer_file, b"")]
    return await _grade_staged(
        task,
        attempt,
        grading,
        submissions,
        factory,
        machine_spec,
        task_machine,
        dict(os.environ),
        judge_connection,
    )


async def _grade_staged(
    task: TaskSpec,
    attempt: GradingAttempt,
    grading: _SandboxGrading,
    submissions: list[StagedFile],
    factory: MachineFactory,
    machine_spec: MachineSpec,
    task_machine: Machine | None,
    host_environment: Mapping[str, str],
    judge_connection: JudgeConnection | None,
) -> GradeResult:
    """Stage the submissions with the task's other grader inputs in a fresh machine and grade them there."""
    files = _grading_files(task, attempt, grading)
    runtime_sha256 = None
    if grading.spec is not None:
        for file in files:
            path = PurePosixPath(file.path)
            if path == PurePosixPath(RUNTIME_ROOT) or PurePosixPath(RUNTIME_ROOT) in path.parents or ".." in path.parts:
                raise ValueError(f"Task resource collides with the private Verifyit runtime: {file.path}")
        runtime_files, runtime_sha256 = verifyit_runtime_files()
        files.extend(runtime_files)
    try:
        for command in grading.collect:
            assert task_machine is not None
            await _run_checked(
                task_machine,
                Command(
                    command.argv,
                    cwd=command.cwd,
                    env=resolve_env_vars(command.env, host_environment),
                    timeout=grading.limit,
                    user=ROOT,
                ),
                "Cannot collect grading inputs",
            )
        with TemporaryDirectory(prefix="taskcompendium-grading-") as directory:
            root = Path(directory)
            downloaded = []
            for index, artifact in enumerate(grading.artifacts):
                assert task_machine is not None
                local = root / f"artifact-{index}"
                if await _download_artifact(task_machine, artifact, local, grading.limit):
                    downloaded.append((local, artifact.target))
            archive_path = root / "grading.tar"
            write_archive(archive_path, files, [])
            submission_archive = root / "submission.tar"
            write_archive(submission_archive, submissions, downloaded)
            reply_status_archive = None
            if isinstance(grading.grader, ScriptGrader) and grading.grader.reply_status_path is not None:
                assert attempt.reply_status is not None
                status = json.dumps(asdict(attempt.reply_status), allow_nan=False).encode()
                reply_status_archive = root / "reply-status.tar"
                write_archive(reply_status_archive, [StagedFile(grading.grader.reply_status_path, status)], [])
            async with asyncio.timeout(machine_spec.startup_timeout):
                prepared = await asyncio.to_thread(
                    prepare_machine_spec,
                    grading.environment,
                    factory,
                    machine_spec,
                    host_environment,
                )
                # The grading machine starts in the grader's workspace unless its environment names a
                # directory; the spec's own workdir is the task machine's, or empty for an image machine.
                if grading.environment.working_directory is None:
                    prepared = replace(prepared, workdir=grading.workspace)
                if attempt.stop_reason is not None:
                    prepared = replace(prepared, env={**prepared.env, "TASKCOMPENDIUM_STOP_REASON": attempt.stop_reason})
                script_relay_connection = None
                judge = judge_spec(grading.grader)
                if judge is not None:
                    if judge_connection is None:
                        raise ValueError("A sandbox judge requires an explicit connection")
                    model = judge.model.strip() or (judge_connection.default_model or "").strip()
                    if not model:
                        raise ValueError("A sandbox judge requires an explicit model")
                    if (
                        isinstance(grading.grader, ScriptGrader)
                        and judge_connection.location == JudgeEndpointLocation.HOST
                    ):
                        script_relay_connection = judge_connection
                    prepared = replace(
                        prepared,
                        env={
                            **prepared.env,
                            BASE_URL_ENV: (
                                SCRIPT_JUDGE_BASE_URL
                                if script_relay_connection is not None
                                else judge_connection.base_url
                            ),
                            API_KEY_ENV: (
                                SCRIPT_JUDGE_GUEST_KEY
                                if script_relay_connection is not None
                                else judge_connection.api_key
                            ),
                            MODEL_ENV: model,
                        },
                    )
                machine = await factory.create(prepared)
            try:
                async with AsyncExitStack() as services:
                    if script_relay_connection is not None:
                        await services.enter_async_context(script_judge_service(machine, script_relay_connection))
                    return await _grade_on(
                        machine,
                        archive_path,
                        submission_archive,
                        grading.workspace,
                        grading.environment,
                        grading.spec,
                        grading.grader,
                        grading.limit,
                        runtime_sha256=runtime_sha256,
                        reply_status_archive=reply_status_archive,
                        preparation_timeout=machine_spec.startup_timeout,
                        user=setup_user(factory.backend),
                        deliverable_roots=grading.deliverable_roots,
                    )
            finally:
                await machine.close()
    except _StepFailed as failure:
        return failure.result
    except SubmissionFailure as error:
        return GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, str(error))


async def _grade_on(
    machine: Machine,
    archive_path: Path,
    submission_archive: Path,
    workspace: str,
    environment: EnvironmentRequirements,
    spec: Spec | None,
    grader: VerifyitGrader | ScriptGrader,
    timeout: float | None,
    *,
    runtime_sha256: str | None,
    reply_status_archive: Path | None,
    preparation_timeout: float | None,
    user: str | None,
    deliverable_roots: tuple[str, ...] = (),
) -> GradeResult:
    await _install_grading_archive(machine, archive_path, preparation_timeout, user)
    await _run_checked(
        machine,
        Command(("mkdir", "-p", workspace), cwd="/", timeout=preparation_timeout),
        "Could not initialize the grading workspace",
    )
    if isinstance(grader, ScriptGrader) and grader.answer_path is not None:
        # Script graders may read the candidate answer from ``answer_path`` in a
        # setup command (the Evalchemy code graders' prepare.py builds the
        # candidate program from it), so the submission must exist before setup.
        # The post-setup install below still runs: a setup that writes fixtures
        # at the answer path keeps its replace-afterward semantics.
        await _install_grading_archive(machine, submission_archive, preparation_timeout, user)
    for setup in environment.setup_commands:
        await _run_checked(
            machine,
            Command(("sh", "-c", setup), timeout=preparation_timeout, user=user),
            "Grading environment setup failed",
        )
    # Setup provisions the declared environment; candidate files must replace its initial fixtures afterward.
    await _install_grading_archive(machine, submission_archive, preparation_timeout, user)
    if reply_status_archive is not None:
        # Provider evidence is host-owned, including when a captured output uses the same path.
        await _install_grading_archive(machine, reply_status_archive, preparation_timeout, user)
    if spec is not None:
        # A verifyit grader always carries a concrete limit (GRADING_TIMEOUT fallback).
        assert timeout is not None
        assert runtime_sha256 is not None
        return await _verifyit_reward(machine, spec, workspace, timeout, runtime_sha256)
    assert isinstance(grader, ScriptGrader)
    return await _script_reward(machine, grader, timeout, preparation_timeout, deliverable_roots)


async def _install_grading_archive(
    machine: Machine, archive_path: Path, preparation_timeout: float | None, user: str | None
) -> None:
    await machine.upload(archive_path, STAGING_ARCHIVE)
    await _run_checked(
        machine,
        Command(("tar", "-xf", STAGING_ARCHIVE, "-C", "/"), cwd="/", timeout=preparation_timeout, user=user),
        "Could not unpack grading inputs",
    )
    # The archive holds references and tests; protecting /tests does not protect a copy in /tmp.
    await _run_checked(
        machine,
        Command(("rm", "-f", STAGING_ARCHIVE), cwd="/", timeout=preparation_timeout, user=user),
        "Could not remove the grading archive",
    )
