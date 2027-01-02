# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade an attempt with the verifyit command or a grader script, in the machine its placement selects.

A ``GraderMachine`` placement grades in a fresh machine. Resources, metadata and extracted
conversation answers are installed there before environment setup; captured agent files and
copied artifacts are installed after setup in a separate archive. An ``AgentMachine`` placement
grades in the agent's machine after its harness ends; only the verifier resources, the extracted
answer, the state and the conversation are staged there.
"""

import asyncio
import errno
import json
import math
import os
import tarfile
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from pydantic import BaseModel
from shellbox.context import ShellboxContext
from shellbox.http_service import HTTP_SERVICE_CAPABILITIES, forward_http_posts
from shellbox.machine import Command, ExitReason, Machine, MachineCapability, MachineSpec, Result, finish_setup
from shellbox.requirements import apply_machine_requirements, resource_capabilities
from shellbox.users import setup_user, with_user
from verifyit.modes.grade_judge import API_KEY_ENV, BASE_URL_ENV, EXTRA_BODY_ENV, MODEL_ENV, JudgeConnection
from verifyit.spec import Spec, apply_judge_extra_body, render_spec

from taskcompendium.grading import answer_submission, gradeable_empty_text, parse_grade_result, terminal_grade
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import (
    CONVERSATION_ANSWERS,
    ActionSubmission,
    AgentMachine,
    AnswerType,
    ArtifactKind,
    ConversationTrace,
    EnvironmentRequirements,
    ExitCodeReward,
    FileReward,
    GraderMachine,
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
    VerifyitGrader,
    grader_collects_task_machine,
    grader_workspace,
    under_grader_root,
    validate_output_paths,
    verifyit_answer_file,
    verifyit_spec,
)
from taskcompendium.runtime.environment import resolve_env_vars, resolve_host_environment, setup_commands
from taskcompendium.runtime.output_capture import selected_output_files
from taskcompendium.runtime.staging import StagedFile, resource_files, write_archive
from taskcompendium.submission import conversation_messages, native_action_text, require_submission_compatibility

GRADING_TIMEOUT = 600.0
SPEC_PATH = "/tests/verifier.toml"
VERDICT_DIRECTORY = "/logs/verifier"
VERDICT_PATH = f"{VERDICT_DIRECTORY}/verdict.json"
JUDGE_SPEC_PATH = "/tests/judge.toml"
JUDGE_RELAY_PORT = 8790
JUDGE_RELAY_URL = f"http://127.0.0.1:{JUDGE_RELAY_PORT}/v1"
JUDGE_RELAY_KEY = "machine-local-judge-relay"
_JUDGE_RELAY_ENDPOINTS = MappingProxyType(
    {
        "/v1/chat/completions": ("/chat/completions", "chat_completions"),
        "/v1/responses": ("/responses", "responses"),
    }
)
JUDGE_RELAY_ROUTES = MappingProxyType({path: target for path, (target, _) in _JUDGE_RELAY_ENDPOINTS.items()})
_JUDGE_RELAY_APIS = MappingProxyType({path: api for path, (_, api) in _JUDGE_RELAY_ENDPOINTS.items()})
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


def _script_submission_bytes(submission: Submission) -> bytes:
    """A submission as bytes for a script grader's answer file: text as text, JSON as JSON, a final message as JSON."""
    if isinstance(submission, ActionSubmission):
        return submission.message.model_dump_json().encode()
    return _verifyit_answer_bytes(submission)


def _script_answer_bytes(task: TaskSpec, attempt: GradingAttempt, answer_path: str) -> bytes:
    """The file a script grader reads at ``answer_path``.

    A captured file the agent wrote is the graded artifact the task defines; the extracted
    conversation answer is staged only when the attempt carries no captured file at that path.
    """
    if answer_path in attempt.files:
        return attempt.files[answer_path]
    return _script_submission_bytes(answer_submission(task, attempt))


def _captured_files(task: TaskSpec, attempt: GradingAttempt, paths: tuple[str, ...]) -> list[StagedFile]:
    selected = selected_output_files(task.output_paths, attempt.files)
    selected.update({path: attempt.files[path] for path in paths if path in attempt.files})
    for path in selected:
        candidate = PurePosixPath(path)
        if not candidate.is_absolute() or ".." in candidate.parts or under_grader_root(path):
            raise ValueError(f"Captured file cannot be staged for grading: {path}")
    return [StagedFile(path, data) for path, data in selected.items()]


async def _run_checked(machine: Machine, command: Command, failure: str, *, authored: bool = False) -> None:
    result = await machine.run(command)
    if result.reason == ExitReason.TIMED_OUT:
        raise _StepFailed(_infra_error(f"{failure}: timed out", GradingFailure.TIMEOUT, _diagnostics(result)))
    if result.exit_code != 0:
        raise _StepFailed(
            _infra_error(
                f"{failure}: exit={result.exit_code}",
                _grader_failure(result) if authored else GradingFailure.EXECUTION,
                _diagnostics(result),
            )
        )


async def _download_artifact(machine: Machine, artifact: VerifierArtifact, target: Path, timeout: float) -> bool:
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


class ProcessDiagnostics(BaseModel):
    """The process fields present in a sandbox grader's diagnostics."""

    stdout: str | None = None
    stderr: str | None = None
    exit_code: int | None = None
    exit_reason: ExitReason | None = None
    stdout_truncated: bool = False
    stderr_truncated: bool = False


def _diagnostics(result: Result) -> dict[str, Any]:
    return ProcessDiagnostics(
        stdout=result.stdout.decode(errors="replace"),
        stderr=result.stderr.decode(errors="replace"),
        exit_code=result.exit_code,
        exit_reason=result.reason,
        stdout_truncated=result.stdout_truncated,
        stderr_truncated=result.stderr_truncated,
    ).model_dump(mode="json")


def _grader_failure(result: Result) -> GradingFailure:
    """Only an ordinary nonzero exit of an authored command establishes an authored process failure."""
    if result.reason is ExitReason.EXITED and result.exit_code is not None and 0 < result.exit_code < 128:
        return GradingFailure.GRADER_EXIT
    return GradingFailure.EXECUTION


def _infra_error(message: str, failure: GradingFailure, diagnostics: dict[str, Any]) -> GradeResult:
    return GradeResult(Outcome.INFRA_ERROR, None, message, diagnostics=diagnostics, failure=failure)


def _json_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float)


def _reward_value(data: bytes, file_format: RewardFileFormat, key: str) -> tuple[float, dict | None]:
    detail = None
    if file_format in (RewardFileFormat.JSON, RewardFileFormat.JSON_METRICS):
        document = json.loads(data)
        if not isinstance(document, dict):
            raise ValueError("A JSON reward file must hold an object")
        value = document[key]
        if not _json_number(value):
            raise ValueError("A JSON reward must be a number")
        if file_format == RewardFileFormat.JSON_METRICS:
            detail = {name: metric for name, metric in document.items() if name != key}
            if not all(_json_number(metric) and math.isfinite(metric) for metric in detail.values()):
                raise ValueError("JSON reward metrics must be finite numbers")
            detail = detail or None
        else:
            detail = document.get("detail")
            if detail is not None and not isinstance(detail, dict):
                raise ValueError("A JSON reward detail must be an object")
    else:
        value = data.decode()
    reward = float(value)
    if not math.isfinite(reward):
        raise ValueError("Nonfinite reward")
    return reward, detail


async def _file_reward(machine: Machine, reward: FileReward, timeout: float, diagnostics: dict[str, Any]) -> GradeResult:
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


async def _script_reward(machine: Machine, grader: ScriptGrader, timeout: float, env: Mapping[str, str]) -> GradeResult:
    result = await machine.run(
        Command(
            grader.argv,
            cwd=grader.cwd,
            env={**env, **grader.env},
            timeout=timeout,
            output_limit_bytes=DIAGNOSTIC_OUTPUT_BYTES,
        )
    )
    diagnostics = _diagnostics(result)
    if isinstance(grader.reward, ExitCodeReward):
        passed = result.reason == ExitReason.EXITED and result.exit_code == 0
        return GradeResult(Outcome.GRADED, float(passed), passed=passed, diagnostics=diagnostics)
    if result.reason == ExitReason.TIMED_OUT:
        return _infra_error("Grader command timed out", GradingFailure.GRADER_TIMEOUT, diagnostics)
    if isinstance(grader.reward, FileReward):
        if result.exit_code != 0 and any(file.format is RewardFileFormat.VERDICT_JSON for file in grader.reward.files):
            return _infra_error(
                f"Grader command failed: {result.reason}, exit={result.exit_code}", _grader_failure(result), diagnostics
            )
        return await _file_reward(machine, grader.reward, timeout, diagnostics)
    if result.exit_code != 0:
        return _infra_error(
            f"Grader command failed: {result.reason}, exit={result.exit_code}", _grader_failure(result), diagnostics
        )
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
    machine: Machine, spec: Spec, workspace: str, timeout: float, env: Mapping[str, str]
) -> GradeResult:
    result = await machine.run(
        Command(
            (
                "python3",
                "-c",
                "from verifyit.grade import main; raise SystemExit(main())",
                SPEC_PATH,
                "--workspace",
                workspace,
            ),
            # Bootstrap trusted imports outside submitted Python modules.
            cwd="/",
            env=dict(env),
            timeout=timeout,
            output_limit_bytes=DIAGNOSTIC_OUTPUT_BYTES,
        )
    )
    diagnostics = _diagnostics(result)
    if result.reason == ExitReason.TIMED_OUT:
        return _infra_error("Verifier command timed out", GradingFailure.GRADER_TIMEOUT, diagnostics)
    if result.exit_code != 0:
        return _infra_error(
            f"Verifier command failed (exit_code={result.exit_code}): {diagnostics['stderr']}",
            _grader_failure(result),
            diagnostics,
        )
    with TemporaryDirectory(prefix="taskcompendium-verdict-") as directory:
        verdict = Path(directory) / "verdict.json"
        await machine.download(VERDICT_PATH, verdict)
        return replace(parse_grade_result(spec, verdict.read_bytes()), diagnostics=diagnostics)


@dataclass(frozen=True)
class _SandboxGrading:
    """A machine grader with its spec, placement, working directory, and time limit."""

    grader: VerifyitGrader | ScriptGrader
    spec: Spec | None
    placement: AgentMachine | GraderMachine
    workspace: str | None
    limit: float


def _sandbox_grading(task: TaskSpec, timeout: float | None) -> _SandboxGrading:
    """The task's machine grader."""
    grader = task.grader
    if isinstance(grader, VerifyitGrader) and grader.placement is not None:
        limit = GRADING_TIMEOUT if timeout is None else timeout
        grading = _SandboxGrading(grader, verifyit_spec(grader), grader.placement, grader_workspace(grader), limit)
    elif isinstance(grader, ScriptGrader):
        limit = grader.timeout if timeout is None else min(timeout, grader.timeout)
        grading = _SandboxGrading(grader, None, grader.placement, grader.cwd, limit)
    else:
        raise TypeError(
            f"Machine grading requires a verifyit grader with a placement or a script grader, not {grader.kind}"
        )
    validate_output_paths(task.output_paths)
    return grading


def grader_requires_task_machine(task: TaskSpec) -> bool:
    """Whether ``task`` uses a separate grading machine that collects inputs or artifacts from the task machine."""
    return grader_collects_task_machine(task.grader)


def _grader_machine_grading(
    task: TaskSpec, task_machine: Machine | None, timeout: float | None
) -> tuple[_SandboxGrading, GraderMachine]:
    """The task's fresh-machine grader; collecting its inputs requires the task machine."""
    grading = _sandbox_grading(task, timeout)
    placement = grading.placement
    if not isinstance(placement, GraderMachine):
        raise TypeError("This grader grades in the agent's machine, not in a fresh grading machine")
    if grader_requires_task_machine(task) and task_machine is None:
        raise ValueError("Collecting grader inputs requires the task machine")
    return grading, placement


def required_verifier_capabilities(task: TaskSpec) -> MachineCapability:
    """Return the capabilities needed by a fresh verifier and its resources."""
    capabilities = resource_capabilities(task.resources.all + task.resources.worker + task.resources.verifier)
    grader = task.grader
    if isinstance(grader, ScriptGrader) and grader.judge is not None:
        capabilities |= HTTP_SERVICE_CAPABILITIES
    return capabilities


def _grading_files(
    task: TaskSpec, attempt: GradingAttempt, grading: _SandboxGrading, submissions: list[StagedFile]
) -> list[StagedFile]:
    """Verifier resources, metadata and the extracted conversation answer among ``submissions``.

    A fresh machine also receives the task's resources.
    """
    files = resource_files(task.resources.verifier, "/tests")
    if isinstance(grading.placement, GraderMachine):
        files.extend(resource_files(task.resources.all + task.resources.worker, ""))
    if attempt.state is not None:
        files.append(StagedFile(STATE_PATH, json.dumps(attempt.state.value, allow_nan=False).encode()))
    if grading.spec is not None:
        files.append(StagedFile(SPEC_PATH, render_spec(grading.spec).encode()))
    if isinstance(grading.grader, ScriptGrader):
        messages = conversation_messages(attempt.conversation.events)
        files.append(StagedFile(grading.grader.conversation_path, json.dumps(messages, allow_nan=False).encode()))
        if grading.grader.judge is not None:
            files.append(StagedFile(JUDGE_SPEC_PATH, render_spec(grading.grader.judge).encode()))
    if task.answer_type in CONVERSATION_ANSWERS:
        if grading.spec is not None:
            answer_path = verifyit_answer_file(grading.spec)
        else:
            assert isinstance(grading.grader, ScriptGrader)
            answer_path = grading.grader.answer_path
        if answer_path is not None:
            answer = next((file for file in reversed(submissions) if file.path == answer_path), None)
            if answer is not None:
                files.append(answer)
    return files


@dataclass(frozen=True, repr=False)
class Verifier:
    """One staged grade, ready to run on a machine that meets its request."""

    request: MachineSpec
    startup_deadline: float | None
    _grading: _SandboxGrading
    _attempt: GradingAttempt
    _environment: EnvironmentRequirements
    _archive: Path
    _submission: Path
    _judge_connection: JudgeConnection | None
    _setup_started: float

    async def grade(self, machine: Machine) -> GradeResult:
        """Install the staged inputs, run the grader, and read its verdict."""
        grader = self._grading.grader
        judge = grader.judge if isinstance(grader, ScriptGrader) else None
        connection = self._judge_connection
        relay = nullcontext()
        if judge is not None and connection is not None:
            relay = _relay_script_judge(machine, connection, judge.request_timeout)
            # The relay adds the connection's request-body fields, whatever client the script uses.
            connection = replace(connection, base_url=JUDGE_RELAY_URL, api_key=JUDGE_RELAY_KEY, extra_body={})
        env = _grading_env(self._grading, self._attempt, connection)
        try:
            async with relay:
                setup_seconds = time.monotonic() - self._setup_started
                result = await _grade_on(
                    machine,
                    self._archive,
                    self._submission,
                    self._environment,
                    self._grading,
                    env,
                    self.request,
                )
        except _StepFailed as failure:
            return failure.result
        return replace(result, verifier_setup_seconds=setup_seconds + result.verifier_setup_seconds)


async def grade_in_sandbox(
    task: TaskSpec,
    attempt: GradingAttempt,
    machines: ShellboxContext,
    request: MachineSpec,
    *,
    task_machine: Machine | None = None,
    timeout: float | None = None,
    judge_connection: JudgeConnection | None = None,
    verify: Callable[[Verifier], Awaitable[GradeResult]] | None = None,
) -> GradeResult:
    """Run a verifyit or script grader with a ``GraderMachine`` placement.

    ``task_machine`` is the agent's machine for collecting inputs and copying artifacts.
    A supplied ``verify`` runs the staged grade with its own machine lifetime.
    Input unpacking and environment setup use the machine's startup timeout. The grader's
    execution limit applies only to the grading command, so slow staging cannot consume its budget.
    """
    grading, placement = _grader_machine_grading(task, task_machine, timeout)
    request = _verifier_request(task, placement.environment, request)
    machines.check(request)
    answer_file = None if grading.spec is None else verifyit_answer_file(grading.spec)
    answers = _answer_files(task, attempt, grading)
    if isinstance(answers, GradeResult):
        return answers
    submissions = [
        *_captured_files(task, attempt, (*task.output_paths, *([answer_file] if answer_file else []))),
        *answers,
    ]
    if (
        grading.spec is not None
        and not submissions
        and not (task.answer_type == AnswerType.STATE and attempt.state is not None)
    ):
        return GradeResult(Outcome.GRADED, 0.0, "Missing submission")
    return await _grade_staged(
        task, attempt, grading, submissions, machines, request, task_machine, dict(os.environ), judge_connection, verify
    )


def _answer_files(task: TaskSpec, attempt: GradingAttempt, grading: _SandboxGrading) -> list[StagedFile] | GradeResult:
    """The extracted answer as the file the grader reads, or the grade that ends grading before the grader runs."""
    answer_file = None if grading.spec is None else verifyit_answer_file(grading.spec)
    try:
        if grading.spec is not None and task.answer_type in CONVERSATION_ANSWERS:
            require_submission_compatibility(task)
            assert answer_file is not None
            submission = answer_submission(task, attempt)
            terminal = terminal_grade(grading.spec, submission)
            if terminal is not None:
                return terminal
            return [StagedFile(answer_file, _verifyit_answer_bytes(submission))]
        if isinstance(grading.grader, ScriptGrader) and grading.grader.answer_path is not None:
            # A verifyit grader grades the extracted conversation answer by declaration; only a script
            # grader's own prompt can name a file as the artifact, so only that path prefers the file.
            answer_path = grading.grader.answer_path
            return [StagedFile(answer_path, _script_answer_bytes(task, attempt, answer_path))]
    except SubmissionFailure as error:
        if not gradeable_empty_text(task, attempt, grading.spec):
            return GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, str(error))
        empty_answer_file = grading.grader.answer_path if isinstance(grading.grader, ScriptGrader) else answer_file
        assert empty_answer_file is not None
        return [StagedFile(empty_answer_file, b"")]
    return []


def _grading_env(
    grading: _SandboxGrading, attempt: GradingAttempt, judge_connection: JudgeConnection | None
) -> dict[str, str]:
    """Variables the grading command receives beyond its environment's: the stop reason and a script judge."""
    env = {}
    if attempt.stop_reason is not None:
        env["TASKCOMPENDIUM_STOP_REASON"] = attempt.stop_reason
    if isinstance(grading.grader, ScriptGrader) and grading.grader.judge is not None:
        if judge_connection is None:
            raise ValueError("A script judge requires an explicit connection")
        model = grading.grader.judge.model.strip() or (judge_connection.default_model or "").strip()
        if not model:
            raise ValueError("A script judge requires an explicit model")
        env.update({BASE_URL_ENV: judge_connection.base_url, API_KEY_ENV: judge_connection.api_key, MODEL_ENV: model})
        if judge_connection.extra_body:
            env[EXTRA_BODY_ENV] = json.dumps(judge_connection.extra_body)
    return env


def _relay_script_judge(
    machine: Machine, connection: JudgeConnection, request_timeout: float
) -> AbstractAsyncContextManager[None]:
    rewrite = (
        (lambda path, payload: apply_judge_extra_body(payload, connection.extra_body, api=_JUDGE_RELAY_APIS[path]))
        if connection.extra_body
        else None
    )
    return forward_http_posts(
        machine,
        port=JUDGE_RELAY_PORT,
        upstream=connection.base_url,
        routes=JUDGE_RELAY_ROUTES,
        headers={"Authorization": f"Bearer {connection.api_key}", "Content-Type": "application/json"},
        timeout=request_timeout,
        rewrite_body=rewrite,
    )


def _empty_attempt_and_submissions(task: TaskSpec, grading: _SandboxGrading) -> tuple[GradingAttempt, list[StagedFile]]:
    if isinstance(grading.grader, ScriptGrader):
        answer_file = grading.grader.answer_path
    else:
        assert grading.spec is not None
        answer_file = verifyit_answer_file(grading.spec)
    attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=""))))
    submissions = [] if answer_file is None else [StagedFile(answer_file, b"")]
    return attempt, submissions


async def _grade_agent_machine_staged(
    task: TaskSpec,
    attempt: GradingAttempt,
    grading: _SandboxGrading,
    answers: list[StagedFile],
    task_machine: Machine,
    judge_connection: JudgeConnection | None,
) -> GradeResult:
    env = _grading_env(grading, attempt, judge_connection)
    try:
        with TemporaryDirectory(prefix="taskcompendium-grading-") as directory:
            archive_path = Path(directory) / "grading.tar"
            write_archive(archive_path, [*_grading_files(task, attempt, grading, []), *answers], [])
            await _run_checked(
                task_machine,
                Command(
                    (
                        "sh",
                        "-c",
                        'rm -rf "$1" && mkdir -p "$1" && chmod 777 "$1"',
                        "verdict-directory",
                        VERDICT_DIRECTORY,
                    ),
                    cwd="/",
                    timeout=grading.limit,
                    user=ROOT,
                ),
                "Could not clear the verifier log directory",
            )
            await _install_grading_archive(task_machine, archive_path, grading.limit, ROOT)
        await _prepare_reward_files(task_machine, grading, grading.limit)
        return await _staged_reward(task_machine, grading, env)
    except _StepFailed as failure:
        return failure.result


def _agent_machine_grading(task: TaskSpec, timeout: float | None) -> _SandboxGrading:
    """The task's in-place agent-machine grader."""
    grading = _sandbox_grading(task, timeout)
    if not isinstance(grading.placement, AgentMachine):
        raise TypeError("This grader grades in a fresh grading machine, not in the agent's machine")
    return grading


async def grade_in_agent_machine(
    task: TaskSpec,
    attempt: GradingAttempt,
    task_machine: Machine,
    *,
    timeout: float | None = None,
    judge_connection: JudgeConnection | None = None,
) -> GradeResult:
    """Grade a submission in the supplied agent machine.

    Stage verifier resources, the conversation, and any verifyit specification or extracted answer
    as root. Clear ``/logs/verifier`` and run the grader as the machine's default user with access
    to the files already on the machine. The grader's execution limit applies to each staging and
    grading command. Machine failures propagate.
    """
    grading = _agent_machine_grading(task, timeout)
    answers = _answer_files(task, attempt, grading)
    if isinstance(answers, GradeResult):
        return answers
    return await _grade_agent_machine_staged(task, attempt, grading, answers, task_machine, judge_connection)


async def grade_empty_in_agent_machine(
    task: TaskSpec,
    task_machine: Machine,
    *,
    timeout: float | None = None,
    judge_connection: JudgeConnection | None = None,
) -> GradeResult:
    """Grade an empty submission in the prepared agent machine, bypassing the empty-submission policy.

    Stages verifier resources, an empty assistant reply, and an empty answer file if the grader
    reads one. Machine failures propagate.
    """
    grading = _agent_machine_grading(task, timeout)
    attempt, answers = _empty_attempt_and_submissions(task, grading)
    return await _grade_agent_machine_staged(task, attempt, grading, answers, task_machine, judge_connection)


async def grade_empty_in_sandbox(
    task: TaskSpec,
    machines: ShellboxContext,
    request: MachineSpec,
    *,
    task_machine: Machine | None = None,
    timeout: float | None = None,
    judge_connection: JudgeConnection | None = None,
) -> GradeResult:
    """Grade an empty submission in a fresh machine regardless of the empty-submission policy.

    Stage the task's resources, an empty assistant reply, and an empty answer file if the grader
    reads one. Supply a clean ``task_machine`` for graders that collect inputs or artifacts.
    Machine failures propagate.
    """
    grading, placement = _grader_machine_grading(task, task_machine, timeout)
    request = _verifier_request(task, placement.environment, request)
    attempt, submissions = _empty_attempt_and_submissions(task, grading)
    return await _grade_staged(
        task, attempt, grading, submissions, machines, request, task_machine, dict(os.environ), judge_connection, None
    )


def _verifier_request(
    task: TaskSpec,
    environment: EnvironmentRequirements,
    request: MachineSpec,
) -> MachineSpec:
    request = replace(request, capabilities=request.capabilities | required_verifier_capabilities(task))
    return apply_machine_requirements(environment, request)


async def _grade_staged(
    task: TaskSpec,
    attempt: GradingAttempt,
    grading: _SandboxGrading,
    submissions: list[StagedFile],
    machines: ShellboxContext,
    request: MachineSpec,
    task_machine: Machine | None,
    host_environment: Mapping[str, str],
    judge_connection: JudgeConnection | None,
    verify: Callable[[Verifier], Awaitable[GradeResult]] | None,
) -> GradeResult:
    """Collect the submission and build the archives for sandbox grading."""
    placement = grading.placement
    assert isinstance(placement, GraderMachine)
    files = _grading_files(task, attempt, grading, submissions)

    try:
        for command in placement.collect:
            assert task_machine is not None
            await _run_checked(
                task_machine,
                Command(
                    command.argv,
                    cwd=command.cwd,
                    env=resolve_env_vars(command.env, host_environment),
                    timeout=grading.limit if command.timeout is None else min(command.timeout, grading.limit),
                    user=ROOT,
                ),
                "Cannot collect grading inputs",
                authored=True,
            )
        with TemporaryDirectory(prefix="taskcompendium-grading-") as directory:
            root = Path(directory)
            downloaded = []
            for index, artifact in enumerate(placement.artifacts):
                assert task_machine is not None
                local = root / f"artifact-{index}"
                if await _download_artifact(task_machine, artifact, local, grading.limit):
                    downloaded.append((local, artifact.target))
            archive_path = root / "grading.tar"
            write_archive(archive_path, files, [])
            submission_archive = root / "submission.tar"
            write_archive(submission_archive, submissions, downloaded)
            setup_started = time.monotonic()
            async with asyncio.timeout(request.startup_timeout) as startup:
                request = await asyncio.to_thread(
                    resolve_host_environment, placement.environment, request, host_environment
                )
            if placement.environment.working_directory is None and grading.workspace is not None:
                request = replace(request, workdir=grading.workspace)

            verifier = Verifier(
                request,
                startup.when(),
                grading,
                attempt,
                placement.environment,
                archive_path,
                submission_archive,
                judge_connection,
                setup_started,
            )
            if verify is not None:
                return await verify(verifier)
            async with AsyncExitStack() as lifetime:
                async with asyncio.timeout_at(verifier.startup_deadline):
                    machine = await lifetime.enter_async_context(machines.allocate_machine(request))
                return await verifier.grade(machine)
    except _StepFailed as failure:
        return failure.result
    except SubmissionFailure as error:
        return GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, str(error))


async def _grade_on(
    machine: Machine,
    archive_path: Path,
    submission_archive: Path,
    environment: EnvironmentRequirements,
    grading: _SandboxGrading,
    env: dict[str, str],
    request: MachineSpec,
) -> GradeResult:
    setup_started = time.monotonic()
    preparation_timeout = request.startup_timeout
    user = setup_user(request)
    await _install_grading_archive(machine, archive_path, preparation_timeout, user)
    if grading.workspace is not None:
        await _run_checked(
            machine,
            Command(("mkdir", "-p", grading.workspace), cwd="/", timeout=preparation_timeout),
            "Could not initialize the grading workspace",
        )
    for command in setup_commands(environment, request, timeout=preparation_timeout, env=env):
        await _run_checked(machine, command, "Grading environment setup failed")
    # A task whose network is only for setup grades offline, before any captured agent file arrives.
    await finish_setup(machine, request)
    # Setup provisions the declared environment; candidate files must replace its initial fixtures afterward.
    await _install_grading_archive(machine, submission_archive, preparation_timeout, user)
    await _prepare_reward_files(machine, grading, preparation_timeout)
    setup_seconds = time.monotonic() - setup_started
    result = await _staged_reward(with_user(machine, environment.execution_user), grading, env)
    return replace(result, verifier_setup_seconds=setup_seconds)


async def _prepare_reward_files(machine: Machine, grading: _SandboxGrading, preparation_timeout: float | None) -> None:
    """Remove stale reward files a script grader reads, and create their directories."""
    grader = grading.grader
    if not (isinstance(grader, ScriptGrader) and isinstance(grader.reward, FileReward)):
        return
    paths = tuple(file.path for file in grader.reward.files)
    directories = tuple(sorted({str(PurePosixPath(path).parent) for path in paths}))
    for argv in (("mkdir", "-p", *directories), ("rm", "-f", *paths)):
        await _run_checked(machine, Command(argv, timeout=preparation_timeout), "Cannot prepare reward files")


async def _staged_reward(machine: Machine, grading: _SandboxGrading, env: Mapping[str, str]) -> GradeResult:
    """Run the staged grader and read its reward."""
    if grading.spec is not None:
        assert grading.workspace is not None, "Verifyit specs always name a workspace"
        return await _verifyit_reward(machine, grading.spec, grading.workspace, grading.limit, env)
    assert isinstance(grading.grader, ScriptGrader)
    return await _script_reward(machine, grading.grader, grading.limit, env)


_REPLACE_CONFLICTS_SCRIPT = (
    'while [ "$#" -gt 0 ]; do '
    "kind=$1; path=$2; shift 2; "
    'if [ "$kind" = d ]; then '
    'if [ -L "$path" ]; then rm -rf -- "$path"; '
    'elif [ -e "$path" ] && [ ! -d "$path" ]; then rm -rf -- "$path"; fi; '
    'elif [ "$kind" = f ]; then '
    'if [ -L "$path" ] || [ -d "$path" ]; then rm -rf -- "$path"; fi; '
    'elif [ "$kind" = a ]; then '
    'if [ ! -d "$path" ] && { [ -e "$path" ] || [ -L "$path" ]; }; then rm -rf -- "$path"; fi; '
    "else "
    'if [ -L "$path" ] || [ -e "$path" ]; then rm -rf -- "$path"; fi; '
    "fi; "
    "done"
)
_CONFLICT_RECORD_BATCH = 256


def _archive_conflict_records(archive_path: Path) -> list[tuple[str, str]]:
    """Destination paths whose existing type would block extracting the archive."""
    kinds: dict[str, str] = {}
    with tarfile.open(archive_path) as archive:
        for member in archive:
            if not member.name:
                continue
            path = str(PurePosixPath("/" + member.name.lstrip("/")))
            kind = "d" if member.isdir() else "f" if member.isfile() else "o"
            if kinds.get(path) in (None, "a"):
                kinds[path] = kind
            parent = PurePosixPath(path).parent
            while str(parent) not in ("/", "."):
                kinds.setdefault(str(parent), "a")
                parent = parent.parent
    return [(kind, path) for path, kind in kinds.items()]


async def _clear_archive_type_conflicts(
    machine: Machine, archive_path: Path, preparation_timeout: float | None, user: str | None
) -> None:
    records = _archive_conflict_records(archive_path)
    for start in range(0, len(records), _CONFLICT_RECORD_BATCH):
        batch = records[start : start + _CONFLICT_RECORD_BATCH]
        await _run_checked(
            machine,
            Command(
                (
                    "sh",
                    "-c",
                    _REPLACE_CONFLICTS_SCRIPT,
                    "grading-input-conflicts",
                    *(part for kind, path in batch for part in (kind, path)),
                ),
                cwd="/",
                timeout=preparation_timeout,
                user=user,
            ),
            "Could not replace conflicting grading inputs",
        )


async def _install_grading_archive(
    machine: Machine, archive_path: Path, preparation_timeout: float | None, user: str | None
) -> None:
    await machine.upload(archive_path, STAGING_ARCHIVE)
    # The machine's setup may already hold a path the captured workspace also names (a language cache,
    # say); the submission is authoritative, so clear paths whose type conflicts instead of failing.
    await _clear_archive_type_conflicts(machine, archive_path, preparation_timeout, user)
    await _run_checked(
        machine,
        Command(("tar", "-xf", STAGING_ARCHIVE, "-C", "/"), cwd="/", timeout=preparation_timeout, user=user),
        "Could not unpack grading inputs",
    )
    # Each grading call stages exactly the inputs it needs; removing the archive
    # keeps them from surviving into later commands.
    await _run_checked(
        machine,
        Command(("rm", "-f", STAGING_ARCHIVE), cwd="/", timeout=preparation_timeout, user=user),
        "Could not remove the grading archive",
    )
