# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run untrusted candidate programs in fresh machines that hold only the request's files.

The trusted worker creates one machine per request from the operator's clean image, with no network and no
environment variables. A standard-library supervisor in that machine runs the program once per case under
per-case limits and returns bounded results. Admission rejects any factory that does not declare
``CANDIDATE_ISOLATION`` before anything is created.
"""

import asyncio
import base64
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError

from shellbox import candidate_guest
from shellbox.machine import (
    CANDIDATE_ISOLATION,
    Command,
    CommandSemantics,
    ExecutionRequirements,
    ExitReason,
    Machine,
    MachineFactory,
    MachineSpec,
    MachineTerminated,
    Result,
    UnsupportedMachineSpec,
)
from shellbox.process_session import await_cleanup, finish_owned, own_cleanup

logger = logging.getLogger(__name__)

SUPERVISOR_STARTUP_ALLOWANCE = 10.0
"""Seconds for the supervisor to start, read its request and write the request's files."""
CASE_OVERHEAD_ALLOWANCE = 1.0
"""Seconds per case beyond its wall time: starting the program, stopping what it left and reporting it."""
COMMAND_STOP_ALLOWANCE = 20.0
"""Seconds a backend may take to stop a timed-out supervisor; Docker allows two 10-second steps."""
SUPERVISOR_RESERVE_MB = 128
"""Memory kept for the supervisor beside one case process's address-space limit."""
MAX_REQUEST_BYTES = 8 * 1024 * 1024
"""Largest total of a request's file contents and case inputs; the supervisor holds several copies at once."""
MAX_PATH_COMPONENT_BYTES = 255
"""Longest name of one file or directory of a request, in UTF-8: the kernel's own limit."""
MAX_PATH_BYTES = 1024
"""Longest file path of a request, in UTF-8."""
MAX_PATH_NAMES = 32
"""Most names in one file path of a request, the file's own included; writing deeper paths slows the supervisor."""
REPORT_BASE_BYTES = 256
CASE_REPORT_BYTES = 512
FAILURE_STDERR_BYTES = 2048
_BASE64_BYTES_PER_GROUP = 4
_RAW_BYTES_PER_GROUP = 3
_MIB = 1024 * 1024
_RLIMIT_CEILING = 2**63


@dataclass(frozen=True)
class CandidateLimits:
    """Limits of each case; every rlimit is set with soft equal to hard, so a program cannot raise it.

    Attributes:
        wall_time: Seconds; the supervisor kills the case's processes at the deadline.
        cpu_time: CPU seconds of each process (RLIMIT_CPU), rounded up to whole seconds.
        memory_mb: Address space and data segment of each process (RLIMIT_AS and RLIMIT_DATA).
        file_size_mb: Largest file a process may write (RLIMIT_FSIZE).
        processes: Processes of the case user (RLIMIT_NPROC), applied only when cases run under a dedicated user.
        output_bytes: Bytes kept of each of stdout and stderr; the rest is read and reported as truncated.
    """

    wall_time: float
    cpu_time: float
    memory_mb: int
    file_size_mb: int
    processes: int
    output_bytes: int


@dataclass(frozen=True)
class CandidateRequest:
    """A program and its inputs: ``argv`` runs once per case, in order, with the case's bytes on stdin.

    ``files`` maps normalized relative POSIX paths to contents; they are written below the cases' working
    directory, which all cases of the request share.
    """

    files: Mapping[str, bytes]
    argv: tuple[str, ...]
    cases: tuple[bytes, ...]
    limits: CandidateLimits


class CaseTermination(StrEnum):
    EXITED = "exited"
    SIGNALED = "signaled"
    WALL_TIME = "wall_time"
    CPU_TIME = "cpu_time"


@dataclass(frozen=True)
class CaseResult:
    """One case's outcome; ``cpu_time``, ``wall_time`` and ``max_rss_kb`` come from ``wait4`` and are diagnostic."""

    __pydantic_config__: ClassVar[ConfigDict] = ConfigDict(strict=True, extra="forbid", val_json_bytes="base64")

    termination: CaseTermination
    exit_code: int | None
    signal: int | None
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool
    stderr_truncated: bool
    cpu_time: float
    wall_time: float
    max_rss_kb: int


class RunTermination(StrEnum):
    COMPLETED = "completed"
    """Every case ran and the supervisor reported it."""
    DEADLINE = "deadline"
    """The request's deadline passed before the supervisor finished."""
    UNREPORTED = "unreported"
    """The supervisor started but did not finish a valid report."""
    MACHINE_LOST = "machine_lost"
    """The machine ended while the supervisor ran."""


@dataclass(frozen=True)
class CandidateResult:
    """The run's outcome; ``cases`` holds one result per requested case only when the run completed."""

    termination: RunTermination
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class CandidateMachines:
    """Where candidate programs run: the operator's choice, which graders never see or change.

    Attributes:
        factory: Creates one machine per request; it must declare ``CANDIDATE_ISOLATION``.
        spec: The clean image, with ``memory_mb`` and ``cpus`` set and an empty ``env``.
        case_uid: The user each case runs as; None runs cases as the supervisor's own user, which must then hold
            no capabilities.
        create_timeout: Seconds allowed for creating the machine.
        close_timeout: Seconds allowed for closing it.
    """

    factory: MachineFactory
    spec: MachineSpec
    case_uid: int | None
    create_timeout: float
    close_timeout: float


class CandidateSupervisorFailed(RuntimeError):
    """The supervisor did not start in the candidate machine, so no candidate code ran."""


class CandidateCloseFailed(RuntimeError):
    """A candidate machine's close failed or overran its timeout, so the machine may still exist."""


class _Report(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    case_uid: int
    processes_enforced: bool
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class _Requirements:
    command_semantics: CommandSemantics | None
    capabilities: tuple[str, ...]
    docker_image: str | None


_RUN_REQUIREMENTS = _Requirements(CommandSemantics.LINUX_PROCESS, ("process",), None)


def admit_candidate_machines(machines: CandidateMachines, requirements: ExecutionRequirements) -> None:
    """Raise ``UnsupportedMachineSpec`` unless ``machines`` may run hostile programs for ``requirements``.

    The factory must accept ``requirements`` with ``CANDIDATE_ISOLATION`` added, which also requires a deny network
    policy and the required image. The spec must set ``memory_mb`` and ``cpus`` and no environment variables.
    Nothing is acquired.
    """
    if machines.spec.env:
        raise UnsupportedMachineSpec("Candidate machines must not set environment variables")
    if machines.spec.memory_mb is None or machines.spec.cpus is None:
        raise UnsupportedMachineSpec("Candidate machines must set memory_mb and cpus")
    capabilities = (*requirements.capabilities, CANDIDATE_ISOLATION)
    machines.factory.check_environment(
        _Requirements(requirements.command_semantics, capabilities, requirements.docker_image), machines.spec
    )


def request_deadline(request: CandidateRequest) -> float:
    """The supervisor command's timeout: startup plus each case's wall time and overhead."""
    return SUPERVISOR_STARTUP_ALLOWANCE + len(request.cases) * (request.limits.wall_time + CASE_OVERHEAD_ALLOWANCE)


def worst_case_duration(machines: CandidateMachines, request: CandidateRequest) -> float:
    """The longest ``run_candidate`` can take once the backend's creation and close keep to their timeouts."""
    return machines.create_timeout + request_deadline(request) + COMMAND_STOP_ALLOWANCE + machines.close_timeout


def worst_case_report_bytes(request: CandidateRequest) -> int:
    """The largest supervisor output this request can produce, which is also the run command's output limit."""
    encoded = _BASE64_BYTES_PER_GROUP * math.ceil(request.limits.output_bytes / _RAW_BYTES_PER_GROUP)
    return REPORT_BASE_BYTES + len(request.cases) * (CASE_REPORT_BYTES + 2 * encoded)


async def run_candidate(machines: CandidateMachines, request: CandidateRequest) -> CandidateResult:
    """Run ``request`` in a fresh machine and close the machine before returning its result.

    Raises ``UnsupportedMachineSpec`` or ``ValueError`` before creating anything when the machines are not admitted
    or the request does not fit them, and ``CandidateSupervisorFailed`` when the supervisor could not start. Errors
    of creation and of the run command propagate, except the run command's ``TimeoutError``, which is a ``DEADLINE``
    result. Every outcome after the supervisor starts is a result.

    Every machine the call created is closed before it returns or raises, however often its caller is cancelled. A
    close that fails or overruns ``close_timeout`` raises ``CandidateCloseFailed`` from the close's error: it discards
    a completed run's result, and a failed run's error stays in its context. A cancelled call propagates the
    cancellation once the close succeeded, and raises ``CandidateCloseFailed`` instead when the close failed, because
    a machine that may still hold a hostile program outranks the cancellation and the caller that cancelled must
    know. One cancellation does not propagate: when the run command timed out and the backend could not stop it, the
    backend closes the machine itself and then raises its timeout, so a cancellation that arrives during that close
    ends the call as a ``DEADLINE`` result.
    """
    admit_candidate_machines(machines, _RUN_REQUIREMENTS)
    check_candidate_request(machines, request)
    command = _supervisor_command(machines, request)
    machine = await _create(machines)
    try:
        result = await _supervise(machine, command, machines, request)
    except BaseException:
        await _confirm_close(own_cleanup(_close(machine, machines.close_timeout)))
        raise
    if result.termination is RunTermination.MACHINE_LOST:
        await await_cleanup(own_cleanup(_close_lost(machine, machines.close_timeout)))
        return result
    closing = own_cleanup(_close(machine, machines.close_timeout))
    try:
        await asyncio.shield(closing)
    except BaseException:
        # The close failed, or the caller was cancelled: a cancellation waits for the close and yields to its failure.
        await _confirm_close(closing)
        raise
    return result


def check_candidate_request(machines: CandidateMachines, request: CandidateRequest) -> None:
    """Raise ``ValueError``, creating nothing, for a request that ``run_candidate`` refuses on ``machines``.

    That is a request without an argv or a case, with a NUL byte in an argv entry, with a nonpositive or infinite
    limit or one whose resource limit does not fit the kernel's range, with a file path that is not normalized and
    relative, exceeds ``MAX_PATH_BYTES``, ``MAX_PATH_NAMES`` or ``MAX_PATH_COMPONENT_BYTES`` per name, or is also
    another file's directory, with more than ``MAX_REQUEST_BYTES`` of files and inputs, or whose ``memory_mb`` plus
    ``SUPERVISOR_RESERVE_MB`` exceeds the machine's memory. ``run_candidate`` calls it. An argv that the machine's
    kernel cannot execute, such as one longer than its argument limit or a program that does not exist, is not
    refused: each case then exits 127 with no candidate code run.
    """
    limits = request.limits
    if not request.argv or not request.cases:
        raise ValueError("Candidate requests need an argv and at least one case")
    if any("\0" in argument for argument in request.argv):
        raise ValueError("Candidate argv entries cannot hold a NUL byte")
    if min(asdict(limits).values()) <= 0 or not math.isfinite(limits.wall_time) or not math.isfinite(limits.cpu_time):
        raise ValueError("Candidate limits must be positive and finite")
    rlimits = {
        "memory_mb": limits.memory_mb * _MIB,
        "file_size_mb": limits.file_size_mb * _MIB,
        "cpu_time": math.ceil(limits.cpu_time),
        "processes": limits.processes,
    }
    if oversized := [name for name, value in rlimits.items() if value >= _RLIMIT_CEILING]:
        raise ValueError(f"Candidate limits exceed the kernel's resource limit range (below 2**63): {oversized}")
    directories = set()
    for path in request.files:
        parts = path.split("/")
        if "\0" in path or any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"Candidate file paths must be normalized relative POSIX paths: {path!r}")
        name_bytes = max(len(part.encode()) for part in parts)
        if len(path.encode()) > MAX_PATH_BYTES or len(parts) > MAX_PATH_NAMES or name_bytes > MAX_PATH_COMPONENT_BYTES:
            raise ValueError(
                f"Candidate file paths are limited to {MAX_PATH_BYTES} bytes, {MAX_PATH_NAMES} names and "
                f"{MAX_PATH_COMPONENT_BYTES} bytes per name: {path[:100]!r}"
            )
        directories.update("/".join(parts[:end]) for end in range(1, len(parts)))
    if conflicts := directories & set(request.files):
        raise ValueError(f"Candidate file paths are also directories: {sorted(conflicts)}")
    size = sum(map(len, request.files.values())) + sum(map(len, request.cases))
    if size > MAX_REQUEST_BYTES:
        raise ValueError(f"Candidate request holds {size} bytes of files and inputs, more than {MAX_REQUEST_BYTES}")
    machine_memory = machines.spec.memory_mb
    assert machine_memory is not None
    # One process at its limit fails as a case, not as a lost machine. Many processes, or files in a memory-backed
    # directory such as gVisor's /tmp, can still exhaust the machine; that ends the program's own run as UNREPORTED.
    reserved = SUPERVISOR_RESERVE_MB + limits.memory_mb
    if reserved > machine_memory:
        raise ValueError(
            f"Candidate limits need {reserved} MiB of the machine's {machine_memory} MiB "
            "(one case process's memory_mb plus the supervisor's reserve)"
        )


def _encode(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _supervisor_command(machines: CandidateMachines, request: CandidateRequest) -> Command:
    document = {
        "argv": list(request.argv),
        "cases": [_encode(case) for case in request.cases],
        "files": {path: _encode(data) for path, data in request.files.items()},
        "limits": asdict(request.limits),
        "case_uid": machines.case_uid,
    }
    return Command(
        ("python3", "-I", "-c", Path(candidate_guest.__file__).read_text()),
        stdin=json.dumps(document).encode(),
        timeout=request_deadline(request),
        output_limit_bytes=worst_case_report_bytes(request),
        # A dedicated case user needs a root supervisor that can drop to it; otherwise the machine's own user runs it.
        user=None if machines.case_uid is None else "0",
    )


async def _create(machines: CandidateMachines) -> Machine:
    creation = asyncio.create_task(machines.factory.create(machines.spec))
    try:
        async with asyncio.timeout(machines.create_timeout):
            return await asyncio.shield(creation)
    except BaseException as error:
        # Stop a creation that overran its bound or whose caller was cancelled; close a machine that arrived anyway.
        creation.cancel()
        try:
            late = await finish_owned(creation)
        except BaseException as cleanup_error:
            if cleanup_error is not error and not isinstance(cleanup_error, asyncio.CancelledError):
                error.add_note(f"Candidate machine cleanup failed ({type(cleanup_error).__name__})")
        else:
            await _confirm_close(own_cleanup(_close(late, machines.close_timeout)))
        raise


async def _supervise(
    machine: Machine, command: Command, machines: CandidateMachines, request: CandidateRequest
) -> CandidateResult:
    try:
        result = await machine.run(command)
    except MachineTerminated:
        return CandidateResult(RunTermination.MACHINE_LOST, ())
    except TimeoutError:
        # The command reached its timeout, and the backend stopped it only by closing the machine, or failed to.
        # Reaching the deadline is the program's outcome however the backend stops it; run_candidate confirms the close.
        return CandidateResult(RunTermination.DEADLINE, ())
    if result.reason is ExitReason.TIMED_OUT:
        return CandidateResult(RunTermination.DEADLINE, ())
    if not result.stdout.startswith(candidate_guest.READY_LINE):
        # No candidate code runs before the ready line, so stderr holds only the supervisor's and the backend's text.
        stderr = result.stderr[-FAILURE_STDERR_BYTES:].decode(errors="replace")
        raise CandidateSupervisorFailed(
            f"The candidate supervisor did not start (exit code {result.exit_code}); stderr: {stderr!r}"
        )
    cases = _reported_cases(result, machines, request)
    if cases is None:
        logger.info("Candidate supervisor ended without a valid report (exit code %s)", result.exit_code)
        return CandidateResult(RunTermination.UNREPORTED, ())
    return CandidateResult(RunTermination.COMPLETED, cases)


def _reported_cases(
    result: Result, machines: CandidateMachines, request: CandidateRequest
) -> tuple[CaseResult, ...] | None:
    body = result.stdout.removeprefix(candidate_guest.READY_LINE)
    if result.exit_code != 0 or result.stdout_truncated or not body.endswith(b"\n") or b"\n" in body[:-1]:
        return None
    try:
        report = _Report.model_validate_json(body)
    except ValidationError:
        return None
    dedicated = machines.case_uid is not None
    if report.processes_enforced != dedicated or (dedicated and report.case_uid != machines.case_uid):
        return None
    limit = request.limits.output_bytes
    if len(report.cases) != len(request.cases) or any(
        len(case.stdout) > limit or len(case.stderr) > limit for case in report.cases
    ):
        return None
    return report.cases


async def _close(machine: Machine, timeout: float) -> None:
    # A close cut short could leave the machine running; one that overruns keeps going while the caller fails.
    closing = own_cleanup(machine.close())
    async with asyncio.timeout(timeout):
        await asyncio.shield(closing)


async def _confirm_close(closing: asyncio.Task[None]) -> None:
    """Wait for ``closing``, absorbing repeated cancellation of the caller, which then re-raises its own error.

    Raises ``CandidateCloseFailed`` from the close's error when the close failed, overran its timeout or was cancelled;
    the error or cancellation its caller was handling stays as its context.
    """
    try:
        await finish_owned(closing)
    except BaseException as error:
        failure = error
    else:
        return
    # Raised outside the handler, so the context is the caller's error rather than the close's.
    raise CandidateCloseFailed(f"Candidate machine close failed ({type(failure).__name__})") from failure


async def _close_lost(machine: Machine, timeout: float) -> None:
    try:
        await _close(machine, timeout)
    except Exception as error:
        # The machine already ended; a failed close cannot leave candidate processes behind.
        logger.warning("Closing a lost candidate machine failed (%s)", type(error).__name__)
