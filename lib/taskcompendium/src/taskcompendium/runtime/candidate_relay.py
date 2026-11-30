# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a script grader's candidate programs in fresh machines on the worker, owned by the grade.

The grading command reaches one host route through a listener on its machine's loopback interface. Each request
is checked against Shellbox's request rules and admitted against its worst case before any candidate machine exists,
so whether it runs never depends on how long earlier candidates ran. Every candidate outcome is answered with status
200 for the grader to score. A refusal is status 400, a grader error. A failure on the worker is status 503 and makes
the grade an infrastructure error, as does an admitted request left unanswered. A request still running when the
grading command ends is cancelled, and its machine closed, before the grade returns; it makes the grade an
infrastructure error only when that close fails or when the grade from the command has no failure of its own, as
for an ``ExitCodeReward`` command that timed out or exited nonzero, which scores 0.
"""

import asyncio
import base64
import json
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from shellbox import http_service_guest
from shellbox.candidate import (
    CandidateLimits,
    CandidateMachines,
    CandidateRequest,
    CandidateResult,
    admit_candidate_machines,
    check_candidate_request,
    run_candidate,
    worst_case_duration,
    worst_case_report_bytes,
)
from shellbox.http_service import MAX_BODY, TRANSPORT_TIMEOUT, HttpRequest, HttpResponse, serve_http
from shellbox.machine import Machine, UnsupportedMachineSpec
from shellbox.process_session import await_cleanup, own_cleanup

from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import (
    CANDIDATE_CLIENT_PATH,
    CommandSemantics,
    EnvironmentRequirements,
    ScriptGrader,
    VerifyitGrader,
)
from taskcompendium.runtime import candidate_client
from taskcompendium.runtime.staging import StagedFile

CANDIDATE_RELAY_PORT = 8791
CANDIDATE_ROUTE = "/v1/candidate/run"
GRADER_RESERVE_SHARE = 0.2
"""Share of the grader's time limit kept for its own work; the worst cases of its candidate requests share the rest."""
REQUEST_LIMIT = http_service_guest.REQUEST_TIMEOUT - TRANSPORT_TIMEOUT
"""Longest worst case of one request: the relay's request timeout less the time it allows for writing the response."""
MAX_FILES = 256
MAX_ARGV = 256
WORKER_FAILURE_BODY = b'{"error":"Candidate execution failed on the worker"}'

assert candidate_client.MAX_BODY == MAX_BODY, "The client's copy of the relay's body limit differs from Shellbox's"


class _Limits(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    wall_time: float = Field(gt=0)
    cpu_time: float = Field(gt=0)
    memory_mb: int = Field(gt=0)
    file_size_mb: int = Field(gt=0)
    processes: int = Field(gt=0)
    output_bytes: int = Field(gt=0)


class _RunRequest(BaseModel):
    """The client's request; the relay body bounds every size, and the time admission bounds the number of cases."""

    model_config = ConfigDict(strict=True, extra="forbid", val_json_bytes="base64")

    files: dict[str, bytes] = Field(max_length=MAX_FILES)
    argv: tuple[str, ...] = Field(min_length=1, max_length=MAX_ARGV)
    cases: tuple[bytes, ...] = Field(min_length=1)
    limits: _Limits

    def candidate_request(self) -> CandidateRequest:
        return CandidateRequest(self.files, self.argv, self.cases, CandidateLimits(**self.limits.model_dump()))


def _first_error(error: ValidationError) -> str:
    detail = error.errors(include_url=False, include_input=False)[0]
    location = ".".join(str(part) for part in detail["loc"]) or "body"
    return f"{location}: {detail['msg']}"


def _encode(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _response_body(result: CandidateResult) -> bytes:
    cases = [{**asdict(case), "stdout": _encode(case.stdout), "stderr": _encode(case.stderr)} for case in result.cases]
    return json.dumps({"termination": result.termination, "cases": cases}, allow_nan=False).encode()


async def _settled(task: asyncio.Task) -> None:
    await asyncio.wait({task})


class CandidateRelay:
    """One grade's candidate requests: their admission, the run in flight, and the failures the grade must report."""

    def __init__(self, machines: CandidateMachines, grader_limit: float):
        self._machines = machines
        self._budget = grader_limit * (1 - GRADER_RESERVE_SHARE)
        self._admitted: list[float] = []
        self._answered = 0
        self._refused = 0
        self._accepting = True
        self._unfinished = False
        self._unanswered_while_running = 0
        self._running: asyncio.Task[CandidateResult] | None = None
        self._failures: list[str] = []
        self._worker_seconds: list[float] = []
        self._case_wall_time = 0.0
        self._case_cpu_time = 0.0

    async def handle(self, request: HttpRequest) -> HttpResponse:
        """Admit and run one request, or refuse it before any candidate machine exists."""
        if request.method != "POST" or request.path != CANDIDATE_ROUTE:
            return HttpResponse(404, b'{"error":"Unknown route"}')
        try:
            candidate = _RunRequest.model_validate_json(request.body).candidate_request()
        except ValidationError as error:
            return self._refuse(f"Invalid candidate request: {_first_error(error)}")
        try:
            check_candidate_request(self._machines, candidate)
        except ValueError as error:
            return self._refuse(f"Invalid candidate request: {error}")
        if not self._accepting:
            return self._refuse("The grading command has ended")
        if self._running is not None and not self._running.done():
            return self._refuse("Another candidate request of this grade is running")
        response_bytes = worst_case_report_bytes(candidate)
        if response_bytes > MAX_BODY:
            return self._refuse(f"The worst-case response of {response_bytes} bytes exceeds the relay's {MAX_BODY}")
        duration = worst_case_duration(self._machines, candidate)
        if duration > REQUEST_LIMIT:
            return self._refuse(f"The worst case of {duration:.0f} s exceeds the relay's {REQUEST_LIMIT} s per request")
        if sum(self._admitted) + duration > self._budget:
            return self._refuse(
                f"The worst case of {duration:.0f} s exceeds what remains of the grader's {self._budget:.0f} s "
                f"for candidates ({self._budget - sum(self._admitted):.0f} s)"
            )
        self._admitted.append(duration)
        run = self._running = asyncio.create_task(self._run(candidate))
        try:
            body = _response_body(await asyncio.shield(run))
            assert len(body) <= MAX_BODY, "The response exceeds its worst case"
        except asyncio.CancelledError:
            if not run.cancelled():
                # The relay cancelled this handler, for example at its request timeout; the grade owns the run and
                # settles it. Before admission closes, the grading command was still waiting for this answer.
                if self._accepting:
                    self._unanswered_while_running += 1
                raise
            response = HttpResponse(503, WORKER_FAILURE_BODY)
        except Exception as error:
            if run.exception() is None:
                # The run succeeded and its response failed; _run records the run's own failures.
                self._failures.append(type(error).__name__)
            response = HttpResponse(503, WORKER_FAILURE_BODY)
        else:
            response = HttpResponse(200, body)
        self._answered += 1
        return response

    def close_admission(self) -> None:
        """Refuse every later request and note whether a run is still in flight as the grading command ends."""
        self._accepting = False
        self._unfinished = self._running is not None and not self._running.done()

    async def finish(self) -> None:
        """Cancel the run still in flight and wait until it ends, which run_candidate allows only after its close."""
        run = self._running
        if run is None:
            return
        if not run.done():
            run.cancel()
            await await_cleanup(own_cleanup(_settled(run)))
        if not run.cancelled():
            # Recorded by _run; retrieving it here keeps an abandoned handler's error from going unreported.
            run.exception()

    def final_grade(self, result: GradeResult) -> GradeResult:
        """The grader's result with candidate diagnostics, or an infrastructure error with ``CANDIDATE_MACHINE``.

        Recorded worker failures and admitted requests left unanswered while the grading command ran always make the
        grade an infrastructure error. A request still in flight when the command ended does so only when
        ``result.failure`` is None, which includes an ``ExitCodeReward`` command that timed out or exited nonzero.
        """
        unanswered = len(self._admitted) - self._answered
        diagnostics = {
            **result.diagnostics,
            "candidate": {
                "requests": len(self._admitted),
                "refused": self._refused,
                "unanswered": unanswered,
                "worker_seconds": list(self._worker_seconds),
                "case_wall_time": self._case_wall_time,
                "case_cpu_time": self._case_cpu_time,
                "failures": list(self._failures),
            },
        }
        problems = []
        if self._failures:
            problems.append("Candidate execution failed on the worker: " + ", ".join(self._failures))
        if self._unanswered_while_running:
            problems.append(f"{self._unanswered_while_running} admitted candidate request(s) went unanswered")
        if self._unfinished and result.failure is None:
            problems.append("The grading command ended while a candidate request was still running")
        if not problems:
            return replace(result, diagnostics=diagnostics)
        return replace(
            result,
            status=Outcome.INFRA_ERROR,
            reward=None,
            passed=None,
            detail=None,
            error="; ".join(problems),
            failure=GradingFailure.CANDIDATE_MACHINE,
            diagnostics=diagnostics,
        )

    def _refuse(self, reason: str) -> HttpResponse:
        self._refused += 1
        return HttpResponse(400, json.dumps({"error": reason}).encode())

    async def _run(self, request: CandidateRequest) -> CandidateResult:
        started = time.monotonic()
        try:
            result = await run_candidate(self._machines, request)
        except BaseException as error:
            # Recorded here, where the grade owns the run: serve_http turns a handler's error into a bare 502, and
            # CancelledError is not an Exception. Once admission has closed, the grade itself cancels the run.
            if self._accepting or not isinstance(error, asyncio.CancelledError):
                self._failures.append(type(error).__name__)
            raise
        finally:
            self._worker_seconds.append(time.monotonic() - started)
        self._case_wall_time += sum(case.wall_time for case in result.cases)
        self._case_cpu_time += sum(case.cpu_time for case in result.cases)
        return result


def admitted_candidates(
    grader: VerifyitGrader | ScriptGrader, machines: CandidateMachines | None
) -> CandidateMachines | None:
    """The machines for ``grader``'s candidate programs, or None when it declares no candidate environment.

    Raises ``UnsupportedMachineSpec``, before anything is created, when the grader declares one and ``machines`` is
    None or may not run hostile programs from the declared image.
    """
    if not isinstance(grader, ScriptGrader) or grader.candidate_environment is None:
        return None
    if machines is None:
        raise UnsupportedMachineSpec("A grader with a candidate environment requires candidate machines")
    requirements = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        capabilities=("process",),
        docker_image=grader.candidate_environment.docker_image,
    )
    admit_candidate_machines(machines, requirements)
    return machines


def candidate_client_file() -> StagedFile:
    return StagedFile(CANDIDATE_CLIENT_PATH, Path(candidate_client.__file__).read_bytes())


@asynccontextmanager
async def serve_candidates(machine: Machine, relay: CandidateRelay) -> AsyncGenerator[dict[str, str], None]:
    """Serve ``relay`` in ``machine`` and yield the grading command's variables; settle its run on exit.

    Raises ``UnsupportedMachineSpec`` before yielding when ``machine`` has no persistent process sessions.
    """
    try:
        try:
            async with asyncio.TaskGroup() as services:
                async with serve_http(machine, relay.handle, port=CANDIDATE_RELAY_PORT, task_group=services) as url:
                    try:
                        yield {candidate_client.URL_VARIABLE: url + CANDIDATE_ROUTE}
                    finally:
                        relay.close_admission()
        except BaseExceptionGroup as errors:
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0]  # noqa: B904
            raise
    finally:
        await relay.finish()
