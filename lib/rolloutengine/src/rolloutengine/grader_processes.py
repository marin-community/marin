# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade in-process verifyit answers in long-lived processes that the engine can kill.

verifyit bounds each math-verify parse and comparison with ``signal.alarm``, which only a main thread can arm, so a
math grade requested from an executor thread runs in a child that verifyit forks for that grade and kills at
``GRADE_PROCESS_TIMEOUT``. A grader process grades on its main thread, so verifyit's deadline applies there without a
fork per grade, and the pool applies the same limit to each math grade. A grade past that limit or the engine's
verifier deadline, or whose caller is cancelled, ends with the process, which the pool kills and replaces.

Grader processes start from a fork server: a fresh interpreter that imports the graders once and forks each grader
from its own single thread, so no grader inherits the threads, locks, or sockets of the rollout process.

The rollout process never blocks on a grader's socket. It sends a request and reads the reply as the event loop
allows, so a request larger than the socket buffer waits for a grader that is not reading yet without stopping the
loop, and the verifier deadline can still end that grade.
"""

import asyncio
import multiprocessing
import pickle
import socket
import struct
from enum import StrEnum
from multiprocessing.context import ForkServerContext, ForkServerProcess
from types import TracebackType

from taskcompendium.grading import grade_answer, grade_result
from taskcompendium.grading_result import GradeResult
from taskcompendium.models import GradingAttempt, TaskSpec, VerifyitGrader
from verifyit.grade import infra_error
from verifyit.modes.grade_math import GRADE_PROCESS_DEADLINE_ERROR, GRADE_PROCESS_TIMEOUT, MATH_VERIFIER_DEADLINE
from verifyit.spec import Mode

START_METHOD = "forkserver"
PRELOAD_MODULES = ("rolloutengine.grader_processes", "math_verify")
"""Modules the fork server imports once, so that a new grader is ready without importing them. The fork server
skips a module that is not installed."""

FRAME_LENGTH = struct.Struct("!Q")
"""A request or a reply on a grader's socket is the length of its pickle, then the pickle."""


class GraderProcessExited(RuntimeError):
    """A grader process ended before it returned a grade."""


def _frame(message: object) -> bytes:
    data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    return FRAME_LENGTH.pack(len(data)) + data


def _serve(connection: socket.socket) -> None:
    """Grade each task and attempt received on ``connection`` on this process's main thread, until it closes."""
    with connection, connection.makefile("rb") as requests:
        while header := requests.read(FRAME_LENGTH.size):
            (length,) = FRAME_LENGTH.unpack(header)
            task, attempt = pickle.loads(requests.read(length))
            try:
                reply: GradeResult | Exception = grade_answer(task, attempt)
            except Exception as error:
                reply = error
            connection.sendall(_frame(reply))


class _Grader:
    """One grader process and the parent's end of its socket, which the parent reads and writes without blocking."""

    def __init__(self, context: ForkServerContext):
        self.connection, child = socket.socketpair()
        self.connection.setblocking(False)
        self.process: ForkServerProcess = context.Process(target=_serve, args=(child,), name="grader", daemon=True)
        self.process.start()
        child.close()

    async def grade(self, task: TaskSpec, attempt: GradingAttempt) -> GradeResult | Exception:
        """The grade, or the exception that ``grade_answer`` raised in the grader process."""
        loop = asyncio.get_running_loop()
        try:
            await loop.sock_sendall(self.connection, _frame((task, attempt)))
            (length,) = FRAME_LENGTH.unpack(await self._received(loop, FRAME_LENGTH.size))
            return pickle.loads(await self._received(loop, length))
        except (EOFError, ConnectionError) as error:
            # A grader that exits closes its end of the socket. The parent then reads end-of-file if the grader had
            # taken the request, and gets a reset or a broken pipe if it had not.
            self.process.join()
            raise GraderProcessExited(f"Grader process exited with code {self.process.exitcode}") from error

    async def _received(self, loop: asyncio.AbstractEventLoop, size: int) -> bytearray:
        data = bytearray(size)
        unread = memoryview(data)
        while unread:
            count = await loop.sock_recv_into(self.connection, unread)
            if not count:
                raise EOFError("The grader closed its socket")
            unread = unread[count:]
        return data

    def kill(self) -> None:
        self.process.kill()
        self.process.join()
        self.connection.close()


class _PoolState(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    CLOSED = "closed"


class GraderPool:
    """Grade in-process verifyit answers in ``size`` grader processes, one answer at a time each.

    A grade waits for an idle grader. A math grade still running ``GRADE_PROCESS_TIMEOUT`` after its grader took it
    scores as the infrastructure error verifyit gives a math grade killed on a thread. That grade, one that is
    cancelled, by the engine's verifier deadline or by its caller, or one whose grader exits, kills that grader and
    starts a replacement, so the pool keeps ``size`` graders.
    Use the pool as a context manager, or call ``start`` and ``close``: starting starts the graders, and closing kills
    them. A closed pool cannot be started again, and a grade still running when it closes fails with
    ``GraderProcessExited``.
    """

    def __init__(self, size: int):
        if size < 1:
            raise ValueError(f"A grader pool needs at least one process, not {size}")
        self.size = size
        self._context = multiprocessing.get_context(START_METHOD)
        self._idle: asyncio.Queue[_Grader] = asyncio.Queue()
        self._graders: set[_Grader] = set()
        self._state = _PoolState.CREATED

    def start(self) -> None:
        if self._state is not _PoolState.CREATED:
            raise RuntimeError("A grader pool can be started only once")
        self._context.set_forkserver_preload(list(PRELOAD_MODULES))
        self._state = _PoolState.RUNNING
        for _ in range(self.size):
            self._idle.put_nowait(self._start())

    def close(self) -> None:
        self._state = _PoolState.CLOSED
        graders, self._graders = self._graders, set()
        while not self._idle.empty():
            idle = self._idle.get_nowait()
            graders.discard(idle)
            idle.kill()
        # The event loop still waits on the socket of a grader that is grading. Ending its process wakes that grade,
        # which then fails and closes the socket.
        for grader in graders:
            grader.process.kill()
            grader.process.join()

    def __enter__(self) -> "GraderPool":
        self.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()

    def _start(self) -> _Grader:
        grader = _Grader(self._context)
        self._graders.add(grader)
        return grader

    async def grade(self, task: TaskSpec, attempt: GradingAttempt) -> GradeResult:
        """Grade ``attempt`` with ``task``'s in-process verifyit grader, as ``grade_answer`` does."""
        if self._state is not _PoolState.RUNNING:
            raise RuntimeError("Start the grader pool before grading")
        math = isinstance(task.grader, VerifyitGrader) and task.grader.mode == Mode.MATH
        grader = await self._idle.get()
        # The limit starts once a grader has the grade, as verifyit's starts once its child runs.
        limit = asyncio.timeout(GRADE_PROCESS_TIMEOUT if math else None)
        try:
            async with limit:
                reply = await grader.grade(task, attempt)
        except BaseException as error:
            # The grader may still be grading, or be gone; either way it cannot take the next grade. A grade that
            # ends after the pool was closed starts no replacement.
            self._graders.discard(grader)
            grader.kill()
            if self._state is _PoolState.RUNNING:
                self._idle.put_nowait(self._start())
            if isinstance(error, TimeoutError) and limit.expired():
                verdict = infra_error(GRADE_PROCESS_DEADLINE_ERROR, code=MATH_VERIFIER_DEADLINE)
                return grade_result(None, verdict)
            raise
        if self._state is _PoolState.RUNNING:
            self._idle.put_nowait(grader)
        else:
            # The pool closed during this grade and ended the grader's process.
            grader.kill()
        if isinstance(reply, Exception):
            raise reply
        return reply
