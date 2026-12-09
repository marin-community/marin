# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade in-process verifyit answers in long-lived processes that the engine can kill.

verifyit bounds each math-verify parse and comparison with ``signal.alarm``, which only a main thread can arm, so a
grade on an executor thread runs without that deadline. A comparison that evaluates a huge integer then holds the
GIL inside one C call, and the rollout process's event loop stops with it. A grader process grades on its main
thread, so verifyit's deadline applies there; a grade that outlives the engine's verifier deadline, or whose caller
is cancelled, ends with the process, which the pool kills and replaces.

Grader processes start from a fork server: a fresh interpreter that imports the graders once and forks each grader
from its own single thread, so no grader inherits the threads, locks, or sockets of the rollout process.
"""

import asyncio
import multiprocessing
from multiprocessing.connection import Connection
from multiprocessing.context import ForkServerContext, ForkServerProcess
from types import TracebackType

from taskcompendium.grading import grade_answer
from taskcompendium.grading_result import GradeResult
from taskcompendium.models import GradingAttempt, TaskSpec

START_METHOD = "forkserver"
PRELOAD_MODULES = ("rolloutengine.grader_processes", "math_verify")
"""Modules the fork server imports once, so that a new grader is ready without importing them. The fork server
skips a module that is not installed."""


class GraderProcessExited(RuntimeError):
    """A grader process ended before it returned a grade."""


def _serve(connection: Connection) -> None:
    """Grade each task and attempt received on ``connection`` on this process's main thread, until it closes."""
    while True:
        try:
            task, attempt = connection.recv()
        except EOFError:
            return
        try:
            reply: GradeResult | Exception = grade_answer(task, attempt)
        except Exception as error:
            reply = error
        connection.send(reply)


class _Grader:
    """One grader process and the parent's end of its pipe."""

    def __init__(self, context: ForkServerContext):
        self.connection, child = context.Pipe()
        self.process: ForkServerProcess = context.Process(target=_serve, args=(child,), name="grader", daemon=True)
        self.process.start()
        child.close()

    async def grade(self, task: TaskSpec, attempt: GradingAttempt) -> GradeResult | Exception:
        """The grade, or the exception that ``grade_answer`` raised in the grader process."""
        loop = asyncio.get_running_loop()
        try:
            self.connection.send((task, attempt))
            readable = loop.create_future()
            descriptor = self.connection.fileno()
            loop.add_reader(descriptor, lambda: readable.done() or readable.set_result(None))
            try:
                await readable
            finally:
                loop.remove_reader(descriptor)
            return self.connection.recv()
        except (EOFError, ConnectionError) as error:
            # A grader that exits closes its end of the pipe. The parent then reads end-of-file if the grader had
            # taken the request, and gets a reset or a broken pipe if it had not.
            self.process.join()
            raise GraderProcessExited(f"Grader process exited with code {self.process.exitcode}") from error

    def kill(self) -> None:
        self.process.kill()
        self.process.join()
        self.connection.close()


class GraderPool:
    """Grade in-process verifyit answers in ``size`` grader processes, one answer at a time each.

    A grade waits for an idle grader. A grade that is cancelled, by the engine's verifier deadline or by its
    caller, or whose grader exits, kills that grader and starts a replacement, so the pool keeps ``size`` graders.
    Use the pool as a context manager, or call ``start`` and ``close``: starting starts the graders, and closing kills
    them. A closed pool cannot be started again.
    """

    def __init__(self, size: int):
        if size < 1:
            raise ValueError(f"A grader pool needs at least one process, not {size}")
        self.size = size
        self._context = multiprocessing.get_context(START_METHOD)
        self._idle: asyncio.Queue[_Grader] = asyncio.Queue()
        self._graders: set[_Grader] = set()
        self._running = False

    def start(self) -> None:
        self._context.set_forkserver_preload(list(PRELOAD_MODULES))
        self._running = True
        for _ in range(self.size):
            self._idle.put_nowait(self._start())

    def close(self) -> None:
        self._running = False
        graders, self._graders = self._graders, set()
        for grader in graders:
            grader.kill()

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
        if not self._running:
            raise RuntimeError("Start the grader pool before grading")
        grader = await self._idle.get()
        try:
            reply = await grader.grade(task, attempt)
        except BaseException:
            # The grader may still be grading, or be gone; either way it cannot take the next grade. A grade that
            # ends after the pool was closed starts no replacement.
            self._graders.discard(grader)
            grader.kill()
            if self._running:
                self._idle.put_nowait(self._start())
            raise
        self._idle.put_nowait(grader)
        if isinstance(reply, Exception):
            raise reply
        return reply
