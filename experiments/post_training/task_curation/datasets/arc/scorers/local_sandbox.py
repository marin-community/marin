# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the submitted NVARC transform in a fresh interpreter inside the grader machine."""

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass

STDOUT_LIMIT_CHARACTERS = 65_536
STDERR_TAIL_CHARACTERS = 1000


@dataclass(frozen=True)
class ExecutionResult:
    """Captured transform output. A missing exit code indicates a timeout."""

    exit_code: int | None
    stdout: str
    stdout_truncated: bool
    stderr_tail: str


@dataclass(frozen=True)
class LocalSandbox:
    """Run each program in a fresh interpreter.

    ``user`` is the uid and gid the program runs as. A root grader should pass an unprivileged id such as
    65534 (``nobody``) and make the file holding the expected output unreadable to it; ``None`` runs the
    program as the grader's own user.
    """

    user: int | None

    def execute(self, code: str, *, timeout_seconds: float) -> ExecutionResult:
        identity = {} if self.user is None else {"user": self.user, "group": self.user, "extra_groups": []}
        with subprocess.Popen(
            (sys.executable, "-c", code),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            cwd=tempfile.gettempdir(),
            start_new_session=True,
            **identity,
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
                exit_code = None
                stderr += f"Execution timed out after {timeout_seconds} seconds\n"
            else:
                exit_code = process.returncode
        return ExecutionResult(
            exit_code=exit_code,
            stdout=stdout[:STDOUT_LIMIT_CHARACTERS],
            stdout_truncated=len(stdout) > STDOUT_LIMIT_CHARACTERS,
            stderr_tail=stderr[-STDERR_TAIL_CHARACTERS:],
        )
