# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run NVARC's sandbox requests as subprocesses of the grader.

``nvarc.grade_inductive_arc`` executes the submitted transform through a NeMo Skills sandbox
server (``sandbox.SandboxClient``). The grader machine is already a sandbox, so ``LocalSandbox`` takes
the client's place and runs the program with ``python -c``. It records the exit code, bounds stdout,
and retains the end of stderr where Python writes its exception message.
"""

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LocalSandbox:
    """Run each program in a fresh interpreter.

    ``user`` is the uid and gid the program runs as. A root grader should pass an unprivileged id such as
    65534 (``nobody``) and make the file holding the expected output unreadable to it; ``None`` runs the
    program as the grader's own user.
    """

    user: int | None

    def execute(
        self,
        code: str,
        *,
        language: str,
        timeout_seconds: float,
        session_id: str | None = None,
        max_output_characters: int = 1000,
    ) -> dict[str, Any]:
        if language != "python" or session_id is not None:
            raise ValueError(f"LocalSandbox runs stateless python only, not {language!r} session {session_id!r}")
        identity = {} if self.user is None else {"user": self.user, "group": self.user, "extra_groups": []}
        process = subprocess.Popen(
            (sys.executable, "-c", code),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            cwd=tempfile.gettempdir(),
            start_new_session=True,
            **identity,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            _, stderr = process.communicate()
            return {
                "process_status": "timeout",
                "stdout": "",
                "stderr": f"{stderr}Execution timed out after {timeout_seconds} seconds\n"[-max_output_characters:],
            }
        return {
            "process_status": "completed",
            "exit_code": process.returncode,
            "stdout": stdout[:max_output_characters],
            "stdout_truncated": len(stdout) > max_output_characters,
            "stderr": stderr[-max_output_characters:],
        }
