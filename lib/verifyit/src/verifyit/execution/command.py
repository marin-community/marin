# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Command execution and process-group cleanup."""

import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

KILL_GRACE = 5.0


@dataclass(frozen=True)
class Completed:
    """One finished command. ``stdout``/``stderr`` are decoded with replacement, never raising."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


def _supports_process_groups() -> bool:
    return hasattr(os, "setsid") and hasattr(os, "killpg")


def _resolved_argv(argv: Sequence[str], env: Mapping[str, str] | None) -> list[str]:
    args = list(argv)
    if sys.platform == "wasi" and args and "/" not in args[0]:
        path = env.get("PATH") if env is not None else os.environ.get("PATH")
        resolved = shutil.which(args[0], path=path)
        if resolved is not None:
            args[0] = resolved
    return args


def run_command(
    argv: Sequence[str],
    cwd: Path,
    timeout: float,
    stdin_text: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Completed:
    """Run ``argv`` in ``cwd``, capturing output. A timeout kills the whole process group when supported.

    Raises ``FileNotFoundError`` when the program does not exist; callers decide whether that is the
    agent's fault or the image's.
    """
    use_process_groups = _supports_process_groups()
    merged_env = {**os.environ, **env} if env else None
    proc = subprocess.Popen(
        _resolved_argv(argv, merged_env),
        cwd=str(cwd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=use_process_groups,
        env=merged_env,
    )
    with proc:
        try:
            stdout, stderr = proc.communicate(stdin_text or "", timeout=timeout)
            return Completed(proc.returncode, stdout, stderr, timed_out=False)
        except subprocess.TimeoutExpired:
            _kill_group(proc, use_process_groups=use_process_groups)
            try:
                stdout, stderr = proc.communicate(timeout=KILL_GRACE)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
            return Completed(proc.returncode, stdout, stderr, timed_out=True)
        finally:
            _kill_group(proc, use_process_groups=use_process_groups)


def _kill_group(proc: subprocess.Popen, *, use_process_groups: bool = True) -> None:
    if not use_process_groups:
        proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()
