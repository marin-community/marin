# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the RL gate's native configuration command in one long-lived process during tests.

``rl_gate._native_config`` starts a fresh SkyRL CPU interpreter for every composition,
and much of each call is interpreter start-up and native imports. This worker runs the
same module with the same arguments and environment in one SkyRL interpreter and
returns its stdout, stderr and exit status, so ``rl_gate._native_config`` still reads
the progress file and maps failures. Modules and global state persist between calls;
``test_reused_native_composer_matches_fresh_process`` compares the two paths.
"""

import json
import select
import subprocess
from collections.abc import Callable, Mapping

from marin.rl.skyrl import skyrl_cpu_environment

from experiments.post_training import rl_gate as gate

_WORKER_PROGRAM = """
import contextlib, io, json, os, runpy, sys, traceback
for line in sys.stdin:
    request = json.loads(line)
    os.environ.clear()
    os.environ.update(request["env"])
    sys.argv = [request["module"], *request["args"]]
    stdout, stderr = io.StringIO(), io.StringIO()
    returncode = 0
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            runpy.run_module(request["module"], run_name="__main__", alter_sys=True)
    except SystemExit as exit:
        if exit.code not in (None, 0):
            returncode = exit.code if isinstance(exit.code, int) else 1
            if not isinstance(exit.code, int):
                stderr.write(str(exit.code) + "\\n")
    except BaseException:
        returncode = 1
        stderr.write(traceback.format_exc())
    reply = {"returncode": returncode, "stdout": stdout.getvalue(), "stderr": stderr.getvalue()}
    sys.__stdout__.write(json.dumps(reply) + "\\n")
    sys.__stdout__.flush()
"""


class NativeComposer:
    """Serve ``rl_gate.run_skyrl_cpu`` calls for the native configuration module from one process.

    Each call replaces the worker's ``os.environ`` with the environment a fresh process
    would get. The adapter calls a supplied ``on_poll`` once after waiting for the reply.
    Other commands run in a fresh subprocess.
    """

    def __init__(self):
        self._run_skyrl_cpu = gate.run_skyrl_cpu
        self._process: subprocess.Popen[str] | None = None
        self._interpreter: str | None = None

    def run_skyrl_cpu(
        self,
        command: list[str],
        *,
        env_vars: Mapping[str, str] | None = None,
        timeout: float | None = None,
        on_poll: Callable[[], None] | None = None,
        **kwargs,
    ) -> subprocess.CompletedProcess[str]:
        interpreter, *options = command[:4]
        if options != ["-I", "-m", gate._NATIVE_CONFIG_MODULE] or kwargs:
            return self._run_skyrl_cpu(command, env_vars=env_vars, timeout=timeout, on_poll=on_poll, **kwargs)
        process = self._worker(interpreter)
        assert process.stdin is not None and process.stdout is not None
        request = {"module": gate._NATIVE_CONFIG_MODULE, "args": command[4:], "env": skyrl_cpu_environment(env_vars)}
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        ready, _, _ = select.select([process.stdout], [], [], timeout)
        if on_poll is not None:
            on_poll()
        if not ready:
            self.close()
            raise subprocess.TimeoutExpired(command, timeout)
        line = process.stdout.readline()
        if not line:
            self.close()
            return subprocess.CompletedProcess(command, 1, "", "native composer worker exited\n")
        reply = json.loads(line)
        return subprocess.CompletedProcess(command, reply["returncode"], reply["stdout"], reply["stderr"])

    def _worker(self, interpreter: str) -> subprocess.Popen[str]:
        if self._process is None or self._process.poll() is not None or interpreter != self._interpreter:
            self.close()
            self._interpreter = interpreter
            self._process = subprocess.Popen(
                [interpreter, "-I", "-c", _WORKER_PROGRAM],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=skyrl_cpu_environment(None),
                text=True,
            )
        return self._process

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            self._process = None
