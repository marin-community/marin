# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import AsyncMock

import pytest
from shellbox.machine import ExitReason, Machine, Result
from skyrl_gym.python_execution import PythonKernel


@pytest.mark.asyncio
async def test_python_executes_the_next_call_after_a_kernel_timeout():
    machine = AsyncMock(spec=Machine)
    command_ok = Result(0, b"", b"", False, False, ExitReason.EXITED)
    timed_out = Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
    response = json.dumps(
        {
            "exit_code": 0,
            "stdout": "hello\n",
            "stderr": "",
            "stdout_truncated": False,
            "stderr_truncated": False,
            "reason": "exited",
        }
    ).encode()
    completed_call = Result(0, response, b"", False, False, ExitReason.EXITED)
    machine.run.side_effect = [
        command_ok,  # initial start
        timed_out,
        command_ok,  # cleanup
        command_ok,  # restart
        completed_call,
        completed_call,
        command_ok,  # final cleanup
    ]
    kernel = PythonKernel(machine)

    await kernel.start()
    try:
        failed = await kernel.execute("while True: pass", timeout=1)
        assert failed.reason is ExitReason.TIMED_OUT

        recovered = await kernel.execute("print('hello')", timeout=1)
        assert recovered.exit_code == 0
        assert b"state was lost" in recovered.stdout.lower()
        assert recovered.stdout.endswith(b"hello\n")
        assert (await kernel.execute("print('hello')", timeout=1)).stdout == b"hello\n"
    finally:
        await kernel.close()
