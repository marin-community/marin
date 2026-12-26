# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import AsyncMock

import pytest
from rolloutengine.harness.shell import ToolContext
from shellbox.machine import ExitReason, Machine, Result
from skyrl_gym.python_execution import KERNEL_RESTART_NOTICE, PythonKernel
from skyrl_gym.rollout_specs import TOOL_PROVIDERS
from taskcompendium.models import ProviderRequirement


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

        limited = await kernel.execute("print('hello')", timeout=1, output_limit_bytes=len(KERNEL_RESTART_NOTICE) + 2)
        assert limited.stdout == KERNEL_RESTART_NOTICE + b"he"
        assert limited.stdout_truncated

        recovered = await kernel.execute("print('hello')", timeout=1)
        assert recovered.exit_code == 0
        assert recovered.stdout == b"hello\n"
    finally:
        await kernel.close()


@pytest.mark.asyncio
async def test_nemotron_python_tool_returns_task_machine_output():
    machine = AsyncMock(spec=Machine)
    command_ok = Result(0, b"", b"", False, False, ExitReason.EXITED)
    tool_output = json.dumps(
        {
            "exit_code": 0,
            "stdout": "42\n",
            "stderr": "",
            "stdout_truncated": False,
            "stderr_truncated": False,
            "reason": "exited",
        }
    ).encode()
    machine.run.side_effect = [command_ok, Result(0, tool_output, b"", False, False, ExitReason.EXITED), command_ok]
    requirement = ProviderRequirement(action_interface="nemotron-agent:ns_tools_simple_agent", initial_state={})
    provider = TOOL_PROVIDERS[requirement.action_interface]
    (tool,) = provider.tools(requirement)
    session = await provider.open(ToolContext(machine, requirement))
    try:
        result = await session.call(tool.name, {"code": "print(6 * 7)"})
        assert result.content == "42"
        assert not result.done
        payload = json.loads(machine.run.await_args.args[0].stdin)
        assert payload["code"] == "print(6 * 7)"
    finally:
        await session.close()
