# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run Pi in a private worker process. Only Shellbox commands touch the task filesystem."""

import asyncio
import base64
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from shellbox.http_service import MAX_BODY, HttpRequest
from shellbox.machine import Command, Machine

from rolloutengine.agents.model_relay import ModelRelay, PromptTokenizer
from rolloutengine.agents.pi.agent import (
    API_KEY,
    API_KEY_ENV,
    PROVIDER,
    RELAY_PORT,
    PiOptions,
    task_instruction,
)
from rolloutengine.harness.core import HarnessContext
from rolloutengine.harness.external import AgentCompletion, AgentHarness, LengthStopPolicy, ReplyMatch

WORKER = Path(__file__).with_name("worker.mjs")
API_BASE = "http://relay.invalid/v1"


async def _request(machine: Machine, relay: ModelRelay, request: dict[str, Any]) -> dict[str, Any]:
    if "path" in request:
        response = await relay.handle(HttpRequest("POST", request["path"], request["body"].encode()))
        return {"status": response.status, "type": response.content_type, "body": response.body.decode()}

    result = await machine.run(
        Command(tuple(request["argv"]), stdin=request.get("input", "").encode(), timeout=request.get("timeout"))
    )
    if result.stdout_truncated or result.stderr_truncated:
        return {"error": "Shellbox output exceeded the command limit"}
    return {
        "exitCode": result.exit_code,
        "output": base64.b64encode(result.stdout + result.stderr).decode(),
    }


def _pi_package(options: PiOptions) -> Path:
    executable = shutil.which("pi")
    if not executable:
        raise FileNotFoundError("Install Pi on the worker and add it to PATH")
    package = Path(executable).resolve().parents[2]
    if package.parent.name != "@earendil-works" or package.name != "pi-coding-agent":
        raise ValueError("Expected npm-installed @earendil-works/pi-coding-agent")
    version = json.loads((package / "package.json").read_text())["version"]
    if options.version and version != options.version:
        raise ValueError(f"Expected Pi {options.version}, found {version}")
    return package


async def _setup(machine: Machine, options: PiOptions, instruction: str, directory: Path) -> bytes:
    pwd = await machine.run(Command(("pwd",)))
    if pwd.exit_code != 0:
        raise RuntimeError(f"Pi could not determine the guest workdir: {pwd.stderr!r}")
    # Stop Pi project discovery at the private working directory.
    (directory / ".git").mkdir()
    providers = options.provider_document()
    providers["providers"][PROVIDER]["baseUrl"] = API_BASE
    (directory / "models.json").write_text(json.dumps(providers))
    (directory / "budget.mjs").write_text(options.context_budget_extension(API_BASE))
    config = {
        "apiBase": API_BASE,
        "cwd": pwd.stdout.decode().removesuffix("\n"),
        "instruction": instruction,
        "model": options.model,
        "provider": PROVIDER,
        "thinking": options.thinking,
        "settings": options.settings_document(),
    }
    return json.dumps(config).encode() + b"\n"


async def _start_worker(package: Path, directory: Path) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        "node",
        "--permission",
        f"--allow-fs-read={package.parent.parent}",
        f"--allow-fs-read={directory}",
        f"--allow-fs-read={WORKER}",
        f"--allow-fs-write={directory}",
        str(WORKER),
        str(package / "dist/index.js"),
        cwd=directory,
        env={"PATH": os.environ["PATH"], "HOME": str(directory), "TMPDIR": str(directory), API_KEY_ENV: API_KEY},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=2 * MAX_BODY,
    )


async def _session(context: HarnessContext, relay: ModelRelay, options: PiOptions, directory: Path) -> None:
    machine = context.machine
    if machine is None:
        raise ValueError("Pi requires a task machine")
    async with asyncio.timeout(options.setup_timeout) as deadline:
        package = _pi_package(options)
        config = await _setup(machine, options, task_instruction(context.task), directory)
        process = await _start_worker(package, directory)
        try:
            assert process.stdin and process.stdout
            process.stdin.write(config)
            if await process.stdout.readline() != b"ready\n":
                raise RuntimeError("Pi failed to initialize")
            deadline.reschedule(None)
            if options.setup_timeout is not None:
                context.begin_turn_budget()
            while line := await process.stdout.readline():
                response = await _request(machine, relay, json.loads(line))
                process.stdin.write(json.dumps(response).encode() + b"\n")
                await process.stdin.drain()
            status = await process.wait()
            if relay.upstream_failure:
                raise relay.upstream_failure
            if status:
                raise RuntimeError(f"Pi worker exited with status {status}")
        finally:
            if process.returncode is None:
                process.kill()
            await process.wait()


def worker_pi_harness(options: PiOptions, tokenize: PromptTokenizer) -> AgentHarness:
    """Use worker-installed Pi for a task with a Shellbox machine and no MCP servers."""

    if options.mcp_excluded_tools or options.relay_port != RELAY_PORT:
        raise ValueError("MCP and TCP relay options require in-machine Pi")

    async def run(context: HarnessContext, complete: AgentCompletion) -> None:
        with TemporaryDirectory(prefix="pi-worker-") as directory:
            await _session(context, ModelRelay(complete, tokenize), options, Path(directory))

    return AgentHarness(run, length_stop=LengthStopPolicy.NEW_CONVERSATION, reply_match=ReplyMatch.EXACT)
