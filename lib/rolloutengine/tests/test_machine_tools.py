# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The machine-tool provider serves one declared tool at a time inside the actor machine."""

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from shellbox.machine import Command, ExitReason, Result
from taskcompendium.machine_tools import machine_tool_requirement, machine_tool_state
from taskcompendium.models import FunctionDefinition, ProviderRequirement

from rolloutengine.harness.machine_tools import MachineToolProvider
from rolloutengine.harness.shell import ToolContext

SEARCH = FunctionDefinition(
    name="search",
    description="Search the machine's corpus.",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
        "additionalProperties": False,
    },
)
DOCUMENT = FunctionDefinition(
    name="document",
    description="Return one complete document.",
    parameters={
        "type": "object",
        "properties": {"docid": {"type": "string"}},
        "required": ["docid"],
        "additionalProperties": False,
    },
)
FIXTURE_STATE = {"budget": 3, "pinned": {"revision": "a" * 40}}

TOOL_PROVIDER = MachineToolProvider(command_timeout=30)


class CapturedProcessMachine:
    """Run real fixture entrypoints and emulate the machine's stdout capture boundary."""

    def __init__(self, environment: dict[str, str]):
        self.environment = environment
        self.downloads: list[Path] = []
        self.commands: list[Command] = []

    async def run(self, command: Command) -> Result:
        self.commands.append(command)
        result = await asyncio.to_thread(
            subprocess.run,
            command.argv,
            cwd=command.cwd,
            env={**os.environ, **self.environment, **command.env},
            input=command.stdin,
            capture_output=True,
            timeout=command.timeout,
        )
        limit = command.output_limit_bytes
        return Result(
            result.returncode,
            result.stdout[:limit],
            result.stderr[:limit],
            len(result.stdout) > limit,
            len(result.stderr) > limit,
            ExitReason.EXITED,
        )

    async def upload(self, source: Path, target: str) -> None:
        shutil.copyfile(source, target)

    async def download(self, source: str, target: Path) -> None:
        self.downloads.append(Path(source))
        shutil.copyfile(source, target)


def fixture_machine(tmp_path: Path, producer: str) -> CapturedProcessMachine:
    """A machine whose ``fixture_tools.tool`` module runs ``producer`` source."""
    package = tmp_path / "fixture_tools"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "tool.py").write_text(producer)
    return CapturedProcessMachine({"PYTHONPATH": str(tmp_path)})


def fixture_requirement(**state) -> ProviderRequirement:
    return machine_tool_requirement(
        argv=("python3", "-m", "fixture_tools.tool"),
        tools=(SEARCH, DOCUMENT),
        file_output_tools=("document",),
        state={**FIXTURE_STATE, **state},
    )


def search_producer(captured: Path) -> str:
    """A producer that records the request it read and answers with one search hit."""
    return (
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "request = json.load(sys.stdin)",
                f"Path({str(captured)!r}).write_text(json.dumps(request))",
                "json.dump({'docid': '39012345', 'score': 12.5, 'snippet': 'Intimal hyperplasia narrows the vessel.'}, "
                "sys.stdout, ensure_ascii=False)",
            ]
        )
        + "\n"
    )


def document_producer(document: Path) -> str:
    """A producer that writes the document fixture as one observation."""
    return (
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                f"sys.stdout.buffer.write(Path({str(document)!r}).read_bytes())",
            ]
        )
        + "\n"
    )


def never_run_producer() -> str:
    """A producer that fails the command if the provider reaches the machine at all."""
    return "import sys\nsys.exit('the provider ran an undeclared tool')\n"


@pytest.mark.asyncio
async def test_a_declared_call_sends_the_requirements_state_and_returns_the_observation(tmp_path):
    captured = tmp_path / "request.json"
    machine = fixture_machine(tmp_path, search_producer(captured))
    session = await TOOL_PROVIDER.open(ToolContext(machine, fixture_requirement()))
    result = json.loads((await session.call("search", {"query": "intimal hyperplasia"})).content)
    assert result == {"docid": "39012345", "score": 12.5, "snippet": "Intimal hyperplasia narrows the vessel."}
    assert json.loads(captured.read_text()) == {
        "name": "search",
        "arguments": {"query": "intimal hyperplasia"},
        "state": FIXTURE_STATE,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("browse", {"query": "q"}),
        ("search", {}),
        ("search", {"query": 7}),
        ("search", {"query": "q", "limit": "three"}),
        ("search", {"query": "q", "docid": "1"}),
    ],
    ids=["undeclared-tool", "missing-argument", "mistyped-argument", "mistyped-optional", "undeclared-argument"],
)
async def test_a_call_outside_the_declared_schema_never_runs_the_producer(tmp_path, name, arguments):
    machine = fixture_machine(tmp_path, never_run_producer())
    session = await TOOL_PROVIDER.open(ToolContext(machine, fixture_requirement()))
    assert json.loads((await session.call(name, arguments)).content)["error"]
    assert machine.commands == []


@pytest.mark.asyncio
async def test_a_declared_optional_argument_reaches_the_entrypoint(tmp_path):
    captured = tmp_path / "request.json"
    machine = fixture_machine(tmp_path, search_producer(captured))
    session = await TOOL_PROVIDER.open(ToolContext(machine, fixture_requirement()))
    await session.call("search", {"query": "q", "limit": 2})
    assert json.loads(captured.read_text())["arguments"] == {"query": "q", "limit": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("repetitions", [1, 900_000], ids=["normal", "over-16MiB"])
async def test_a_file_output_observation_larger_than_the_capture_limit_arrives_complete(tmp_path, repetitions):
    document = tmp_path / "document.json"
    text = "Cedar evidence with café.\n" * repetitions
    document.write_bytes(json.dumps({"docid": "fixture", "text": text}, ensure_ascii=False).encode())
    machine = fixture_machine(tmp_path, document_producer(document))
    session = await TOOL_PROVIDER.open(ToolContext(machine, fixture_requirement()))
    result = json.loads((await session.call("document", {"docid": "fixture"})).content)
    assert result["docid"] == "fixture"
    assert hashlib.sha256(result["text"].encode()).digest() == hashlib.sha256(text.encode()).digest()
    assert len(result["text"].encode()) == len(text.encode())
    assert machine.downloads and all(not path.exists() for path in machine.downloads)


@pytest.mark.asyncio
async def test_an_observation_outside_the_file_output_tools_reads_stdout(tmp_path):
    document = tmp_path / "document.json"
    document.write_bytes(json.dumps({"ok": True}).encode())
    machine = fixture_machine(tmp_path, document_producer(document))
    requirement = machine_tool_requirement(
        argv=("python3", "-m", "fixture_tools.tool"), tools=(SEARCH, DOCUMENT), state={}
    )
    session = await TOOL_PROVIDER.open(ToolContext(machine, requirement))
    assert json.loads((await session.call("document", {"docid": "fixture"})).content) == {"ok": True}
    assert machine.downloads == []


@pytest.mark.asyncio
async def test_a_malformed_file_output_aborts_and_removes_the_machines_copy(tmp_path):
    document = tmp_path / "document.json"
    document.write_bytes(b'{"text":')
    machine = fixture_machine(tmp_path, document_producer(document))
    session = await TOOL_PROVIDER.open(ToolContext(machine, fixture_requirement()))
    with pytest.raises(json.JSONDecodeError):
        await session.call("document", {"docid": "fixture"})
    assert machine.downloads and all(not path.exists() for path in machine.downloads)


@pytest.mark.asyncio
async def test_a_failing_entrypoint_raises_instead_of_returning_an_observation(tmp_path):
    machine = fixture_machine(tmp_path, never_run_producer())
    session = await TOOL_PROVIDER.open(ToolContext(machine, fixture_requirement()))
    with pytest.raises(RuntimeError, match="Machine tool failed"):
        await session.call("search", {"query": "q"})


@pytest.mark.asyncio
async def test_the_provider_requires_the_declared_actor_machine(tmp_path):
    with pytest.raises(ValueError, match="actor machine"):
        await TOOL_PROVIDER.open(ToolContext(None, fixture_requirement()))


def test_the_provider_rejects_a_foreign_action_interface():
    requirement = ProviderRequirement(action_interface="fetch-v1", initial_state={})
    with pytest.raises(ValueError, match="Unsupported machine-tool interface"):
        TOOL_PROVIDER.tools(requirement)


def test_a_requirement_round_trips_its_declared_functions():
    requirement = machine_tool_requirement(
        argv=("python3", "-m", "fixture_tools.tool"),
        tools=(SEARCH, DOCUMENT),
        file_output_tools=("document",),
        state=FIXTURE_STATE,
    )
    assert TOOL_PROVIDER.tools(requirement) == (SEARCH, DOCUMENT)
    assert machine_tool_state(requirement).file_output_tools == ("document",)
