# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The offline retrieval provider serves one request at a time inside the actor machine."""

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from shellbox.machine import Command, ExitReason, Result
from taskcompendium.models import ProviderRequirement
from taskcompendium.openresearcher import OPENRESEARCHER_ACTION_INTERFACE, OpenResearcherState

from rolloutengine.harness.openresearcher import OpenResearcherProvider
from rolloutengine.harness.shell import ToolContext

PINNED_STATE = {
    "implementation_revision": "036cceab31e06844720488fd29e504d479777f05",
    "corpus_revision": "8367703babe6e080899a48782f365c284c32b668",
    "index_manifest_sha256": "c" * 64,
    "tokenizer_revision": "d" * 40,
    "top_k": 5,
    "snippet_max_tokens": 512,
    "include_get_document": True,
}


class CapturedProcessMachine:
    """Run real fixture producers and emulate the machine's stdout capture boundary."""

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


def fixture_machine(root: Path, producer: str) -> CapturedProcessMachine:
    """A machine whose ``openresearcher.tool`` module runs ``producer`` source instead of Pyserini."""
    package = root / "openresearcher"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "tool.py").write_text(producer)
    return CapturedProcessMachine({"PYTHONPATH": str(root)})


def research_requirement(**overrides) -> ProviderRequirement:
    state = OpenResearcherState(**{**PINNED_STATE, **overrides})
    return ProviderRequirement(
        action_interface=OPENRESEARCHER_ACTION_INTERFACE, initial_state=state.model_dump(mode="json")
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
async def test_search_sends_the_pinned_request_and_returns_the_observation(tmp_path):
    captured = tmp_path / "request.json"
    machine = fixture_machine(tmp_path, search_producer(captured))
    session = await OpenResearcherProvider(command_timeout=30).open(ToolContext(machine, research_requirement()))
    result = json.loads((await session.call("search", {"query": "intimal hyperplasia"})).content)
    assert result == {"docid": "39012345", "score": 12.5, "snippet": "Intimal hyperplasia narrows the vessel."}
    assert json.loads(captured.read_text()) == {
        "name": "search",
        "arguments": {"query": "intimal hyperplasia"},
        "state": PINNED_STATE,
    }


@pytest.mark.asyncio
async def test_an_undeclared_tool_or_argument_shape_never_runs_the_producer(tmp_path):
    machine = fixture_machine(tmp_path, never_run_producer())
    session = await OpenResearcherProvider(command_timeout=30).open(ToolContext(machine, research_requirement()))
    assert json.loads((await session.call("browse", {"url": "https://example.com"})).content)["error"]
    assert json.loads((await session.call("search", {"query": "q", "docid": "1"})).content)["error"]
    assert json.loads((await session.call("search", {"query": 7})).content)["error"]
    assert machine.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize("repetitions", [1, 900_000], ids=["normal", "over-16MiB"])
async def test_a_document_larger_than_the_capture_limit_arrives_complete(tmp_path, repetitions):
    document = tmp_path / "document.json"
    text = "Cedar evidence with café.\n" * repetitions
    document.write_bytes(json.dumps({"docid": "fixture", "text": text}, ensure_ascii=False).encode())
    machine = fixture_machine(tmp_path, document_producer(document))
    session = await OpenResearcherProvider(command_timeout=30).open(ToolContext(machine, research_requirement()))
    result = json.loads((await session.call("get_document", {"docid": "fixture"})).content)
    assert result["docid"] == "fixture"
    assert hashlib.sha256(result["text"].encode()).digest() == hashlib.sha256(text.encode()).digest()
    assert len(result["text"].encode()) == len(text.encode())
    assert machine.downloads and all(not path.exists() for path in machine.downloads)


@pytest.mark.asyncio
async def test_a_malformed_document_aborts_and_removes_the_machines_copy(tmp_path):
    document = tmp_path / "document.json"
    document.write_bytes(b'{"text":')
    machine = fixture_machine(tmp_path, document_producer(document))
    session = await OpenResearcherProvider(command_timeout=30).open(ToolContext(machine, research_requirement()))
    with pytest.raises(json.JSONDecodeError):
        await session.call("get_document", {"docid": "fixture"})
    assert machine.downloads and all(not path.exists() for path in machine.downloads)


@pytest.mark.asyncio
async def test_the_provider_requires_the_declared_actor_machine(tmp_path):
    with pytest.raises(ValueError, match="actor machine"):
        await OpenResearcherProvider(command_timeout=30).open(ToolContext(None, research_requirement()))


def test_the_provider_rejects_a_foreign_action_interface():
    requirement = ProviderRequirement(action_interface="fetch-v1", initial_state=PINNED_STATE)
    with pytest.raises(ValueError, match="Unsupported OpenResearcher interface"):
        OpenResearcherProvider(command_timeout=None).tools(requirement)
