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

from rolloutengine.harness.openresearcher import (
    OPENRESEARCHER_COMMAND_TIMEOUT,
    OpenResearcherProvider,
)
from rolloutengine.harness.providers import default_tool_providers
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


def echo_producer(*, document_fixture: Path | None = None) -> str:
    """A producer that echoes the request it read, or writes a document fixture to a requested path."""
    source = [
        "import json, os, sys",
        "from pathlib import Path",
        "request = json.load(sys.stdin)",
        "assert request['state'] == json.loads(os.environ['PINNED_STATE'])",
    ]
    if document_fixture is None:
        source.append("json.dump({'request': request}, sys.stdout, ensure_ascii=False)")
    else:
        source += [
            "assert request['name'] == 'get_document'",
            f"sys.stdout.buffer.write(Path({str(document_fixture)!r}).read_bytes())",
        ]
    return "\n".join(source) + "\n"


@pytest.fixture
def document_fixture(tmp_path, monkeypatch):
    path = tmp_path / "document.json"
    monkeypatch.setenv("PINNED_STATE", json.dumps(PINNED_STATE))
    return path


@pytest.mark.asyncio
async def test_search_returns_the_producer_observation_and_its_requested_state(tmp_path, monkeypatch):
    monkeypatch.setenv("PINNED_STATE", json.dumps(PINNED_STATE))
    machine = fixture_machine(tmp_path, echo_producer())
    session = await OpenResearcherProvider(command_timeout=30).open(ToolContext(machine, research_requirement()))
    result = json.loads((await session.call("search", {"query": "intimal hyperplasia"})).content)
    assert result["request"] == {
        "name": "search",
        "arguments": {"query": "intimal hyperplasia"},
        "state": PINNED_STATE,
    }


@pytest.mark.asyncio
async def test_an_undeclared_tool_or_argument_shape_never_runs_the_producer(tmp_path, document_fixture):
    machine = fixture_machine(tmp_path, echo_producer(document_fixture=document_fixture))
    session = await OpenResearcherProvider(command_timeout=30).open(ToolContext(machine, research_requirement()))
    assert json.loads((await session.call("browse", {"url": "https://example.com"})).content)["error"]
    assert json.loads((await session.call("search", {"query": "q", "docid": "1"})).content)["error"]
    assert json.loads((await session.call("search", {"query": 7})).content)["error"]
    assert machine.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize("repetitions", [1, 900_000], ids=["normal", "over-16MiB"])
async def test_a_document_larger_than_the_capture_limit_arrives_complete(tmp_path, document_fixture, repetitions):
    text = "Cedar evidence with café.\n" * repetitions
    document_fixture.write_bytes(json.dumps({"docid": "fixture", "text": text}, ensure_ascii=False).encode())
    machine = fixture_machine(tmp_path, echo_producer(document_fixture=document_fixture))
    session = await OpenResearcherProvider(command_timeout=30).open(ToolContext(machine, research_requirement()))
    result = json.loads((await session.call("get_document", {"docid": "fixture"})).content)
    assert result["docid"] == "fixture"
    assert hashlib.sha256(result["text"].encode()).digest() == hashlib.sha256(text.encode()).digest()
    assert len(result["text"].encode()) == len(text.encode())
    assert machine.downloads and all(not path.exists() for path in machine.downloads)


@pytest.mark.asyncio
async def test_a_malformed_document_aborts_and_removes_the_machines_copy(tmp_path, document_fixture):
    document_fixture.write_bytes(b'{"text":')
    machine = fixture_machine(tmp_path, echo_producer(document_fixture=document_fixture))
    session = await OpenResearcherProvider(command_timeout=30).open(ToolContext(machine, research_requirement()))
    with pytest.raises(json.JSONDecodeError):
        await session.call("get_document", {"docid": "fixture"})
    assert machine.downloads and all(not path.exists() for path in machine.downloads)


@pytest.mark.asyncio
async def test_the_provider_requires_the_declared_actor_machine():
    with pytest.raises(ValueError, match="actor machine"):
        await OpenResearcherProvider(command_timeout=30).open(ToolContext(None, research_requirement()))


def test_the_provider_rejects_a_foreign_action_interface():
    requirement = ProviderRequirement(action_interface="fetch-v1", initial_state=PINNED_STATE)
    with pytest.raises(ValueError, match="Unsupported OpenResearcher interface"):
        OpenResearcherProvider(command_timeout=None).tools(requirement)


class TimedOutMachine:
    """Return a timed-out result for every retrieval producer and succeed for the document cleanup."""

    async def run(self, command: Command) -> Result:
        if command.argv[:1] == ("rm",):
            return Result(0, b"", b"", False, False, ExitReason.EXITED)
        return Result(None, b"", b"detailed failure", False, False, ExitReason.TIMED_OUT)

    async def upload(self, source: Path, target: str) -> None:
        raise AssertionError("upload should not run")

    async def download(self, source: str, target: Path) -> None:
        raise AssertionError("download should not run")


@pytest.mark.asyncio
async def test_a_timed_out_retrieval_returns_a_tool_error_observation():
    machine = TimedOutMachine()
    session = await OpenResearcherProvider(command_timeout=7).open(ToolContext(machine, research_requirement()))
    for name, arguments in (("search", {"query": "q"}), ("get_document", {"docid": "doc"})):
        observation = json.loads((await session.call(name, arguments)).content)
        assert observation["reason"] == "timed_out"
        assert observation["timeout"] == 7
        assert "7 seconds" in observation["error"]
        assert "detailed failure" in observation["stderr"]


def test_default_tool_providers_bound_the_offline_retrieval_timeout():
    provider = default_tool_providers()[OPENRESEARCHER_ACTION_INTERFACE]
    assert provider.command_timeout == OPENRESEARCHER_COMMAND_TIMEOUT == 120.0
