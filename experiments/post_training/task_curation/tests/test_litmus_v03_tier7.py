# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import hashlib
import json
from pathlib import Path

import pytest
from rolloutengine.harness.shell import ToolContext
from rolloutengine.harness.synclaw import SynClawProvider
from shellbox.machine import CommandSemantics, ExitReason, NetworkPolicy, ProcessMachine, Result
from taskcompendium.models import (
    AnswerType,
    FileReward,
    GraderMachine,
    ProviderRequirement,
    ScriptGrader,
    Source,
    StatedFormat,
)
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.synclaw import (
    SYNCLAW_ACTION_INTERFACE,
    SYNCLAW_TOOL_NAMES,
    SynClawTaskState,
    synclaw_requirement,
    synclaw_state,
    synclaw_tools,
)

from experiments.post_training.task_curation.datasets.litmus_v03 import convert, golden, sources, tier7_task, v03_row
from experiments.post_training.task_curation.datasets.synclaw import runtime
from experiments.post_training.task_curation.datasets.synclaw.environment import (
    ACTOR_IMAGE,
    DATABASE_SHA256,
    EMOLECULES_RELEASE,
    PROMPT_FINGERPRINT,
    SYNCLAW_REVISION,
    SYNCLAW_VERSION,
)
from experiments.post_training.task_curation.tests.litmus_fixtures import litmus_context


def _tier7_data(**overrides):
    target = "CCO"
    data = {
        "uuid": "0eda31b3a6ea5259a85c49189fb2cbbc",
        "messages": [
            {"role": "system", "content": "You are performing synthesis planning."},
            {"role": "user", "content": f"Target molecule: {target}"},
        ],
        "question_license": "CC-BY-SA-4.0",
        "question_family": "tier7_synclaw",
        "property": "retrosynthesis",
        "method": "agentic",
        "expected_answer": target,
        "answer_type": "string",
        "metadata": {
            "sources": [{"dataset": "synclaw", "dataset_version": SYNCLAW_REVISION}],
            "synclaw": {
                "subset": "steps1to5",
                "prompt_fingerprint": PROMPT_FINGERPRINT,
                "stock": "eMolecules 2026-12-01 and common reagents",
                "synclaw_version": f"v{SYNCLAW_VERSION}",
            },
        },
        "task_config": {
            "target_smiles": target,
            "excluded_tools": ["mces", "similarity"],
            "max_turns": "inf",
            "max_tool_calls": 150,
            "max_tokens": 32768,
            "max_model_len": "inf",
        },
    }
    data.update(overrides)
    return data


def _tier7_row(**overrides):
    return RawRow(
        "row-0",
        Source(dataset="nvidia", revision="pin", row="0", importer_revision="1"),
        _tier7_data(**overrides),
    )


def test_tier7_row_converts_to_offline_synclaw_tool_task():
    task = tier7_task(_tier7_row())
    assert not isinstance(task, ImportRejection)
    assert task.id == "0eda31b3a6ea5259a85c49189fb2cbbc"
    assert task.environment_requirements.command_semantics is CommandSemantics.LINUX_PROCESS
    assert task.environment_requirements.docker_image == ACTOR_IMAGE
    assert task.environment_requirements.network is NetworkPolicy.DENY
    requirement = task.environment_requirements.tool_providers["synclaw"]
    assert requirement.action_interface == SYNCLAW_ACTION_INTERFACE
    state = synclaw_state(requirement)
    assert state.target_smiles == "CCO"
    assert state.excluded_tools == ("mces", "similarity")
    assert state.database_sha256 == DATABASE_SHA256
    assert state.emolecules_release == EMOLECULES_RELEASE
    assert state.implementation_revision == SYNCLAW_REVISION
    assert [tool.name for tool in task.interaction_tools] == [
        "search_building_blocks",
        "search_reaction_templates",
        "simulate_reaction",
        "simulate_reverse_reaction",
        "submit_pathway",
    ]
    assert task.final_tools == ()
    assert task.answer_type == AnswerType.TEXT
    assert isinstance(task.answer_format, StatedFormat)
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    assert task.grader.placement.environment.docker_image == ACTOR_IMAGE
    assert task.grader.placement.environment.network is NetworkPolicy.DENY
    assert task.grader.answer_path is None
    assert isinstance(task.grader.reward, FileReward)
    assert task.grader.reward.files[0].path == "/logs/verifier/reward.json"
    assert [resource.path for resource in task.resources.verifier] == ["synclaw_grade.py", "meta.json"]
    meta = json.loads(base64.b64decode(task.resources.verifier[1].source.content_base64))
    assert meta["target_smiles"] == "CCO"
    assert meta["excluded_tools"] == ["mces", "similarity"]
    assert meta["max_turns"] == "inf"
    assert meta["max_tool_calls"] == 150
    assert task.labels == {"family": "tier7_synclaw", "subset": "steps1to5", "synclaw_version": SYNCLAW_VERSION}


@pytest.mark.parametrize(
    "override",
    [
        {"question_license": "OpenMDW-1.1"},
        {"method": "direct"},
        {"answer_type": "float"},
        {"property": "retrosynthesis-other"},
        {"expected_answer": ""},
        {"messages": [{"role": "user", "content": "Target molecule: CCO"}]},
        {"messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "Target molecule: CCC"}]},
    ],
)
def test_tier7_malformed_rows_are_rejected(override):
    assert isinstance(tier7_task(_tier7_row(**override)), ImportRejection)


@pytest.mark.parametrize(
    "metadata_override",
    [
        {"synclaw_version": "v0.1.0"},
        {"stock": "common reagents only"},
        {"prompt_fingerprint": "000000000000"},
        {"subset": ""},
    ],
)
def test_tier7_version_stock_prompt_and_subset_are_pinned(metadata_override):
    data = _tier7_data()
    data["metadata"]["synclaw"].update(metadata_override)
    row = RawRow("row-0", Source(dataset="nvidia", revision="pin", row="0", importer_revision="1"), data)
    assert isinstance(tier7_task(row), ImportRejection)


@pytest.mark.parametrize(
    "config_override",
    [
        {"excluded_tools": ["submit_pathway"]},
        {"excluded_tools": ["unknown"]},
        {"max_turns": 0},
        {"max_tool_calls": True},
        {"budget_feedback": "yes"},
        {"extra": 1},
        {"target_smiles": ""},
    ],
)
def test_tier7_task_config_is_validated(config_override):
    data = _tier7_data()
    data["task_config"].update(config_override)
    row = RawRow("row-0", Source(dataset="nvidia", revision="pin", row="0", importer_revision="1"), data)
    assert isinstance(tier7_task(row), ImportRejection)


def test_tier7_has_no_golden_control_but_short_answer_keeps_its_oracle():
    task = tier7_task(_tier7_row())
    assert golden(task) is None
    short_answer = _short_answer_row()
    converted = convert(short_answer, litmus_context())
    assert not isinstance(converted, ImportRejection)
    assert golden(converted.task).event.content


def _short_answer_row():
    data = v03_row(
        {
            "uuid": "short",
            "messages": [{"role": "user", "content": "Report the value as [[5.0]]."}],
            "question_license": "OpenMDW-1.1",
            "question_family": "tier1_rdkit",
            "property": "x",
            "method": "direct",
            "expected_answer": 5.0,
            "answer_type": "float",
            "metadata": {"sources": [{"dataset": "chembl"}]},
            "task_config": {
                "output_regex": r"\[\[([-\d.]+)\]\]",
                "match": {"rule": "abs_window", "abs_tol": 0.2},
            },
        }
    )
    return RawRow("short", Source(dataset="nvidia", revision="pin", row="1", importer_revision="1"), data)


def test_v03_source_reads_only_the_train_split():
    source = sources()[0]
    assert source.config.source.files == ("train.jsonl",)
    assert source.config.version == "4"
    assert "retrosynthesis" in source.info.tags
    assert source.config.controls.golden is golden


def test_synclaw_contract_filters_tools_and_validates_state():
    state = SynClawTaskState(
        implementation_revision=SYNCLAW_REVISION,
        synclaw_version=SYNCLAW_VERSION,
        emolecules_release=EMOLECULES_RELEASE,
        database_sha256=DATABASE_SHA256,
        prompt_fingerprint=PROMPT_FINGERPRINT,
        excluded_tools=(),
        target_smiles="CCO",
    )
    requirement = synclaw_requirement(state)
    assert [tool.name for tool in synclaw_tools(requirement)] == list(SYNCLAW_TOOL_NAMES)
    limited = synclaw_requirement(state.model_copy(update={"excluded_tools": ("mces", "similarity")}))
    assert [tool.name for tool in synclaw_tools(limited)] == [
        "search_building_blocks",
        "search_reaction_templates",
        "simulate_reaction",
        "simulate_reverse_reaction",
        "submit_pathway",
    ]
    with pytest.raises(ValueError, match="Unknown SynClaw tools"):
        state.model_copy(update={"excluded_tools": ("nope",)}).model_validate(
            state.model_dump() | {"excluded_tools": ("nope",)}
        )
    with pytest.raises(ValueError, match="Required SynClaw tools"):
        state.model_validate(state.model_dump() | {"excluded_tools": ("submit_pathway",)})
    with pytest.raises(ValueError, match="Unsupported SynClaw interface"):
        synclaw_state(ProviderRequirement(action_interface="fetch-v1", initial_state=state.model_dump(mode="json")))


class FakeOneShotMachine:
    def __init__(self):
        self.commands = []

    async def run(self, command):
        self.commands.append(command)
        request = json.loads(command.stdin)
        assert request["state"]["target_smiles"] == "CCO"
        return Result(0, b'{"valid": true, "count": 1}', b"", False, False, ExitReason.EXITED)


def test_synclaw_provider_dispatches_one_json_request_and_rejects_excluded_tools():

    async def run():
        state = SynClawTaskState(
            implementation_revision=SYNCLAW_REVISION,
            synclaw_version=SYNCLAW_VERSION,
            emolecules_release=EMOLECULES_RELEASE,
            database_sha256=DATABASE_SHA256,
            prompt_fingerprint=PROMPT_FINGERPRINT,
            target_smiles="CCO",
            excluded_tools=("mces",),
        )
        requirement = synclaw_requirement(state)
        provider = SynClawProvider(command_timeout=30)
        assert [tool.name for tool in provider.tools(requirement)] == [
            "search_building_blocks",
            "similarity",
            "search_reaction_templates",
            "simulate_reaction",
            "simulate_reverse_reaction",
            "submit_pathway",
        ]
        with pytest.raises(ValueError, match="actor machine"):
            await provider.open(ToolContext(None, requirement))
        machine = FakeOneShotMachine()
        session = await provider.open(ToolContext(machine, requirement))
        result = json.loads((await session.call("search_building_blocks", {"query": "CCO"})).content)
        assert result == {"valid": True, "count": 1}
        assert len(machine.commands) == 1
        assert machine.commands[0].argv == ("python3", "-m", "synclaw_runtime.tool")
        rejected = json.loads((await session.call("mces", {"smiles_a": "CCO", "smiles_b": "CCO"})).content)
        assert rejected["error"] == "tool_not_available"
        assert len(machine.commands) == 1
        await session.close()

    asyncio.run(run())


def test_synclaw_provider_reuses_one_persistent_process_and_reads_framed_lines():

    class FakeSession:
        def __init__(self):
            self.responses = [
                [b'{"valid": true, "count": 1}\n'],
                [b'{"valid": true, "cou', b'nt": 2}\n'],
            ]
            self.chunks = []
            self.requests = []
            self.closed = False

        @property
        def stderr(self):
            return b""

        async def write(self, data):
            self.requests.append(json.loads(data))
            self.chunks = list(self.responses.pop(0))

        async def read(self, max_bytes):
            if not self.chunks:
                return b""
            return self.chunks.pop(0)[:max_bytes]

        async def wait(self):
            return 0

        async def close(self):
            self.closed = True

    class FakeProcessMachine(ProcessMachine):
        def __init__(self):
            self.session = FakeSession()
            self.opened = 0

        async def open_process(self, command):
            self.opened += 1
            assert command.argv == ("python3", "-u", "-m", "synclaw_runtime.tool")
            return self.session

        async def run(self, command):
            raise AssertionError("persistent sessions should not use one-shot run")

        async def upload(self, source, target):
            raise AssertionError

        async def download(self, source, target):
            raise AssertionError

        async def close(self):
            await self.session.close()

    async def run():
        state = SynClawTaskState(
            implementation_revision=SYNCLAW_REVISION,
            synclaw_version=SYNCLAW_VERSION,
            emolecules_release=EMOLECULES_RELEASE,
            database_sha256=DATABASE_SHA256,
            prompt_fingerprint=PROMPT_FINGERPRINT,
            target_smiles="CCO",
        )
        requirement = synclaw_requirement(state)
        machine = FakeProcessMachine()
        session = await SynClawProvider(command_timeout=30).open(ToolContext(machine, requirement))
        first = json.loads((await session.call("search_building_blocks", {"query": "CCO"})).content)
        second = json.loads((await session.call("similarity", {"smiles_a": "CCO", "smiles_b": "CCO"})).content)
        assert first == {"valid": True, "count": 1}
        assert second == {"valid": True, "count": 2}
        assert machine.opened == 1
        assert len(machine.session.requests) == 2
        assert machine.session.requests[0]["state"]["target_smiles"] == "CCO"
        await session.close()
        assert machine.session.closed

    asyncio.run(run())


def test_runtime_context_layers_state_and_dockerfile(tmp_path: Path):
    checkout = tmp_path / "checkout"
    (checkout / "src").mkdir(parents=True)
    (checkout / "src" / "x").write_text("x")
    database = tmp_path / "synclaw.sqlite"
    database.write_bytes(b"database")
    digest = hashlib.sha256(b"database").hexdigest()
    lock = tmp_path / "requirements.lock"
    lock.write_text("rdkit==2026.3.2\n")
    context = runtime.prepare_context(
        tmp_path / "work",
        synclaw_checkout=checkout,
        database=database,
        requirements_lock=lock,
        state=runtime.pinned_state(digest),
    )
    assert (context.directory / "Dockerfile").read_text() == runtime.RUNTIME_DOCKERFILE.read_text()
    assert json.loads((context.directory / "state.json").read_text())["database_sha256"] == digest
    assert (context.directory / "image_runtime" / "tool.py").is_file()
    assert (context.directory / "synclaw.sqlite").read_bytes() == b"database"
    runtime.verify_state_file(context.directory / "state.json", context.state)
    with pytest.raises(ValueError, match="SHA-256"):
        runtime.prepare_context(
            tmp_path / "bad",
            synclaw_checkout=checkout,
            database=database,
            requirements_lock=lock,
            state=runtime.pinned_state("0" * 64),
        )
