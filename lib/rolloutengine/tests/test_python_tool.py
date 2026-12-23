# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for StatefulPythonToolProvider (nemotron-agent:ns_tools_simple_agent)."""

import pytest
from taskcompendium.models import (
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    ProviderRequirement,
    Source,
    TaskSpec,
    TextMessage,
)

from rolloutengine.harness.python_tool import (
    STATEFUL_PYTHON_DEFINITION,
    STATEFUL_PYTHON_INTERFACE,
    STATEFUL_PYTHON_TOOL_NAME,
    StatefulPythonToolProvider,
)
from rolloutengine.harness.shell import ShellHarness, ToolContext
from rolloutengine.test_support import rollout_limits


@pytest.mark.asyncio
async def test_stateful_python_provider_persists_state_across_cells():
    provider = StatefulPythonToolProvider(cell_timeout=5.0)
    requirement = ProviderRequirement(action_interface=STATEFUL_PYTHON_INTERFACE, initial_state={})
    task = TaskSpec(
        id="math-tir-fixture",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Compute 6 * 7."),)),
        interaction_tools=(STATEFUL_PYTHON_DEFINITION,),
        environment_requirements=EnvironmentRequirements(tool_providers={"nemotron_agent": requirement}),
        answer_type=AnswerType.TEXT,
        answer_format=Boxed(),
        grader=NoGrader(reason="fixture"),
    )
    harness = ShellHarness(command_timeout=None, tools={STATEFUL_PYTHON_INTERFACE: provider})
    harness.check(task, rollout_limits())

    session = await provider.open(ToolContext(machine=None, requirement=requirement))
    try:
        r1 = await session.call(STATEFUL_PYTHON_TOOL_NAME, {"code": "x = 6 * 7"})
        assert r1.content == "(no output)"
        r2 = await session.call(STATEFUL_PYTHON_TOOL_NAME, {"code": "print(x)"})
        assert r2.content == "42"
    finally:
        await session.close()
