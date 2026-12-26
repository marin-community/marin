# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.spec import ExactSpec

from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.shell import ShellToolConfig, resolve_shell_tool, shell_tool_description

SHELL_TASK = TaskSpec(
    id="shell-probe",
    context=ConversationInput(events=(TextMessage(role="user", content="Write 12 to /workspace/answer."),)),
    environment_requirements=EnvironmentRequirements(capabilities=("shell",)),
    answer_type=AnswerType.TEXT,
    answer_format=PlainText(),
    grader=verifyit_package(ExactSpec(expected=("12",))).grader,
    source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
)


def test_harness_shell_tool_states_the_command_limit():
    tool = resolve_shell_tool(SHELL_TASK, ShellToolConfig(), command_timeout=30.0)
    assert tool is not None
    assert "stopped after 30 seconds," in tool.definition.description


def test_harness_shell_tool_without_a_limit_states_none():
    tool = resolve_shell_tool(SHELL_TASK, ShellToolConfig())
    assert tool is not None
    assert tool.definition.description == "Run a Bash command in the task workspace. Files persist between commands."


@pytest.mark.parametrize(("timeout", "text"), [(30, "30 seconds"), (2.5, "2.5 seconds"), (120.0, "120 seconds")])
def test_shell_tool_description_formats_the_limit(timeout, text):
    assert f"stopped after {text}," in shell_tool_description(timeout)
