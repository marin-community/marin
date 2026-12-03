# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Retained math_tir rows lower and serve their stateful-Python tool through the rollout path.

The v11 selection rows predate state-carried tool declarations: they pose the
``stateful_python_code_exec`` tool at the task level and carry an empty provider state.
This test drives the worker's own lowering and the Shellbox harness check — the path that
failed in rollout workers after engine startup — so a provider regression fails here first.
The row is a real retained selection row, verbatim.
"""

import asyncio
import json
from pathlib import Path

import pytest

from rolloutengine.harness.shell import ToolContext, _provider_tools
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from skyrl_gym.nemotron_python_tools import NemotronPythonProvider
from skyrl_gym.rollout_specs import shell_harness
from skyrl_train.dataset.tasks import TASK_SPEC_COLUMN, _canonical_task_prompt
from taskcompendium.models import TaskSpec

ROW_PATH = Path(__file__).parent.parent / "fixtures" / "retained_math_tir_row.json"


def retained_row() -> dict:
    return json.loads(ROW_PATH.read_text())

ENVIRONMENT_CONFIGS = {
    "task_spec": {
        "default_harness": "shellbox",
        "harness_by_dataset": {},
        "max_turns_by_dataset": {},
        "task_machine_by_dataset": {},
        "task_machine_by_backend": {
            "local": {
                "backend": "local",
                "cpus": 1,
                "memory_mb": 8192,
                "storage_mb": None,
                "gpus": 0,
                "network": "deny",
                "user": None,
                "startup_timeout": 600,
                "cleanup_timeout": 60,
            }
        },
        "session": {
            "max_turns": 1,
            "max_total_tokens": None,
            "model_turn_timeout": 1800,
            "tool_turn_timeout": 90,
            "total_turn_timeout": 2400,
            "attempt_timeout": 3600,
            "verifier_timeout": 300,
            "cleanup_timeout": 60,
            "command_timeout": 30,
            "shell_tool": {},
        },
    }
}


def lowered_retained_row() -> dict:
    row = {TASK_SPEC_COLUMN: json.dumps(retained_row()), "family": "math_tir"}
    return _canonical_task_prompt(row, 0, environment_configs=ENVIRONMENT_CONFIGS)


def lowered_spec() -> tuple[TaskSpec, dict]:
    lowered = lowered_retained_row()
    spec = TaskRolloutSpec.model_validate_json(lowered[TASK_ROLLOUT_COLUMN])
    return spec.task, spec


def test_a_retained_math_tir_row_validates_as_a_task_spec():
    task = TaskSpec.model_validate(retained_row())
    assert [tool.name for tool in task.interaction_tools] == ["stateful_python_code_exec"]
    requirement = task.environment_requirements.tool_providers["nemotron_agent"]
    assert requirement.action_interface == "nemotron-agent:ns_tools_simple_agent"
    assert requirement.initial_state == {}


def test_a_retained_math_tir_row_lowers_with_a_local_task_machine():
    lowered = lowered_retained_row()
    spec = TaskRolloutSpec.model_validate_json(lowered[TASK_ROLLOUT_COLUMN])
    assert lowered["env_class"] == "taskcompendium"
    assert spec.task_machine is not None and spec.task_machine.backend == "local"


def test_a_retained_math_tir_row_passes_the_harness_check():
    """The check that died in rollout workers after engine startup passes on the CPU."""
    task, spec = lowered_spec()
    harness = shell_harness(spec.harness)
    harness.check(task, spec.limits)


def test_the_provider_serves_the_rows_declared_tool_exactly():
    """The harness requires the provider's derived tool to equal the row's declaration."""
    task, spec = lowered_spec()
    bound = _provider_tools(
        task, None, {"nemotron-agent:ns_tools_simple_agent": NemotronPythonProvider()}
    )
    assert tuple(bound[tool.name].definition for tool in task.interaction_tools) == task.interaction_tools


def test_the_provider_requires_a_machine_for_retained_rows():
    task, spec = lowered_spec()
    requirement = task.environment_requirements.tool_providers["nemotron_agent"]
    with pytest.raises(ValueError, match="requires a task machine"):
        asyncio.run(NemotronPythonProvider().open(ToolContext(None, requirement)))
