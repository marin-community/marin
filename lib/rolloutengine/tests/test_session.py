# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The session contract between a source row, its private inputs, and a rollout specification."""

import json

from taskcompendium.fetch import FETCH_ACTION_INTERFACE
from taskcompendium.models import NoGrader, Source

from rolloutengine.harness.shell import (
    SHELLBOX_HARNESS,
    ShellHarnessSettings,
    is_shell_harness,
    shell_harness,
)
from rolloutengine.models import TaskRolloutSpec
from rolloutengine.session import rollout_spec, session_parameters, source_task

SESSION = {
    "task_session": SHELLBOX_HARNESS,
    "command_timeout": 30.0,
    "max_turns": 2,
    "model_turn_timeout": None,
    "tool_turn_timeout": 60.0,
    "total_turn_timeout": None,
    "attempt_timeout": None,
    "verifier_timeout": None,
    "cleanup_timeout": 30.0,
    "max_total_tokens": None,
    "repeat_stall_copies": None,
    "shell_tool": {"name": "shell", "command_parameter": "command"},
}


def _task(extras=None, config=None):
    return source_task(
        [{"role": "user", "content": "count the cats"}],
        {"n": 3} if extras is None else extras,
        {"max_turns": 2} if config is None else config,
        Source(dataset="canary", revision="sha256:" + "0" * 64, row="7", importer_revision="test"),
    )


def test_source_task_hides_session_inputs_in_the_grader_contract_and_config_resource():
    task = _task()

    assert isinstance(task.grader, NoGrader)
    assert [resource.path for resource in task.resources.verifier] == ["config.json"]
    assert session_parameters(task).model_dump() == {"extras": {"n": 3}, "config": {"max_turns": 2}}
    assert task.id == "canary:7"
    assert task.context.events[-1].content == "count the cats"


def test_rollout_spec_encodes_shellbox_settings_in_the_harness_and_keeps_limits():
    task = _task()

    spec = rollout_spec(task, SESSION)

    assert spec.harness == SHELLBOX_HARNESS + ":" + json.dumps(
        ShellHarnessSettings(
            command_timeout=30.0, shell_tool={"name": "shell", "command_parameter": "command"}
        ).model_dump(),
        sort_keys=True,
        separators=(",", ":"),
    )
    assert spec.limits.max_turns == 2
    assert spec.limits.tool_turn_timeout == 60.0


def test_shell_harness_restores_the_encoded_settings_and_serves_the_fetch_tool():
    spec = rollout_spec(_task(), SESSION)

    harness = shell_harness(spec.harness)

    assert is_shell_harness(spec.harness)
    assert harness.command_timeout == 30.0
    assert harness.shell_tool.command_parameter == "command"
    assert set(harness.tools) == {FETCH_ACTION_INTERFACE}


def test_non_shellbox_sessions_keep_their_harness_name():
    spec = rollout_spec(_task(), {**SESSION, "task_session": "pi"})

    assert spec.harness == "pi"
    assert not is_shell_harness(spec.harness)


def test_rollout_spec_round_trips_through_its_artifact():
    spec = rollout_spec(_task(), SESSION)

    restored = TaskRolloutSpec.from_artifact(spec.model_dump_json())

    assert restored == spec
