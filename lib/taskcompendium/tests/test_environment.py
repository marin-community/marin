# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Environment values passed to task and verifier machines."""

import os
import subprocess

import pytest
from shellbox.machine import HostImage, MachineSpec

from taskcompendium.models import EnvironmentRequirements
from taskcompendium.runtime.environment import resolve_env_vars, setup_commands


def _setup_command(script: str, *, timeout: float):
    (command,) = setup_commands(
        EnvironmentRequirements(setup_commands=(script,)), MachineSpec(HostImage()), timeout=timeout
    )
    return command


@pytest.mark.parametrize("pipeline,exit_code", [("printf ready | cat", 0), ("false | true", 1)])
def test_setup_scripts_preserve_bash_pipefail(tmp_path, pipeline, exit_code):
    command = _setup_command(f"set -euo pipefail\n{pipeline}\nprintf done > completed", timeout=5)
    result = subprocess.run(command.argv, cwd=tmp_path, capture_output=True, timeout=command.timeout)
    assert result.returncode == exit_code
    assert (tmp_path / "completed").exists() == (exit_code == 0)


def test_setup_without_bash_names_the_missing_requirement(tmp_path):
    command = _setup_command("touch completed", timeout=5)
    result = subprocess.run(
        command.argv,
        executable="/bin/sh",
        cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path)},
        capture_output=True,
        timeout=command.timeout,
    )
    assert result.returncode == 127
    assert b"Environment setup requires bash in the task image" in result.stderr
    assert not (tmp_path / "completed").exists()


def test_task_environment_resolves_host_values_and_defaults() -> None:
    host_environment = {"TASK_TOKEN": "host-token"}
    assert resolve_env_vars(
        {
            "TOKEN": "${TASK_TOKEN}",
            "REGION": "${TASK_REGION:-us-east-1}",
            "LITERAL": "prefix-${TASK_TOKEN}",
        },
        host_environment,
    ) == {"TOKEN": "host-token", "REGION": "us-east-1", "LITERAL": "prefix-${TASK_TOKEN}"}

    with pytest.raises(ValueError, match="TASK_REGION"):
        resolve_env_vars({"REGION": "${TASK_REGION}"}, host_environment)
