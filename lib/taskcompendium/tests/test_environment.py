# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

import pytest
from shellbox.machine import CommandSemantics, HostImage, MachineSpec

from taskcompendium.models import EnvironmentRequirements
from taskcompendium.runtime.environment import resolve_env_vars, setup_commands


@pytest.mark.parametrize("pipeline,exit_code", [("printf ready | cat", 0), ("false | true", 1)])
def test_setup_scripts_preserve_bash_pipefail(tmp_path: Path, pipeline: str, exit_code: int) -> None:
    requirements = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        setup_commands=(f"set -euo pipefail\n{pipeline}\nprintf done > completed",),
    )
    spec = MachineSpec(source=HostImage(), workdir=str(tmp_path))
    (command,) = setup_commands(requirements, spec, timeout=5)
    result = subprocess.run(command.argv, cwd=command.cwd, capture_output=True, timeout=command.timeout)
    assert result.returncode == exit_code, result.stderr.decode()
    assert (tmp_path / "completed").exists() == (exit_code == 0)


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
