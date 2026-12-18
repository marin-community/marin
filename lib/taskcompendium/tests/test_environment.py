# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Environment values passed to task and verifier machines."""

import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError
from shellbox.machine import CommandSemantics, HostImage, MachineSpec

from taskcompendium.models import EnvironmentRequirements
from taskcompendium.runtime.environment import resolve_env_vars, setup_commands


def test_setup_scripts_run_in_bash(tmp_path: Path) -> None:
    # dash rejects pipefail, and a POSIX-mode Bash (macOS sh) fails the probe.
    requirements = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        setup_commands=("set -o pipefail; [[ -o posix ]] && exit 1; printf ready > ready.txt",),
    )
    spec = MachineSpec(source=HostImage(), workdir=str(tmp_path))
    for command in setup_commands(requirements, spec, timeout=10):
        subprocess.run(command.argv, cwd=command.cwd, timeout=command.timeout, check=True)

    assert (tmp_path / "ready.txt").read_text() == "ready"


def test_a_task_cannot_declare_more_than_an_hour_of_environment_startup() -> None:
    environment = {"command_semantics": CommandSemantics.LINUX_PROCESS, "startup_timeout": 3600.0}
    assert EnvironmentRequirements.model_validate(environment).startup_timeout == 3600.0
    with pytest.raises(ValidationError, match="startup_timeout"):
        EnvironmentRequirements.model_validate({**environment, "startup_timeout": 7200.0})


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
