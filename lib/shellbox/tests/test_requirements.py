# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""An environment's declared startup budget raises its machine's start deadline."""

import pytest
from shellbox.machine import CommandSemantics, NetworkPolicy
from shellbox.requirements import MachineRequirements, MachineRuntimeSpec, machine_spec

IMAGE_REQUIREMENTS = MachineRequirements(
    docker_image="fixture@sha256:" + "a" * 64, command_semantics=CommandSemantics.LINUX_PROCESS
)


def runtime(startup_timeout: float | None) -> MachineRuntimeSpec:
    return MachineRuntimeSpec(
        network=NetworkPolicy.DENY,
        cpus=None,
        memory_mb=None,
        storage_mb=None,
        gpus=0,
        startup_timeout=startup_timeout,
        cleanup_timeout=None,
    )


@pytest.mark.parametrize(
    "declared,configured,expected",
    [(900.0, 60.0, 900.0), (900.0, 1200.0, 1200.0), (900.0, None, 900.0), (None, 60.0, 60.0), (None, None, None)],
)
def test_the_declared_startup_budget_raises_the_requested_deadline(declared, configured, expected):
    requirements = IMAGE_REQUIREMENTS
    if declared is not None:
        requirements = MachineRequirements.model_validate(
            {**IMAGE_REQUIREMENTS.model_dump(), "startup_timeout": declared}
        )
    assert machine_spec(requirements, runtime(configured)).startup_timeout == expected
