# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Daytona start probe must report a provider failure cause instead of discarding it."""

import pytest
from shellbox.image import RegistryImage
from shellbox.machine import Backend, MachineOperationFailed, MachineSpec
from taskcompendium.models import EnvironmentRequirements

from experiments.post_training.atlas_v2.adapters.daytona_env import DaytonaStartProber
from experiments.post_training.atlas_v2.stages.build_env import BackendStartTarget


class _FailureIdentity:
    def __init__(self, message: str) -> None:
        self._message = message

    def model_dump_json(self) -> str:
        return f'{{"message": "{self._message}", "provider_status_code": 400}}'


class _RaisingFactory:
    def __init__(self, error: BaseException) -> None:
        self._error = error

    async def create(self, spec: MachineSpec) -> object:
        raise self._error


def _target() -> BackendStartTarget:
    return BackendStartTarget(
        signature_digest="digest",
        image="python:3.12-slim",
        backend=Backend.DAYTONA.value,
        platforms=("linux",),
        machine_role="task_machine",
        requirements=EnvironmentRequirements(),
        machine_spec=MachineSpec(source=RegistryImage(reference="python:3.12-slim"), cpus=1, memory_mb=1024),
        declared_startup_timeout=30.0,
    )


def test_a_classified_provider_failure_keeps_its_identity_in_the_probe_result() -> None:
    error = MachineOperationFailed(
        "Machine provider operation failed",
        failure=_FailureIdentity("snapshot size exceeds maximum allowed size"),
    )
    result = DaytonaStartProber(_RaisingFactory(error)).probe_start(_target())

    assert result.status == "start_failed"
    assert result.failure_class == "snapshot_size_exceeded"
    assert result.error is not None
    assert "snapshot size exceeds maximum allowed size" in result.error
    assert "provider_status_code" in result.error


def test_an_unclassified_provider_failure_raises_with_its_identity_in_the_message() -> None:
    error = MachineOperationFailed("Machine provider operation failed", failure=_FailureIdentity("quota exhausted"))

    with pytest.raises(RuntimeError) as raised:
        DaytonaStartProber(_RaisingFactory(error)).probe_start(_target())

    assert "quota exhausted" in str(raised.value)
