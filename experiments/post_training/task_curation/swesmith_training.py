# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The released SWESmith training wrappers bound onto their native conversion."""

from collections.abc import Mapping

from marin.execution.lazy import ArtifactStep
from rolloutengine.models import MachineRuntimeSpec
from shellbox.machine import Backend, NetworkPolicy
from taskcompendium.importers.harbor.package import JobSettings
from taskcompendium.models import TaskSpec

from experiments.evaluation.benchmarks.harbor import image_lock
from experiments.post_training.task_curation.harness_training import (
    HarnessTrainingSpec,
    lower_harness_task,
    native_harness_selection,
)

SWESMITH_DATASET = "long-loop-smartie-swesmith"
SWESMITH_PI_VERSION = "0.87.0"
SWESMITH_MACHINE = MachineRuntimeSpec(
    backend=Backend.DAYTONA,
    network=NetworkPolicy.ALLOW,
    cpus=None,
    memory_mb=None,
    storage_mb=None,
    gpus=0,
    user="longloop-agent",
    startup_timeout=1800,
    cleanup_timeout=120,
)
VERIFIER_TIMEOUT = 900
_PI_LOCK = "environment/long-loop-pi/package-lock.json"
_PI_LOCK_PACKAGE = "node_modules/@earendil-works/pi-coding-agent"


def _swesmith_spec(machine: MachineRuntimeSpec, image_digests: Mapping[str, str]) -> HarnessTrainingSpec:
    return HarnessTrainingSpec(
        dataset=SWESMITH_DATASET,
        machine=machine,
        job=JobSettings(
            verifier_timeout=VERIFIER_TIMEOUT,
            agent_user=machine.user,
            setup_timeout=machine.startup_timeout,
        ),
        image_digests=image_digests,
        verify_agent_lock=(_PI_LOCK, _PI_LOCK_PACKAGE, SWESMITH_PI_VERSION),
    )


def lower_swesmith_task(task: TaskSpec, machine: MachineRuntimeSpec, image_digests: Mapping[str, str]) -> TaskSpec:
    """Lower one sealed wrapper using its own bootstrap, image, and verifier."""
    return lower_harness_task(_swesmith_spec(machine, image_digests), task)


def native_swesmith_selection(selection: ArtifactStep) -> ArtifactStep:
    """Build a native Pi selection with the parent selection's exact membership and task IDs."""
    return native_harness_selection(
        _swesmith_spec(SWESMITH_MACHINE, image_lock(SWESMITH_DATASET)), selection, name_suffix="-pi"
    )
