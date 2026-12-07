# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired SWE-rebench V2.1 release bound onto its native conversion."""

from marin.execution.lazy import ArtifactStep
from rolloutengine.models import MachineRuntimeSpec
from shellbox.machine import NetworkPolicy
from taskcompendium.importers.harbor.package import JobSettings
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.harness_training import (
    HarnessTrainingSpec,
    lower_harness_task,
    native_harness_selection,
)

SWE_REBENCH_DATASET = "ibragim-bad/SWE-rebench-V2.1"

# The sealed release's declared execution profile (swe_rebench_v2/convert.py): the
# fidelity gate passed every admitted row at 4 CPUs / 8 GiB / 10 GiB with network
# allow, and the agent runs as the integrity contract's uid 10001 so the
# protected grading root stays unreachable. The published task.toml declares its
# environment bootstrap at 3600 s (the shared bootstrap controller runs inside
# that budget), so both the conversion's job settings and the machine that runs
# the commands must allow the full declared budget. The verifier runs as root
# (the controller self-drops to grader uid 10002) and keeps the package's own
# 2400 s deadline.
SWE_REBENCH_MACHINE = MachineRuntimeSpec(
    network=NetworkPolicy.ALLOW,
    cpus=4,
    memory_mb=8192,
    storage_mb=10240,
    gpus=0,
    startup_timeout=3600,
    cleanup_timeout=120,
)

SWE_REBENCH_TRAINING = HarnessTrainingSpec(
    dataset=SWE_REBENCH_DATASET,
    machine=SWE_REBENCH_MACHINE,
    # ``verifier_timeout=None`` keeps the package's own 2400 s deadline and
    # ``agent_timeout=None`` its 3000 s agent budget: the session limits the
    # binding sets already cover both. The shared base images are digest-pinned
    # in each row's Dockerfile, so no digests resolve here. The package's own
    # agent user (uid 10001) reaches the lowered task through its declaration.
    job=JobSettings(setup_timeout=SWE_REBENCH_MACHINE.startup_timeout),
)


def lower_swe_rebench_task(task: TaskSpec) -> TaskSpec:
    """Lower one released SWE-rebench wrapper using its own bootstrap, image, and verifier."""
    return lower_harness_task(SWE_REBENCH_TRAINING, task)


def native_swe_rebench_selection(selection: ArtifactStep) -> ArtifactStep:
    """Build a native selection with the parent selection's exact membership and task IDs."""
    return native_harness_selection(SWE_REBENCH_TRAINING, selection)
