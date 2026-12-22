# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 5 admission keeps the network policy a task's grader environment declares."""

from __future__ import annotations

from typing import Any

from shellbox.machine import NetworkPolicy

from experiments.post_training.atlas_v2.models import GraderType, TaskSpec
from experiments.post_training.atlas_v2.stages.build_env import check_shellbox_admission

VERIFIER_IMAGE = (
    "ghcr.io/scaleapi/swe-bench_pro-v2:instance_NodeBB_NodeBB-97c8569a798075c50e93e585ac741ab55cb7c28b"
    "@sha256:0c1bda3771a33dc39070bf3b130b7217a352a144a7e2a9e1360d88113840ed1b"
)


def _harbor_task(*, verifier_network: str | None, judge: str | None = None) -> TaskSpec:
    verifier_environment: dict[str, Any] = {
        "capabilities": [],
        "command_semantics": "linux_process",
        "cpus": 1,
        "docker_image": VERIFIER_IMAGE,
        "memory_mb": 4096,
        "network": verifier_network,
        "storage_mb": 10240,
    }
    spec = {
        "environment_requirements": {
            "capabilities": ["shell", "filesystem", "process"],
            "command_semantics": "linux_process",
            "cpus": 1,
            "docker_image": VERIFIER_IMAGE,
            "memory_mb": 4096,
            "network": "deny",
            "setup_commands": ["mkdir -p /logs/agent /logs/artifacts"],
            "storage_mb": 10240,
        },
        "grader": {
            "argv": ["bash", "/tests/test.sh"],
            "judge": judge,
            "kind": "script",
            "placement": {"kind": "grader_machine", "environment": verifier_environment},
        },
    }
    return TaskSpec(
        task_id="0",
        prompt="fix the repository",
        grader_type=GraderType.UNIT_TEST,
        grader_config={"taskcompendium_spec": spec},
        intended_use="eval",
    )


def _admitted_verifier_specs(result) -> list[Any]:
    return [target.machine_spec for target in result.admitted_targets if target.machine_role == "grader_machine"]


def test_a_verifier_that_declares_internet_is_admitted_with_that_network() -> None:
    result = check_shellbox_admission([_harbor_task(verifier_network="allow")])

    assert result.failures == []
    specs = _admitted_verifier_specs(result)
    assert specs, "the verifier machine should be an admitted start target"
    assert all(spec.network is NetworkPolicy.ALLOW for spec in specs)


def test_a_verifier_that_declares_nothing_stays_offline() -> None:
    result = check_shellbox_admission([_harbor_task(verifier_network=None)])

    assert result.failures == []
    specs = _admitted_verifier_specs(result)
    assert specs
    assert all(spec.network is NetworkPolicy.DENY for spec in specs)


def test_a_judged_verifier_that_declares_internet_is_still_refused() -> None:
    result = check_shellbox_admission([_harbor_task(verifier_network="allow", judge="zai-org/GLM-5.3-Flash")])

    assert result.failures
    assert {(failure.machine_role, failure.failure_class) for failure in result.failures} == {
        ("grader_machine", "network_policy_conflict")
    }
