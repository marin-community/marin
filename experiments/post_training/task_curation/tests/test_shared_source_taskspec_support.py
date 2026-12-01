# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The shared-source contract is a supported executable-TaskSpec shared-executor opt-in.

Ruling 2026-11-28: the converted shared-source population grades the agent's
mutated workspace through the shared runner's protected, image-enforced
identities; the adapter and the grading-environment assessment accept the
contract, and the backend stage's task-machine pathway verifies the protection
inside the sandbox before any control runs.
"""

import asyncio
from types import SimpleNamespace

import pytest
from rolloutengine.models import MachineRuntimeSpec
from shellbox.image import RegistryImage
from shellbox.machine import Backend, ExitReason, NetworkPolicy, Result
from taskcompendium.grading_environment import GradingEnvironmentMode, assess_grading_environment
from taskcompendium.harbor.adapter import unsupported_harbor_contract
from taskcompendium.integrity import SharedDependencyState, SharedIntegrityContract
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    DockerBuildExecution,
    EnvironmentRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifierCommand,
)
from taskcompendium.pipeline.models import CheckStatus
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.acceptance_controls import (
    TaskMachineUnavailable,
    daytona_task_machine,
    grading_machine_spec,
)
from experiments.post_training.task_curation.calibration_inventory import task_blockers
from experiments.post_training.task_curation.ingest_stages.backend import shared_source_protection_check

CONTRACT = SharedIntegrityContract(
    dependency_state=SharedDependencyState.AGENT_MUTABLE,
    reference_sha256="c" * 64,
    harness_sha256="d" * 64,
)


def shared_source_task() -> TaskSpec:
    """A converted shared-source row: the cohort script grader behind the protected contract."""
    return TaskSpec(
        id="shared-source-fixture",
        source=Source(dataset="fixture", revision="a" * 40, row="row-1", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the repository."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image="fixture@sha256:" + "0" * 64,
            working_directory="/testbed",
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="fixture@sha256:" + "0" * 64,
            ),
            answer_path=None,
            collect=(VerifierCommand(argv=("bash", "/tests/test.sh"), cwd="/testbed"),),
            reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.json", format=RewardFileFormat.JSON),)),
            timeout=600.0,
        ),
        integrity_contract=CONTRACT,
        resources=ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"#!/bin/bash\ntrue\n"),)),
    )


def test_the_shared_source_contract_declares_the_shared_boundary():
    assessment = assess_grading_environment(shared_source_task())
    assert assessment.required is GradingEnvironmentMode.SHARED
    assert assessment.declared is GradingEnvironmentMode.SHARED


def test_the_shared_source_converted_task_carries_no_static_blocker():
    task = shared_source_task()
    assert unsupported_harbor_contract(task, docker_build=DockerBuildExecution.DECLARATIVE) is None
    assert task_blockers(task, docker_build=DockerBuildExecution.DECLARATIVE) == set()


class ProbeMachine:
    """A machine boundary that replays one canned probe result."""

    def __init__(self, result: Result):
        self.result = result
        self.commands: list[tuple] = []

    async def run(self, command):
        self.commands.append(command.argv)
        return self.result


def _result(exit_code: int, stdout: bytes) -> Result:
    return Result(exit_code, stdout, b"", False, False, ExitReason.EXITED)


def test_protection_probe_passes_with_the_recorded_observation():
    machine = ProbeMachine(_result(0, b"test-path-write-permitted\nshared-source-protection-ok\n"))
    check = asyncio.run(shared_source_protection_check(machine, CONTRACT))
    assert check.status is CheckStatus.PASS
    assert "test-path-write-permitted" in check.detail


def test_protection_probe_fails_typed_on_a_refused_write():
    machine = ProbeMachine(_result(13, b""))
    check = asyncio.run(shared_source_protection_check(machine, CONTRACT))
    assert check.status is CheckStatus.FAIL
    assert "probe exit 13" in check.detail


def test_the_task_machine_fails_closed_without_the_daytona_credential(monkeypatch):
    """Neither the mounted credential nor its secret-store fallback is available."""

    monkeypatch.setattr("experiments.post_training.task_curation.acceptance_controls.get_secret", lambda name: None)
    monkeypatch.setattr("rigging.secrets.resolve_secret_spec", lambda spec: SimpleNamespace(value=None))

    def refuse_provider(*args, **kwargs):
        raise AssertionError("The missing-credential test must not construct a provider connection")

    monkeypatch.setattr("experiments.post_training.task_curation.acceptance_controls.DaytonaConnection", refuse_provider)

    async def enter():
        async with daytona_task_machine(shared_source_task()):
            pass

    with pytest.raises(TaskMachineUnavailable, match="DAYTONA_EVAL_API_KEY"):
        asyncio.run(enter())


def _runtime() -> MachineRuntimeSpec:
    return MachineRuntimeSpec(
        backend=Backend.SHELLSIM,
        network=NetworkPolicy.ALLOW,
        cpus=None,
        memory_mb=None,
        storage_mb=None,
        gpus=0,
        user=None,
        startup_timeout=None,
        cleanup_timeout=None,
    )


def _baked_task() -> TaskSpec:
    """A baked cohort row: both roles resolved to their own digest-pinned builds.

    The actor and the grader built the same declared context, but the builds are
    distinct images — the bake receipt names each role's own digest.
    """
    return TaskSpec(
        id="baked-cohort-row",
        source=Source(dataset="fixture", revision="a" * 40, row="row-0", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the bug."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image="reg/actor@sha256:" + "1" * 64,
            working_directory="/testbed",
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        output_paths=("/testbed/model.patch",),
        grader=ScriptGrader(
            answer_path=None,
            argv=("bash", "/tests/test.sh"),
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="reg/grader@sha256:" + "2" * 64,
            ),
            collect=(VerifierCommand(argv=("true",), cwd="/"),),
            timeout=600.0,
        ),
    )


def test_the_grading_spec_carries_the_graders_own_built_image():
    """The grading machine runs the grader's built image, not the actor's: the grading
    machinery validates the machine against the grader's environment, and the two
    roles' builds of one declared context are different images (the 2026-12-01
    SWE-Lego run-3 backend-oracle failure, 'Machine must use the task's required
    image')."""
    spec = grading_machine_spec(_baked_task(), _runtime(), None)
    assert spec.source == RegistryImage("reg/grader@sha256:" + "2" * 64)


def test_the_grading_spec_keeps_the_actor_image_for_an_imageless_grader():
    """A grader that declares no image of its own (the lock-only and package-spec
    cohorts) keeps the actor-derived spec: the task machine already runs the actor
    environment, and the lock case rebinds to its composed toolchain image at
    grading time."""
    task = _baked_task().model_copy(
        update={
            "grader": task_grader_with(
                docker_image=None,
                packages_lock="s3://bucket/rl-data/atlas/locks/grader.lock",
            )
        }
    )
    spec = grading_machine_spec(task, _runtime(), None)
    assert spec.source == RegistryImage("reg/actor@sha256:" + "1" * 64)


def task_grader_with(**update: object) -> ScriptGrader:
    """The baked task's grader with its environment fields replaced."""
    task = _baked_task()
    environment = task.grader.environment.model_copy(update=update)
    return task.grader.model_copy(update={"environment": environment})
