# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sampled backend controls follow the stage-g split between oracle-bearing and no-oracle tasks.

Oracle-bearing tasks run the production trial path and require the converter's reference
submission; no-oracle tasks are retained under the current static-retention ruling and prove only
that their grader fails closed on the empty submission.
"""

import asyncio
from dataclasses import replace
from typing import ClassVar

import pytest
from shellbox.backends.iris.machine import IrisMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend, ExitReason, MachineSpec, PackageSpec, Result
from taskcompendium.integrity import SharedDependencyState, SharedIntegrityContract
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    ExecutionRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifierCommand,
    VerifyitGrader,
)
from taskcompendium.pipeline.controls import OracleCommand, answer_reply
from taskcompendium.pipeline.models import CheckResult, CheckStatus, Controls
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.acceptance_controls import (
    TaskMachineControls,
    TaskMachineUnavailable,
)
from experiments.post_training.task_curation.difficulty_config import (
    SUBSTITUTE_JUDGE_MODEL,
    TOGETHER_BASE_URL,
)
from experiments.post_training.task_curation.ingest_stages import backend
from experiments.post_training.task_curation.ingest_stages.backend import (
    grader_collects_from_task,
    sampled_task_controls,
    task_machine_control_checks,
)
from experiments.post_training.task_curation.ingest_stages.publication import shared_source_gap_note


def exact_match_task(solution_files: tuple[str, ...] = ()) -> TaskSpec:
    """An in-process exact-match task; nonempty ``solution_files`` makes it oracle-bearing."""
    return TaskSpec(
        id="fixture-task",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Reply with 42."),)),
        environment_requirements=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS),
        execution_requirements=ExecutionRequirements(
            cpus=1, memory_mb=512, storage_mb=1024, agent_timeout_sec=60, verifier_timeout_sec=60
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=VerifyitGrader(mode="exact", parameters={"expected": "42"}),
        resources=ResourceGroups(
            oracle=tuple(inline_resource(f"solution/{name}", b"golden") for name in solution_files)
        ),
    )


def test_no_oracle_task_runs_only_the_failing_noop_control():
    oracle_bearing, checks = sampled_task_controls(exact_match_task(), Controls(), machines=None)
    assert not oracle_bearing
    assert {check.check: check.status for check in checks} == {"empty": CheckStatus.PASS}


def test_no_oracle_task_runs_the_golden_arm_when_a_golden_is_available():
    """A declared golden runs the positive arm even without an oracle (ruling d2b54b36).

    The golden-declared, non-oracle-bearing judge families (the safety rows that carry a
    principled golden) must grade the golden: the backend's positive-arm gate opens on
    ``golden_available``, not just on oracle-bearing.
    """
    task = exact_match_task()
    golden = answer_reply(task, "42")
    oracle_bearing, checks = sampled_task_controls(task, Controls(golden=lambda _task: golden), machines=None)
    assert not oracle_bearing
    assert {check.check: check.status for check in checks} == {
        "golden": CheckStatus.PASS,
        "empty": CheckStatus.PASS,
    }


def test_oracle_bearing_task_runs_the_reference_and_noop_controls():
    task = exact_match_task(solution_files=("solve.py",))
    golden = answer_reply(task, "42")
    oracle_bearing, checks = sampled_task_controls(task, Controls(golden=lambda _task: golden), machines=None)
    assert oracle_bearing
    assert {check.check: check.status for check in checks} == {
        "golden": CheckStatus.PASS,
        "empty": CheckStatus.PASS,
    }


def test_oracle_bearing_task_requires_a_reference_submission():
    with pytest.raises(ValueError, match="reference control is missing"):
        sampled_task_controls(exact_match_task(solution_files=("solve.py",)), Controls(), machines=None)


def test_campaign_machines_resolve_the_enclosing_iris_image_backend(monkeypatch):
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.delenv("IRIS_CONTROLLER_ADDRESS", raising=False)
    outside = backend.campaign_machines()
    assert outside.image_factory is None

    class JobInfo:
        controller_address = "http://controller.invalid:1"

    monkeypatch.setattr(backend, "get_job_info", lambda: JobInfo())
    inside = backend.campaign_machines()
    assert isinstance(inside.image_factory, IrisMachineFactory)
    assert inside.image_factory.controller_url == "http://controller.invalid:1"


FIXTURE_IMAGE = "fixture@sha256:" + "0" * 64
ORACLE_TEXT = "oracle"


def collect_grader_task() -> TaskSpec:
    """A workspace-state task whose collect grader copies the task machine's workspace evidence.

    The collect copies whatever the task machine's ``/app/answer.txt`` carries to
    ``/grader/answer.txt``; the artifact bridges it into the grading machine; the
    grader rewards 1 only for the oracle's text. An empty workspace scores 0.
    """
    grader = ScriptGrader(
        argv=(
            "sh",
            "-c",
            'if [ "$(cat /grader/answer.txt)" = "' + ORACLE_TEXT + '" ]; then printf 1 > /logs/verifier/reward.txt; '
            "else printf 0 > /logs/verifier/reward.txt; fi",
        ),
        environment=EnvironmentRequirements(
            docker_image=FIXTURE_IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS
        ),
        answer_path=None,
        collect=(
            VerifierCommand(
                argv=(
                    "sh",
                    "-c",
                    'mkdir -p /grader && printf "%s" "$(cat /app/answer.txt 2>/dev/null)" > /grader/answer.txt',
                ),
                cwd="/",
            ),
        ),
        artifacts=(VerifierArtifact(source="/grader/answer.txt", target="/grader/answer.txt", kind=ArtifactKind.FILE),),
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        timeout=60.0,
    )
    return TaskSpec(
        id="collect-fixture",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Produce the oracle marker."),)),
        environment_requirements=EnvironmentRequirements(
            docker_image=FIXTURE_IMAGE,
            command_semantics=CommandSemantics.LINUX_PROCESS,
            working_directory="/app",
        ),
        execution_requirements=ExecutionRequirements(
            cpus=1, memory_mb=512, storage_mb=1024, agent_timeout_sec=60, verifier_timeout_sec=60
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"#!/bin/sh\ntrue\n"),)),
    )


ORACLE_COMMAND = OracleCommand(f"printf {ORACLE_TEXT} > /app/answer.txt")


class SimTaskMachineFactory:
    """The test's Daytona stand-in: ShellSim machines for any resolved environment."""

    backend = Backend.SHELLSIM

    def check_environment(self, requirements, spec) -> None:
        return None

    async def create(self, spec: MachineSpec):
        return await ShellSimMachineFactory().create(replace(spec, source=PackageSpec()))


class SimTaskMachines:
    """The test stand-in for ``daytona_task_machine``: one fresh ShellSim machine per entry."""

    def __init__(self, *, fail_start: bool = False):
        self.factory = SimTaskMachineFactory()
        self.fail_start = fail_start
        self.started = 0

    async def __aenter__(self) -> TaskMachineControls:
        if self.fail_start:
            raise TaskMachineUnavailable("the task machine did not start")
        self.started += 1
        machine = await self.factory.create(MachineSpec(PackageSpec(), workdir="/app"))
        return TaskMachineControls(
            machine=machine,
            factory=self.factory,
            grading_spec=MachineSpec(PackageSpec(), workdir="/app"),
        )

    async def __aexit__(self, *args) -> bool:
        return False


def test_collect_graders_route_to_the_task_machine_pathway():
    assert grader_collects_from_task(collect_grader_task())
    plain = collect_grader_task().model_copy(
        update={"grader": collect_grader_task().grader.model_copy(update={"collect": (), "artifacts": ()})}
    )
    assert not grader_collects_from_task(plain)
    assert not grader_collects_from_task(exact_match_task())


def test_shared_source_populations_carry_the_residual_risk_note():
    """The shared-source note states the detection-enforced gap and cites the tamper receipts."""
    noted = shared_source_gap_note("Original notes.", ("shared-source", "other"))
    assert noted.startswith("Original notes. Shared-source contract: test-path writes are detected at grading")
    assert "scale-lego-protected-qa-report-v15" in noted
    # A population without the contract keeps its notes verbatim.
    assert shared_source_gap_note("Original notes.", (None,)) == "Original notes."


def test_contract_tasks_run_the_protection_probe_before_their_controls(monkeypatch):
    """A shared-source contract task's task-machine controls carry the in-sandbox
    protection probe check (the ruling's evidence) ahead of the graded controls."""
    contract = SharedIntegrityContract(
        dependency_state=SharedDependencyState.AGENT_MUTABLE,
        reference_sha256="c" * 64,
        harness_sha256="d" * 64,
    )
    probed = []

    async def fake_check(machine, contract):
        probed.append(contract)
        return CheckResult(check="shared-source-protection", status=CheckStatus.PASS, detail="probe ok")

    sim = SimTaskMachines()
    monkeypatch.setattr(backend, "daytona_task_machine", lambda task, **_: sim)
    monkeypatch.setattr(backend, "shared_source_protection_check", fake_check)
    task = collect_grader_task().model_copy(update={"integrity_contract": contract})
    controls = Controls(golden=lambda _task: ORACLE_COMMAND, memory_mb=512)
    checks = asyncio.run(task_machine_control_checks(task, controls, oracle_bearing=True))
    assert len(probed) == 1  # one probe per task: the bridged machine carries the contract check
    assert checks[0].check == "shared-source-protection"
    assert {check.check for check in checks} == {"shared-source-protection", "golden", "empty"}


def test_task_machine_controls_grade_the_oracle_and_the_fresh_noop(monkeypatch):
    sim = SimTaskMachines()
    monkeypatch.setattr(backend, "daytona_task_machine", lambda task, **_: sim)
    controls = Controls(golden=lambda _task: ORACLE_COMMAND, memory_mb=512)
    checks = asyncio.run(task_machine_control_checks(collect_grader_task(), controls, oracle_bearing=True))
    assert sim.started == 2  # the oracle grading bridges one machine; the noop uses a fresh one
    assert {check.check: check.status for check in checks} == {"golden": CheckStatus.PASS, "empty": CheckStatus.PASS}


class RecordingMachine:
    """A ShellSim machine that records every command the controls run on it."""

    def __init__(self, inner):
        self.inner = inner
        self.commands = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    async def run(self, command):
        self.commands.append(command)
        return await self.inner.run(command)


class RecordingSimTaskMachines(SimTaskMachines):
    """Task machines whose machines record the commands the controls run."""

    def __init__(self):
        super().__init__()
        self.recorded: list[RecordingMachine] = []

    async def __aenter__(self) -> TaskMachineControls:
        handle = await super().__aenter__()
        machine = RecordingMachine(handle.machine)
        self.recorded.append(machine)
        return TaskMachineControls(machine=machine, factory=handle.factory, grading_spec=handle.grading_spec)


def test_the_task_machine_oracle_path_initializes_the_grading_workspace(monkeypatch):
    """The oracle command runs with the grading workspace as its cwd on the task machine,
    whose build creates only the task's own working directory — the machinery initializes
    the workspace first, as the grading path and the standalone oracle construction both do
    (the d09.urban_plan_evaluation/11 fork/exec refusal, 2026-12-01)."""
    sim = RecordingSimTaskMachines()
    monkeypatch.setattr(backend, "daytona_task_machine", lambda task, **_: sim)
    controls = Controls(golden=lambda _task: ORACLE_COMMAND, memory_mb=512)
    checks = asyncio.run(task_machine_control_checks(collect_grader_task(), controls, oracle_bearing=True))
    assert {check.check: check.status for check in checks} == {"golden": CheckStatus.PASS, "empty": CheckStatus.PASS}
    initialized = [
        command
        for machine in sim.recorded
        for command in machine.commands
        if command.argv[:2] == ("mkdir", "-p") and command.argv[2] == machine.inner.spec.workdir
    ]
    assert initialized, "the oracle workspace was never created on the task machine"


def test_the_task_machine_oracle_path_fails_closed_when_the_workspace_cannot_be_created(monkeypatch):
    """A task machine that refuses the workspace initialization reports the golden as an
    infrastructure error, never as an admission defect, and the fresh noop still runs."""

    class NoWorkspaceMachine(RecordingMachine):
        # The first mkdir (the task machine's oracle workspace) fails; later mkdirs
        # (the grading path's own workspace initialization on a fresh machine) succeed.
        refused: ClassVar[list] = []

        async def run(self, command):
            if command.argv[:2] == ("mkdir", "-p") and not self.refused:
                self.refused.append(command)
                return Result(1, b"", b"mkdir: cannot create directory", False, False, ExitReason.EXITED)
            return await self.inner.run(command)

    class RefusingSimTaskMachines(RecordingSimTaskMachines):
        async def __aenter__(self) -> TaskMachineControls:
            handle = await super().__aenter__()
            machine = NoWorkspaceMachine(handle.machine)
            self.recorded.append(machine)
            return TaskMachineControls(machine=machine, factory=handle.factory, grading_spec=handle.grading_spec)

    sim = RefusingSimTaskMachines()
    monkeypatch.setattr(backend, "daytona_task_machine", lambda task, **_: sim)
    controls = Controls(golden=lambda _task: ORACLE_COMMAND, memory_mb=512)
    checks = asyncio.run(task_machine_control_checks(collect_grader_task(), controls, oracle_bearing=True))
    golden = next(check for check in checks if check.check == "golden")
    assert golden.status is CheckStatus.INFRA_ERROR and "Could not initialize the oracle workspace" in golden.detail
    assert next(check for check in checks if check.check == "empty").status is CheckStatus.PASS


def test_task_machine_controls_fail_closed_when_the_machine_does_not_start(monkeypatch):
    monkeypatch.setattr(backend, "daytona_task_machine", lambda task, **_: SimTaskMachines(fail_start=True))
    with pytest.raises(TaskMachineUnavailable, match="the task machine did not start"):
        asyncio.run(task_machine_control_checks(collect_grader_task(), Controls(), oracle_bearing=False))


def test_task_machine_controls_report_a_failed_oracle_as_a_failing_control(monkeypatch):
    sim = SimTaskMachines()
    monkeypatch.setattr(backend, "daytona_task_machine", lambda task, **_: sim)
    controls = Controls(golden=lambda _task: OracleCommand("exit 3"), memory_mb=512)
    checks = asyncio.run(task_machine_control_checks(collect_grader_task(), controls, oracle_bearing=True))
    assert {check.check: check.status for check in checks} == {"golden": CheckStatus.FAIL, "empty": CheckStatus.PASS}
    assert "exited 3" in next(check for check in checks if check.check == "golden").detail


def test_the_negative_control_honors_the_binding_declared_invalid_submission():
    task = exact_match_task()
    oracle_bearing, checks = sampled_task_controls(
        task,
        Controls(negative=lambda _task: answer_reply(task, "wrong"), negative_reward=lambda _task: 0.0),
        machines=None,
    )
    assert not oracle_bearing
    assert {check.check: check.status for check in checks} == {"negative": CheckStatus.PASS}


def test_control_host_environment_routes_the_bundle_secret(monkeypatch):
    """The controls' grader env routes the served Together judge under the task-declared
    names (the source-judge-substitution ruling, 2026-11-23): the forwarded worker-secret
    bundle supplies the key; the substitution supplies the endpoint and model."""
    monkeypatch.setattr(backend, "get_secret", lambda name: "bundle-key")
    assert backend.control_host_environment() == {
        "OPENAI_BASE_URL": TOGETHER_BASE_URL,
        "JUDGE_MODEL": SUBSTITUTE_JUDGE_MODEL,
        "OPENAI_API_KEY": "bundle-key",
    }
    monkeypatch.setattr(backend, "get_secret", lambda name: None)
    # The routing stays declared without the grant: the grader's own key resolution fails
    # closed when a task-declared env needs the missing bundle secret.
    assert backend.control_host_environment() == {
        "OPENAI_BASE_URL": TOGETHER_BASE_URL,
        "JUDGE_MODEL": SUBSTITUTE_JUDGE_MODEL,
    }


def test_control_grading_passes_the_bundle_environment(monkeypatch):
    """The task-declared grader env (e.g. the substitute judge's credential) is
    resolved against the bundle environment the controls carry, not the worker's
    os.environ — a declared var the bundle lacks still fails closed at
    resolution."""
    sent = {}
    sim = SimTaskMachines()
    monkeypatch.setattr(backend, "daytona_task_machine", lambda task, **_: sim)
    monkeypatch.setattr(backend, "control_host_environment", lambda: {"TOGETHER_API_KEY": "bundle-key"})
    real_empty = backend.grade_empty_in_sandbox

    async def spy_empty(task, factory, machine_spec, **kwargs):
        sent.update(kwargs)
        return await real_empty(task, factory, machine_spec, **kwargs)

    monkeypatch.setattr(backend, "grade_empty_in_sandbox", spy_empty)
    checks = asyncio.run(task_machine_control_checks(collect_grader_task(), Controls(), oracle_bearing=False))
    assert sent["host_environment"] == {"TOGETHER_API_KEY": "bundle-key"}
    assert {check.check: check.status for check in checks} == {"empty": CheckStatus.PASS}
