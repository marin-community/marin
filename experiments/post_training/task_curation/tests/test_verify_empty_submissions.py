# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
from dataclasses import replace

from shellbox.backends.shellsim.machine import ShellSimMachine, ShellSimMachineFactory
from shellbox.context import MachineFactory, ShellboxContext
from shellbox.machine import (
    DEFAULT_MACHINE_WORKDIR,
    Backend,
    Command,
    CommandSemantics,
    Machine,
    MachineSpec,
    NetworkPolicy,
    PackageSpec,
)
from shellbox.users import with_user
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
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
)
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation import verify_empty_submissions
from experiments.post_training.task_curation.lowered_envelope import LoweredSpec, MachineShape
from experiments.post_training.task_curation.verify_empty_submissions import (
    LivenessOutcome,
    QualificationNetwork,
    classify_result,
    run_one,
)


class _ShellSimDockerFactory(MachineFactory):
    backend = Backend.DOCKER

    def matches(self, _spec: MachineSpec) -> bool:
        return True

    async def create(self, spec: MachineSpec) -> Machine:
        return await ShellSimMachineFactory().create(
            replace(spec, source=PackageSpec(), cpus=None, workdir=spec.workdir or DEFAULT_MACHINE_WORKDIR)
        )


_DIGEST_IMAGE = f"ubuntu:24.04@sha256:{'0' * 64}"


def _agent_machine_lowered_spec(
    *, setup_command: str, answer_type: AnswerType = AnswerType.WORKSPACE_STATE
) -> LoweredSpec:
    reward_path = "/logs/verifier/reward.json"
    reward = '{"reward": 0.0, "total": 2, "report": 1}'
    condition = "-f /app/answer.txt" if answer_type is AnswerType.TEXT else '"$(cat /etc/task-ready)" = "yes"'
    verifier = (
        "#!/bin/sh\n" "mkdir -p /logs/verifier\n" f"test {condition} || exit 1\n" f"echo '{reward}' > {reward_path}\n"
    )
    task = TaskSpec(
        id="agent-machine-fixture",
        context=ConversationInput(events=(TextMessage(role="user", content="Solve the task."),)),
        environment_requirements=EnvironmentRequirements(
            capabilities=("shell", "filesystem"),
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=_DIGEST_IMAGE,
            working_directory="/app",
            setup_commands=(setup_command,),
        ),
        answer_type=answer_type,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("sh", "/tests/test.sh"),
            cwd="/app",
            placement=AgentMachine(),
            answer_path="/app/answer.txt" if answer_type is AnswerType.TEXT else None,
            reward=FileReward(files=(RewardFile(path=reward_path, format=RewardFileFormat.JSON_METRICS),)),
        ),
        source=Source(dataset="calibforge-test", revision="1", row="0", importer_revision="6"),
        resources=ResourceGroups(
            all=(inline_resource("setup_files/flag.txt", b"yes"),),
            verifier=(inline_resource("test.sh", verifier.encode()).model_copy(update={"mode": "0755"}),),
        ),
    )
    shape = MachineShape(cpus=2, memory_mb=4096, storage_mb=10240)
    return LoweredSpec(task=task, task_machine=shape, verifier_machine=shape)


def test_crashed_or_unexecuted_verifier_cannot_qualify_a_zero_reward():
    crashed = GradeResult(
        Outcome.GRADED, 0.0, detail={"total": 2}, diagnostics={"exit_code": 1, "stderr": "ImportError"}
    )
    result = classify_result("task", "base", crashed)
    assert not result.passed and result.exit_code == 1 and "ImportError" in result.detail
    no_tests = GradeResult(Outcome.GRADED, 0.0, diagnostics={"exit_code": 0})
    assert not classify_result("task", "base", no_tests).passed
    rejected = GradeResult(Outcome.GRADED, 0.0, detail={"total": 2}, diagnostics={"exit_code": 0})
    assert classify_result("task", "base", rejected).passed


def test_run_one_grades_agent_machine_after_setup_and_reports_setup_failure():
    machines = ShellboxContext((_ShellSimDockerFactory(),))
    ok_spec = _agent_machine_lowered_spec(setup_command="mkdir -p /etc && cp /setup_files/flag.txt /etc/task-ready")
    ok_result = asyncio.run(run_one(ok_spec, "ubuntu:24.04", machines))
    assert ok_result.outcome == LivenessOutcome.NEGATIVE_VERDICT
    assert ok_result.passed and ok_result.tests_executed == 2

    bad_spec = _agent_machine_lowered_spec(setup_command="exit 2")
    bad_result = asyncio.run(run_one(bad_spec, "ubuntu:24.04", machines))
    assert bad_result.outcome == LivenessOutcome.INFRA_ERROR


def test_run_one_grades_after_the_setup_only_network_cutoff(monkeypatch):
    async def cut_network(machine: ShellSimMachine) -> None:
        assert machine.spec.network is NetworkPolicy.ALLOW
        result = await machine.run(Command(("sh", "-c", 'test "$(cat /etc/task-ready)" = setup')))
        assert result.exit_code == 0
        await machine.run(Command(("sh", "-c", "echo yes > /etc/task-ready")))

    monkeypatch.setattr(ShellSimMachine, "block_network", cut_network)
    machines = ShellboxContext((_ShellSimDockerFactory(),))
    spec = _agent_machine_lowered_spec(setup_command="mkdir -p /etc && echo setup > /etc/task-ready")

    result = asyncio.run(run_one(spec, "ubuntu:24.04", machines, network=QualificationNetwork.SETUP_ONLY))

    assert result.outcome == LivenessOutcome.NEGATIVE_VERDICT
    assert result.tests_executed == 2


def test_run_one_executes_the_verifier_for_an_empty_text_submission():
    """A text grader whose empty-output policy rejects a blank reply still runs its verifier."""
    machines = ShellboxContext((_ShellSimDockerFactory(),))
    spec = _agent_machine_lowered_spec(setup_command="true", answer_type=AnswerType.TEXT)
    result = asyncio.run(run_one(spec, "ubuntu:24.04", machines))
    assert result.outcome == LivenessOutcome.NEGATIVE_VERDICT
    assert result.passed and result.tests_executed == 2


def test_a_verifier_resource_does_not_overwrite_the_task_file_at_the_same_path():
    """Setup sees the task's own file; a same-path verifier resource is staged under /tests instead."""
    machines = ShellboxContext((_ShellSimDockerFactory(),))
    spec = _agent_machine_lowered_spec(
        setup_command='test "$(cat /setup_files/flag.txt)" = yes && mkdir -p /etc && echo yes > /etc/task-ready'
    )
    shadow = inline_resource("setup_files/flag.txt", b"verifier")
    verifier = (*spec.task.resources.verifier, shadow)
    task = spec.task.model_copy(update={"resources": spec.task.resources.model_copy(update={"verifier": verifier})})
    lowered = LoweredSpec(task=task, task_machine=spec.task_machine, verifier_machine=spec.verifier_machine)

    result = asyncio.run(run_one(lowered, "ubuntu:24.04", machines))

    assert result.outcome == LivenessOutcome.NEGATIVE_VERDICT, result.detail


def test_an_agent_machine_grader_does_not_run_as_the_execution_user(monkeypatch):
    """The check grades as a rollout does: the execution user belongs to the agent, not the grader.

    A task with ``execution_user`` set hands the grader a machine whose default user is that
    execution user. ShellSim rejects any user but root, so a check that graded without stripping
    it would report an infrastructure error instead of the grader's own verdict.
    """
    prepare_machine = verify_empty_submissions.prepare_machine

    @contextlib.asynccontextmanager
    async def prepare_with_execution_user(requirements, *args, **kwargs):
        # ShellSim cannot start a session as the execution user, so the prepared machine is
        # wrapped instead of probing one; the grader under test sees the same wrapper.
        async with prepare_machine(requirements.model_copy(update={"execution_user": None}), *args, **kwargs) as machine:
            yield with_user(machine, "learner")

    monkeypatch.setattr(verify_empty_submissions, "prepare_machine", prepare_with_execution_user)
    machines = ShellboxContext((_ShellSimDockerFactory(),))
    task = _agent_machine_lowered_spec(setup_command="mkdir -p /etc && cp /setup_files/flag.txt /etc/task-ready")
    requirements = task.task.environment_requirements.model_copy(update={"execution_user": "learner"})
    lowered = LoweredSpec(
        task=task.task.model_copy(update={"environment_requirements": requirements}),
        task_machine=task.task_machine,
        verifier_machine=task.verifier_machine,
    )

    result = asyncio.run(run_one(lowered, "ubuntu:24.04", machines))

    assert result.outcome == LivenessOutcome.NEGATIVE_VERDICT, result.detail
    assert result.passed and result.tests_executed == 2
