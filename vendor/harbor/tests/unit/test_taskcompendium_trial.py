# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Original converted TaskSpecs cross the production trial and grading boundaries."""

import asyncio
import hashlib
import importlib.metadata
import json
import inspect
import shutil
import os
import tarfile
from decimal import Decimal
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
import pytest
import tomlkit
from rolloutengine.models import RolloutLimits
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.image import DockerfileSource, RegistryImage
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.machine import Backend, ExitReason, HostImage, NetworkPolicy, Result, UnsupportedMachineSpec, check_execution_requirements
from taskcompendium.harbor.adapter import write_harbor_task
from taskcompendium.harbor.oracle import ORACLE_COMMAND_FILE, write_oracle_command
from taskcompendium.harbor.negative_control import NegativeControlSource, public_task_preparation
from taskcompendium.harbor.protected_runtime import (
    RUNTIME_OBSERVATION_SCRIPT,
    ExpectedRuntime,
    RuntimeFile,
    RuntimeRole,
    write_runtime_binding,
)
from taskcompendium.harbor.runtime import TaskNetworkPolicyReceipt, TaskSpecRuntimeBinding, write_source_runtime
from taskcompendium.identity import canonical_sha256
from taskcompendium.integrity import DeliveredVerifierFile, MultiSweDeliveryContract, RootDeliveryContract, SharedDependencyState
from taskcompendium.convert.answers import exact_answer_task
from taskcompendium.importers.evalchemy.financebench import convert_finance
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    CommandSemantics,
    ConversationInput,
    ConversationTrace,
    DockerBuildContext,
    DockerBuildExecution,
    EnvironmentRequirements,
    PlainText,
    ProviderRequirement,
    ResourceGroups,
    ScriptGrader,
    Source,
    FileReward,
    RewardFile,
    RewardFileFormat,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifierCommand,
    verifyit_spec,
    grader_workspace,
)
from taskcompendium.pipeline.models import OracleCommand, RawRow
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.resource_calibration import INITIAL_REQUIREMENTS
from taskcompendium.runtime.resources import inline_resource
from taskcompendium.submission import conversation_messages
from verifyit.spec import JudgeSpec

from harbor.agents import taskcompendium as agents
from harbor.environments import local as local_environments
from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    TaskConfig,
    TrialConfig,
)
from harbor.models.task.task import Task
from harbor.host_capabilities import HostCapabilities
from harbor.trial.negative_control import run_negative_control
from harbor.trial import taskcompendium as adapter
from harbor.trial.trial import Trial
from experiments.post_training.task_curation.tests.review_server import (
    JudgeReply,
    running_review_server,
)
from lib.taskcompendium.tests.grading_machines import LocalGradingMachine

FIXTURES = Path(__file__).parents[4] / "experiments/post_training/task_curation/tests/fixtures/harbor_task_specs"
REPOSITORY_INTERFACE = "shell:v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("agent,expected", [("nop", 0.0), ("oracle", 1.0), ("task-spec-chat", 1.0)])
@pytest.mark.parametrize("delivery", ["rst", "multiswe"])
async def test_declarative_task_spec_grades_original_actor_state_and_closes_contexts(tmp_path, monkeypatch, agent, expected, delivery):
    build = DockerBuildContext(files=(
        inline_resource("Dockerfile", b"FROM ubuntu:24.04\nWORKDIR /app\nCOPY initial value\n"),
        inline_resource("initial", b"base"),
    ))
    environment = EnvironmentRequirements(capabilities=("shell",), command_semantics=CommandSemantics.LINUX_PROCESS,
                                          docker_build=build, working_directory="/app")
    source_check = 'if [ "$(cat value)" = gold ]; then printf 1; else printf 0; fi > collected.txt'
    task = TaskSpec(
        id="declared-build-state", source=Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Replace value with gold."),)),
        answer_type=AnswerType.WORKSPACE_STATE, answer_format=PlainText(), environment_requirements=environment,
        grader=ScriptGrader(argv=("cp", "/source-reward.txt", "/logs/verifier/reward.txt"), environment=environment, answer_path=None, timeout=None,
                            collect=(VerifierCommand(argv=("bash", "-c", source_check), cwd="/app"),),
                            artifacts=(VerifierArtifact(source="/app/collected.txt", target="/source-reward.txt", kind=ArtifactKind.FILE),),
                            reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),))),
        resources=ResourceGroups(worker=(inline_resource("app/gold", b"gold"),), oracle=(inline_resource("solution/solve.sh", b"cp gold value\n"),)),
        integrity_contract=RootDeliveryContract(dependency_state=SharedDependencyState.AGENT_MUTABLE,
                           verifier_files=(DeliveredVerifierFile(name="state.sh", mode=0o755, sha256=hashlib.sha256(source_check.encode()).hexdigest()),),
                           undeclared_deadline=True) if delivery == "rst" else MultiSweDeliveryContract(
                               dependency_state=SharedDependencyState.AGENT_MUTABLE,
                               archive_sha256=hashlib.sha256(source_check.encode()).hexdigest(), undeclared_deadline=True),
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS, docker_build=DockerBuildExecution.DECLARATIVE)
    machines = Machines(tmp_path / "sandboxes", disk_pool=object())
    original_create = machines.create
    contexts = []

    async def create(spec):
        assert isinstance(spec.source, DockerfileSource)
        contexts.append(spec.source.context)
        assert spec.source.dockerfile.read_bytes() == b"FROM ubuntu:24.04\nWORKDIR /app\nCOPY initial value\n"
        machine = await original_create(spec)
        machine.local("/tmp").mkdir()
        machine.local("/app/value").write_bytes((spec.source.context / "initial").read_bytes())
        return machine

    monkeypatch.setattr(machines, "create", create)
    monkeypatch.setattr(adapter, "DaytonaDeclarativeMachineFactory", lambda client, **kwargs: machines)
    requests = []
    if agent == "task-spec-chat":
        def response(request):
            body = json.loads(request.content)
            requests.append(body)
            message = {"role": "assistant", "content": "Done."}
            finish = "stop"
            if len(requests) == 1 and body.get("tools"):
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "workspace-shell", "type": "function", "function": {
                        "name": body["tools"][0]["function"]["name"],
                        "arguments": json.dumps({"command": "cp gold value"}),
                    },
                }]}
                finish = "tool_calls"
            return httpx.Response(200, json={
                "id": f"reply-{len(requests)}", "object": "chat.completion", "created": 0, "model": "candidate",
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })
        real_client = agents.AsyncOpenAI
        monkeypatch.setattr(agents, "AsyncOpenAI", lambda **kwargs: real_client(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(response)),
        ))
    trial = await Trial.create(TrialConfig(
        task=TaskConfig(path=directory), trial_name=agent, trials_dir=tmp_path / "trials",
        agent=AgentConfig(name=agent, model_name="openai/candidate" if agent == "task-spec-chat" else None,
                          kwargs={"api_base":"https://candidate.fixture/v1", "max_turns":2, "max_tokens":128,
                                  "request_parameters":{"temperature":0.7}} if agent == "task-spec-chat" else {}),
        environment=EnvironmentConfig(type="daytona", kwargs={"provisioning": "declarative"}),
    ), host_capabilities=HostCapabilities(daytona=DaytonaConnection("fixture-key", "https://offline.invalid", "us")))
    result = await trial.run()
    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards == {"reward": expected}
    assert len(machines.machines) == 2 and all(machine.closed for machine in machines.machines)
    assert all(not context.exists() for context in contexts)
    assert TaskSpec.model_validate_json((directory / "task-spec.json").read_text()) == task
    evidence = Path(trial.paths.verifier_dir) / "source-artifacts"
    downloads = json.loads((evidence / "index.json").read_text())
    assert len(downloads) == 1
    archive = evidence / downloads[0]["file"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == downloads[0]["sha256"]
    with tarfile.open(archive) as bundle:
        assert float(bundle.extractfile("collected.txt").read()) == expected


@dataclass
class LockedRuntime:
    root: Path
    bin_dir: Path = field(default_factory=lambda: Path(sys.executable).parent)
    mounts: tuple = ()
    env: dict = field(default_factory=dict)

    def ensure_built(self):
        pass


class FileMachine(LocalGradingMachine):
    prepared_image = False

    async def upload(self, source, target):
        await super().upload(source, target)
        shutil.copystat(source, self.local(target))

    async def run(self, command):
        if self.prepared_image and command.user not in (None, "0", "0:0"):
            raise UnsupportedMachineSpec("Prepared local images currently support only root USER")
        result = await super().run(command)
        if command.argv[:2] == ("tar", "-xf"):
            # Emulate the Linux guest's exact PAX metadata on the fake host filesystem.
            with tarfile.open(self.local(command.argv[2])) as archive:
                for member in archive:
                    if "mtime" in member.pax_headers:
                        nanos = int(Decimal(member.pax_headers["mtime"]) * 1_000_000_000)
                        os.utime(self.local(member.name), ns=(nanos, nanos))
        return result


@pytest.mark.asyncio
async def test_collect_graded_nop_collects_the_prepared_workspace_without_a_contract(tmp_path, monkeypatch):
    """A shared task whose grader declares the collect bridge exports and runs its liveness control.

    The nop starts the task machine, runs the declared collect commands against the prepared
    workspace, and grades the collected state beside an empty answer in the grader's own
    environment: the initial workspace scores zero, so the control proves no reward leakage.
    """
    build = DockerBuildContext(files=(
        inline_resource("Dockerfile", b"FROM ubuntu:24.04\nWORKDIR /app\nCOPY initial value\n"),
        inline_resource("initial", b"base"),
    ))
    environment = EnvironmentRequirements(capabilities=("shell",), command_semantics=CommandSemantics.LINUX_PROCESS,
                                          docker_build=build, working_directory="/app")
    source_check = 'if [ "$(cat value)" = gold ]; then printf 1; else printf 0; fi > collected.txt'
    task = TaskSpec(
        id="collect-graded-nop", source=Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Replace value with gold."),)),
        answer_type=AnswerType.WORKSPACE_STATE, answer_format=PlainText(), environment_requirements=environment,
        grader=ScriptGrader(argv=("cp", "/source-reward.txt", "/logs/verifier/reward.txt"), environment=environment, answer_path=None, timeout=None,
                            collect=(VerifierCommand(argv=("bash", "-c", source_check), cwd="/app"),),
                            artifacts=(VerifierArtifact(source="/app/collected.txt", target="/source-reward.txt", kind=ArtifactKind.FILE),),
                            reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),))),
        resources=ResourceGroups(worker=(inline_resource("app/gold", b"gold"),), oracle=(inline_resource("solution/solve.sh", b"cp gold value\n"),)),
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS, docker_build=DockerBuildExecution.DECLARATIVE)
    machines = Machines(tmp_path / "sandboxes", disk_pool=object())
    original_create = machines.create

    async def create(spec):
        machine = await original_create(spec)
        machine.local("/tmp").mkdir()
        machine.local("/app/value").write_bytes((spec.source.context / "initial").read_bytes())
        return machine

    monkeypatch.setattr(machines, "create", create)
    monkeypatch.setattr(adapter, "DaytonaDeclarativeMachineFactory", lambda client, **kwargs: machines)
    trial = await Trial.create(TrialConfig(
        task=TaskConfig(path=directory), trial_name="nop", trials_dir=tmp_path / "trials",
        agent=AgentConfig(name="nop"),
        environment=EnvironmentConfig(type="daytona", kwargs={"provisioning": "declarative"}),
    ), host_capabilities=HostCapabilities(daytona=DaytonaConnection("fixture-key", "https://offline.invalid", "us")))
    result = await trial.run()
    assert result.exception_info is None, result.exception_info
    # The collect ran against the prepared workspace: the initial value scores zero.
    assert result.verifier_result.rewards == {"reward": 0.0}
    assert len(machines.machines) == 2 and all(machine.closed for machine in machines.machines)


@pytest.mark.asyncio
async def test_declarative_task_spec_accepts_attempt_timeout_argument(tmp_path, monkeypatch):
    """The campaign passes trial_attempt_timeout_sec to every Daytona task; the TaskSpec
    path pins the JOB provider wait policy that argument selects and must consume it
    instead of rejecting the whole attempt."""
    build = DockerBuildContext(files=(
        inline_resource("Dockerfile", b"FROM ubuntu:24.04\nWORKDIR /app\nCOPY initial value\n"),
        inline_resource("initial", b"base"),
    ))
    environment = EnvironmentRequirements(capabilities=("shell",), command_semantics=CommandSemantics.LINUX_PROCESS,
                                          docker_build=build, working_directory="/app")
    source_check = 'if [ "$(cat value)" = gold ]; then printf 1; else printf 0; fi > collected.txt'
    task = TaskSpec(
        id="declared-build-attempt-timeout", source=Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Replace value with gold."),)),
        answer_type=AnswerType.WORKSPACE_STATE, answer_format=PlainText(), environment_requirements=environment,
        grader=ScriptGrader(argv=("cp", "/source-reward.txt", "/logs/verifier/reward.txt"), environment=environment, answer_path=None, timeout=None,
                            collect=(VerifierCommand(argv=("bash", "-c", source_check), cwd="/app"),),
                            artifacts=(VerifierArtifact(source="/app/collected.txt", target="/source-reward.txt", kind=ArtifactKind.FILE),),
                            reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),))),
        resources=ResourceGroups(worker=(inline_resource("app/gold", b"gold"),), oracle=(inline_resource("solution/solve.sh", b"cp gold value\n"),)),
        integrity_contract=RootDeliveryContract(dependency_state=SharedDependencyState.AGENT_MUTABLE,
                           verifier_files=(DeliveredVerifierFile(name="state.sh", mode=0o755, sha256=hashlib.sha256(source_check.encode()).hexdigest()),),
                           undeclared_deadline=True),
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS, docker_build=DockerBuildExecution.DECLARATIVE)
    machines = Machines(tmp_path / "sandboxes", disk_pool=object())
    original_create = machines.create

    async def create(spec):
        machine = await original_create(spec)
        machine.local("/tmp").mkdir()
        machine.local("/app/value").write_bytes((spec.source.context / "initial").read_bytes())
        return machine

    monkeypatch.setattr(machines, "create", create)
    monkeypatch.setattr(adapter, "DaytonaDeclarativeMachineFactory", lambda client, **kwargs: machines)
    trial = await Trial.create(TrialConfig(
        task=TaskConfig(path=directory), trial_name="candidate", trials_dir=tmp_path / "trials",
        agent=AgentConfig(name="nop", model_name=None, kwargs={}),
        environment=EnvironmentConfig(type="daytona", kwargs={
            "provisioning": "declarative", "trial_attempt_timeout_sec": 900.0,
        }),
    ), host_capabilities=HostCapabilities(daytona=DaytonaConnection("fixture-key", "https://offline.invalid", "us")))
    result = await trial.run()
    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards == {"reward": 0.0}


@dataclass
class Machines:
    """Machine boundary: use real verifier subprocesses, with guest paths rooted in tmp_path."""

    root: Path
    backend = Backend.LOCAL
    cgroup_parent: Path = Path("/fixture/cgroup")
    disk_pool: object | None = None
    machines: list = field(default_factory=list)
    specifications: list = field(default_factory=list)
    requirements: list = field(default_factory=list)

    def check_environment(self, requirements, spec):
        self.requirements.append(requirements)

    async def create(self, spec):
        assert self.disk_pool is not None
        root = self.root / f"machine-{len(self.machines)}"
        (root / spec.workdir.lstrip("/")).mkdir(parents=True)
        machine = FileMachine(root=root, workdir=spec.workdir, env=dict(spec.env))
        machine.prepared_image = isinstance(spec.source, RegistryImage)
        self.machines.append(machine)
        self.specifications.append(spec)
        return machine


@pytest.mark.asyncio
async def test_daytona_trial_runs_the_framework_worker_on_the_host_local_factory(tmp_path, monkeypatch):
    """An environmentless grader on a Daytona trial runs host-side, not on Daytona.

    The 2026-12-04 Daytona-only grading ruling routes every machine to Daytona, whose
    factory accepts only registry images and build contexts. The in-process framework
    worker mounts the host's own interpreter read-only, so it is host-bound by
    construction: a Daytona trial carrying ``local_grader`` options runs it in the
    host-side LOCAL factory while the Daytona factory serves nothing for it.
    """
    task = exact_answer_task(
        RawRow("text", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="What is six plus six?",
        answers=("12",),
        ignore_case=False,
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    response = tmp_path / "response.json"
    response.write_text(json.dumps([{"role": "assistant", "content": "12"}]))
    framework = Machines(tmp_path / "framework-sandboxes")
    bind_factory(monkeypatch, framework, tmp_path / "framework-disks")
    daytona = Machines(tmp_path / "daytona-sandboxes", disk_pool=object())
    daytona.backend = Backend.DAYTONA

    def daytona_factory(client, **kwargs):
        def create(spec):
            raise AssertionError("The Daytona factory must not create the host-bound framework worker")

        daytona.create = create
        return daytona

    monkeypatch.setattr(adapter, "DaytonaDeclarativeMachineFactory", daytona_factory)
    trial = await Trial.create(
        TrialConfig(
            task=TaskConfig(path=directory),
            trial_name="text",
            environment=EnvironmentConfig(
                type="daytona",
                kwargs={
                    "provisioning": "declarative",
                    "trial_attempt_timeout_sec": 900.0,
                    "local_grader": {"disk_root": str(tmp_path / "framework-disks")},
                },
            ),
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="task-spec-response", kwargs={"response_path": str(response)}),
        ),
        host_capabilities=HostCapabilities(daytona=DaytonaConnection("fixture-key", "https://offline.invalid", "us")),
    )
    result = await trial.run()
    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards == {"reward": 1.0}
    assert len(framework.machines) == 1
    selected = framework.specifications[0]
    assert isinstance(selected.source, HostImage)
    assert (selected.cpus, selected.memory_mb, selected.storage_mb) == (1, 2048, 2048)
    assert framework.machines[0].closed
    assert TaskSpec.model_validate_json(framework.machines[0].local("/tests/task-spec.json").read_text()) == task


def bind_factory(monkeypatch, machines, disk_root):
    pool = object()
    qualified = []

    async def qualify(root):
        qualified.append(root)
        return pool

    def factory(**kwargs):
        # Bind the real provider signature: forwarding disk_root used to bypass this boundary.
        inspect.signature(LocalMachineFactory).bind(**kwargs)
        assert qualified == [disk_root]
        assert kwargs["disk_pool"] is pool
        machines.disk_pool = pool
        return machines

    monkeypatch.setattr(local_environments, "verified_local_disk_pool", qualify)
    monkeypatch.setattr(local_environments, "LocalMachineFactory", factory)


def original_task(name):
    return TaskSpec.model_validate_json((FIXTURES / f"{name}.json").read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["tau-rlvr1-repaired", "language-mixing"])
@pytest.mark.parametrize("missing_lock", [False, True])
async def test_physical_nop_writer_records_original_preparation_without_shell_exit_or_actor(
    tmp_path, monkeypatch, name, missing_lock
):
    task = original_task(name)
    packet = tmp_path / "source"
    write_harbor_task(task, packet, INITIAL_REQUIREMENTS)
    before = (packet / "task-spec.json").read_bytes()
    checksum = Task(packet).checksum
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    # Availability is an external artifact boundary; no task lock is installed by a judge worker.
    monkeypatch.setattr(adapter.StoragePath, "exists", lambda path: not missing_lock)
    root = tmp_path / "control"
    judge = verifyit_spec(task.grader)
    with running_review_server() as server:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"

        record = await run_negative_control(
            TrialConfig(
                task=TaskConfig(
                    path=packet, verifier_execution_requirements=INITIAL_REQUIREMENTS.model_dump(mode="json")
                ),
                trial_name="physical-nop",
                trials_dir=root / "trials",
                agent=AgentConfig(name="nop"),
                environment=EnvironmentConfig(
                    kwargs={"model_endpoint": endpoint, "model_name": judge.model, "disk_root": str(tmp_path / "disks")}
                ),
            ),
            NegativeControlSource(
                task_id=task.id,
                source_task_sha256=canonical_sha256(task.model_dump(mode="json")),
                source_task_checksum=checksum,
                task_sha256=canonical_sha256(task.model_dump(mode="json")),
                runtime_sha256=None,
                task_checksum=checksum,
                execution_requirements=INITIAL_REQUIREMENTS,
                verifier_execution_requirements=INITIAL_REQUIREMENTS,
            ),
            root,
            None,
            HostCapabilities(),
        )
        assert server.requests == []
    setup = json.loads((root / "setup-receipt.json").read_text())
    preparation = json.loads((root / "task-spec-preparation.json").read_text())
    assert setup["setup_exit_code"] is None
    assert setup["preparation_completed"] is not missing_lock
    assert record["hook_calls"] == (0 if missing_lock else 1)
    assert record["native_package_unchanged"] is True
    assert preparation["actor_required"] is False
    assert preparation["public_preparation_sha256"] == canonical_sha256(public_task_preparation(task))
    assert (root / "source-task-spec.json").read_bytes() == before == (packet / "task-spec.json").read_bytes()
    assert not (root / "original-public-setup.sh").exists()
    if missing_lock:
        assert record["trial_result"]["exception_info"]["exception_type"] == "FileNotFoundError"
        assert record["physical_verdict"] is None
        assert machines.machines == []
    else:
        assert record["physical_verdict"]["status"] == "scored"
        assert record["physical_verdict"]["reward"] == 0
        assert setup["environment_setup"] == record["trial_result"]["environment_setup"]
        assert len(machines.machines) == 1
        assert all(machine.closed for machine in machines.machines)


@pytest.mark.parametrize(
    "runtime,expected",
    [
        ({"task_machine": {"cpus": 2, "memory_mb": 4096, "storage_mb": 10240},
          "verifier_machine": {"cpus": 3, "memory_mb": 6144, "storage_mb": 20480}},
         [(2, 4096, 10240), (3, 6144, 20480)]),
        ({"task_machine": {"cpus": 2, "memory_mb": 4096}, "verifier_machine": {"storage_mb": 4096}},
         [(2, 4096, 2048), (1, 2048, 4096)]),
        ({"task_machine": {"cpus": 2, "memory_mb": 4096}, "verifier_machine": {"storage_mb": 4096}},
         [(2, 4096, 2048), (1, 4096, 4096)]),
    ],
)
@pytest.mark.asyncio
@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("grader_kind", ["script", "verifyit"])
async def test_source_budgets_reach_actor_and_verifier_allocations_independently(
    tmp_path, monkeypatch, runtime, expected, grader_kind, published
):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="offline.test/task@sha256:" + "a" * 64,
        working_directory="/app",
    )
    task = TaskSpec(
        id="role-budgets", source=Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Return 42."),)),
        environment_requirements=environment, answer_type=AnswerType.TEXT, answer_format=PlainText(),
        grader=ScriptGrader(argv=("python3", "/tests/check.py"), cwd="/app", environment=environment,
                            answer_path="/app/answer.txt"),
        resources=ResourceGroups(verifier=(inline_resource(
            "check.py", b"from pathlib import Path\nprint(float(Path('answer.txt').read_text() == '42'))\n"
        ),)),
    )
    if grader_kind == "verifyit":
        reference = exact_answer_task(
            RawRow("role-budgets", task.source, {}), prompt="Return 42.", answers=("42",), ignore_case=False
        )
        task = task.model_copy(update={"grader": reference.grader})
    directory = tmp_path / "task"
    actor_shape = INITIAL_REQUIREMENTS.model_copy(update={
        name: value for name, value in runtime["task_machine"].items() if value is not None
    })
    verifier_shape = INITIAL_REQUIREMENTS.model_copy(update=dict(zip(("cpus", "memory_mb", "storage_mb"), expected[1])))
    if published:
        task = task.model_copy(update={
            "execution_requirements": actor_shape, "verifier_execution_requirements": verifier_shape
        })
    write_harbor_task(task, directory, actor_shape)
    write_source_runtime(task, runtime, directory)
    response = tmp_path / "response.json"
    response.write_text(json.dumps([{"role": "assistant", "content": "42"}]))
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    trial = await Trial.create(TrialConfig(
        task=TaskConfig(path=directory, verifier_execution_requirements=(
            verifier_shape.model_dump(mode="json") if not published else None
        )), trial_name="role-budgets", trials_dir=tmp_path / "trials",
        environment=EnvironmentConfig(kwargs={"disk_root": str(tmp_path / "disks")}),
        agent=AgentConfig(name="task-spec-response", kwargs={"response_path": str(response)}),
    ))
    result = await trial.run()
    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards == {"reward": 1.0}
    assert [(spec.cpus, spec.memory_mb, spec.storage_mb) for spec in machines.specifications] == expected
    assert result.config.task.verifier_execution_requirements == verifier_shape.model_dump(mode="json")
    assert all(machine.closed for machine in machines.machines)


def declared_oracle(task):
    return OracleCommand("bash ../solution/solve.sh", answer_file=grader_workspace(task.grader) + "/answer.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("final_finish,refusal", [("stop", None), ("length", None), ("stop", "Cannot answer")])
async def test_candidate_preserves_tool_wire_history_across_turns(tmp_path, monkeypatch, final_finish, refusal):
    task = exact_answer_task(
        RawRow("tool-replay", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="Use the shell, then return 42.", answers=("42",), ignore_case=False,
    ).model_copy(update={"environment_requirements": EnvironmentRequirements(
        capabilities=("shell",), command_semantics=CommandSemantics.LINUX_PROCESS, working_directory="/workspace",
    )})
    requests = []
    arguments = json.dumps({"command": "printf replay > marker"})

    def response(request):
        requests.append(json.loads(request.content))
        message = {"role": "assistant", "content": "42", "refusal": refusal}
        finish = final_finish
        if len(requests) == 1:
            message = {"role": "assistant", "content": "", "tool_calls": [{
                "id": "shell-1", "type": "function", "function": {"name": "shell", "arguments": arguments},
            }]}
            finish = "tool_calls"
        return httpx.Response(200, json={
            "id": f"reply-{len(requests)}", "object": "chat.completion", "created": 0, "model": "candidate",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    real_client = agents.AsyncOpenAI
    monkeypatch.setattr(agents, "AsyncOpenAI", lambda **kwargs: real_client(
        **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(response)),
    ))
    agent = agents.TaskSpecChatAgent(
        logs_dir=tmp_path / "agent", model_name="openai/candidate", model_alias="openai/candidate",
        api_base="https://candidate.fixture/v1", max_turns=2, max_tokens=128,
        request_parameters={"temperature": 0.7},
    )
    actor_root = tmp_path / "actor"
    (actor_root / "workspace").mkdir(parents=True)
    machine = FileMachine(root=actor_root, workdir="/workspace")
    limits = RolloutLimits(max_turns=2, max_total_tokens=None, model_turn_timeout=5, tool_turn_timeout=5,
                          total_turn_timeout=10, attempt_timeout=15, verifier_timeout=5, cleanup_timeout=1)
    attempt = await agent.run_task(task, machine, limits)
    assert (actor_root / "workspace/marker").read_text() == "replay"
    assert requests[1]["messages"][1]["tool_calls"][0]["function"]["arguments"] == arguments
    assert requests[1]["messages"][-1]["role"] == "tool"
    assert attempt.conversation.events[-1].content == "42"
    assert asdict(attempt.reply_status) == {
        "origin": "provider",
        "finish_reason": final_finish,
        "truncated": final_finish == "length",
        "provider_refusal": refusal is not None,
        "tool_events": (),
    }


@pytest.mark.asyncio
async def test_repository_provider_uses_original_task_through_trial_and_grading(tmp_path, monkeypatch):
    state = {"repository": "fixture/product", "source_ref": "source-commit", "workspace": "/product"}
    task = exact_answer_task(
        RawRow("repository-provider", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="Use the shell in the product workspace, then return 42.", answers=("42",), ignore_case=False,
    ).model_copy(update={"environment_requirements": EnvironmentRequirements(
        capabilities=("shell",), command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="fixture@sha256:" + "0" * 64,
        tool_providers={"shell": ProviderRequirement(action_interface=REPOSITORY_INTERFACE, initial_state=state)},
    )})
    original = task.model_dump_json()
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    requests = []

    def response(request):
        requests.append(json.loads(request.content))
        message = {"role": "assistant", "content": "42"}
        finish = "stop"
        if len(requests) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "source-shell", "type": "function", "function": {
                    "name": "shell", "arguments": json.dumps({"command": "printf changed > product.txt; cat product.txt"}),
                },
            }]}
            finish = "tool_calls"
        return httpx.Response(200, json={
            "id": f"reply-{len(requests)}", "object": "chat.completion", "created": 0, "model": "candidate",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    real_client = agents.AsyncOpenAI
    monkeypatch.setattr(agents, "AsyncOpenAI", lambda **kwargs: real_client(
        **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(response)),
    ))
    trial = await Trial.create(TrialConfig(
        task=TaskConfig(path=directory), trial_name="repository-provider", trials_dir=tmp_path / "trials",
        agent=AgentConfig(name="task-spec-chat", model_name="openai/candidate", kwargs={
            "api_base": "https://candidate.fixture/v1", "max_turns": 2, "max_tokens": 128,
            "request_parameters": {"temperature": 0.7},
        }),
        environment=EnvironmentConfig(kwargs={"disk_root": str(tmp_path / "disks")}),
    ))
    result = await trial.run()
    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards == {"reward": 1.0}
    assert machines.machines[0].local("/product/product.txt").read_text() == "changed"
    assert json.loads(requests[1]["messages"][-1]["content"])["stdout"] == "changed"
    assert [tool["function"]["name"] for tool in requests[0]["tools"]] == ["shell"]
    binding = json.loads((tmp_path / "trials/repository-provider/tool-providers.json").read_text())
    assert binding == {
        "task_sha256": canonical_sha256(task.model_dump(mode="json")),
        "providers": {"shell": {"action_interface": REPOSITORY_INTERFACE, "initial_state": state}},
    }
    assert task.model_dump_json() == original
    assert (directory / "task-spec.json").read_text().strip() == original


@pytest.mark.parametrize(
    "answer,reward,exit_code,timed_out,custom_workspace,worker_input",
    [("42", 1.0, 0, False, None, None), ("41", 0.0, 0, False, None, None),
     ("42", 1.0, 7, False, None, None), ("42", 0.0, -1, True, None, None),
     ("42", 1.0, 0, False, "/custom-grader", None), ("42", 1.0, 0, False, None, b"42\n")],
)
@pytest.mark.asyncio
@pytest.mark.parametrize("runtime_in_config", [False, True])
async def test_actorless_original_command_runs_in_grader_environment_and_preserves_answer(
    tmp_path, monkeypatch, answer, reward, exit_code, timed_out, custom_workspace, worker_input, runtime_in_config
):
    task = exact_answer_task(
        RawRow("original-command", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="Return the answer as text.",
        answers=("42",),
        ignore_case=False,
    )
    environment = EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="fixture-lock")
    task = task.model_copy(
        update={
            "grader": task.grader.model_copy(update={"environment": environment}),
            "resources": ResourceGroups(
                oracle=(
                    inline_resource(
                        "solution/solve.sh",
                        f"#!/bin/bash\nset -eu\nprintf '{answer}\\n' > answer.txt\nexit {exit_code}\n".encode(),
                    ),
                )
            ),
        }
    )
    if worker_input is not None:
        task = task.model_copy(update={"resources": ResourceGroups(
            worker=(inline_resource("app/input.txt", worker_input),),
            oracle=(inline_resource("solution/solve.sh", b"cat input.txt > answer.txt\n"),),
        )})
    task = task.model_copy(update={"resources": task.resources.model_copy(update={
        "oracle": tuple(resource.model_copy(update={"mode": "0750", "mtime_ns": 123000000456}) for resource in task.resources.oracle),
    })})
    if custom_workspace is not None:
        task = task.model_copy(update={
            "grader": ScriptGrader(
                argv=("python3", "/tests/check.py"), cwd=custom_workspace,
                answer_path=custom_workspace + "/answer.txt", environment=environment,
            ),
            "resources": task.resources.model_copy(update={
                "verifier": (inline_resource("check.py", b"from pathlib import Path\nprint(float(Path('answer.txt').read_text().strip() == '42'))\n"),),
            }),
        })
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    runtime = {"task_machine": {"network": "deny"}, "verifier_machine": {
        "network": "allow", "cpus": 3, "memory_mb": 6144, "storage_mb": 10240
    }}
    binding = TaskSpecRuntimeBinding(task_sha256=canonical_sha256(task.model_dump(mode="json")),
        runtime_sha256=canonical_sha256(runtime), runtime=runtime)
    if not runtime_in_config:
        write_source_runtime(task, runtime, directory)
    write_oracle_command(task, runtime, declared_oracle, directory, source_revision="a" * 40)
    original_files = {path.relative_to(directory): path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    monkeypatch.setattr(adapter.StoragePath, "exists", lambda path: True)
    monkeypatch.setattr("taskcompendium.runtime.environment.local_runtime", lambda path: LockedRuntime(tmp_path))
    original_run = FileMachine.run
    command_deadlines = []

    async def source_boundary(machine, command):
        if command.argv == ("/bin/bash", "-lc", "bash ../solution/solve.sh"):
            source = machine.local("/solution/solve.sh")
            assert source.stat().st_mtime_ns == 123000000456
            assert source.stat().st_mode & 0o777 == 0o750
            command_deadlines.append(command.timeout)
            if timed_out:
                return Result(exit_code, b"partial oracle log", b"", False, False, ExitReason.TIMED_OUT)
        return await original_run(machine, command)

    monkeypatch.setattr(FileMachine, "run", source_boundary)
    trial = await Trial.create(
        TrialConfig(
            task=TaskConfig(path=directory, source_runtime=binding.model_dump(mode="json") if runtime_in_config else None),
            trial_name="original-command",
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="oracle"),
            environment=EnvironmentConfig(kwargs={"disk_root": str(tmp_path / "disks")}),
        )
    )
    result = await trial.run()
    assert {path.relative_to(directory): path.read_bytes() for path in directory.rglob("*") if path.is_file()} == original_files
    assert command_deadlines == [INITIAL_REQUIREMENTS.agent_timeout_sec]
    assert all(spec.network is NetworkPolicy.ALLOW for spec in machines.specifications)
    assert all((spec.cpus, spec.memory_mb, spec.storage_mb) == (3, 6144, 10240) for spec in machines.specifications)
    network = TaskNetworkPolicyReceipt.model_validate_json((trial.paths.trial_dir / "network-policy.json").read_text())
    assert network.actor_effective is None
    assert not network.actor_required
    assert network.verifier_effective is NetworkPolicy.ALLOW
    assert all(machine.closed for machine in machines.machines)
    assert (trial.paths.agent_dir / "resource-usage.json").is_file()
    if timed_out:
        assert result.exception_info.exception_type == "AgentTimeoutError"
        assert not (trial.paths.agent_dir / "answer.bin").exists()
        assert (trial.paths.agent_dir / "oracle.txt").read_bytes() == b"partial oracle log"
        return
    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards == {"reward": reward}
    assert (trial.paths.agent_dir / "answer.bin").read_bytes() == f"{answer}\n".encode()
    assert (trial.paths.agent_dir / "exit-code.txt").read_text() == str(exit_code)
    assert len(machines.machines) == 2
    assert all(requirements.packages_lock == environment.packages_lock for requirements in machines.requirements)
    grader = machines.machines[-1]
    conversation = ConversationTrace.model_validate_json((trial.paths.agent_dir / "conversation.json").read_text())
    assert conversation.events == (*task.context.events, TextMessage(role="assistant", content=f"{answer}\n"))
    assert not grader.local("/solution/solve.sh").exists()


@pytest.mark.parametrize("actor_required", [False, True])
@pytest.mark.parametrize("changed_field", ["task_sha256", "runtime_sha256"])
@pytest.mark.parametrize("runtime_in_config", [False, True])
@pytest.mark.asyncio
async def test_changed_original_command_binding_allocates_no_machine(tmp_path, monkeypatch, actor_required, changed_field, runtime_in_config):
    task = exact_answer_task(
        RawRow("bound-command", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="Return 42.", answers=("42",), ignore_case=False,
    ).model_copy(update={"resources": ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"exit 0\n"),))})
    if actor_required:
        task = task.model_copy(
            update={"environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="fixture-lock",
                setup_commands=("touch setup-ran",),
            )}
        )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    write_oracle_command(
        task, {}, declared_oracle, directory, source_revision="a" * 40,
    )
    binding = json.loads((directory / ORACLE_COMMAND_FILE).read_text())
    runtime_binding = TaskSpecRuntimeBinding(task_sha256=canonical_sha256(task.model_dump(mode="json")), runtime_sha256=canonical_sha256({}), runtime={})
    if not runtime_in_config:
        write_source_runtime(task, {}, directory)
    binding[changed_field] = "0" * 64
    (directory / ORACLE_COMMAND_FILE).write_text(json.dumps(binding))
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    with pytest.raises(ValueError, match="belongs to another TaskSpec|differs from the preserved source runtime"):
        await Trial.create(
            TrialConfig(
                task=TaskConfig(path=directory, source_runtime=runtime_binding.model_dump(mode="json") if runtime_in_config else None), trial_name="changed-command", trials_dir=tmp_path / "trials",
                agent=AgentConfig(name="oracle"),
                environment=EnvironmentConfig(kwargs={"disk_root": str(tmp_path / "disks")}),
            )
        )
    assert machines.machines == []
    assert not list(tmp_path.rglob("setup-ran"))


@pytest.mark.parametrize("actor_required", [False, True])
@pytest.mark.parametrize("role", [RuntimeRole.ORACLE_CONTROL, RuntimeRole.SOURCE_GRADER])
@pytest.mark.parametrize("failure", [None, "wrong_import", "timeout", "nonzero", "host_timeout", "transport"])
@pytest.mark.asyncio
async def test_protected_runtime_records_actual_role_and_stops_wrong_import_before_source(
    tmp_path, monkeypatch, role, failure, actor_required
):
    task = exact_answer_task(
        RawRow("protected-runtime", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="Return 42.", answers=("42",), ignore_case=False,
    )
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        packages_lock="fixture-lock",
        working_directory="/app",
        setup_commands=("touch setup-ran",),
    )
    task = task.model_copy(update={
        "grader": task.grader.model_copy(update={"environment": environment}),
        "resources": ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"printf '42\\n' > answer.txt\n"),)),
    })
    if actor_required:
        task = task.model_copy(update={"environment_requirements": environment})
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    write_oracle_command(
        task, {}, declared_oracle, directory, source_revision="a" * 40,
    )
    expected = ExpectedRuntime(
        python_version=(3, 12), verifyit_root="/frozen/verifyit", lock_sha256="e" * 64,
        files={"/frozen/verifyit/grade.py": RuntimeFile(sha256="d" * 64, mode=0o644)},
    )
    write_runtime_binding(task, {}, {role: expected}, directory)
    observed = {
        "executable": "/venv/bin/python3", "version": [3, 12, 15], "prefix": "/venv",
        "import_path": ["", "/frozen"],
        "module_origins": {"verifyit": "/frozen/verifyit/__init__.py",
                           "verifyit.grade": "/current/verifyit/grade.py" if failure == "wrong_import" else "/frozen/verifyit/grade.py"},
        "files": {"/frozen/verifyit/grade.py": {"sha256": "d" * 64, "mode": 0o644}},
        "lock_path": "/requirements.lock", "lock_sha256": "e" * 64,
    }
    original_run = FileMachine.run

    async def runtime_boundary(machine, command):
        if command.argv[:3] == ("python3", "-c", RUNTIME_OBSERVATION_SCRIPT):
            assert command.cwd == "/"
            assert 0 < command.timeout <= INITIAL_REQUIREMENTS.verifier_timeout_sec
            if failure == "host_timeout":
                await asyncio.Event().wait()
            if failure == "transport":
                raise OSError("probe transport unavailable")
            if failure == "timeout":
                return Result(-1, b"partial probe", b"probe timed out", False, False, ExitReason.TIMED_OUT)
            if failure == "nonzero":
                return Result(1, b"", b"missing runtime dependency", False, False, ExitReason.EXITED)
            return Result(0, json.dumps(observed).encode(), b"", False, False, ExitReason.EXITED)
        return await original_run(machine, command)

    monkeypatch.setattr(FileMachine, "run", runtime_boundary)
    if failure == "host_timeout":
        monkeypatch.setattr(adapter, "RUNTIME_OBSERVATION_TIMEOUT", 0.01)
    monkeypatch.setattr(adapter.StoragePath, "exists", lambda path: True)
    monkeypatch.setattr("taskcompendium.runtime.environment.local_runtime", lambda path: LockedRuntime(tmp_path))
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    trial = await Trial.create(TrialConfig(
        task=TaskConfig(path=directory), trial_name="protected-runtime", trials_dir=tmp_path / "trials",
        agent=AgentConfig(name="oracle"), environment=EnvironmentConfig(kwargs={"disk_root": str(tmp_path / "disks")}),
    ))
    result = await trial.run()
    artifacts = trial.paths.agent_dir if role is RuntimeRole.ORACLE_CONTROL else trial.paths.verifier_dir
    if failure == "host_timeout":
        observation = json.loads((artifacts / "protected-runtime-failure.json").read_text())
        assert observation["role"] == role.value
        assert observation["status"] == "infrastructure_pending"
        assert observation["stdout"] is None
    else:
        observation = json.loads((artifacts / "protected-runtime.json").read_text())
        assert observation["role"] == role.value
        if failure == "transport":
            assert observation["stdout"] is None
            assert observation["exit_code"] is None
            assert observation["exception_type"] == "OSError"
        elif failure not in {"timeout", "nonzero"}:
            assert json.loads(observation["stdout"]) == observed
    assert all(machine.closed for machine in machines.machines)
    if failure is not None:
        assert result.exception_info.exception_type == "RuntimeServiceError"
        assert result.verifier_result is None
        if role is RuntimeRole.ORACLE_CONTROL:
            assert not machines.machines[0].local("/solution/solve.sh").exists()
            assert not machines.machines[0].local("/app/setup-ran").exists()
        else:
            assert not machines.machines[-1].local("/tests/task-spec.json").exists()
            assert not machines.machines[-1].local("/app/setup-ran").exists()
    else:
        assert result.exception_info is None, result.exception_info
        assert result.verifier_result.rewards == {"reward": 1.0}


@pytest.mark.parametrize(
    "agent_name,reward",
    [("task-spec-chat", 0.0), ("task-spec-chat", 1.0), ("oracle", 0.0), ("oracle", 1.0), ("nop", 0.0)],
)
@pytest.mark.parametrize("name", ["tau", "tau-rlvr1-repaired", "tau-rlvr2-repaired", "language-mixing"])
@pytest.mark.asyncio
async def test_converted_judge_task_preserves_contract_through_production_trial(
    tmp_path, monkeypatch, name, reward, agent_name
):
    task = original_task(name)
    original = task.model_dump_json()
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    assert json.loads((directory / "instruction.md").read_text()) == conversation_messages(task.context.events)
    assert TaskSpec.model_validate_json((directory / "task-spec.json").read_text()) == task
    assert not list(directory.rglob("Dockerfile"))
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    # Frozen locks are an external artifact boundary; these tests do not qualify their availability.
    monkeypatch.setattr(adapter.StoragePath, "exists", lambda path: True)
    locks = []

    def locked_runtime(path):
        locks.append(path)
        return LockedRuntime(tmp_path)

    monkeypatch.setattr("taskcompendium.runtime.environment.local_runtime", locked_runtime)
    candidate_requests = []
    if task.final_tools:
        candidate = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "candidate-call",
                    "type": "function",
                    "function": {"name": task.final_tools[0].name, "arguments": "{}"},
                }
            ],
        }
        finish = "tool_calls"
    else:
        candidate = {"role": "assistant", "content": "A candidate response."}
        finish = "stop"

    def candidate_response(request):
        candidate_requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "candidate-response",
                "object": "chat.completion",
                "created": 0,
                "model": "candidate",
                "choices": [{"index": 0, "message": candidate, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 8,
                    "total_tokens": 18,
                },
            },
        )

    if agent_name == "oracle":
        (directory / "solution").mkdir()
        (directory / "solution/response.json").write_text(json.dumps([candidate]))

    real_client = agents.AsyncOpenAI
    monkeypatch.setattr(
        agents,
        "AsyncOpenAI",
        lambda **kwargs: real_client(
            **kwargs,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(candidate_response)),
        ),
    )
    with running_review_server() as server:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        judge = verifyit_spec(task.grader)
        label = next(label for label, score in judge.label_scores.items() if score == reward)
        server.judge_replies.append(JudgeReply(label))

        trial = await Trial.create(
            TrialConfig(
                task=TaskConfig(path=directory),
                trial_name="task-spec",
                trials_dir=tmp_path / "trials",
                agent=AgentConfig(
                    name=agent_name,
                    model_name="openai/candidate" if agent_name == "task-spec-chat" else None,
                    kwargs=(
                        {
                            "api_base": "https://candidate.fixture/v1",
                            "max_turns": 1,
                            "max_tokens": 128,
                            "request_parameters": {"temperature": 0.7, "top_p": 0.95, "extra_body": {"top_k": 20}},
                        }
                        if agent_name == "task-spec-chat"
                        else {}
                    ),
                ),
                environment=EnvironmentConfig(
                    kwargs={"model_endpoint": endpoint, "model_name": judge.model, "disk_root": str(tmp_path / "disks")}
                ),
            )
        )
        result = await trial.run()
        assert result.exception_info is None, result.exception_info
        assert result.verifier_result.rewards == {"reward": reward}
        if agent_name != "nop":
            assert len(server.requests) == 1
            assert server.requests[0]["model"] == judge.model
            assert judge.references[0] in server.requests[0]["messages"][-1]["content"]
        else:
            conversation = ConversationTrace.model_validate_json(
                machines.machines[-1].local("/tests/conversation.json").read_text()
            )
            assert conversation.events[-1].content == ""
    if agent_name == "task-spec-chat":
        assert candidate_requests[0]["messages"] == conversation_messages(task.context.events)
        assert {key: candidate_requests[0][key] for key in ("temperature", "top_p", "top_k", "max_tokens")} == {
            "temperature": 0.7, "top_p": 0.95, "top_k": 20, "max_tokens": 128,
        }
    else:
        assert candidate_requests == []
    if agent_name == "task-spec-chat":
        assert candidate_requests[0].get("tools", []) == [
            {"type": "function", "function": tool.model_dump(exclude_none=True)} for tool in task.final_tools
        ]
    assert locks == []  # The production judge service does not install SDK packages in the task environment.
    assert len(machines.machines) == 1  # No synthetic actor environment for either source.
    selected = machines.specifications[0]
    assert (selected.cpus, selected.memory_mb, selected.storage_mb) == (1, 2048, 2048)
    machine = machines.machines[0]
    assert machine.closed
    assert TaskSpec.model_validate_json(machine.local("/tests/task-spec.json").read_text()) == task
    verdict = json.loads((trial.paths.verifier_dir / "verdict.json").read_text())
    assert (verdict["status"], verdict["reward"]) == ("scored", reward)
    assert (trial.paths.verifier_dir / "verdict.json").read_bytes() == machine.local(
        "/logs/verifier/verdict.json"
    ).read_bytes()
    assert task.model_dump_json() == original
    assert all(
        resource.path not in {str(path.relative_to(machine.root)) for path in machine.root.rglob("*")}
        for resource in task.resources.oracle
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [
    {"tools": []}, {"tool_choice": "none"}, {"parallel_tool_calls": False},
    {"extra_body": {"tools": []}}, {"extra_body": {"chat_template_kwargs": {"tools": []}}},
])
async def test_candidate_sampling_cannot_replace_original_task_tools(tmp_path, monkeypatch, override):
    task = original_task("tau")
    original = task.model_dump_json()
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    calls = []
    monkeypatch.setattr(agents, "AsyncOpenAI", lambda **kwargs: calls.append(kwargs))
    with pytest.raises(ValueError, match="sampling and template|task interface"):
        await Trial.create(TrialConfig(
            task=TaskConfig(path=directory), trial_name="tool-replacement", trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="task-spec-chat", model_name="openai/candidate", kwargs={
                "api_base": "https://candidate.fixture/v1", "max_turns": 1, "max_tokens": 128,
                "request_parameters": override,
            }),
        ))
    assert calls == []
    assert TaskSpec.model_validate_json((directory / "task-spec.json").read_text()).model_dump_json() == original


@pytest.mark.asyncio
async def test_tau_missing_original_lock_stops_before_candidate_or_machine(tmp_path, monkeypatch):
    task = original_task("tau")
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    monkeypatch.setattr(adapter.StoragePath, "exists", lambda path: False)
    allocations = []
    monkeypatch.setattr(local_environments, "LocalMachineFactory", lambda **kwargs: allocations.append(kwargs))
    trial = await Trial.create(
        TrialConfig(
            task=TaskConfig(path=directory),
            trial_name="missing-lock",
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="nop"),
        )
    )
    result = await trial.run()
    assert result.exception_info.exception_type == "FileNotFoundError"
    assert task.grader.environment.packages_lock in result.exception_info.exception_message
    assert result.verifier_result is None
    assert allocations == []


@pytest.mark.parametrize("resources", [{"gpus": 1}, {"tpu": {"type": "v6e", "topology": "2x4"}}], ids=["gpu", "tpu"])
@pytest.mark.asyncio
async def test_task_spec_local_hardware_policy_rejects_before_allocation(tmp_path, monkeypatch, resources):
    directory = tmp_path / "task"
    write_harbor_task(original_task("language-mixing"), directory, INITIAL_REQUIREMENTS)
    path = directory / "task.toml"
    document = tomlkit.parse(path.read_text())
    document["environment"].update(resources)
    path.write_text(tomlkit.dumps(document))
    allocations = []
    monkeypatch.setattr(local_environments, "LocalMachineFactory", lambda **kwargs: allocations.append(kwargs))
    with pytest.raises(ValueError, match="GPU and TPU allocations are unsupported"):
        await Trial.create(
            TrialConfig(
                task=TaskConfig(path=directory),
                trial_name="unsupported-hardware",
                trials_dir=tmp_path / "trials",
                agent=AgentConfig(name="nop"),
            )
        )
    assert allocations == []


@pytest.mark.asyncio
async def test_environmentless_grader_runs_inside_declared_limits_without_actor(tmp_path, monkeypatch):
    task = exact_answer_task(
        RawRow("text", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="What is six plus six?",
        answers=("12",),
        ignore_case=False,
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    response = tmp_path / "response.json"
    response.write_text(json.dumps([{"role": "assistant", "content": "12"}]))
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    trial = await Trial.create(
        TrialConfig(
            task=TaskConfig(path=directory),
            trial_name="text",
            environment=EnvironmentConfig(kwargs={"disk_root": str(tmp_path / "disks")}),
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="task-spec-response", kwargs={"response_path": str(response)}),
        )
    )
    result = await trial.run()
    assert result.exception_info is None, result.exception_info
    assert result.verifier_result.rewards == {"reward": 1.0}
    assert len(machines.machines) == 1
    selected = machines.specifications[0]
    assert (selected.cpus, selected.memory_mb, selected.storage_mb) == (1, 2048, 2048)
    assert machines.machines[0].closed
    assert TaskSpec.model_validate_json(machines.machines[0].local("/tests/task-spec.json").read_text()) == task


@pytest.mark.parametrize(
    "name,model", [("financebench", "selected-judge"), ("financebench", None), ("language-mixing", "conflicting-judge")]
)
@pytest.mark.asyncio
async def test_judge_model_selection_respects_source_delegation(tmp_path, monkeypatch, name, model):
    task = (
        convert_finance(
            RawRow(
                "finance",
                Source(dataset="PatronusAI/financebench", revision="fixture-pin", row="0", importer_revision="1"),
                {"evidence_text": "Revenue was 42 dollars.", "question": "What was revenue?", "answer": "42 dollars"},
            ),
            ConversionContext(inputs={}, grader_environment=None),
        )
        if name == "financebench"
        else original_task(name)
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    original = (directory / "task-spec.json").read_bytes()
    response = tmp_path / "response.json"
    if model == "selected-judge":
        response.write_text(json.dumps([{"role": "assistant", "content": "42 dollars"}]))
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    monkeypatch.setattr(adapter.StoragePath, "exists", lambda path: True)
    with running_review_server() as server:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        server.judge_replies.append(JudgeReply("correct"))

        kwargs = {"model_endpoint": endpoint, "disk_root": str(tmp_path / "disks")}
        if model is not None:
            kwargs["model_name"] = model
        trial = await Trial.create(
            TrialConfig(
                task=TaskConfig(path=directory),
                trial_name="judge-model",
                trials_dir=tmp_path / "trials",
                agent=AgentConfig(name="task-spec-response", kwargs={"response_path": str(response)}),
                environment=EnvironmentConfig(kwargs=kwargs),
            )
        )
        result = await trial.run()
        if model == "selected-judge":
            assert result.exception_info is None, result.exception_info
            assert result.verifier_result.rewards == {"reward": 1.0}
            assert server.requests[0]["model"] == model
            assert len(machines.machines) == 1
        else:
            assert result.exception_info.exception_type == "ValueError"
            assert result.verifier_result is None
            assert server.requests == []
            assert machines.machines == []
            assert not response.exists()  # A missing model must fail before candidate execution.
    assert (directory / "task-spec.json").read_bytes() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["provider_outage", "input_budget"])
async def test_unserved_candidate_requests_retain_history_without_scoring(tmp_path, monkeypatch, failure):
    task = exact_answer_task(
        RawRow("outage", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="Use the shell, then answer 42.",
        answers=("42",),
        ignore_case=False,
    ).model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                capabilities=("shell", "filesystem"),
                command_semantics=CommandSemantics.LINUX_PROCESS,
                packages_lock="fixture-lock",
                working_directory="/app",
            )
        }
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    monkeypatch.setattr(adapter.StoragePath, "exists", lambda path: True)
    monkeypatch.setattr("taskcompendium.runtime.environment.local_runtime", lambda path: LockedRuntime(tmp_path))
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        if len(requests) == 2:
            if failure == "input_budget":
                return httpx.Response(400, json={"error": {"code": "input_budget_unserved"}})
            return httpx.Response(503, json={"error": {"message": "provider unavailable", "type": "server_error"}})
        return httpx.Response(
            200,
            json={
                "id": "shell-turn",
                "object": "chat.completion",
                "created": 0,
                "model": "candidate",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "shell-call",
                                    "type": "function",
                                    "function": {
                                        "name": "shell",
                                        "arguments": json.dumps({"command": "printf 'partial observation\\n'"}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
            },
        )

    real_client = agents.AsyncOpenAI
    monkeypatch.setattr(
        agents,
        "AsyncOpenAI",
        lambda **kwargs: real_client(
            **kwargs,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ),
    )
    trial = await Trial.create(
        TrialConfig(
            task=TaskConfig(path=directory),
            trial_name="provider-outage",
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(
                name="task-spec-chat",
                model_name="openai/candidate",
                kwargs={
                    "api_base": "https://candidate.fixture/v1",
                    "max_turns": 3,
                    "max_tokens": 128,
                    "request_parameters": {"temperature": 0.7},
                },
            ),
            environment=EnvironmentConfig(kwargs={"disk_root": str(tmp_path / "disks")}),
        )
    )
    result = await trial.run()
    assert len(requests) == 2
    assert result.exception_info.exception_type == "RolloutInterrupted"
    assert result.verifier_result is None
    assert not (trial.paths.verifier_dir / "verdict.json").exists()
    trace = ConversationInput.model_validate_json((trial.paths.agent_dir / "model-input.json").read_text())
    messages = conversation_messages(trace.events)
    assert any(
        message["role"] == "tool" and json.loads(message["content"])["stdout"] == "partial observation\n"
        for message in messages
    )
    assert len(machines.machines) == 1
    assert machines.machines[0].closed


@pytest.mark.parametrize("exit_code", [0, 1])
@pytest.mark.parametrize("packaging", ["lock", "image"])
@pytest.mark.parametrize(
    "actor_network,verifier_network,cleanup_failure,grader_network",
    [(NetworkPolicy.ALLOW, NetworkPolicy.DENY, None, False),
     (NetworkPolicy.DENY, NetworkPolicy.ALLOW, None, False),
     (NetworkPolicy.ALLOW, NetworkPolicy.DENY, "verifier", False),
     (NetworkPolicy.ALLOW, NetworkPolicy.DENY, "startup", False),
     (NetworkPolicy.ALLOW, NetworkPolicy.DENY, "factory", False),
     (None, None, None, False),
     (None, None, None, True),
     (NetworkPolicy.DENY, None, None, True),
     (NetworkPolicy.DENY, NetworkPolicy.DENY, None, True)],
)
@pytest.mark.asyncio
async def test_actor_files_and_private_grader_remain_in_their_declared_roles(
    tmp_path, monkeypatch, exit_code, packaging, actor_network, verifier_network, cleanup_failure, grader_network
):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/app",
        **(
            {"docker_image": "offline.test/task@sha256:" + "a" * 64}
            if packaging == "image"
            else {"packages_lock": "fixture-lock"}
        ),
    )
    script = (
        b"import json,pathlib,stat,sys\np=pathlib.Path(sys.argv[1])\n"
        b"assert p.read_bytes()==b'41\\n'\nassert stat.S_IMODE(p.stat().st_mode)==0o750\n"
        b"assert p.stat().st_mtime_ns==123000000456\n"
        b"assert pathlib.Path(sys.argv[2]).read_text()=='42'\n"
        b"pathlib.Path(sys.argv[3]).write_text(json.dumps({'status':'scored','reward':1,'detail':{}}))\n"
        + f"raise SystemExit({exit_code})\n".encode()
    )
    public = inline_resource("app/value.txt", b"41\n").model_copy(update={"mode": "0750", "mtime_ns": 123000000456})
    task = TaskSpec(
        id="files",
        source=Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        context=ConversationInput(
            events=(TextMessage(role="user", content="Read /app/value.txt and return its successor."),)
        ),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        resources=ResourceGroups(worker=(public,), verifier=(inline_resource("check.py", script),)),
        grader=ScriptGrader(
            argv=("python3", "/tests/check.py", "/app/value.txt", "/app/answer.txt", "/logs/verifier/verdict.json"),
            cwd="/app",
            environment=environment.model_copy(update={"capabilities": ("network",) if grader_network else ()}),
            answer_path="/app/answer.txt",
            reward=FileReward(
                files=(RewardFile(path="/logs/verifier/verdict.json", format=RewardFileFormat.VERDICT_JSON),)
            ),
        ),
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    runtime = {
        role: {"network": policy.value}
        for role, policy in (("task_machine", actor_network), ("verifier_machine", verifier_network))
        if policy is not None
    }
    write_source_runtime(task, runtime, directory)
    response = tmp_path / "response.json"
    response.write_text(json.dumps([{"role": "assistant", "content": "42"}]))
    class NetworkCheckingMachines(Machines):
        def check_environment(self, requirements, spec):
            check_execution_requirements(
                requirements, spec, semantics=CommandSemantics.LINUX_PROCESS,
                capabilities=frozenset({"network"}),
                image_reference=spec.source.reference if isinstance(spec.source, RegistryImage) else None,
            )
            super().check_environment(requirements, spec)

    machines = NetworkCheckingMachines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    monkeypatch.setattr(adapter.StoragePath, "exists", lambda path: True)
    monkeypatch.setattr("taskcompendium.runtime.environment.local_runtime", lambda path: LockedRuntime(tmp_path))
    if cleanup_failure == "startup":
        async def qualify_failure(root):
            raise RuntimeError("Disk probe allocation retained for startup recovery")

        monkeypatch.setattr(local_environments, "verified_local_disk_pool", qualify_failure)
    if cleanup_failure == "factory":
        async def create_failure(factory, spec):
            raise RuntimeError("Machine allocation retained for startup recovery")

        monkeypatch.setattr(Machines, "create", create_failure)
    if cleanup_failure == "verifier":
        close = FileMachine.close

        async def provider_close(machine):
            if machine.root.name == "machine-1":
                raise RuntimeError("Local disk guardian cleanup failed")
            await close(machine)

        monkeypatch.setattr(FileMachine, "close", provider_close)
    trial = await Trial.create(
        TrialConfig(
            task=TaskConfig(path=directory),
            trial_name="files",
            environment=EnvironmentConfig(kwargs={"disk_root": str(tmp_path / "disks")}),
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="task-spec-response", kwargs={"response_path": str(response)}),
        )
    )
    result = await trial.run()
    if cleanup_failure:
        assert result.completion is None
        persisted = json.loads(trial.paths.result_path.read_text())
        assert persisted["completion"] is None
        if cleanup_failure == "verifier":
            assert machines.machines[0].closed
            assert not machines.machines[1].closed
        else:
            assert not machines.machines
        return
    if grader_network and verifier_network == NetworkPolicy.DENY:
        assert result.exception_info.exception_type == "UnsupportedMachineSpec"
        assert result.verifier_result is None
        assert all(machine.closed for machine in machines.machines)
        assert len(machines.machines) == 1
        return
    assert result.completion is not None
    if exit_code:
        assert result.exception_info.exception_type == "VerifierRuntimeError"
        assert result.verifier_result is None
    else:
        assert result.exception_info is None, result.exception_info
        assert result.verifier_result.rewards == {"reward": 1.0}
    actor, verifier = machines.machines
    assert actor.local("/app/value.txt").read_bytes() == b"41\n"
    assert not actor.local("/tests/check.py").exists()
    assert verifier.local("/tests/check.py").read_bytes() == script
    assert actor.closed and verifier.closed
    effective_actor = actor_network if actor_network is not None else NetworkPolicy.DENY
    effective_verifier = (
        verifier_network if verifier_network is not None
        else NetworkPolicy.ALLOW if grader_network else NetworkPolicy.DENY
    )
    assert [spec.network for spec in machines.specifications] == [effective_actor, effective_verifier]
    network = TaskNetworkPolicyReceipt.model_validate_json(
        (Path(trial.paths.trial_dir) / "network-policy.json").read_text()
    )
    assert (network.actor_declared, network.actor_effective) == (actor_network, effective_actor)
    assert (network.verifier_declared, network.verifier_effective) == (verifier_network, effective_verifier)
    assert all((spec.cpus, spec.memory_mb, spec.storage_mb) == (1, 2048, 2048) for spec in machines.specifications)


@pytest.mark.asyncio
async def test_native_script_judge_uses_the_trial_guest_relay(tmp_path, monkeypatch):
    task = exact_answer_task(
        RawRow("text", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), {}),
        prompt="Return PASS.", answers=("PASS",), ignore_case=False,
    )
    script = (
        "import json,os,sys,urllib.request\nfrom pathlib import Path\n"
        "assert os.environ['VERIFYIT_JUDGE_API_KEY']=='EMPTY'\n"
        "body={'model':'untrusted-selection','messages':[{'role':'user','content':'frozen prompt'}]}\n"
        "request=urllib.request.Request(os.environ['VERIFYIT_JUDGE_BASE_URL']+'/chat/completions',"
        "data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})\n"
        "with urllib.request.urlopen(request) as response: answer=json.load(response)\n"
        "Path(sys.argv[1]).write_text(json.dumps({'status':'scored',"
        "'reward':float(answer['choices'][0]['message']['content']=='PASS'),'detail':{}}))\n"
    ).encode()
    task = task.model_copy(update={
        "resources": ResourceGroups(verifier=(inline_resource("grade.py", script),)),
        "grader": ScriptGrader(
            argv=("python3", "/tests/grade.py", "/logs/verifier/verdict.json"),
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="offline.test/grader@sha256:" + "a" * 64,
                capabilities=("network",),
            ),
            judge=JudgeSpec(model="pinned-judge", references=("PASS",), exact_gate=False),
            reward=FileReward(files=(RewardFile(
                path="/logs/verifier/verdict.json", format=RewardFileFormat.VERDICT_JSON,
            ),)),
        ),
    })
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    write_source_runtime(task, {}, directory)
    original = (directory / "task-spec.json").read_bytes()
    response = tmp_path / "response.json"
    response.write_text(json.dumps([{"role": "assistant", "content": "PASS"}]))
    machines = Machines(tmp_path / "sandboxes")
    bind_factory(monkeypatch, machines, tmp_path / "disks")
    with running_review_server() as server:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        server.judge_replies.append(JudgeReply("PASS"))
        trial = await Trial.create(TrialConfig(
            task=TaskConfig(path=directory), trial_name="native-judge", trials_dir=tmp_path / "trials",
            agent=AgentConfig(name="task-spec-response", kwargs={"response_path": str(response)}),
            environment=EnvironmentConfig(kwargs={
                "model_endpoint": endpoint, "model_name": "pinned-judge", "disk_root": str(tmp_path / "disks"),
            }),
        ), host_capabilities=HostCapabilities(model_authentication={endpoint: "host-only-key"}))
        result = await trial.run()
        assert result.exception_info is None, result.exception_info
        assert result.verifier_result.rewards == {"reward": 1.0}
        assert server.requests == [{
            "model": "pinned-judge", "messages": [{"role": "user", "content": "frozen prompt"}], "stream": False,
        }]
    assert [spec.network for spec in machines.specifications] == [NetworkPolicy.ALLOW]
    assert all(machine.closed and "host-only-key" not in machine.env.values() for machine in machines.machines)
    assert (directory / "task-spec.json").read_bytes() == original


@pytest.mark.asyncio
async def test_trusted_judge_uses_framework_python_when_path_selects_an_incomplete_environment(tmp_path, monkeypatch):
    """Honor the selected executable at the machine boundary instead of rewriting it."""
    shadow = tmp_path / 'unrelated-python'
    shadow.mkdir()
    executable = shadow / 'python3'
    executable.write_text('#!/bin/sh\necho "No taskcompendium in PATH-selected Python" >&2\nexit 86\n')
    executable.chmod(0o755)
    create = Machines.create

    async def create_with_real_program_selection(factory, spec):
        machine = await create(factory, spec)
        original_run = machine.run

        async def run(command):
            if 'taskcompendium.harbor.in_process' not in command.argv:
                return await original_run(command)
            arguments = machine.local_arguments(command.argv)
            arguments[0] = command.argv[0]
            environment = {**os.environ, **machine.env, **command.env, 'PATH': str(shadow)}
            process = await asyncio.create_subprocess_exec(
                *arguments, cwd=machine.local(command.cwd or machine.workdir), env=environment,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()
            return Result(process.returncode, stdout, stderr, False, False, ExitReason.EXITED)

        machine.run = run
        return machine

    monkeypatch.setattr(Machines, 'create', create_with_real_program_selection)
    await test_converted_judge_task_preserves_contract_through_production_trial(
        tmp_path, monkeypatch, 'language-mixing', 1.0, 'task-spec-chat'
    )


@pytest.mark.asyncio
async def test_trusted_judge_exposes_symlinked_wheel_archive_without_mounting_the_cache(tmp_path, monkeypatch):
    archive = tmp_path / 'uv-cache' / 'archive-v0' / 'wheel-id'
    metadata = archive / 'example-1.0.dist-info'
    metadata.mkdir(parents=True)
    (metadata / 'METADATA').write_text('Name: example\nVersion: 1.0\n')
    (metadata / 'RECORD').write_text('example-1.0.dist-info/METADATA,,\nexample-1.0.dist-info/RECORD,,\n')
    installed = tmp_path / 'venv' / 'site-packages' / metadata.name
    installed.mkdir(parents=True)
    for name in ('METADATA', 'RECORD'):
        (installed / name).symlink_to(metadata / name)
    distribution = importlib.metadata.PathDistribution(installed)
    monkeypatch.setattr(importlib.metadata, 'distributions', lambda: [distribution])
    create = Machines.create
    mounted = []

    async def record_mounts(factory, spec):
        mounted.extend(getattr(spec.source, 'read_only', ()))
        return await create(factory, spec)

    monkeypatch.setattr(Machines, 'create', record_mounts)
    await test_converted_judge_task_preserves_contract_through_production_trial(
        tmp_path, monkeypatch, 'language-mixing', 1.0, 'task-spec-chat'
    )
    assert archive in mounted
    assert archive.parent not in mounted
    assert archive.parent.parent not in mounted


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.asyncio
async def test_measured_machine_closes_after_usage_accounting_fails(tmp_path, monkeypatch, cancelled):
    class Machine:
        closed = False

        async def close(self):
            self.closed = True

    entered = asyncio.Event()

    async def failed_usage(*args):
        entered.set()
        if cancelled:
            await asyncio.Future()
        raise RuntimeError("Resource usage evidence unavailable")

    machine = Machine()
    measured = adapter._MeasuredMachine(machine, [], tmp_path / "usage.json", {})
    monkeypatch.setattr(adapter, "write_resource_usage", failed_usage)
    closing = asyncio.create_task(measured.close())
    await entered.wait()
    if cancelled:
        closing.cancel()
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
        await closing
    assert machine.closed


@pytest.mark.asyncio
async def test_overlapping_trusted_graders_keep_their_judge_endpoints_separate(tmp_path, monkeypatch):
    task = convert_finance(
        RawRow(
            "finance", Source(dataset="PatronusAI/financebench", revision="fixture-pin", row="0", importer_revision="1"),
            {"evidence_text": "Revenue was 42 dollars.", "question": "What was revenue?", "answer": "42 dollars"},
        ),
        ConversionContext(inputs={}, grader_environment=None),
    )
    directory = tmp_path / "task"
    write_harbor_task(task, directory, INITIAL_REQUIREMENTS)
    write_source_runtime(task, {"verifier_machine": {"network": "allow"}}, directory)
    original = (directory / "task-spec.json").read_bytes()
    response = tmp_path / "response.json"
    response.write_text(json.dumps([{"role": "assistant", "content": "42 dollars"}]))
    machines = Machines(tmp_path / "sandboxes", disk_pool=object())
    both_grading = asyncio.Barrier(2)
    create = machines.create

    async def create_overlapping(spec):
        machine = await create(spec)
        run = machine.run

        async def run_together(command):
            if command.argv[1:3] == ("-m", "taskcompendium.harbor.in_process"):
                await asyncio.wait_for(both_grading.wait(), 5)
            return await run(command)

        machine.run = run_together
        return machine

    async def qualify(root):
        return machines.disk_pool

    monkeypatch.setattr(machines, "create", create_overlapping)
    monkeypatch.setattr(local_environments, "verified_local_disk_pool", qualify)
    monkeypatch.setattr(local_environments, "LocalMachineFactory", lambda **kwargs: machines)
    with running_review_server() as first, running_review_server() as second:
        trials = []
        for index, server in enumerate((first, second)):
            endpoint = f"http://127.0.0.1:{server.server_port}/v1"
            server.judge_replies.append(JudgeReply("correct"))
            trials.append(await Trial.create(TrialConfig(
                task=TaskConfig(path=directory), trial_name=f"judge-{index}", trials_dir=tmp_path / "trials",
                agent=AgentConfig(name="task-spec-response", kwargs={"response_path": str(response)}),
                environment=EnvironmentConfig(kwargs={
                    "model_endpoint": endpoint, "model_name": f"pinned-judge-{index}",
                    "disk_root": str(tmp_path / "disks"),
                }),
            ), host_capabilities=HostCapabilities(model_authentication={endpoint: f"host-only-key-{index}"})))
        results = await asyncio.gather(*(trial.run() for trial in trials))
        assert all(result.exception_info is None for result in results), [result.exception_info for result in results]
        assert [result.verifier_result.rewards for result in results] == [{"reward": 1.0}, {"reward": 1.0}]
        assert [[request["model"] for request in server.requests] for server in (first, second)] == [
            ["pinned-judge-0"], ["pinned-judge-1"],
        ]
    assert all(spec.network == NetworkPolicy.ALLOW for spec in machines.specifications)
    assert len(machines.machines) == 2 and all(machine.closed for machine in machines.machines)
    assert all(not value.startswith("host-only-key-") for machine in machines.machines for value in machine.env.values())
    assert (directory / "task-spec.json").read_bytes() == original
