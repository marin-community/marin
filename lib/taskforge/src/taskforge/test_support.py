# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared fakes, fixtures, and harnesses for Taskforge tests."""

import asyncio
import errno
import json
import re
import shutil
import subprocess
from argparse import Namespace
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import NoReturn, override

import httpx
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.types import JobName
from iris.resources.state import TaskState
from rolloutengine.models import (
    GradedRollout,
    Model,
    ModelRequest,
    ModelTurn,
    Rollout,
    RolloutInterrupted,
    RolloutOperation,
    TaskRolloutSpec,
)
from rolloutengine.test_support import arithmetic_task
from shellbox.backends.iris.machine import EXEC_ADMISSION_REFUSED, EXEC_SETUP_FAILURE, IrisMachine
from shellbox.image import RegistryImage
from shellbox.machine import Backend, ExecutionRequirements, MachineSpec
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import EnvironmentRequirements

from taskforge.config import TaskforgeConfig
from taskforge.content_hash import digest
from taskforge.effects.context import Context
from taskforge.effects.events import Fingerprint, ReplayPolicy
from taskforge.effects.issues import ContextExceeded, Hold, Restart, Transient
from taskforge.effects.retry import Notify
from taskforge.harness.protocol import Harness, Tool
from taskforge.models import (
    Candidate,
    Completion,
    Control,
    ControlKind,
    Conversation,
    Exit,
    RewardBand,
    Submission,
    Workpiece,
)
from taskforge.proposal import (
    TASK_PROPOSAL,
    BuildItem,
    Environment,
    Grounding,
    ProposalHeader,
    ResearchItem,
    ResearchKind,
    ResearchNeed,
    SourceKind,
    SourceRef,
    TaskProposal,
    Verification,
)
from taskforge.resources.env import CommandResult, Env, EnvFactory
from taskforge.resources.grading import GradingResource
from taskforge.resources.inference import InferenceClient, InferenceRequest
from taskforge.resources.rollouts import Engine, RolloutResource
from taskforge.resources.runtime import Clock, Resources
from taskforge.resources.web import WebClient, WebFetch, WebSearch
from taskforge.wiring import install

SAMPLE_PROPOSAL_BODY = (
    "## Task\nFind the kernel of the map.\n\n## Realism and workflow\nA lab handout.\n\n"
    "## Research plan\n### Sources\nTwo handouts, research[0].\n\n## Build plan\nGenerate fixtures.\n\n"
    "## Grader design and controls\ncheck.py scores the JSON.\n\n## Risks and null conditions\nNone known.\n"
)


@dataclass
class VirtualClock:
    """Deterministic virtual clock whose async ``sleep`` advances ``now``."""

    now: float = 0.0
    waits: list[float] = field(default_factory=list)

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.waits.append(delay)
        self.now += delay


def sample_proposal() -> TaskProposal:
    return TaskProposal(
        ProposalHeader(
            id="d01.algebra.linear-transformations/3",
            source=SourceRef(SourceKind.CAPABILITY, "d01.algebra.linear-transformations", "9f3a12"),
            environment=Environment.CONTAINER,
            verification=Verification.CODE,
            grounding=Grounding.UNVERIFIED,
            research_need=ResearchNeed.NEEDED,
            research_reason="Follow real handouts",
            research=(ResearchItem(ResearchKind.WEB, "two real lab handouts"),),
            build=(BuildItem("fixtures", "30 matrices"), BuildItem("grader", "check.py")),
            resources=("fixtures/data.json", "grader/*.py"),
            null_reason=None,
            composite=(),
        ),
        SAMPLE_PROPOSAL_BODY,
    )


def sample_controls() -> tuple[Control, ...]:
    return (
        Control(Candidate("12"), RewardBand(Outcome.GRADED, 1, 1), ControlKind.POSITIVE),
        Control(Candidate("9"), RewardBand(Outcome.GRADED, 0, 0), ControlKind.NEGATIVE),
    )


def sample_workpiece(proposal: TaskProposal | None = None) -> Workpiece:
    return Workpiece(
        proposal or sample_proposal(), submission=Submission(arithmetic_task(), sample_controls(), "authored")
    )


@dataclass(frozen=True, slots=True)
class FakeCommand:
    result: CommandResult
    writes: Mapping[PurePosixPath, bytes] = field(default_factory=dict)


class FakeEnv(Env):
    """In-memory filesystem and scripted shell command executor."""

    def __init__(
        self,
        image: str = "fake",
        commands: Mapping[str, FakeCommand | Transient | Restart] | None = None,
        notify: Notify = lambda _event: None,
        *,
        on_run: Callable[[str, int], Exception | None] | None = None,
    ) -> None:
        self.digest = digest((image,))
        self.notify = notify
        self.closed = False
        self.commands = dict(commands or {})
        self.files: dict[PurePosixPath, bytes] = {}
        self.executed: list[str] = []
        self._on_run = on_run

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("env", self.digest, ReplayPolicy.REEXECUTE)

    def _check_open(self) -> None:
        if self.closed:
            raise Restart("Environment is closed")

    @override
    async def run(self, cmd: str, *, timeout: float) -> CommandResult:
        self._check_open()
        self.executed.append(cmd)
        if self._on_run is not None and (error := self._on_run(cmd, len(self.executed))) is not None:
            raise error
        scripted = self.commands.get(cmd)
        if scripted is None:
            raise ValueError(f"Unscripted fake command: {cmd}")
        if isinstance(scripted, Transient | Restart):
            raise scripted
        self.files.update(scripted.writes)
        return scripted.result

    @override
    async def read(self, path: PurePosixPath, *, offset: int = 0, limit: int | None = None) -> bytes:
        self._check_open()
        if offset < 0 or (limit is not None and limit < 0):
            raise ValueError("offset and limit must be nonnegative")
        try:
            return self.files[path][offset : None if limit is None else offset + limit]
        except KeyError as error:
            raise FileNotFoundError(errno.ENOENT, "No such file", str(path)) from error

    @override
    async def write(self, path: PurePosixPath, data: bytes) -> None:
        self._check_open()
        self.files[path] = data

    @override
    async def write_many(self, files: Sequence[tuple[PurePosixPath, bytes]]) -> None:
        for path, data in files:
            await self.write(path, data)

    @override
    async def close(self) -> None:
        self.closed = True


class FakeEnvFactory(EnvFactory):
    """Create and record ``FakeEnv`` instances."""

    def __init__(
        self,
        commands: Mapping[str, FakeCommand | Transient | Restart] | None = None,
        *,
        on_run: Callable[[str, int], Exception | None] | None = None,
    ) -> None:
        self.commands = dict(commands or {})
        self.on_run = on_run
        self.created: list[FakeEnv] = []
        self.requested: list[EnvironmentRequirements] = []

    @override
    async def create(self, requirements: EnvironmentRequirements) -> FakeEnv:
        self.requested.append(requirements)
        env = FakeEnv(requirements.model_dump_json(), self.commands, on_run=self.on_run)
        self.created.append(env)
        return env


class FakeInference(InferenceClient):
    """Scripted ``InferenceClient`` returning completions or raising effect issues."""

    def __init__(
        self, completions: Sequence[Completion | Transient | Restart | Hold | ContextExceeded], *, identity: str = "fake"
    ) -> None:
        self.script = tuple(completions)
        self.requests: list[InferenceRequest] = []
        self.identity = identity

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("inference", self.identity, ReplayPolicy.CACHE)

    @override
    async def complete(self, request: InferenceRequest) -> Completion:
        index = len(self.requests)
        self.requests.append(request)
        if index >= len(self.script):
            raise RuntimeError("Fake inference script exhausted")
        result = self.script[index]
        if isinstance(result, Transient | Restart | Hold | ContextExceeded):
            raise result
        return result


class FakeWeb(WebClient):
    """In-memory ``WebClient`` recording search and fetch requests."""

    def __init__(
        self,
        searches: Mapping[str, str] | None = None,
        pages: Mapping[str, str] | None = None,
        *,
        identity: str = "fake",
    ) -> None:
        self.searches = dict(searches or {})
        self.pages = dict(pages or {})
        self.identity = identity
        self.requests: list[WebSearch | WebFetch] = []

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("web", self.identity, ReplayPolicy.CACHE)

    @override
    async def search(self, query: str) -> str:
        self.requests.append(WebSearch(query))
        return self.searches[query]

    @override
    async def fetch(self, url: str) -> str:
        self.requests.append(WebFetch(url))
        return self.pages[url]


class FakeEngine(Engine):
    """Configurable rollout engine supporting scripted results, barriers, and grading."""

    def __init__(
        self,
        results: Sequence[GradedRollout | RolloutInterrupted] | None = None,
        *,
        barrier: int | None = None,
        restart_trial: int | None = None,
        grade: GradeResult | None = None,
    ) -> None:
        self.results = tuple(results) if results is not None else None
        self.barrier = barrier
        self.restart_trial = restart_trial
        self.fixed_grade = grade
        self.run_ids: list[str | None] = []
        self.replies: list[str] = []
        self.ready = asyncio.Event()

    @override
    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
        index = len(self.run_ids)
        self.run_ids.append(run_id)
        if self.barrier is not None:
            if len(self.run_ids) == self.barrier:
                self.ready.set()
            await self.ready.wait()
            assert run_id is not None
            trial = int(run_id.split(":")[-2])
            rollout = Rollout(run_id, (), "stop")
            if trial == self.restart_trial:
                raise RolloutInterrupted(rollout, RolloutOperation.MODEL)
            return GradedRollout(rollout, GradeResult(Outcome.GRADED, float(trial % 2 == 0)))
        turn = await model(ModelRequest((), {}))
        self.replies.append(str(turn.message.get("content")))
        if self.results is not None:
            result = self.results[index]
            if isinstance(result, RolloutInterrupted):
                raise result
            return result
        resolved = self.fixed_grade or GradeResult(Outcome.GRADED, float(turn.message.get("content") == "12"))
        return GradedRollout(Rollout(run_id or "grade", (), "stop"), resolved)


async def fixed_model(_request: ModelRequest) -> ModelTurn:
    return ModelTurn({"role": "assistant", "content": "12"}, (), (), None, "stop")


class RecordingHarness(Harness):
    """Stub harness recording session/client and returning or raising a preset outcome."""

    def __init__(self, result: Exit | Restart | Hold | ExceptionGroup) -> None:
        self.result = result
        self.session: Conversation | None = None
        self.client: InferenceClient | None = None

    @override
    async def run(
        self,
        ctx: Context,
        session: Conversation,
        client: InferenceClient,
        tools: Mapping[str, Tool[object]],
        *,
        spill: bool = True,
    ) -> Exit:
        _ = spill
        self.session = session
        self.client = client
        if isinstance(self.result, (Restart, Hold, ExceptionGroup)):
            raise self.result
        return self.result


def fake_resources(ctx: Context, *, restart_trial: int | None = None, solver_count: int = 3) -> Resources:
    bundle = Resources(
        FakeEnvFactory(),
        FakeInference(()),
        RolloutResource(FakeEngine(barrier=solver_count, restart_trial=restart_trial), fixed_model, "solver"),
        GradingResource(FakeEngine(), "grader"),
        Clock(),
        {},
        FakeWeb(),
    )
    install(ctx, bundle)
    return bundle


@dataclass
class DriverHarness:
    """Temp proposal, policy overlay, and output directories for driver tests."""

    root: Path
    proposal: TaskProposal = field(default_factory=sample_proposal)
    overlay: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.proposal_path = self.root / "inputs" / "cap" / "slot-1.proposal.json"
        self.proposal_path.parent.mkdir(parents=True, exist_ok=True)
        self.proposal_path.write_bytes(TASK_PROPOSAL.dump_json(self.proposal))
        self.policy_path = self.root / "policy.json"
        self.policy_path.write_text(json.dumps(dict(self.overlay)))
        self.output_dir = self.root / "output"

    def args(
        self,
        *,
        resume_held: bool = False,
        glm_base_url: str | None = "http://fake/v1",
        glm_relay_job: str | None = None,
        controller_url: str | None = None,
    ) -> Namespace:
        return Namespace(
            proposals=str(self.proposal_path),
            output=str(self.output_dir),
            policy=str(self.policy_path),
            glm_base_url=glm_base_url,
            glm_relay_job=glm_relay_job,
            controller_url=controller_url,
            resume_held=resume_held,
        )

    @property
    def published_dir(self) -> Path:
        return self.output_dir / "cap" / "1"

    def fake_runtime(
        self, factory: Callable[[object], tuple[TaskforgeConfig, Resources]]
    ) -> Callable[..., AbstractAsyncContextManager[tuple[TaskforgeConfig, Resources]]]:
        @asynccontextmanager
        async def _runtime(
            policy: object, _source: object, _key: str, *, controller_url: str | None = None
        ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
            _ = controller_url
            yield factory(policy)

        return _runtime


# ---------------------------------------------------------------------------
# Local Iris sandbox fakes with scripted RPC faults
# ---------------------------------------------------------------------------

_GUEST_SH = shutil.which("dash") or "sh"
_STREAM_LOST = "Connection to remote host was lost."
_GUEST_ROOTS = re.compile(r"(?<![\w.-])/(workspace|\.forge-candidates)(?=/|[\s'\"]|$)")


class Fault(StrEnum):
    """How one scripted Iris sandbox RPC fails."""

    CONNECT_REFUSED = "connect-refused"
    ADMISSION_REFUSED = "admission-refused"
    SETUP_FAILED = "setup-failed"
    SETUP_FAILED_LATE = "setup-failed-late"
    LOSE_REPLY = "lose-reply"
    STREAM_LOST = "stream-lost"


_NEVER_AFTER_RUN = {Fault.CONNECT_REFUSED, Fault.ADMISSION_REFUSED}
_REPLY_ERRORS = {
    Fault.SETUP_FAILED: EXEC_SETUP_FAILURE,
    Fault.SETUP_FAILED_LATE: EXEC_SETUP_FAILURE,
    Fault.STREAM_LOST: _STREAM_LOST,
}

type Injection = tuple[str, Fault, bool]
"""An RPC site, its fault, and whether the controller runs the exec before the fault."""

_RPC_SITES: dict[str, Callable[[str], bool]] = {
    "command": lambda script: re.search(r"[24]> /tmp/\.shellbox-", script) is not None,
    "status": lambda script: script == "status",
    "stdout-size": lambda script: script.startswith("wc -c") and script.endswith("-out"),
    "stdout-chunk": lambda script: script.startswith("tail -c") and "-out |" in script,
    "stderr-size": lambda script: script.startswith("wc -c") and script.endswith("-err"),
    "stderr-chunk": lambda script: script.startswith("tail -c") and "-err |" in script,
    "cleanup": lambda script: script.startswith("rm -f /tmp/.shellbox-"),
    "truncate": lambda script: 'true > "$p"' in script or (script.startswith("mkdir -p") and " && : > " in script),
    "append": lambda script: "| base64 -d >>" in script,
    "read-chunk": lambda script: script.startswith("tail -c") and "/tmp/.shellbox-" not in script,
}


def _raise_fault(fault: Fault) -> NoReturn:
    if fault is Fault.CONNECT_REFUSED:
        raise ConnectError(Code.UNAVAILABLE, "connection refused") from httpx.ConnectError("refused")
    if fault is Fault.ADMISSION_REFUSED:
        raise ConnectError(Code.RESOURCE_EXHAUSTED, EXEC_ADMISSION_REFUSED)
    if fault is Fault.LOSE_REPLY:
        raise ConnectError(Code.UNAVAILABLE, "reply lost")
    raise RuntimeError(_REPLY_ERRORS[fault])


class LocalController:
    """Run each exec script locally after ``prelude``; each scripted fault fires once."""

    def __init__(self, faults: Sequence[Injection] = (), prelude: str = "") -> None:
        self.faults, self.prelude = list(faults), prelude
        self.scripts: list[str] = []
        self.late: list[tuple[list[str], str]] = []

    def _fault(self, script: str) -> Injection | None:
        entry = next((item for item in self.faults if _RPC_SITES[item[0]](script)), None)
        if entry is not None:
            self.faults.remove(entry)
        return entry

    def status(self) -> SimpleNamespace:
        self.scripts.append("status")
        if (entry := self._fault("status")) is not None:
            _raise_fault(entry[1])
        return SimpleNamespace(state=TaskState.RUNNING, error_message="")

    def _execute(self, shell: list[str], script: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([_GUEST_SH, *shell[1:], self.prelude + script], capture_output=True, text=True, timeout=30)

    def exec_in_container(self, request: object, timeout_ms: int) -> SimpleNamespace:
        *shell, script = request.command  # type: ignore[attr-defined]
        self.scripts.append(script)
        entry = self._fault(script)
        if entry is None:
            result = self._execute(shell, script)
            for late in self.late:
                self._execute(*late)
            self.late.clear()
            return SimpleNamespace(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr, error="")
        _, fault, ran = entry
        if ran and fault is Fault.SETUP_FAILED_LATE:
            self.late.append((shell, script))
        elif ran:
            self._execute(shell, script)
        assert not (ran and fault in _NEVER_AFTER_RUN), f"{fault} cannot follow an executed exec"
        if fault in _REPLY_ERRORS:
            return SimpleNamespace(exit_code=0, stdout="", stderr="", error=_REPLY_ERRORS[fault])
        _raise_fault(fault)


def local_iris_machine(
    workdir: Path, controller: LocalController, cancel: Callable[[], None] = lambda: None
) -> IrisMachine:
    task = SimpleNamespace(task_id=JobName.from_wire("/fixture/sandbox/0"), status=controller.status)
    return IrisMachine(
        SimpleNamespace(close=lambda: None),  # type: ignore[arg-type]
        SimpleNamespace(shutdown=lambda: None),  # type: ignore[arg-type]
        controller,  # type: ignore[arg-type]
        SimpleNamespace(cancel=cancel),  # type: ignore[arg-type]
        task,  # type: ignore[arg-type]
        MachineSpec(source=RegistryImage("fixture"), workdir=str(workdir)),
    )


class _RootedController(LocalController):
    def __init__(self, root: Path, faults: Sequence[Injection] = ()) -> None:
        super().__init__(faults)
        self.root = root

    @override
    def exec_in_container(self, request: object, timeout_ms: int) -> SimpleNamespace:
        command = [_GUEST_ROOTS.sub(lambda match: str(self.root / match[1]), part) for part in request.command]  # type: ignore[attr-defined]
        return super().exec_in_container(SimpleNamespace(command=command), timeout_ms)


class LocalIrisFactory:
    """Creates each machine as a local Iris sandbox in a fresh directory with scripted faults."""

    backend = Backend.GVISOR

    def __init__(self, root: Path, faults: Sequence[Injection] = ()) -> None:
        self.root, self.faults = root, faults
        self.created: list[Path] = []
        self.controllers: list[_RootedController] = []

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        pass

    async def create(self, spec: MachineSpec) -> IrisMachine:
        root = self.root / f"machine-{len(self.created)}"
        (root / "workspace").mkdir(parents=True)
        self.created.append(root)
        self.controllers.append(controller := _RootedController(root, self.faults))
        return local_iris_machine(root / "workspace", controller)
