# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import re
from argparse import Namespace
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import override

import pytest
from lib.taskforge.tests.resources.iris_fakes import SITES, Fault, Injection, LocalController, local_iris_machine
from lib.taskforge.tests.stage_fakes import CandidateEngine, SolverEngine, solver_model
from rolloutengine.engine import RolloutEngine
from rolloutengine.models import TOTAL_TURN_TIMEOUT_STOP_REASON, GradedRollout, Model, Rollout, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task
from shellbox.context import ShellboxContext
from shellbox.image import TaskResource
from shellbox.machine import Command, ExitReason, GuestHelperFailed, Machine, Result
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import EnvironmentRequirements

from taskforge import checkpoint, driver
from taskforge.config import TaskforgeConfig
from taskforge.coordinator import STAGE_REPLAY_ATTEMPTS, run_workpiece
from taskforge.effects.events import StageCompleted
from taskforge.effects.issues import Restart, Transient
from taskforge.effects.log import EventLog, JsonlSink, fold
from taskforge.harness.protocol import Stopped, StopReason
from taskforge.llm.glm_client import EndpointSource
from taskforge.model.controls import CONTROL, CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.model.llm import Completion, FinishReason, ToolCall
from taskforge.model.proposal import TASK_PROPOSAL, TaskProposal
from taskforge.model.review import Abandon, Accept, BandRules, Budget, Cause, Decision, Incomplete, Modify, Retry
from taskforge.model.stage import Stage
from taskforge.model.workpiece import WORKPIECE, Conversation, Generated, Repaired, Submission, Terminal, Workpiece
from taskforge.policy import Policy, load_policy
from taskforge.policy.defaults import DEFAULTS_DIR
from taskforge.resources.bundle import Resources
from taskforge.resources.clock import Clock
from taskforge.resources.env import CommandResult, EnvFactory, FakeCommand, FakeEnv, ShellboxEnv
from taskforge.resources.grading import GradingResource
from taskforge.resources.ids import Ids
from taskforge.resources.inference import FakeInference, InferenceRequest
from taskforge.resources.rollouts import Engine, RolloutResource
from taskforge.resources.verifier import RoundVerifier
from taskforge.resources.web import FakeWeb
from taskforge.stages.classify import replayable_grade
from taskforge.stages.rules import NO_CONTROLS, default_review
from taskforge.wiring import build_config, install


class RecordingEnv(FakeEnv):
    def __init__(self, commands: Mapping[str, FakeCommand], fail: bool) -> None:
        super().__init__("workspace", commands, lambda _: None)
        self.executed: list[str] = []
        self.fail = fail

    @override
    async def run(self, cmd: str, *, timeout: float) -> CommandResult:
        self.executed.append(cmd)
        if self.fail and len(self.executed) == 2:
            raise Restart("fake machine died")
        return await super().run(cmd, timeout=timeout)


class Envs(EnvFactory):
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.created: list[RecordingEnv] = []
        controls = (
            Control(Candidate("12"), RewardBand(Outcome.GRADED, 1, 1), ControlKind.POSITIVE),
            Control(Candidate("9"), RewardBand(Outcome.GRADED, 0, 0), ControlKind.NEGATIVE),
        )
        writes = {
            PurePosixPath("/workspace/task.json"): arithmetic_task().model_dump_json().encode(),
            PurePosixPath("/workspace/controls.json"): (
                json.dumps([CONTROL.dump_python(c, mode="json") for c in controls]).encode()
            ),
        }
        result = CommandResult(0, "", "", 0, False)
        self.commands = {"inspect": FakeCommand(result, {}), "write-draft": FakeCommand(result, writes)}

    @override
    async def create(
        self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str
    ) -> RecordingEnv:
        env = RecordingEnv(self.commands, self.fail)
        self.created.append(env)
        return env


def call(name: str, arguments: Mapping[str, object], identity: str) -> Completion:
    return Completion("", (ToolCall(identity, name, json.dumps(arguments)),), FinishReason.TOOL_CALLS)


def script(arm: str) -> tuple[Completion, ...]:
    validate = (call("validate", {}, "validate"),) if arm == "T" else ()
    return (
        call("shell", {"command": "inspect", "timeout": 5}, "inspect"),
        call("shell", {"command": "write-draft", "timeout": 5}, "write"),
        call("grade", {"reply": "12", "files": []}, "grade"),
        *validate,
        call(
            "submit",
            {"notes": "done"},
            "submit",
        ),
    )


def resources(envs: EnvFactory, responses: Sequence[Completion]) -> Resources:
    return Resources(
        envs,
        FakeInference(responses),
        RolloutResource(SolverEngine(2), solver_model, "solver"),
        GradingResource(CandidateEngine(), "grader"),
        Clock(lambda: 1),
        Ids(lambda: "workpiece"),
        ShellboxContext(),
        FakeWeb({}, {}),
    )


def config(arm: str) -> TaskforgeConfig:
    root = Path(__file__).parents[1] / "src/taskforge/policy/defaults"
    policy = load_policy(root).overlaid({"solver.k": 2, "adversary.roster": [], "budget.max_modify_rounds": 1})
    return build_config(policy, arm, ShellboxContext())


@pytest.mark.parametrize("arm", ("S", "T"))
async def test_both_arms_accept_and_record_stage_sequence(proposal: TaskProposal, arm: str) -> None:
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        config(arm),
        resources(Envs(), script(arm)),
        log,
        install=install,
    )
    assert wp.terminal == Terminal.ACCEPTED
    stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
    assert stages == (["author", "validate", "review"] if arm == "S" else ["author", "validate", "author", "review"])
    assert fold(tuple(record.event for record in log.records)).terminal == "accepted"


async def test_crash_resume_replays_commands_without_repeating_inference(proposal: TaskProposal, tmp_path: Path) -> None:
    sink = JsonlSink(str(tmp_path / "events.jsonl"))
    first = EventLog(sink=sink)
    broken = resources(Envs(fail=True), script("S"))
    assert (
        await run_workpiece(
            Workpiece(proposal.header.id, Generated(proposal)), config("S"), broken, first, install=install
        )
    ).terminal == Terminal.HELD
    assert isinstance(broken.inference, FakeInference)
    assert len(broken.inference.requests) == 2
    resumed = resources(Envs(), script("S")[2:])
    log = EventLog(replay_from=await sink.read(), sink=sink)
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)), config("S"), resumed, log, install=install
    )
    assert wp.terminal == Terminal.ACCEPTED
    assert isinstance(resumed.inference, FakeInference)
    assert isinstance(resumed.envs, Envs)
    assert len(resumed.inference.requests) == 2
    assert resumed.envs.created[0].executed == ["inspect", "write-draft"]


def needs_revision(workpiece: Workpiece, band: BandRules, budget: Budget) -> Decision:
    result = workpiece.evidence[-1]
    return Modify((f"Revise {result.task_digest} for band {band.low}-{band.high}",))


async def test_modify_budget_ends_abandoned(proposal: TaskProposal) -> None:
    class RoundPool(RoundVerifier):
        def __init__(self) -> None:
            super().__init__(RolloutEngine(ShellboxContext(), {}), 5)
            self.closes = 0

        @override
        async def close(self) -> None:
            self.closes += 1
            await super().close()

    pool = RoundPool()
    settings = replace(config("S"), review=needs_revision)
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        settings,
        replace(resources(Envs(), (*script("S"), *script("S"))), verifiers=pool),
        EventLog(),
        install=install,
    )
    assert pool.closes == 2  # modification ends round zero; terminal abandonment ends round one
    assert wp.terminal == Terminal.ABANDONED
    assert wp.round == 1
    assert len(wp.decisions) == 2
    final = WORKPIECE.validate_json(WORKPIECE.dump_json(wp)).decisions[-1]
    assert isinstance(final, Abandon)
    assert final.reasons == (
        "budget.max_modify_rounds exhausted after 1 modify rounds",
        f"Revise {wp.evidence[-1].task_digest} for band {settings.band.low}-{settings.band.high}",
    )


async def test_source_task_gets_as_many_author_sessions_as_a_proposal(proposal: TaskProposal) -> None:
    settings = replace(config("S"), review=needs_revision)
    task = Submission(arithmetic_task(), (), "source task")
    source = Workpiece("source", Repaired(task), submission=task)
    runs = {}
    for name, seed in (("proposal", Workpiece(proposal.header.id, Generated(proposal))), ("source", source)):
        log = EventLog()
        bundle = resources(Envs(), (*script("S"), *script("S")))
        wp = await run_workpiece(seed, settings, bundle, log, install=install)
        stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
        runs[name] = (wp.terminal, stages.count(Stage.AUTHOR), wp.decisions[-1])
    assert runs["proposal"][:2] == runs["source"][:2] == (Terminal.ABANDONED, 2)
    final = runs["source"][2]
    assert isinstance(final, Abandon) and final.reasons[0] == "budget.max_modify_rounds exhausted after 1 modify rounds"


async def test_validation_retry_budget_holds_without_restarting_author(proposal: TaskProposal) -> None:
    settings = config("S")

    class UngradedEngine(Engine):
        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
            assert rollout_id is not None
            return GradedRollout(Rollout(rollout_id, (), "stop"), GradeResult(Outcome.UNAVAILABLE, None))

    bundle = resources(Envs(), script("S"))
    bundle = replace(bundle, rollouts=replace(bundle.rollouts, engine=UngradedEngine()))
    log = EventLog()
    wp = await run_workpiece(Workpiece(proposal.header.id, Generated(proposal)), settings, bundle, log, install=install)
    assert wp.terminal == Terminal.HELD
    assert len(wp.decisions) == settings.budget.max_validation_retries + 1
    stages = [r.event.stage for r in log.records if isinstance(r.event, StageCompleted)]
    assert stages == ["author", *[stage for _ in wp.decisions for stage in ("validate", "review")]]


async def test_unavailable_control_grade_is_regraded_on_validation_retry(proposal: TaskProposal) -> None:
    @dataclass(slots=True)
    class OnceUnavailable(Engine):
        calls: int = 0

        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
            self.calls += 1
            if self.calls == 1:
                return GradedRollout(Rollout(rollout_id or "grade", (), "stop"), GradeResult(Outcome.UNAVAILABLE, None))
            return await CandidateEngine().run_task(spec, model, rollout_id=rollout_id)

    without_grade_tool = tuple(c for c in script("S") if c.tool_calls[0].name != "grade")
    bundle = replace(resources(Envs(), without_grade_tool), grading=GradingResource(OnceUnavailable(), "grader"))
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        config("S"),
        bundle,
        EventLog(replayable=replayable_grade),
        install=install,
    )
    assert [type(decision) for decision in wp.decisions] == [Retry, Accept]
    assert wp.terminal == Terminal.ACCEPTED


class FlakySolver(Engine):
    """Trial 0 raises ``Restart`` the given number of times for each validation attempt index."""

    def __init__(self, failures: dict[int, int]) -> None:
        self.failures = failures

    @override
    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
        assert rollout_id is not None
        trial, attempt = (int(part) for part in rollout_id.split(":")[-2:])
        if trial == 0 and self.failures.get(attempt, 0):
            self.failures[attempt] -= 1
            raise Restart("solver sandbox preempted")
        return GradedRollout(Rollout(rollout_id, (), "stop"), GradeResult(Outcome.GRADED, float(trial % 2 == 0)))


# Review 2026-11-20: a same-round validation retry inherited the earlier visit's replay attempts and held.
async def test_stage_replay_budget_restarts_after_each_completed_stage(proposal: TaskProposal) -> None:
    def retry_once(workpiece: Workpiece, band: BandRules, budget: Budget) -> Decision:
        if any(isinstance(decision, Retry) for decision in workpiece.decisions):
            return default_review(workpiece, band, budget)
        return Retry(Cause.AGENT_TIMEOUT, 1)

    solver = FlakySolver({0: STAGE_REPLAY_ATTEMPTS - 1, 1: 1})
    bundle = resources(Envs(), script("S"))
    bundle = replace(bundle, rollouts=replace(bundle.rollouts, engine=solver))
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        replace(config("S"), review=retry_once),
        bundle,
        EventLog(),
        install=install,
    )
    assert [type(decision) for decision in wp.decisions] == [Retry, Accept]
    assert wp.terminal == Terminal.ACCEPTED and not any(solver.failures.values())


@pytest.fixture
def driver_args(proposal: TaskProposal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Namespace:
    monkeypatch.setenv("GLM_BASE_URL", "http://fake/v1")
    monkeypatch.setenv("GLM_API_KEY", "fake")
    monkeypatch.delenv("GLM_RELAY_JOB", raising=False)
    source, overlay = tmp_path / "test.proposal.json", tmp_path / "policy.json"
    source.write_bytes(TASK_PROPOSAL.dump_json(proposal))
    overlay.write_text('{"proposals.environments": ["container"]}')
    return Namespace(
        inputs=str(source),
        policy=str(overlay),
        arm="S",
        output=str(tmp_path / "out"),
        work_dir=str(tmp_path / "work"),
        resume_held=False,
        concurrency=2,
        buckets=4096,
        bucket_range=None,
        ranks=(),
    )


async def test_bucket_split_preserves_manifest_order_and_ownership(
    driver_args: Namespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [tmp_path / f"slot-{index}.proposal.json" for index in range(40)]
    for path in paths:
        path.write_bytes(Path(driver_args.inputs).read_bytes())
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("\n".join(map(str, paths)))
    driver_args.inputs = str(manifest)
    launched: list[str] = []

    def launch(command: list[str]) -> SimpleNamespace:
        launched.append(command[command.index("--inputs") + 1])
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(driver.subprocess, "Popen", launch)
    partitions = []
    for span in ((0, 4096), (0, 3072), (3072, 3584), (3584, 4096)):
        driver_args.bucket_range = span
        launched.clear()
        await driver.run(driver_args)
        partitions.append(tuple(launched))
        assert launched == [str(path) for path in paths if str(path) in launched]
    assert partitions[0] == tuple(map(str, paths))
    assert sorted(path for part in partitions[1:] for path in part) == sorted(partitions[0])


async def test_driver_persists_programming_failure_then_reraises(
    driver_args: Namespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @asynccontextmanager
    async def broken_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield build_config(policy, arm, ShellboxContext()), resources(Envs(), ())

    monkeypatch.setattr(driver, "runtime", broken_runtime)
    args = driver_args

    with pytest.raises(RuntimeError, match="exhaust"):
        await driver.one(args)
    destination = tmp_path / "out" / driver.input_key(args.inputs)
    result = WORKPIECE.validate_json((destination / "workpiece.json").read_bytes())
    assert result.terminal == Terminal.HELD
    assert "bug:" in str(result.decisions[-1]) and "Traceback" in str(result.decisions[-1])
    assert json.loads((destination / "status.json").read_text())["terminal"] == "held"
    assert await JsonlSink(str(destination / "events.jsonl")).read()

    # An Iris retry has a fresh local directory, but must not rerun this held workpiece.
    args.work_dir = str(tmp_path / "retry-work")
    await driver.one(args)
    assert (Path(args.work_dir) / driver.input_key(args.inputs) / "events.jsonl").read_bytes() == (
        destination / "events.jsonl"
    ).read_bytes()


async def test_driver_resumes_published_partial_log_without_repeated_inference(
    driver_args: Namespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class InterruptedInference(FakeInference):
        @override
        async def complete(self, request: InferenceRequest) -> Completion:
            if len(self.requests) == 2:
                raise asyncio.CancelledError()
            return await super().complete(request)

    first = replace(resources(Envs(), ()), inference=InterruptedInference(script("S")))
    second = resources(Envs(), script("S")[2:])
    attempts = iter((first, second))

    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), next(attempts)

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    args = driver_args

    monkeypatch.setattr(checkpoint, "CHECKPOINT_EVENTS", 1)
    final_publish = driver.publish
    # Simulate preemption: only periodic snapshots reach storage, not the finally upload.
    monkeypatch.setattr(driver, "publish", lambda *_args: None)
    with pytest.raises(asyncio.CancelledError):
        await driver.one(args)
    monkeypatch.setattr(driver, "publish", final_publish)
    destination = tmp_path / "out" / driver.input_key(args.inputs)
    assert json.loads((destination / "status.json").read_text())["terminal"] is None
    args.work_dir = str(tmp_path / "second")
    await driver.one(args)
    assert WORKPIECE.validate_json((destination / "workpiece.json").read_bytes()).terminal == Terminal.ACCEPTED
    assert isinstance(first.inference, FakeInference) and len(first.inference.requests) == 2
    assert isinstance(second.inference, FakeInference) and len(second.inference.requests) == len(script("S")) - 2
    published = (destination / "events.jsonl").read_bytes()
    # Even with no resources left to construct, another fresh attempt exits successfully.
    args.work_dir = str(tmp_path / "third")
    await driver.one(args)
    assert (destination / "events.jsonl").read_bytes() == published


@pytest.mark.parametrize("reason", tuple(StopReason))
def test_author_abandonment_publishes_stop_cause(proposal: TaskProposal, reason: StopReason) -> None:
    settings = config("S")
    edge = settings.transitions[(Stage.AUTHOR, Stopped)]
    assert edge[0] is None
    previous = Modify(("prior review",))
    wp = Workpiece(proposal.header.id, Generated(proposal)).with_(decisions=(previous,))
    session = Conversation((), ())
    stopped = edge[1](wp, Stopped(reason, session))
    published = WORKPIECE.validate_json(WORKPIECE.dump_json(stopped))
    assert published.terminal == Terminal.ABANDONED
    assert published.session == session
    assert published.decisions == (previous, Abandon((f"author stopped: {reason.value} after 0 turns",)))


async def test_stage_restart_replays_on_fresh_machine_without_repeating_inference(proposal: TaskProposal) -> None:
    class Recovers(Envs):
        @override
        async def create(
            self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str = ""
        ) -> RecordingEnv:
            env = await super().create(requirements, role=role)
            self.fail = False
            return env

    envs = Recovers(fail=True)
    resource = resources(envs, script("S"))
    result = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)), config("S"), resource, EventLog(), install=install
    )
    assert result.terminal == Terminal.ACCEPTED
    assert len(envs.created) == 2
    assert [env.executed for env in envs.created] == [["inspect", "write-draft"], ["inspect", "write-draft"]]
    assert isinstance(resource.inference, FakeInference)
    assert len(resource.inference.requests) == len(script("S"))


async def test_stage_restart_stops_after_three_attempts_with_cause(proposal: TaskProposal) -> None:
    envs = Envs(fail=True)
    resource = resources(envs, script("S"))
    result = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)), config("S"), resource, EventLog(), install=install
    )
    assert result.terminal == Terminal.HELD
    assert len(envs.created) == 3
    assert "fake machine died" in str(result.decisions[-1])


@pytest.mark.parametrize("command", ["one", "run"])
async def test_container_filter_skips_before_runtime_or_subprocess(
    driver_args: Namespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    args = driver_args
    Path(args.policy).write_text("{}")

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("Filtered proposal must not start runtime or subprocess")

    monkeypatch.setattr(driver, "runtime", unexpected)
    monkeypatch.setattr(driver.subprocess, "Popen", unexpected)
    await (driver.one(args) if command == "one" else driver.run(args))
    assert not (tmp_path / "work").exists()
    assert not (tmp_path / "out").exists()


async def test_driver_only_resumes_held_on_request_and_reexecutes_ungraded_trials(
    driver_args: Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Unavailable(SolverEngine):
        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
            return GradedRollout(Rollout(rollout_id or "trial", (), "stop"), GradeResult(Outcome.UNAVAILABLE, None))

    first = resources(Envs(), script("S"))
    first = replace(first, rollouts=replace(first.rollouts, engine=Unavailable(2)))
    second = resources(Envs(), ())
    attempts = iter((first, second))

    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), next(attempts)

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    await driver.one(driver_args)
    destination = Path(driver_args.output) / driver.input_key(driver_args.inputs)
    assert WORKPIECE.validate_json((destination / "workpiece.json").read_bytes()).terminal is Terminal.HELD
    published = (destination / "events.jsonl").read_bytes()
    driver_args.work_dir += "-skip"
    await driver.one(driver_args)
    assert (destination / "events.jsonl").read_bytes() == published
    driver_args.resume_held = True
    driver_args.work_dir += "-resume"
    await driver.one(driver_args)
    assert WORKPIECE.validate_json((destination / "workpiece.json").read_bytes()).terminal is Terminal.ACCEPTED
    assert isinstance(second.inference, FakeInference) and not second.inference.requests


@pytest.mark.parametrize("failures", [1, 3])
async def test_environment_startup_transient_replays_stage_or_holds_without_bug(
    driver_args: Namespace, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    class Starting(Envs):
        calls = 0

        @override
        async def create(
            self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str = ""
        ) -> RecordingEnv:
            self.calls += 1
            if self.calls <= failures:
                raise Transient("Environment startup did not resolve")
            return await super().create(requirements, role=role)

    envs = Starting()

    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), resources(envs, script("S"))

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    await driver.one(driver_args)
    destination = Path(driver_args.output) / driver.input_key(driver_args.inputs)
    result = WORKPIECE.validate_json((destination / "workpiece.json").read_bytes())
    assert envs.calls == min(failures + 1, 3)
    assert result.terminal is (Terminal.ACCEPTED if failures == 1 else Terminal.HELD)
    if failures == 3:
        assert "Transient: Environment startup did not resolve" in str(result.decisions[-1])
        assert "bug:" not in str(result.decisions[-1])


async def test_recover_resumes_a_stream_published_without_status(tmp_path: Path) -> None:
    """An interrupted publish leaves the stream without status.json; that is a resume, never a fresh start."""
    destination, workdir = tmp_path / "published", tmp_path / "work"
    workdir.mkdir()
    assert await driver.recover(workdir, str(destination)) is None
    destination.mkdir()
    sink = JsonlSink(str(destination / "events.jsonl"))
    await EventLog(sink=sink).record(StageCompleted(Stage.AUTHOR, "", "Held", 0, Terminal.HELD))
    restored = await driver.recover(workdir, str(destination))
    assert restored is not None and restored.terminal is Terminal.HELD and not restored.finished
    assert (workdir / "events.jsonl").read_bytes() == Path(sink.path).read_bytes()
    assert not (workdir / "status.json").exists()


async def test_driver_holds_an_undecodable_stream_without_touching_it(
    driver_args: Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = Path(driver_args.output) / driver.input_key(driver_args.inputs)
    (destination / "events.jsonl.parts").mkdir(parents=True)
    first = JsonlSink(str(destination / "events.jsonl"))
    await EventLog(sink=first).record(StageCompleted(Stage.AUTHOR, "", "Held", 0, Terminal.HELD))
    second = JsonlSink(str(Path(driver_args.work_dir + "-other") / "events.jsonl"))
    log = EventLog(sink=second)
    await log.record(StageCompleted(Stage.AUTHOR, "", "draft"))
    await log.record(StageCompleted(Stage.VALIDATE, "", "ready"))
    (destination / "events.jsonl.parts" / "000000000002.jsonl").write_bytes(Path(second.path).read_bytes())
    (destination / "status.json").write_text(json.dumps({"terminal": None}))
    seed = driver.seed(driver_args.inputs, driver.run_policy(driver_args.policy)[1])
    assert seed is not None
    (destination / "workpiece.json").write_bytes(WORKPIECE.dump_json(seed))
    published = (destination / "events.jsonl").read_bytes()

    @asynccontextmanager
    async def unexpected(*_: object) -> AsyncIterator[None]:
        pytest.fail("An undecodable stream must not start the runtime")
        yield

    monkeypatch.setattr(driver, "runtime", unexpected)
    await driver.one(driver_args)
    workpiece = WORKPIECE.validate_json((destination / "workpiece.json").read_bytes())
    assert workpiece.terminal is Terminal.HELD
    assert isinstance(decision := workpiece.decisions[-1], Incomplete) and "diverged" in decision.reasons[0]
    assert json.loads((destination / "status.json").read_text())["terminal"] == "held"
    assert (destination / "events.jsonl").read_bytes() == published


class HelperlessMachine(Machine):
    """Runs every command; file downloads fail because the image lacks a transfer helper."""

    @override
    async def run(self, command: Command) -> Result:
        return Result(0, b"", b"", False, False, ExitReason.EXITED)

    @override
    async def upload(self, source: Path, target: str) -> None:
        pass

    @override
    async def download(self, source: str, target: Path) -> None:
        raise GuestHelperFailed("Iris command failed (127): wc: not found")

    @override
    async def download_file(self, source: str, target: Path) -> None:
        await self.download(source, target)

    @override
    async def close(self) -> None:
        pass


class HelperlessEnvs(EnvFactory):
    @override
    async def create(
        self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str
    ) -> ShellboxEnv:
        return ShellboxEnv(HelperlessMachine(), "image", lambda _: None, AsyncExitStack())


# Review 2026-11-20 (follow-up 1): a missing guest `wc` was stored as a bug hold and failed the child process.
async def test_broken_guest_helper_holds_with_its_cause_without_a_bug(
    driver_args: Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), resources(HelperlessEnvs(), script("S"))

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    await driver.one(driver_args)
    destination = Path(driver_args.output) / driver.input_key(driver_args.inputs)
    result = WORKPIECE.validate_json((destination / "workpiece.json").read_bytes())
    assert result.terminal is Terminal.HELD
    assert "wc: not found" in str(result.decisions[-1]) and "bug:" not in str(result.decisions[-1])


class SandboxController(LocalController):
    """A local controller whose guest ``/workspace`` is ``root``."""

    def __init__(self, root: Path, faults: Sequence[Injection], prelude: str) -> None:
        super().__init__(faults, prelude)
        self.root = root

    @override
    def exec_in_container(self, request: object, timeout_ms: int) -> SimpleNamespace:
        command = [part.replace("/workspace", str(self.root)) for part in request.command]  # type: ignore[attr-defined]
        return super().exec_in_container(SimpleNamespace(command=command), timeout_ms)


class LocalIrisEnvs(EnvFactory):
    """Each environment is a fresh local Iris sandbox in its own directory with the same scripted faults."""

    def __init__(self, root: Path, faults: Sequence[Injection], prelude: str = "") -> None:
        self.root, self.faults, self.prelude = root, faults, prelude
        self.created: list[Path] = []

    @override
    async def create(
        self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str
    ) -> ShellboxEnv:
        workdir = self.root / f"sandbox-{len(self.created)}"
        workdir.mkdir(parents=True)
        self.created.append(workdir)
        machine = local_iris_machine(workdir, SandboxController(workdir, self.faults, self.prelude))
        return ShellboxEnv(machine, "image", lambda _: None, AsyncExitStack())


# Review 2026-11-20 (follow-up 3): a lost WebSocket upgrade reply reran the command in the same sandbox, and a
# missing `wc` or an OOM-killed sandbox during capture held only after three sandboxes with one append each.
@pytest.mark.parametrize(
    "faults,prelude,sandboxes,cause",
    [
        ((("command", Fault.SETUP_FAILED, True),), "", STAGE_REPLAY_ATTEMPTS, "command outcome unknown"),
        ((), "wc() { echo 'wc: not found' >&2; return 127; }; ", 1, "wc: not found"),
        ((("stdout-size", Fault.OOM_KILLED, True),), "", 1, "OOMKilled"),
    ],
    ids=["lost-upgrade-reply", "capture-without-wc", "capture-oom-killed"],
)
async def test_iris_command_runs_once_per_sandbox_and_holds_with_its_cause(
    driver_args: Namespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    faults: tuple[Injection, ...],
    prelude: str,
    sandboxes: int,
    cause: str,
) -> None:
    envs = LocalIrisEnvs(tmp_path / "sandboxes", faults, prelude)
    counted = (call("shell", {"command": "echo ran >> counter", "timeout": 5}, "inspect"), *script("S")[1:])

    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), resources(envs, counted)

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    await driver.one(driver_args)
    destination = Path(driver_args.output) / driver.input_key(driver_args.inputs)
    result = WORKPIECE.validate_json((destination / "workpiece.json").read_bytes())
    assert result.terminal is Terminal.HELD
    assert cause in str(result.decisions[-1]) and "bug:" not in str(result.decisions[-1])
    assert [(workdir / "counter").read_text() for workdir in envs.created] == ["ran\n"] * sandboxes


# Review 2026-11-21 (follow-up 4): a lost upgrade reply for an upload chunk retried the write in the same sandbox; the
# original append landed after the retry truncated the file, and the next read returned `proofproof` in an ACCEPTED run.
async def test_lost_upload_reply_never_reads_back_a_doubled_write(
    driver_args: Namespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FirstSandboxFaulted(LocalIrisEnvs):
        @override
        async def create(
            self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str = ""
        ) -> ShellboxEnv:
            env = await super().create(requirements, role=role)
            self.faults = ()
            return env

    # The stage hydrates proposal.json first; fault the append of proof.txt itself.
    monkeypatch.setitem(SITES, "proof-append", lambda script: "| base64 -d >>" in script and "proof.txt" in script)
    envs = FirstSandboxFaulted(tmp_path / "sandboxes", (("proof-append", Fault.SETUP_FAILED_LATE, True),))
    responses = (
        call("write_file", {"path": "proof.txt", "content": "proof"}, "write-proof"),
        call("read_file", {"path": "proof.txt"}, "read-proof"),
        *(
            call("write_file", {"path": str(path), "content": data.decode()}, path.name)
            for path, data in Envs().commands["write-draft"].writes.items()
        ),
        *script("S")[2:],
    )

    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), resources(envs, responses)

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    await driver.one(driver_args)
    destination = Path(driver_args.output) / driver.input_key(driver_args.inputs)
    result = WORKPIECE.validate_json((destination / "workpiece.json").read_bytes())
    assert result.terminal is Terminal.ACCEPTED and result.session is not None
    assert [message.content for message in result.session.messages if message.tool_call_id == "read-proof"] == ["proof"]
    assert len(envs.created) == 2 and (envs.created[1] / "proof.txt").read_bytes() == b"proof"


@pytest.mark.parametrize("arm", ("S", "T"))
async def test_driver_repairs_source_task_without_proposal(
    driver_args: Namespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    source = tmp_path / "arithmetic.task.json"
    source.write_text(arithmetic_task().model_dump_json())
    driver_args.inputs = str(source)
    driver_args.arm = arm
    bundle = resources(Envs(), script(arm))

    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), bundle

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    await driver.one(driver_args)

    destination = tmp_path / "out" / driver.input_key(str(source))
    wp = WORKPIECE.validate_json((destination / "workpiece.json").read_bytes())
    assert wp.terminal == Terminal.ACCEPTED
    assert isinstance(wp.origin, Repaired)
    first, second = wp.decisions
    # SolverEngine solves even-numbered trials, so the source task measures 1 of 2 before any author touches it.
    intake = (NO_CONTROLS, "1 of 2 trials solved: in_band")
    assert isinstance(first, Modify) and first.findings == intake
    assert isinstance(second, Accept)
    assert wp.submission is not None and wp.submission.controls
    records = await JsonlSink(str(destination / "events.jsonl")).read()
    stages = [record.event.stage for record in records if isinstance(record.event, StageCompleted)]
    authoring = ["author", "validate"] if arm == "S" else ["author", "validate", "author"]
    assert stages == ["validate", "review", *authoring, "review"]
    assert isinstance(bundle.inference, FakeInference) and isinstance(bundle.envs, Envs)
    opening = bundle.inference.requests[0].messages[1].content
    assert opening == config(arm).policy.prompt("author.repair").render(kind="review", detail="\n".join(intake))
    assert not any(
        path.name == "proposal.json" for env in bundle.envs.created for path in env.files
    ), "a source task has no proposal to hydrate"


async def test_driver_validates_source_task_with_its_own_controls(
    driver_args: Namespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "arithmetic.task.json"
    source.write_text(arithmetic_task().model_dump_json())
    controls = (
        Control(Candidate("12"), RewardBand(Outcome.GRADED, 1, 1), ControlKind.POSITIVE),
        Control(Candidate("9"), RewardBand(Outcome.GRADED, 0, 0), ControlKind.NEGATIVE),
    )
    (tmp_path / "arithmetic.controls.json").write_bytes(CONTROLS.dump_json(controls))
    driver_args.inputs = str(source)
    bundle = resources(Envs(), ())

    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), bundle

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    await driver.one(driver_args)

    destination = tmp_path / "out" / driver.input_key(str(source))
    wp = WORKPIECE.validate_json((destination / "workpiece.json").read_bytes())
    assert wp.terminal == Terminal.ACCEPTED
    assert wp.submission is not None and wp.submission.controls == controls
    (evidence,) = wp.evidence
    assert [control.met for control in evidence.controls] == [True, True]
    records = await JsonlSink(str(destination / "events.jsonl")).read()
    stages = [record.event.stage for record in records if isinstance(record.event, StageCompleted)]
    assert stages == ["validate", "review"]
    assert isinstance(bundle.inference, FakeInference) and not bundle.inference.requests


async def test_driver_refuses_to_resume_a_changed_source_task(
    driver_args: Namespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "arithmetic.task.json"
    source.write_text(arithmetic_task().model_dump_json())
    driver_args.inputs = str(source)

    @asynccontextmanager
    async def fake_runtime(
        policy: Policy, arm: str, _source: EndpointSource, _key: str
    ) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
        yield config(arm), resources(Envs(), script(arm))

    monkeypatch.setattr(driver, "runtime", fake_runtime)
    await driver.one(driver_args)
    destination = tmp_path / "out" / driver.input_key(str(source))
    published = {name: (destination / name).read_bytes() for name in driver.SNAPSHOT_FILES}
    source.write_text(arithmetic_task().model_copy(update={"tags": ("reconverted",)}).model_dump_json())
    driver_args.work_dir = str(tmp_path / "relaunch-work")
    with pytest.raises(ValueError, match="another version of this input"):
        await driver.one(driver_args)
    # The refusal leaves the published result as it was, so the changed input is not skipped as finished.
    assert {name: (destination / name).read_bytes() for name in driver.SNAPSHOT_FILES} == published


async def test_driver_refuses_published_events_it_cannot_match_to_their_input(
    driver_args: Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = Path(driver_args.output) / driver.input_key(driver_args.inputs)
    destination.mkdir(parents=True)
    await EventLog(sink=JsonlSink(str(destination / "events.jsonl"))).record(StageCompleted(Stage.AUTHOR, "", "draft"))

    @asynccontextmanager
    async def unexpected(*_: object) -> AsyncIterator[None]:
        pytest.fail("A stream without its workpiece must not start the runtime")
        yield

    monkeypatch.setattr(driver, "runtime", unexpected)
    with pytest.raises(ValueError, match="no workpiece"):
        await driver.one(driver_args)
    assert not (destination / "workpiece.json").exists()


async def test_run_launches_past_a_malformed_source_task_and_reports_it(
    driver_args: Namespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "sources"
    run.mkdir()
    (run / "good.task.json").write_text(arithmetic_task().model_dump_json())
    (run / "broken.task.json").write_text('{"id": "broken"}')
    (run / "slot-3.proposal.json").write_bytes(Path(driver_args.inputs).read_bytes())
    driver_args.inputs = str(run)
    launched: list[str] = []

    def launch(command: list[str]) -> SimpleNamespace:
        launched.append(Path(command[command.index("--inputs") + 1]).name)
        return SimpleNamespace(wait=lambda: 0, poll=lambda: 0)

    monkeypatch.setattr(driver.subprocess, "Popen", launch)
    with pytest.raises(RuntimeError, match=re.escape("broken.task.json")):
        await driver.run(driver_args)
    assert sorted(launched) == ["good.task.json", "slot-3.proposal.json"]


async def test_arm_t_reuses_validation_when_same_draft_validated_twice(proposal: TaskProposal) -> None:
    log = EventLog()
    responses = (
        call("shell", {"command": "write-draft", "timeout": 5}, "write"),
        call("validate", {}, "validate-1"),
        call("validate", {}, "validate-2"),
        call("submit", {"notes": "done"}, "submit"),
    )
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        config("T"),
        resources(Envs(), responses),
        log,
        install=install,
    )
    assert wp.terminal == Terminal.ACCEPTED
    assert len(wp.evidence) == 1
    stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
    assert stages == ["author", "validate", "author", "review"]


async def test_arm_t_revalidates_on_submit_when_tool_validation_was_incomplete(proposal: TaskProposal) -> None:
    class FlakySolverEngine:
        def __init__(self) -> None:
            self.inner = SolverEngine(2)
            self.calls = 0

        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
            self.calls += 1
            result = await self.inner.run_task(spec, model, rollout_id=rollout_id)
            if self.calls <= 2:
                return replace(result, rollout=replace(result.rollout, stop_reason=TOTAL_TURN_TIMEOUT_STOP_REASON))
            return result

    bundle = replace(
        resources(
            Envs(),
            (
                call("shell", {"command": "write-draft", "timeout": 5}, "write"),
                call("validate", {}, "validate-1"),
                call("submit", {"notes": "done"}, "submit"),
            ),
        ),
        rollouts=RolloutResource(FlakySolverEngine(), solver_model, "solver"),
    )
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        config("T"),
        bundle,
        log,
        install=install,
    )
    assert wp.terminal == Terminal.ACCEPTED
    assert not any(isinstance(decision, Retry) for decision in wp.decisions)
    stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
    assert stages == ["author", "validate", "author", "validate", "review"]


async def test_arm_t_revalidates_unchanged_repaired_submit_after_modify() -> None:
    task = arithmetic_task()
    controls = (
        Control(Candidate("12"), RewardBand(Outcome.GRADED, 1, 1), ControlKind.POSITIVE),
        Control(Candidate("9"), RewardBand(Outcome.GRADED, 0, 0), ControlKind.NEGATIVE),
    )
    source = Submission(task, controls, "source")

    class FlippingSolverEngine:
        def __init__(self) -> None:
            self.calls = 0

        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
            self.calls += 1
            # Round 0 scores 0/2 (too_hard -> Modify); round 1 re-measurement scores 1/2 (in_band -> Accept).
            solved = self.calls == 3
            reply = "12" if solved else "9"
            grade = GradeResult(Outcome.GRADED, 1.0 if solved else 0.0, None, passed=solved)
            return GradedRollout(Rollout(spec.task.id, (), reply, {}, {}), grade)

    solver = FlippingSolverEngine()
    responses = (call("submit", {"notes": "unchanged-1"}, "submit-1"),)
    bundle = replace(
        resources(Envs(), responses),
        rollouts=RolloutResource(solver, solver_model, "solver"),
    )
    log = EventLog()
    wp = await run_workpiece(
        Workpiece("rep-unchanged", Repaired(source), submission=source),
        config("T"),
        bundle,
        log,
        install=install,
    )
    assert wp.terminal == Terminal.ACCEPTED
    assert solver.calls == 4
    stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
    assert stages == ["validate", "review", "author", "validate", "review"]


async def test_arm_t_revalidates_on_submit_when_reuse_policy_is_disabled(proposal: TaskProposal) -> None:
    policy = load_policy(DEFAULTS_DIR).overlaid(
        {"solver.k": 2, "adversary.roster": [], "budget.max_modify_rounds": 1, "arm_t.reuse_validation": False}
    )
    cfg = build_config(policy, "T", ShellboxContext())
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        cfg,
        resources(Envs(), script("T")),
        log,
        install=install,
    )
    assert wp.terminal == Terminal.ACCEPTED
    stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
    assert stages == ["author", "validate", "author", "validate", "review"]


async def test_arm_t_revalidates_on_submit_when_draft_changes_after_validate(proposal: TaskProposal) -> None:
    edited_task = arithmetic_task(id="edited-after-validate")
    log = EventLog()
    responses = (
        call("shell", {"command": "write-draft", "timeout": 5}, "write"),
        call("validate", {}, "validate-1"),
        call(
            "write_file",
            {"path": "/workspace/task.json", "content": edited_task.model_dump_json()},
            "edit-task",
        ),
        call("submit", {"notes": "edited"}, "submit"),
    )
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        config("T"),
        resources(Envs(), responses),
        log,
        install=install,
    )
    assert wp.terminal == Terminal.ACCEPTED
    stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
    assert stages == ["author", "validate", "author", "validate", "review"]


async def test_arm_t_enforces_max_validate_calls_per_workpiece(proposal: TaskProposal) -> None:
    policy = load_policy(DEFAULTS_DIR).overlaid(
        {"solver.k": 2, "adversary.roster": [], "budget.max_modify_rounds": 1, "budget.max_validate_calls": 1}
    )
    cfg = build_config(policy, "T", ShellboxContext())
    edited_task = arithmetic_task(id="edited-over-budget")
    log = EventLog()
    responses = (
        call("validate", {}, "validate-before-draft"),
        call("shell", {"command": "write-draft", "timeout": 5}, "write"),
        call("validate", {}, "validate-1"),
        call("validate", {}, "validate-1-cached"),
        call(
            "write_file",
            {"path": "/workspace/task.json", "content": edited_task.model_dump_json()},
            "edit-task",
        ),
        call("validate", {}, "validate-2-refused"),
        call("shell", {"command": "write-draft", "timeout": 5}, "restore-draft"),
        call("submit", {"notes": "done"}, "submit"),
    )
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        cfg,
        resources(Envs(), responses),
        log,
        install=install,
    )
    assert wp.terminal == Terminal.ACCEPTED
    stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
    assert stages == ["author", "validate", "author", "review"]
    assert wp.session is not None
    assert any(
        msg.tool_call_id == "validate-1-cached" and "reusing previous validation" in msg.content.lower()
        for msg in wp.session.messages
    )
    assert any(
        msg.tool_call_id == "validate-2-refused" and "budget" in msg.content.lower() for msg in wp.session.messages
    )


async def test_arm_t_keeps_validate_budget_across_modify_rounds(proposal: TaskProposal) -> None:
    policy = load_policy(DEFAULTS_DIR).overlaid(
        {"solver.k": 2, "adversary.roster": [], "budget.max_modify_rounds": 1, "budget.max_validate_calls": 1}
    )
    cfg = build_config(policy, "T", ShellboxContext())
    edited_task = arithmetic_task(id="edited-round-1")

    class RoundAwareSolverEngine:
        def __init__(self) -> None:
            self.calls = 0

        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
            self.calls += 1
            # First validation (2 trials): 0/2 solved -> Modify. Second validation (round 1): 1/2 -> Accept.
            solved = self.calls == 3
            reply = "12" if solved else "9"
            grade = GradeResult(Outcome.GRADED, 1.0 if solved else 0.0, None, passed=solved)
            return GradedRollout(Rollout(spec.task.id, (), reply, {}, {}), grade)

    responses = (
        # Round 0: spend the 1 validate call, confirm unchanged re-validate hits cache, then submit -> review -> Modify.
        call("shell", {"command": "write-draft", "timeout": 5}, "write"),
        call("validate", {}, "r0-validate-1"),
        call("validate", {}, "r0-validate-cached"),
        call("submit", {"notes": "r0"}, "r0-submit"),
        # Round 1: budget stays exhausted across Modify so validate is blocked; edited submit validates and accepts.
        call("write_file", {"path": "/workspace/task.json", "content": edited_task.model_dump_json()}, "r1-edit"),
        call("validate", {}, "r1-validate-blocked"),
        call("submit", {"notes": "r1"}, "r1-submit"),
    )
    bundle = replace(
        resources(Envs(), responses),
        rollouts=RolloutResource(RoundAwareSolverEngine(), solver_model, "solver"),
    )
    log = EventLog()
    wp = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        cfg,
        bundle,
        log,
        install=install,
    )
    assert wp.terminal == Terminal.ACCEPTED
    assert wp.round == 1
    assert len(wp.tool_validations) == 1
    stages = [record.event.stage for record in log.records if isinstance(record.event, StageCompleted)]
    assert stages == ["author", "validate", "author", "review", "author", "validate", "review"]
    assert wp.session is not None
    assert isinstance(bundle.inference, FakeInference)
    assert any(
        msg.tool_call_id == "r0-validate-cached" and "reusing previous validation" in msg.content.lower()
        for req in bundle.inference.requests
        for msg in req.messages
    )
    assert any(
        msg.tool_call_id == "r1-validate-blocked" and "budget" in msg.content.lower() for msg in wp.session.messages
    )


async def test_arm_t_resume_after_tool_validation_preserves_budget_and_submit_reuse(
    proposal: TaskProposal, tmp_path: Path
) -> None:
    policy = load_policy(DEFAULTS_DIR).overlaid(
        {"solver.k": 2, "adversary.roster": [], "budget.max_modify_rounds": 1, "budget.max_validate_calls": 1}
    )
    cfg = build_config(policy, "T", ShellboxContext())
    sink = JsonlSink(str(tmp_path / "arm_t_resume.jsonl"))

    first_responses = (
        call("shell", {"command": "write-draft", "timeout": 5}, "write"),
        call("validate", {}, "validate-1"),
        *(Restart("interrupted after tool validation"),) * STAGE_REPLAY_ATTEMPTS,
    )
    first_log = EventLog(sink=sink)
    first_bundle = replace(resources(Envs(), ()), inference=FakeInference(first_responses))
    interrupted = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        cfg,
        first_bundle,
        first_log,
        install=install,
    )
    assert interrupted.terminal is Terminal.HELD

    # Resume: the replayed session already spent its 1 validate call, so validating an unchanged draft
    # returns the cached summary, validating a new draft is refused, and submitting the unchanged draft
    # routes directly to review without revalidating.
    edited_task = arithmetic_task(id="edited-after-resume")
    resumed_responses = (
        call("validate", {}, "validate-cached"),
        call(
            "write_file",
            {"path": "/workspace/task.json", "content": edited_task.model_dump_json()},
            "edit-after-resume",
        ),
        call("validate", {}, "validate-2-refused"),
        call("shell", {"command": "write-draft", "timeout": 5}, "restore-draft"),
        call("submit", {"notes": "done"}, "submit"),
    )
    resumed_log = EventLog(replay_from=await sink.read(), sink=sink)
    resumed_bundle = resources(Envs(), resumed_responses)
    resumed = await run_workpiece(
        Workpiece(proposal.header.id, Generated(proposal)),
        cfg,
        resumed_bundle,
        resumed_log,
        install=install,
    )
    assert resumed.terminal is Terminal.ACCEPTED
    assert len(resumed.evidence) == 1
    assert len(resumed.tool_validations) == 1
    assert resumed.session is not None
    assert any(
        msg.tool_call_id == "validate-cached" and "reusing previous validation" in msg.content.lower()
        for msg in resumed.session.messages
    )
    assert any(
        msg.tool_call_id == "validate-2-refused" and "budget" in msg.content.lower() for msg in resumed.session.messages
    )
