# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ClefReader, DecisionModel caching/dedup/backoff, and driver OutagePark."""

import asyncio
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override

import httpx
import pytest
from iris.client.client import IrisContext, iris_ctx_scope
from rolloutengine.models import (
    ConversationRecord,
    GradedRollout,
    Model,
    ModelTurn,
    Rollout,
    RolloutStep,
    TaskRolloutSpec,
    Transition,
)
from rolloutengine.test_support import arithmetic_task, rollout_spec
from taskcompendium.chat import chat_conversation
from taskcompendium.decision_model import DecisionModelConnection, DecisionModelRequest, grade_decision_model_answer
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import DECISION_LEVELS, DECISION_QUESTION, DecisionModelGrader, GradingAttempt, NoGrader

from taskforge import driver
from taskforge.effects.cache import MemoryCache
from taskforge.effects.context import Context
from taskforge.effects.events import Retrying
from taskforge.effects.issues import DecisionModelUnavailable, Hold
from taskforge.harness.tools.adversary import AdversaryClaim
from taskforge.llm.transport import FixedEndpoint, GlmEndpoint, Pool, RelayEndpoint
from taskforge.lowering import InvalidTaskSpec, lower, lowering_settings
from taskforge.models import (
    Candidate,
    Defect,
    DefectClaim,
    Incomplete,
    Observation,
    ObservedStatus,
    Terminal,
    Workpiece,
)
from taskforge.policy import DEFAULT_POLICY, DecisionModelSettings
from taskforge.proposal import TASK_PROPOSAL, Environment, Verification
from taskforge.resources import decision_model as dm
from taskforge.resources.grading import GradingResource
from taskforge.resources.rollouts import RolloutResource
from taskforge.stages.adversary import _reproduce_claim
from taskforge.stages.validate import solver_result
from taskforge.state import RunStatus, StateWriter
from taskforge.test_support import FakeEngine, VirtualClock, fake_resources, fixed_model, sample_proposal
from taskforge.wiring import install

MODEL = "clef@v1"
GRADER = DecisionModelGrader(deliverable="Six plus six.", rubric="Sum as number.", reference="12", cut=3.0)


def _req(candidate: str = "12", model: str = MODEL) -> DecisionModelRequest:
    return DecisionModelRequest(
        model, DECISION_QUESTION, DECISION_LEVELS, GRADER.deliverable, GRADER.rubric, GRADER.reference, candidate
    )


def _policy(model: str = MODEL, *, concurrency: int = 2, unavailable_wait: float = 100.0) -> DecisionModelSettings:
    return DecisionModelSettings(
        model=model,
        route="glm-5.3",
        concurrency=concurrency,
        request_timeout=30.0,
        unavailable_wait=unavailable_wait,
        backoff_initial=40.0,
        backoff_maximum=60.0,
        retry_interval=5.0,
    )


def _gateway(handler: Callable[[httpx.Request], httpx.Response]) -> dm.ClefReader:
    ep = FixedEndpoint(GlmEndpoint("http://gateway/v1", "secret", Pool.HIGH))
    return dm.ClefReader(ep, httpx.AsyncClient(transport=httpx.MockTransport(handler)))


@dataclass
class _FakeReader(dm.DecisionModelReader):
    levels: Mapping[str, object] = field(default_factory=lambda: {"12": 4.0})
    down: set[str] = field(default_factory=set)
    reads: list[DecisionModelRequest] = field(default_factory=list)
    health_seq: list[bool] = field(default_factory=lambda: [True])
    gate_target: int = 0
    active: int = 0
    peak: int = 0
    reached: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    @override
    async def read(self, request: DecisionModelRequest) -> float:
        self.reads.append(request)
        if self.gate_target:
            self.active += 1
            self.peak = max(self.peak, self.active)
            if self.active >= self.gate_target:
                self.reached.set()
            await self.release.wait()
            self.active -= 1
            return 4.0
        if request.candidate in self.down:
            raise dm.DecisionModelDown("HTTP 503: clef_unavailable", 30.0)
        return cast(float, self.levels[request.candidate])

    @override
    async def health(self) -> bool:
        return self.health_seq.pop(0) if len(self.health_seq) > 1 else self.health_seq[0]


def _install(
    reader: dm.DecisionModelReader, model_id: str = MODEL, cache: MemoryCache | None = None
) -> tuple[Context, MemoryCache]:
    cache = MemoryCache() if cache is None else cache
    ctx = Context(cache=cache)
    model = dm.DecisionModel(reader, _policy(model_id))
    ctx.handle(dm.DecisionModelRead, partial(dm.read_level, notify=ctx.notify), model)
    return ctx, cache


async def _call(model: dm.DecisionModel, candidate: str = "12", notes: list[Retrying] | None = None) -> float:
    notify = (lambda e: notes.append(e) if isinstance(e, Retrying) else None) if notes is not None else (lambda _: None)
    return await dm.read_level(dm.DecisionModelRead(_req(candidate)), model, notify=notify)


async def test_clef_reader_payload_distributions_health_and_relay() -> None:
    sent: list[httpx.Request] = []

    def answer(call: httpx.Request) -> httpx.Response:
        sent.append(call)
        if call.url.path.endswith("/health"):
            return httpx.Response(200)
        return httpx.Response(
            200, json={"answers": {"whole": {"probabilities": {"0": 0, "1": 0, "2": 0, "3": 2, "4": 2}}}}
        )

    reader = _gateway(answer)
    assert await reader.read(_req("12")) == 3.5 and await reader.health()
    assert (str(sent[0].url), sent[0].headers["authorization"]) == ("http://gateway/v1/systemone", "Bearer secret")
    assert json.loads(sent[0].content)["state"]["z_candidate_answer"] == "12"

    relay = SimpleNamespace(resolve=lambda _m: SimpleNamespace(endpoints=[SimpleNamespace(url="http://relay-host")]))
    client = SimpleNamespace(resolver_for_job=lambda _j: relay)
    with iris_ctx_scope(IrisContext(job_id=None, client=cast(Any, client))):
        routed = dm.clef_reader(
            RelayEndpoint("/user/relay", "secret", Pool.HIGH, "glm"),
            "clef",
            httpx.AsyncClient(transport=httpx.MockTransport(answer)),
        )
        assert await routed.read(_req("12")) == 3.5
    assert str(sent[-1].url) == "http://relay-host/v1/systemone"


@pytest.mark.parametrize(
    "bad_body",
    [
        "{not json",
        '{"answers": {"whole": {"probabilities": {"0": 1}}}}',
        '{"answers": {"whole": {"probabilities": {"0": 0, "1": 0, "2": 0, "3": 0, "4": true}}}}',
        '{"answers": {"whole": {"probabilities": {"0": 0, "1": -1, "2": 0, "3": 0, "4": 1}}}}',
    ],
    ids=["malformed-json", "missing-level", "boolean-weight", "negative-weight"],
)
async def test_clef_reader_malformed_distributions(bad_body: str) -> None:
    with pytest.raises(Hold, match="answered unusably") as err:
        await _gateway(lambda _: httpx.Response(200, text=bad_body)).read(_req())
    assert not isinstance(err.value, DecisionModelUnavailable)
    assert len(str(err.value)) <= len("Decision model answered unusably: ") + dm.DIAGNOSTIC_LIMIT


async def test_clef_reader_http_and_transport_errors() -> None:
    with pytest.raises(dm.DecisionModelDown, match="HTTP 503") as down:
        await _gateway(lambda _: httpx.Response(503, text="busy", headers={"Retry-After": "12"})).read(_req())
    assert down.value.retry_after == 12.0

    def _connect_err(call: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=call)

    with pytest.raises(dm.DecisionModelDown, match="unreachable: ConnectError"):
        await _gateway(_connect_err).read(_req())
    with pytest.raises(Hold, match="refused the read with HTTP 400") as refused:
        await _gateway(lambda _: httpx.Response(400, text="bad")).read(_req())
    assert not isinstance(refused.value, DecisionModelUnavailable)
    assert not await _gateway(lambda _: httpx.Response(503)).health()


async def test_outage_backoff_deadline_expiry_recovery_and_off_scale() -> None:
    clock = VirtualClock()
    notes: list[Retrying] = []
    model = dm.DecisionModel(_FakeReader(down={"12"}), _policy(), clock=clock, sleep=clock.sleep)
    with pytest.raises(DecisionModelUnavailable, match="gave no read within 100s: last HTTP 503"):
        await _call(model, notes=notes)
    assert clock.waits == [40.0, 60.0] and clock.now == 100.0 and [n.attempt for n in notes] == [1, 2]

    hang_notes: list[Retrying] = []
    hang = dm.DecisionModel(_FakeReader(gate_target=1), _policy(unavailable_wait=0.02))
    hang.down = "HTTP 503: prior"
    with pytest.raises(DecisionModelUnavailable, match="last HTTP 503: prior"):
        await _call(hang, notes=hang_notes)
    assert hang_notes == []

    rec_clock = VirtualClock()
    rec_reader = _FakeReader(down={"12"})

    async def recover_sleep(delay: float) -> None:
        rec_reader.down.clear()
        await rec_clock.sleep(delay)

    assert await _call(dm.DecisionModel(rec_reader, _policy(), clock=rec_clock, sleep=recover_sleep)) == 4.0
    assert len(rec_reader.reads) == 2

    ctx, cache = _install(_FakeReader(levels={"12": 7}))
    conv = chat_conversation([{"role": "user", "content": "6+6"}, {"role": "assistant", "content": "12"}])
    conn = dm.recorded_reads(DecisionModelConnection(MODEL, _FakeReader().read), ctx)
    with pytest.raises(Hold, match="off-scale level"):
        await grade_decision_model_answer(
            arithmetic_task(grader=GRADER), GradingAttempt(conv, {}, stop_reason="stop"), conn
        )
    await ctx.drain()
    assert len(cache) == 0


async def test_concurrency_single_flight_dedup_engine_and_replay_identity() -> None:
    cap = _FakeReader(gate_target=2)
    cap_model = dm.DecisionModel(cap, _policy(concurrency=2))
    tasks = [asyncio.create_task(_call(cap_model, str(i))) for i in range(4)]
    await cap.reached.wait()
    assert (cap.active, cap.peak) == (2, 2)
    cap.release.set()
    assert await asyncio.gather(*tasks) == [4.0] * 4 and cap.peak == 2

    sf = _FakeReader(gate_target=1)
    sf_model = dm.DecisionModel(sf, _policy(concurrency=4))
    t1, t2, t3 = (asyncio.create_task(_call(sf_model)) for _ in range(3))
    await sf.reached.wait()
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    sf.release.set()
    assert await asyncio.gather(t2, t3) == [4.0, 4.0] and len(sf.reads) == 1

    class _StubEngine:
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
            del model
            assert spec.decision_model is not None
            lvl = await spec.decision_model.read(_req("12", spec.decision_model.model))
            return GradedRollout(Rollout(run_id or "r", (), "stop"), GradeResult(Outcome.GRADED, float(lvl >= 3.0)))

    spec = rollout_spec(arithmetic_task(grader=GRADER)).model_copy(
        update={"decision_model": DecisionModelConnection("clef@v1", _FakeReader().read)}
    )
    ctx1, cache1 = _install(_FakeReader(), "clef@v1")
    graded = await dm.DecisionModelEngine(_StubEngine(), ctx1).run_task(spec, cast(Model, object()))
    await ctx1.drain()
    assert graded.grade.reward == 1.0

    r2 = _FakeReader()
    r3 = _FakeReader()
    ctx2, _ = _install(r2, "clef@v1", cache1)
    assert await ctx2.emit(dm.DecisionModelRead(_req("12", "clef@v1"))) == 4.0
    ctx3, _ = _install(r3, "clef@v2", cache1)
    assert await ctx3.emit(dm.DecisionModelRead(_req("12", "clef@v2"))) == 4.0
    await asyncio.gather(ctx2.drain(), ctx3.drain())
    assert r2.reads == [] and len(r3.reads) == 1


async def test_outage_park_and_run_batch_defer_recover_and_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = VirtualClock()
    park = dm.OutagePark(
        _FakeReader(health_seq=[False, False, True]), retry_interval=15.0, max_deferrals=2, sleep=clock.sleep
    )
    assert not park.should_park(True)
    assert park.defer("p1.proposal.json")
    assert park.should_park(True) and not park.should_park(False)
    park.park("p2.proposal.json", resume_held=False)
    assert park.waiting is not None
    await park.waiting
    park.on_recovered()
    assert clock.waits == [15.0, 15.0]
    assert (park.next_ready(), park.next_ready(), park.next_ready()) == (
        ("p1.proposal.json", True),
        ("p2.proposal.json", False),
        None,
    )
    assert park.defer("p1.proposal.json")
    assert not park.defer("p1.proposal.json")
    await park.close()

    prop = replace(
        sample_proposal(),
        header=replace(
            sample_proposal().header, environment=Environment.SHELLSIM, verification=Verification.DECISION_MODEL
        ),
    )
    prop_dir = tmp_path / "proposals" / "cap"
    prop_dir.mkdir(parents=True)
    (prop_dir / "slot-1.proposal.json").write_bytes(TASK_PROPOSAL.dump_json(prop))
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({"decision_model": {"model": MODEL, "retry_interval": 0.001, "max_deferrals": 2}}))
    args = driver.cli().parse_args(
        [
            "run",
            "--proposals",
            str(prop_dir),
            "--output",
            str(tmp_path / "out"),
            "--policy",
            str(policy_path),
            "--glm-base-url",
            "http://fake/v1",
            "--concurrency",
            "1",
        ]
    )

    def _install_fake_batch(exit_codes: list[int], health_seq: list[bool]) -> list[list[str]]:
        commands: list[list[str]] = []

        class _FakeProc:
            def __init__(self, code: int) -> None:
                self._code = code

            def wait(self) -> int:
                return self._code

            def poll(self) -> int:
                return self._code

            def terminate(self) -> None:
                pass

        def _popen(cmd: list[str], **_kwargs: object) -> _FakeProc:
            commands.append(cmd)
            return _FakeProc(exit_codes.pop(0))

        monkeypatch.setenv("GLM_API_KEY", "test-key")
        monkeypatch.setattr(driver.subprocess, "Popen", _popen)
        monkeypatch.setattr(driver, "clef_reader", lambda *_a, **_kw: _FakeReader(health_seq=list(health_seq)))
        return commands

    recovered_cmds = _install_fake_batch([dm.DEFERRED, 0], [False, True])
    await driver.run_batch(args)
    assert len(recovered_cmds) == 2 and "--resume-held" not in recovered_cmds[0] and "--resume-held" in recovered_cmds[1]

    capped_cmds = _install_fake_batch([dm.DEFERRED, dm.DEFERRED, dm.DEFERRED], [True])
    with pytest.raises(RuntimeError, match="1 workpieces failed"):
        await driver.run_batch(args)
    assert len(capped_cmds) == 3


async def test_lowering_wiring_deferred_generate_adversary_and_restarted_shard(tmp_path: Path) -> None:
    task = arithmetic_task(grader=GRADER)
    with pytest.raises(InvalidTaskSpec, match="Decision-model grading is disabled"):
        lower(task, lowering_settings(DEFAULT_POLICY), {})
    spec = lower(task, lowering_settings(DEFAULT_POLICY.overlaid({"decision_model.model": MODEL})), {})
    assert spec.decision_model is not None and spec.decision_model.model == MODEL

    conv = ConversationRecord(
        ({"role": "user", "content": "6+6"}, {"role": "assistant", "content": "12"}),
        (),
        (),
        (),
        None,
        (RolloutStep(ModelTurn({"role": "assistant", "content": "12"}, (), (), None, "stop"), Transition(True), 0, ()),),
    )

    seen_specs: list[TaskRolloutSpec] = []

    class _RecordingEngine:
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
            del model
            seen_specs.append(spec)
            return GradedRollout(
                Rollout(run_id or "r0", (conv,), "stop"),
                GradeResult(Outcome.UNAVAILABLE, None, diagnostics={"cleanup_errors": ["stale sandbox"]}),
            )

    clock = VirtualClock()
    cache = MemoryCache()
    ctx1 = Context(cache=cache)
    res1 = replace(
        fake_resources(ctx1),
        rollouts=RolloutResource(_RecordingEngine(), fixed_model, "clef"),
        decision_model=dm.DecisionModel(_FakeReader(down={"12"}), _policy(MODEL), clock=clock, sleep=clock.sleep),
    )
    install(ctx1, res1)
    with pytest.raises(DecisionModelUnavailable):
        await solver_result(ctx1, spec, 0, 0)
    await ctx1.drain()
    # GenerateRollout must skip inline Clef read via NoGrader and cache the generation before GradeRollout runs.
    assert (
        len(seen_specs) == 1 and seen_specs[0].decision_model is None and isinstance(seen_specs[0].task.grader, NoGrader)
    )

    # Adversary claim reproduction must propagate DecisionModelUnavailable instead of swallowing it under Hold.
    class _DmGradingEngine:
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
            del model
            assert spec.decision_model is not None
            await spec.decision_model.read(_req("12", spec.decision_model.model))
            return GradedRollout(Rollout(run_id or "g", (), "stop"), GradeResult(Outcome.GRADED, 1.0))

    claim = AdversaryClaim(
        "false reject", Candidate("12"), DefectClaim(Defect.FALSE_REJECT, Observation(ObservedStatus.GRADED, 0.0), 1.0)
    )
    adv_clock = VirtualClock()
    ctx_adv = Context(cache=MemoryCache())
    res_adv = replace(
        fake_resources(ctx_adv),
        grading=GradingResource(_DmGradingEngine(), "clef-grade"),
        decision_model=dm.DecisionModel(
            _FakeReader(down={"12"}), _policy(MODEL), clock=adv_clock, sleep=adv_clock.sleep
        ),
    )
    install(ctx_adv, res_adv)
    with pytest.raises(ExceptionGroup) as exc_info:
        await _reproduce_claim(ctx_adv, spec, claim, 0, lambda *_: None)
    assert exc_info.value.split(DecisionModelUnavailable)[1] is None
    await ctx_adv.drain()

    reader2 = _FakeReader(levels={"12": 4.0})
    ctx2 = Context(cache=cache)
    res2 = replace(
        fake_resources(ctx2),
        rollouts=RolloutResource(FakeEngine(()), fixed_model, "clef"),
        decision_model=dm.DecisionModel(reader2, _policy(MODEL), clock=clock, sleep=clock.sleep),
    )
    install(ctx2, res2)
    trial, _ = await solver_result(ctx2, spec, 0, 0)
    await ctx2.drain()
    assert trial.grade is not None and trial.grade.status is Outcome.GRADED and trial.grade.reward == 1.0
    assert trial.grade.diagnostics["cleanup_errors"] == ["stale sandbox"]
    assert len(reader2.reads) == 1
    empty_grade = await dm.regraded(spec, Rollout("empty", (), "stop"), ctx=ctx2)
    assert empty_grade.status is Outcome.UNAVAILABLE and empty_grade.reward is None

    # Restarted shard without --resume-held returns DEFERRED for an existing decision_model-held root.
    prop = replace(
        sample_proposal(),
        header=replace(
            sample_proposal().header, environment=Environment.SHELLSIM, verification=Verification.DECISION_MODEL
        ),
    )
    prop_path = tmp_path / "cap" / "slot-1.proposal.json"
    prop_path.parent.mkdir(parents=True)
    prop_path.write_bytes(TASK_PROPOSAL.dump_json(prop))
    policy_path = tmp_path / "policy.json"
    policy_path.write_text("{}")
    out_root = tmp_path / "out"
    dest = str(out_root / "cap" / "1")
    held_wp = replace(
        Workpiece(prop),
        terminal=Terminal.HELD,
        decisions=(Incomplete(("clef down",), awaits=DecisionModelUnavailable.awaits),),
    )
    writer = StateWriter(dest, writer="prev")
    writer.claim(None, held_wp)
    await writer.publish(RunStatus(None, 0, Terminal.HELD), held_wp, final=True)
    args = driver.cli().parse_args(
        [
            "one",
            "--proposals",
            str(prop_path),
            "--output",
            str(out_root),
            "--policy",
            str(policy_path),
            "--glm-base-url",
            "http://fake/v1",
        ]
    )
    assert await driver.run_one(args) == dm.DEFERRED
