# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import override

import pytest
from botocore.exceptions import ClientError
from rigging.filesystem.conditional_object import ConditionalWriteError, VersionedBytes, conditional_object
from rolloutengine.models import GradedRollout, Model, Rollout, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grading_result import GradeResult, Outcome

from taskforge import state as state_module
from taskforge.config import TaskforgeConfig
from taskforge.coordinator import run_workpiece, stage_fingerprint
from taskforge.effects.cache import (
    MISSING,
    CacheKey,
    MemoryCache,
    NullCache,
    ObjectEffectCache,
    ObjectTraceSink,
    TraceRow,
    is_transient_storage_error,
)
from taskforge.effects.context import Context
from taskforge.effects.events import Billing
from taskforge.effects.issues import CorruptState, PublicationFailed, Superseded, UnsupportedFormat
from taskforge.harness.protocol import Submitted
from taskforge.models import (
    CONTROL,
    Completion,
    Conversation,
    Exit,
    FinishReason,
    Stage,
    Submission,
    Terminal,
    ToolCall,
    Workpiece,
)
from taskforge.policy import DEFAULT_POLICY
from taskforge.proposal import TaskProposal
from taskforge.resources.env import CommandResult
from taskforge.resources.grading import GradingResource
from taskforge.resources.rollouts import Engine, RolloutResource
from taskforge.resources.runtime import Clock, Resources
from taskforge.stages.author import AuthorReference, author_reference
from taskforge.state import STATE_FORMAT, RunStatus, StateWriter, read_state
from taskforge.test_support import (
    FakeCommand,
    FakeEngine,
    FakeEnvFactory,
    FakeInference,
    FakeWeb,
    fixed_model,
    sample_controls,
)
from taskforge.wiring import build_config, install


@dataclass(frozen=True, slots=True)
class _FloatBox:
    whole: float
    missing: float
    pos_inf: float


async def test_effect_cache_preserves_floats_nan_polymorphic_exits_and_deletes(tmp_path: Path) -> None:
    cache = ObjectEffectCache(str(tmp_path))
    box_key = CacheKey("test.float", "a" * 64)
    await cache.put(box_key, _FloatBox(3.0, float("nan"), float("inf")), _FloatBox)
    raw = json.loads(Path(cache.path_for(box_key)).read_text())
    assert raw["whole"] == 3.0 and type(raw["whole"]) is float
    loaded = await cache.get(box_key, _FloatBox)
    assert isinstance(loaded, _FloatBox) and type(loaded.whole) is float and loaded.whole == 3.0
    assert math.isnan(loaded.missing) and math.isinf(loaded.pos_inf)

    # Arbitrary binary bytes (e.g. Rollout.outputs) round-trip losslessly via base64.
    bin_key = CacheKey("test.rollout", "c" * 64)
    bin_rollout = Rollout("r1", (), "stop", outputs={"bin": b"\xff\x00\xfe"})
    await cache.put(bin_key, bin_rollout, Rollout)
    assert await cache.get(bin_key, Rollout) == bin_rollout

    # Polymorphic Exit round-trips concrete subclasses cleanly.
    sub = Submission(arithmetic_task(), sample_controls(), "notes")
    exit_key = CacheKey("stage.run", "b" * 64)
    val = Submitted(sub, Conversation((), ()))
    await cache.put(exit_key, val, Exit)
    assert await cache.get(exit_key, Exit) == val
    await cache.delete(exit_key)
    assert await cache.get(exit_key, Exit) is MISSING

    # Corrupt cache file fails closed with CorruptState.
    Path(cache.path_for(box_key)).write_text("{broken")
    with pytest.raises(CorruptState):
        await cache.get(box_key, _FloatBox)


def _s3_error(code: str, status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code},
            "ResponseMetadata": {
                "RequestId": "req",
                "HostId": "host",
                "HTTPStatusCode": status,
                "HTTPHeaders": {},
                "RetryAttempts": 0,
            },
        },
        "PutObject",
    )


def test_storage_error_classifier_and_fenced_state_cas_supersession(tmp_path: Path, proposal: TaskProposal) -> None:
    assert is_transient_storage_error(_s3_error("SlowDown", 503))
    assert not is_transient_storage_error(_s3_error("AccessDenied", 403))
    assert not is_transient_storage_error(PermissionError("denied"))

    dest = str(tmp_path / "root")
    wp = Workpiece(proposal)
    assert read_state(dest) is None

    w1 = StateWriter(dest, writer="w1")
    w1.claim(None, wp)
    rec = read_state(dest)
    assert rec is not None and rec.head.format == STATE_FORMAT and rec.head.writer == "w1"

    # Writer 2 takes ownership by CAS against rec; writer 1 is then fenced out.
    w2 = StateWriter(dest, writer="w2")
    w2.claim(rec, wp)
    assert read_state(dest).head.writer == "w2"  # type: ignore[union-attr]

    # Legacy journal.json and format-1 roots (status.json/events.jsonl/workpiece.json) raise UnsupportedFormat.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "journal.json").write_text(json.dumps({"format": 12}))
    with pytest.raises(UnsupportedFormat):
        read_state(str(legacy))
    fmt1 = tmp_path / "fmt1"
    fmt1.mkdir()
    (fmt1 / "status.json").write_text("{}")
    with pytest.raises(UnsupportedFormat):
        read_state(str(fmt1))

    # Wrong state format and corrupt JSON fail closed.
    bad_fmt = tmp_path / "bad_fmt"
    bad_fmt.mkdir()
    (bad_fmt / "state.json").write_text(json.dumps({"format": 99}))
    with pytest.raises(UnsupportedFormat):
        read_state(str(bad_fmt))
    (bad_fmt / "state.json").write_text("not json")
    with pytest.raises(CorruptState):
        read_state(str(bad_fmt))


async def test_state_writer_publish_supersession_and_trace_chunks(
    tmp_path: Path, proposal: TaskProposal, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = str(tmp_path / "run")
    wp = Workpiece(proposal)
    w1 = StateWriter(dest, writer="w1")
    w1.claim(None, wp)

    trace = ObjectTraceSink(dest)
    trace.record(TraceRow(1, 100.0, "inference.request", billed=Billing.AUTHOR, prompt_tokens=10))
    chunk = await trace.flush()
    assert chunk is not None and await trace.flush() is None
    await w1.publish(RunStatus(Stage.VALIDATE, 0, None), wp, trace_chunk=chunk)

    # Writer 2 supersedes w1; w1's next publish stops with Superseded.
    rec = read_state(dest)
    assert rec is not None and rec.head.trace_chunks == (chunk,)
    w2 = StateWriter(dest, writer="w2")
    w2.claim(rec, wp)
    with pytest.raises(Superseded):
        await w1.publish(
            RunStatus(Stage.REVIEW, 0, Terminal.ACCEPTED), replace(wp, terminal=Terminal.ACCEPTED), final=True
        )
    assert isinstance(w1.stopped, Superseded)

    # Non-final transient publish error logs, continues, and retains pending trace chunks for the next publish.
    err_dest = str(tmp_path / "err")
    w3 = StateWriter(err_dest, writer="w3")
    w3.claim(None, wp)
    t3 = ObjectTraceSink(err_dest)
    t3.record(TraceRow(1, 100.0, "inference.request", billed=Billing.AUTHOR, prompt_tokens=7))
    pending_chunk = await t3.flush()
    assert pending_chunk is not None
    orig_sync = w3._publish_sync
    monkeypatch.setattr(w3, "_publish_sync", lambda *_a: (_ for _ in ()).throw(_s3_error("SlowDown", 503)))
    await w3.publish(RunStatus(Stage.VALIDATE, 0, None), wp, trace_chunk=pending_chunk, final=False)
    monkeypatch.setattr(w3, "_publish_sync", orig_sync)
    await w3.publish(RunStatus(Stage.REVIEW, 0, Terminal.ACCEPTED), replace(wp, terminal=Terminal.ACCEPTED), final=True)
    rec3 = read_state(err_dest)
    assert rec3 is not None and rec3.head.trace_chunks == (pending_chunk,)
    # Permanent refusal fails with PublicationFailed.
    monkeypatch.setattr(w3, "_publish_sync", lambda *_a: (_ for _ in ()).throw(PermissionError("denied")))
    with pytest.raises(PublicationFailed):
        await w3.publish(RunStatus(Stage.VALIDATE, 0, None), wp, final=False)

    # Lost CAS ack that already wrote the bytes succeeds on reread.
    target = conditional_object(str(tmp_path / "cas.json"))

    class _FlakyTarget:
        path = target.path
        calls = 0

        def version(self) -> str | None:
            return target.version()

        def read(self) -> VersionedBytes | None:
            return target.read()

        def write(self, data: bytes, *, expected_version: str | None) -> str:
            self.calls += 1
            version = target.write(data, expected_version=expected_version)
            if self.calls == 1:
                raise ConditionalWriteError("lost ack")
            return version

    v = state_module.cas_write(_FlakyTarget(), b'{"ok":true}', None, lambda _: Superseded("other"))
    assert v and target.read() is not None and target.read().data == b'{"ok":true}'  # type: ignore[union-attr]


def _author_script() -> tuple[Completion, ...]:
    def call(name: str, args: dict[str, object], cid: str) -> Completion:
        return Completion("", (ToolCall(cid, name, json.dumps(args)),), FinishReason.TOOL_CALLS)

    return (
        call("shell", {"command": "write-draft", "timeout": 5}, "w"),
        call("submit", {"notes": "done"}, "s"),
    )


def _draft_envs() -> FakeEnvFactory:
    writes = {
        PurePosixPath("/workspace/task.json"): arithmetic_task().model_dump_json().encode(),
        PurePosixPath("/workspace/controls.json"): (
            json.dumps([CONTROL.dump_python(c, mode="json") for c in sample_controls()]).encode()
        ),
    }
    return FakeEnvFactory({"write-draft": FakeCommand(CommandResult(0, "", "", 0.0, False), writes)})


def _make_config(overlay: dict[str, object] | None = None) -> TaskforgeConfig:
    return build_config(
        DEFAULT_POLICY.overlaid({"solver.k": 2, "solver.confirmation_k": 0, "adversary.roster": [], **(overlay or {})}),
        {},
    )


def _make_resources(envs: FakeEnvFactory, responses: tuple[Completion, ...], engine: Engine | None = None) -> Resources:
    return Resources(
        envs,
        FakeInference(responses),
        RolloutResource(engine or FakeEngine(barrier=2), fixed_model, "solver"),
        GradingResource(FakeEngine(), "grader"),
        Clock(lambda: 1.0),
        {},
        FakeWeb(),
    )


async def test_run_stage_levels_fingerprint_invalidation_and_resume_held(proposal: TaskProposal) -> None:
    cfg = _make_config()

    # Level 0 (NullCache): re-runs everything every time.
    envs0 = _draft_envs()
    wp0 = await run_workpiece(
        proposal, cfg, _make_resources(envs0, _author_script()), cache=NullCache(), install=install
    )
    assert wp0.terminal is Terminal.ACCEPTED and len(envs0.created) == 1

    # Level 1 (stage-only hit): second run hits RunStage cache and creates zero sandboxes / zero LLM calls.
    cache = MemoryCache()
    envs1 = _draft_envs()
    res1 = _make_resources(envs1, _author_script())
    wp1 = await run_workpiece(proposal, cfg, res1, cache=cache, install=install)
    assert wp1.terminal is Terminal.ACCEPTED and len(envs1.created) == 1

    envs2 = _draft_envs()
    res2 = _make_resources(envs2, ())
    wp2 = await run_workpiece(proposal, cfg, res2, cache=cache, install=install)
    assert (
        wp2 == wp1
        and len(envs2.created) == 0
        and isinstance(res2.inference, FakeInference)
        and not res2.inference.requests
    )

    # Changing band settings changes REVIEW fingerprint without invalidating AUTHOR or VALIDATE.
    cfg_review = _make_config({"band.low": 0.1})
    assert stage_fingerprint(Stage.AUTHOR, cfg, res1) == stage_fingerprint(Stage.AUTHOR, cfg_review, res1)
    assert stage_fingerprint(Stage.REVIEW, cfg, res1) != stage_fingerprint(Stage.REVIEW, cfg_review, res1)

    # Level 2 + --resume-held: Incomplete validation is invalidated, so resume re-enters VALIDATE
    # while AUTHOR stays cached (0 author sandboxes) and inner valid grades hit EffectCache.
    class _HeldThenGoodEngine(Engine):
        def __init__(self, *, fail: bool) -> None:
            self.fail = fail
            self.calls = 0
            self._good = FakeEngine(barrier=2)

        @override
        async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
            self.calls += 1
            if self.fail:
                return GradedRollout(Rollout(run_id or "r", (), "stop"), GradeResult(Outcome.UNAVAILABLE, None))
            return await self._good.run_task(spec, model, run_id=run_id)

    held_cfg = _make_config({"budget.max_validation_retries": 0})
    held_cache = MemoryCache()
    held_envs = _draft_envs()
    held_wp = await run_workpiece(
        proposal,
        held_cfg,
        _make_resources(held_envs, _author_script(), _HeldThenGoodEngine(fail=True)),
        cache=held_cache,
        install=install,
    )
    assert held_wp.terminal is Terminal.HELD and len(held_envs.created) == 1

    # Resume with --resume-held: author is a RunStage HIT (0 sandboxes), validate re-runs cleanly to ACCEPTED.
    resumed_envs = _draft_envs()
    good_engine = _HeldThenGoodEngine(fail=False)
    resumed_res = _make_resources(resumed_envs, (), good_engine)
    resumed_wp = await run_workpiece(
        proposal, held_cfg, resumed_res, cache=held_cache, install=install, resume_held=True
    )
    assert (
        resumed_wp.terminal is Terminal.ACCEPTED
        and len(resumed_envs.created) == 0
        and good_engine.calls == 2
        and isinstance(resumed_res.grading.engine, FakeEngine)
        and not resumed_res.grading.engine.run_ids
    )


async def test_author_reference_effect_caches_once_per_root() -> None:
    cache = MemoryCache()
    calls = 0

    async def tracked(event: AuthorReference) -> str:
        nonlocal calls
        calls += 1
        return await author_reference(event)

    ctx = Context(cache=cache)
    ctx.handle(AuthorReference, tracked)
    first = await ctx.emit(AuthorReference(allow_decision_model=False))
    second = await ctx.emit(AuthorReference(allow_decision_model=False))
    assert first == second and calls == 1 and "TaskSpec" in first and "Control" in first
