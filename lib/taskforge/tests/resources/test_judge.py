# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import pickle
from dataclasses import fields, replace
from typing import Any

import pytest
from pydantic import TypeAdapter
from rolloutengine.models import TaskRolloutSpec, TraceMode
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import ScriptGrader
from verifyit.modes.grade_judge import JudgeCompletion, JudgeConnection, JudgeRequest
from verifyit.spec import JudgeSpec

from taskforge.effects.cache import MemoryCache, MemoryTraceSink, TraceRow
from taskforge.effects.context import Context
from taskforge.effects.issues import Restart
from taskforge.lowering import (
    InvalidTaskSpec,
    authored_task_schema,
    lower,
    lowering_settings,
    requirements,
    rollout_engine,
)
from taskforge.models import Candidate, Completion, Control, ControlKind, FinishReason, RewardBand, Submission, Usage
from taskforge.policy import DEFAULT_POLICY
from taskforge.resources.grading import GradeCandidate, GradingResource
from taskforge.resources.inference import InferenceClient, InferenceRequest
from taskforge.resources.judge import JudgeEngine
from taskforge.test_support import FakeInference, fake_resources
from taskforge.wiring import install, submit_gate

LABELS = {"PASS": 1.0, "FAIL": 0.0}
TEMPLATE = "Reference: {reference}; candidate: {candidate}"
CUT = Completion("PA", finish_reason=FinishReason.LENGTH)


def _done(text: str) -> Completion:
    return Completion(text, usage=Usage(10, 3))


def _labels(**overrides: Any) -> JudgeSpec:
    return JudgeSpec(rubric="labels", references=("12",), label_scores=LABELS, prompt_template=TEMPLATE, **overrides)


def _judged_spec(judge: JudgeSpec) -> TaskRolloutSpec:
    policy = DEFAULT_POLICY.overlaid({"judge.model": "glm-5.3"})
    task = arithmetic_task(grader=verifyit_package(judge).grader)
    return lower(task, lowering_settings(policy), {}).model_copy(update={"trace": TraceMode.MESSAGES})


async def _grade(
    judge: JudgeSpec, client: InferenceClient, cache: MemoryCache | None = None, *, fresh: bool = False
) -> tuple[GradeResult, MemoryTraceSink]:
    trace = MemoryTraceSink()
    ctx = Context(cache=cache if cache is not None else MemoryCache(), trace=trace)
    bundle = replace(
        fake_resources(ctx),
        grading=GradingResource(rollout_engine({}, command_timeout=None), "judge"),
        role_inference={"judge": client},
    )
    install(ctx, bundle)
    result = await ctx.emit(GradeCandidate(_judged_spec(judge), Candidate("Twelve"), fresh_verifier=fresh))
    await ctx.drain()
    return result, trace


def _judge_rows(trace: MemoryTraceSink) -> list[TraceRow]:
    return [row for row in trace.rows if row.kind == InferenceRequest.kind]


async def test_cancel_host_judge_cancels_active_sample_and_preserves_completed_prefix() -> None:
    entered, cancelled = asyncio.Event(), asyncio.Event()

    class BlockingSecondSample(FakeInference):
        async def complete(self, request: InferenceRequest) -> Completion:
            if request.sample == 0:
                return await super().complete(request)
            self.requests.append(request)
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
            raise AssertionError("unreachable")

    cache = MemoryCache()
    trace = MemoryTraceSink()
    ctx = Context(cache=cache, trace=trace)
    checklist = JudgeSpec(rubric="checklist", criteria=("Correct", "Terse"), exact_gate=False)
    engine = JudgeEngine(rollout_engine({}, command_timeout=None), ctx, BlockingSecondSample((_done("SCORE: 1"),)))
    op = asyncio.create_task(
        GradingResource(engine, "judge").grade(GradeCandidate(_judged_spec(checklist), Candidate("Twelve")))
    )
    await asyncio.wait_for(entered.wait(), 5)
    op.cancel()
    with pytest.raises(asyncio.CancelledError):
        await op
    await asyncio.wait_for(cancelled.wait(), 5)
    await ctx.drain()
    assert len(_judge_rows(trace)) == 1
    resumed = FakeInference((_done("SCORE: 0"),))
    result, _ = await _grade(checklist, resumed, cache)
    assert (result.reward, [r.sample for r in resumed.requests]) == (0.5, [1])


async def test_judge_effect_failure_reaches_caller_unchanged() -> None:
    error = Restart("GLM exhausted availability window")
    client = FakeInference((error,))
    with pytest.raises(Restart) as caught:
        await _grade(_labels(), client)
    assert caught.value is error and len(client.requests) == 1


async def test_judge_samples_number_retry_truncation_and_reject_tool_call_finish() -> None:
    ref = JudgeSpec(references=("12",), exact_gate=False, max_completion_tokens=16, incomplete_retry_tokens=64)
    client = FakeInference((CUT, _done("ok\nSCORE: 1")))
    result, _ = await _grade(ref, client)
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    assert [(r.sample, r.sampling.max_tokens) for r in client.requests] == [(0, 16), (1, 64)]

    bad = FakeInference((Completion("PASS", finish_reason=FinishReason.TOOL_CALLS), _done("PASS")))
    failed, _ = await _grade(_labels(max_completion_tokens=16, incomplete_retry_tokens=64), bad)
    assert (failed.status, failed.reward, len(bad.requests)) == (Outcome.INFRA_ERROR, None, 1)


@pytest.mark.parametrize("rubric", ["reference", "checklist", "labels", "responses"])
async def test_host_judge_records_inference_and_replays_without_provider(rubric: str) -> None:
    is_labels = rubric in {"labels", "responses"}
    judge = JudgeSpec(
        rubric="labels" if is_labels else rubric,
        references=("12",),
        criteria=("Correct",),
        exact_gate=False,
        api="responses" if rubric == "responses" else "chat_completions",
        label_scores=LABELS,
        prompt_template=TEMPLATE,
    )
    cache = MemoryCache()
    for replay in (False, True):
        client = FakeInference(() if replay else (_done("PASS" if is_labels else "SCORE: 1"),), identity="judge")
        result, trace = await _grade(judge, client, cache, fresh=replay)
        assert (result.status, result.reward, len(client.requests)) == (Outcome.GRADED, 1.0, 0 if replay else 1)
        assert _judge_rows(trace)[-1].replayed is replay


def test_judged_spec_schema_excludes_callback_and_rejects_disabled_or_script_judges() -> None:
    def judge(_request: JudgeRequest) -> JudgeCompletion:
        return JudgeCompletion("PASS", "stop")

    assert "judge_connection" not in TaskRolloutSpec.model_json_schema()["properties"]
    conn = TypeAdapter(JudgeConnection).validate_python({"base_url": "", "api_key": "", "callback": judge})
    spec = _judged_spec(_labels()).model_copy(update={"judge_connection": conn})
    assert "judge_connection" not in spec.model_dump()
    assert TaskRolloutSpec.model_validate_json(spec.model_dump_json()).judge_connection is None
    assert pickle.loads(pickle.dumps(spec)).judge_connection is None
    disabled = lowering_settings(DEFAULT_POLICY.overlaid({"judge.model": ""}))
    for script, match in ((False, "policy judge.model"), (True, "host VerifyitGrader")):
        base = JudgeSpec(references=("12",))
        grader = (
            ScriptGrader(argv=("true",), environment=requirements(image=None), judge=base)
            if script
            else verifyit_package(base).grader
        )
        with pytest.raises(InvalidTaskSpec, match=match):
            lower(arithmetic_task(grader=grader), disabled, {})


def test_authored_schema_and_submit_gate_enforce_callback_judge_contract() -> None:
    shown = json.loads(authored_task_schema(allow_decision_model=False))["JudgeSpec"]["properties"]
    hidden = {"temperature", "chat_template_kwargs", "request_timeout", "transport_attempts", "transport_budget"}
    assert shown.keys() == {f.name for f in fields(JudgeSpec)} - hidden
    assert shown["reasoning_effort"]["enum"] == ["", "low", "medium", "high"]
    assert set(shown["rubric"]["enum"]) == {"checklist", "labels", "pairwise", "reference"}
    settings = lowering_settings(DEFAULT_POLICY.overlaid({"judge.model": "glm-5.3"}))
    control = Control(Candidate("12"), RewardBand(Outcome.GRADED, 1, 1), ControlKind.POSITIVE)
    answers = JudgeSpec(
        rubric="answers", references=("12",), prompt_template="{candidate} {references}", exact_gate=False
    )
    for bad, prefix in (
        (_labels(temperature=None), "Leave judge temperature unset"),
        (_labels(temperature=0.7), "Leave judge temperature unset"),
        (_labels(chat_template_kwargs={"enable_thinking": "false"}), "Leave judge chat_template_kwargs unset"),
        (_labels(reasoning_effort="minimal"), "Leave judge reasoning_effort unset or use one of low, medium, high"),
        (answers, "The Taskforge judge cannot grade the answers rubric"),
    ):
        task = arithmetic_task(grader=verifyit_package(bad).grader)
        (msg,) = submit_gate(Submission(task, (control,), ""), settings=settings, factories={})
        assert msg.startswith(prefix)
    _judged_spec(_labels(temperature=0.0, chat_template_kwargs={}, request_timeout=1, transport_attempts=1))
