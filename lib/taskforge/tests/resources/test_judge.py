# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from lib.taskforge.tests.fake_resources import resources
from rolloutengine.models import TraceMode
from rolloutengine.test_support import arithmetic_task
from shellbox.context import ShellboxContext
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import GraderMachine, ScriptGrader
from verifyit.spec import JudgeSpec

from taskforge.effects.context import Context
from taskforge.effects.events import Resolved
from taskforge.effects.issues import Restart
from taskforge.effects.log import EventLog, JsonlSink
from taskforge.lowering import InvalidTaskSpec, lower, lowering_settings, requirements, rollout_engine
from taskforge.model.controls import Candidate
from taskforge.model.llm import Completion, Role
from taskforge.policy import load_policy
from taskforge.policy.defaults import DEFAULTS_DIR
from taskforge.resources.grading import GradeCandidate, GradingResource
from taskforge.resources.inference import FakeInference, InferenceRequest
from taskforge.resources.judge import JudgeEngine
from taskforge.wiring import install


async def test_host_judge_can_write_effects_with_one_default_worker(tmp_path: Path) -> None:
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    sink = JsonlSink(str(tmp_path / "events.jsonl"))
    ctx = Context(log=EventLog(sink=sink))
    client = FakeInference((Completion("PASS"),))
    grader = verifyit_package(
        JudgeSpec(
            rubric="labels",
            references=("12",),
            label_scores={"PASS": 1.0, "FAIL": 0.0},
            system_prompt="Evaluate the candidate's arithmetic.",
            prompt_template="Reference: {reference}; candidate: {candidate}",
            exact_gate=False,
        )
    ).grader
    task = arithmetic_task(grader=grader)
    machines = ShellboxContext()
    policy = load_policy(DEFAULTS_DIR).overlaid({"judge.model": "glm-5.3"})
    spec = lower(task, lowering_settings(policy), machines)
    engine = JudgeEngine(rollout_engine(machines, command_timeout=None), ctx, client)
    result = await asyncio.wait_for(
        GradingResource(engine, "judge").grade(GradeCandidate(spec, Candidate("Twelve"))), timeout=5
    )
    await ctx.drain()
    assert result.status is Outcome.GRADED and result.reward == 1.0
    assert any(
        isinstance(record.event, Resolved) and isinstance(record.event.request, InferenceRequest)
        for record in await sink.read()
    )


async def test_together_binary_schema_is_forwarded_through_the_host_judge() -> None:
    ctx = Context(log=EventLog())
    client = FakeInference((Completion("SCORE: 1\nThe candidate is correct."), Completion('{"score":1}')))
    task = arithmetic_task(grader=verifyit_package(JudgeSpec(
        rubric="checklist", criteria=("Correct arithmetic",), exact_gate=False,
    )).grader)
    machines = ShellboxContext()
    policy = load_policy(DEFAULTS_DIR).overlaid({"judge.model": "zai-org/GLM-5.3-Flash"})
    spec = lower(task, lowering_settings(policy), machines)
    engine = JudgeEngine(
        rollout_engine(machines, command_timeout=None), ctx, client,
        hosted_base_url="https://api.together.ai/v1",
    )

    result = await GradingResource(engine, "judge").grade(GradeCandidate(spec, Candidate("Twelve")))
    await ctx.drain()

    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    first, retry = client.requests
    assert first.response_format is None
    assert retry.response_format is not None
    assert retry.response_format["type"] == "json_schema"


async def test_cancel_host_judge_cancels_recorded_inference() -> None:
    entered, cancelled = asyncio.Event(), asyncio.Event()

    class BlockingInference(FakeInference):
        async def complete(self, request: InferenceRequest) -> Completion:
            self.requests.append(request)
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
            raise AssertionError("unreachable")

    ctx = Context(log=EventLog())
    client = BlockingInference(())
    task = arithmetic_task(grader=verifyit_package(JudgeSpec(references=("12",), exact_gate=False)).grader)
    machines = ShellboxContext()
    spec = lower(task, lowering_settings(load_policy(DEFAULTS_DIR).overlaid({"judge.model": "glm-5.3"})), machines)
    engine = JudgeEngine(rollout_engine(machines, command_timeout=None), ctx, client)
    operation = asyncio.create_task(GradingResource(engine, "judge").grade(GradeCandidate(spec, Candidate("Twelve"))))
    try:
        await asyncio.wait_for(entered.wait(), 5)
    finally:
        operation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await operation
    await asyncio.wait_for(cancelled.wait(), 5)
    await ctx.drain()
    assert len(client.requests) == 1


async def test_host_judge_preserves_provider_exhaustion_without_sdk_retry() -> None:
    ctx = Context(log=EventLog())
    error = Restart("GLM exhausted availability window")
    client = FakeInference((error,))
    task = arithmetic_task(grader=verifyit_package(JudgeSpec(references=("12",), exact_gate=False)).grader)
    machines = ShellboxContext()
    spec = lower(task, lowering_settings(load_policy(DEFAULTS_DIR).overlaid({"judge.model": "glm-5.3"})), machines)
    engine = JudgeEngine(rollout_engine(machines, command_timeout=None), ctx, client)
    with pytest.raises(Restart) as caught:
        await GradingResource(engine, "judge").grade(GradeCandidate(spec, Candidate("Twelve")))
    await ctx.drain()
    assert caught.value is error
    assert len(client.requests) == 1


@pytest.mark.parametrize(
    ("rubric", "system_role"),
    [
        ("reference", "system"),
        ("checklist", "system"),
        ("labels", "system"),
        ("responses", "system"),
        ("labels", "developer"),
        ("responses", "developer"),
    ],
)
async def test_host_judge_records_inference_and_replays_without_provider(
    rubric: str, system_role: Literal["system", "developer"]
) -> None:
    # Full S 20261108: judge endpoint/model omissions held 11 authored tasks.
    labels = rubric in {"labels", "responses"}
    judge = JudgeSpec(
        rubric="labels" if labels else rubric,
        references=("12",),
        criteria=("Correct arithmetic",),
        exact_gate=False,
        api="responses" if rubric == "responses" else "chat_completions",
        label_scores={"PASS": 1.0, "FAIL": 0.0},
        system_prompt="Evaluate the candidate's arithmetic." if labels else "",
        system_role=system_role,
        prompt_template="Reference: {reference}; candidate: {candidate}",
    )
    task = arithmetic_task(grader=verifyit_package(judge).grader)
    policy = load_policy(DEFAULTS_DIR).overlaid({"judge.model": "glm-5.3"})
    spec = lower(task, lowering_settings(policy), ShellboxContext()).model_copy(update={"trace": TraceMode.MESSAGES})
    history = ()
    for replay in (False, True):
        client = FakeInference(() if replay else (Completion("PASS" if labels else "SCORE: 1"),), identity="judge")
        log = EventLog(replay_from=history)
        ctx = Context(log=log)
        bundle = replace(
            resources(ctx),
            grading=GradingResource(rollout_engine(ShellboxContext(), command_timeout=None), "judge"),
            role_inference={"judge": client},
        )
        install(ctx, bundle)
        # Change the outer grading event identity so only the inner inference effect can replay.
        result = await ctx.emit(GradeCandidate(spec, Candidate("Twelve"), fresh_verifier=replay))
        await ctx.drain()
        assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
        assert len(client.requests) == (0 if replay else 1)
        assert all(request.sampling.top_p == 1.0 for request in client.requests)
        recorded = [
            record.event
            for record in log.records
            if isinstance(record.event, Resolved) and isinstance(record.event.request, InferenceRequest)
        ]
        assert recorded[-1].replayed is replay
        if labels:
            request = recorded[-1].request
            assert isinstance(request, InferenceRequest)
            assert request.messages[0].role is Role.SYSTEM
            assert request.messages[0].content == judge.system_prompt
        history = log.records


@pytest.mark.parametrize("script", [False, True])
def test_disabled_and_script_judges_return_actionable_authored_rejection(script: bool) -> None:
    judge = JudgeSpec(references=("12",))
    grader = (
        ScriptGrader(argv=("true",), placement=GraderMachine(environment=requirements(image=None)), judge=judge)
        if script
        else verifyit_package(judge).grader
    )
    policy = load_policy(DEFAULTS_DIR).overlaid({"judge.model": ""})
    with pytest.raises(InvalidTaskSpec, match="host VerifyitGrader" if script else "policy judge.model"):
        lower(arithmetic_task(grader=grader), lowering_settings(policy), ShellboxContext())
