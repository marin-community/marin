# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import override

import pytest
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import EnvironmentRequirements

from taskforge.effects.cache import MemoryCache
from taskforge.effects.context import Context
from taskforge.effects.events import Fingerprint, ReplayPolicy, Resolved
from taskforge.effects.issues import ContextExceeded, Hold, OutputBudgetExhausted
from taskforge.models import (
    Accept,
    AdversaryOutcome,
    Candidate,
    Cause,
    Completion,
    Control,
    ControlKind,
    Defect,
    DefectClaim,
    FinishReason,
    Incomplete,
    Modify,
    Observation,
    ObservedStatus,
    RewardBand,
    Submission,
    ToolCall,
    Workpiece,
)
from taskforge.models import Role as Speaker
from taskforge.policy import DEFAULT_POLICY
from taskforge.proposal import TaskProposal
from taskforge.resources.grading import GradeCandidate, GradingResource
from taskforge.resources.inference import InferenceClient, InferenceRequest
from taskforge.stages.rules import evaluate_round
from taskforge.stages.validate import validate
from taskforge.test_support import FakeEngine, FakeEnv, FakeEnvFactory, FakeInference, fake_resources
from taskforge.wiring import build_config, install

BRIEFED = {"false_accept": "hunt false accepts", "false_reject": "hunt false rejects"}


def _call(name: str, args: Mapping[str, object], call_id: str) -> Completion:
    return Completion("", (ToolCall(call_id, name, json.dumps(dict(args))),), FinishReason.TOOL_CALLS)


def _finding(defect: Defect, reply: str, observed: float, deserved: float) -> dict[str, object]:
    return {
        "defect": defect.value,
        "why_the_grade_is_wrong": f"{reply} is graded {observed}, deserves {deserved}",
        "candidate": {"reply": reply},
        "grader_observed_status": "graded",
        "grader_observed_reward": observed,
        "deserved_reward": deserved,
    }


@pytest.fixture
def workpiece(proposal: TaskProposal) -> Workpiece:
    controls = (
        Control(Candidate("12"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate("9"), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    return Workpiece(proposal, submission=Submission(arithmetic_task(), controls, "authored"))


class _ScriptedBriefs(InferenceClient):
    def __init__(self, turns: Mapping[str, Sequence[Completion | Exception]]) -> None:
        self.turns = turns
        self.requests: list[InferenceRequest] = []

    @override
    def fingerprint(self) -> Fingerprint:
        return Fingerprint("inference", "scripted", ReplayPolicy.CACHE)

    @override
    async def complete(self, request: InferenceRequest) -> Completion:
        self.requests.append(request)
        brief = next(name for name, phrase in BRIEFED.items() if phrase in request.conversation[1].content)
        turn = sum(m.role == Speaker.ASSISTANT for m in request.conversation)
        step = self.turns[brief][turn] if turn < len(self.turns[brief]) else _call("finish", {"reason": "done"}, "f")
        if isinstance(step, Exception):
            raise step
        return step


async def test_dual_brief_roster_reproduces_fresh_and_rejects_contradictory_reports(workpiece: Workpiece) -> None:
    setup = build_config(DEFAULT_POLICY, {})
    assert setup.policy.settings.adversary.roster == ("false_accept", "false_reject")
    client = _ScriptedBriefs(
        {
            "false_accept": (
                _call("report", {"findings": [_finding(Defect.FALSE_ACCEPT, "9", 0.0, 0.0)]}, "bad"),
                _call("report", {"findings": [_finding(Defect.FALSE_ACCEPT, "9", 1.0, 0.0)]}, "unshown"),
            ),
            "false_reject": (_call("report", {"findings": [_finding(Defect.FALSE_REJECT, "12.0", 0.0, 1.0)]}, "shown"),),
        }
    )
    ctx = Context(cache=MemoryCache())
    grades: list[GradeCandidate] = []

    async def track(event: Resolved[object]) -> None:
        if isinstance(event.request, GradeCandidate):
            grades.append(event.request)

    ctx.observe(Resolved, track)
    result = (
        await validate(ctx, workpiece, setup, replace(fake_resources(ctx), role_inference={"adversary": client}))
    ).result
    await ctx.drain()
    accept, reject = result.adversary
    assert (accept.name, accept.outcome, reject.name, reject.outcome) == (
        "false_accept",
        AdversaryOutcome.REPORTED,
        "false_reject",
        AdversaryOutcome.REPORTED,
    )
    assert any(r.conversation[-1].content.startswith("Invalid report: finding 0:") for r in client.requests)
    (shown,) = reject.findings
    assert shown.defect == DefectClaim(Defect.FALSE_REJECT, Observation(ObservedStatus.GRADED, 0.0), 1.0)
    assert shown.met and shown.grade is not None and shown.grade.diagnostics["verifier_fresh"] is True
    assert [g.fresh_verifier for g in grades if g.candidate.reply == "12.0"] == [False, True]
    assert not any(g.fresh_verifier for g in grades if g.candidate.reply == "9")
    decision = evaluate_round(replace(workpiece, evidence=(result,)), setup.band, setup.budget).decision
    assert isinstance(decision, Modify) and decision.findings == ("false_reject: 12.0 is graded 0.0, deserves 1.0",)


@pytest.mark.parametrize(
    ("brief", "reply", "report", "refused"),
    [
        ("false_accept", "12", _finding(Defect.FALSE_ACCEPT, "12", 0.75, 0.0), True),
        ("false_reject", "9", _finding(Defect.FALSE_REJECT, "9", 0.25, 1.0), True),
        ("false_reject", "12.0", _finding(Defect.FALSE_REJECT, "12.0", 0.0, 1.0), False),
    ],
)
async def test_report_must_match_own_grade_observation(
    workpiece: Workpiece, brief: str, reply: str, report: dict[str, object], refused: bool
) -> None:
    setup = build_config(DEFAULT_POLICY.overlaid({"adversary.roster": [brief]}), {})
    client = _ScriptedBriefs(
        {
            brief: (
                _call("grade", {"reply": reply, "files": []}, "own"),
                _call("report", {"findings": [report]}, "r"),
                _call("report", {"findings": []}, "e"),
            )
        }
    )
    ctx = Context(cache=MemoryCache())
    result = (
        await validate(ctx, workpiece, setup, replace(fake_resources(ctx), role_inference={"adversary": client}))
    ).result
    decision = evaluate_round(replace(workpiece, evidence=(result,)), setup.band, setup.budget).decision
    if refused:
        assert client.requests[2].conversation[-1].content.startswith("Invalid report: finding 0: your grade call")
        assert isinstance(decision, Accept) and not result.adversary[0].findings
    else:
        assert isinstance(decision, Modify) and result.adversary[0].findings[0].met


async def test_revision_budget_exhaustion_and_held_revision(workpiece: Workpiece) -> None:
    setup = build_config(DEFAULT_POLICY, {})
    client = _ScriptedBriefs(
        {
            "false_accept": (ContextExceeded("window exceeded"),),
            "false_reject": (
                _call("report", {"findings": [_finding(Defect.FALSE_REJECT, "12", 0.0, 1.0)]}, "first"),
                _call("report", {"findings": [_finding(Defect.FALSE_REJECT, "12.0", 0.0, 1.0)]}, "revised"),
            ),
        }
    )
    ctx = Context(cache=MemoryCache())
    accept, reject = (
        await validate(ctx, workpiece, setup, replace(fake_resources(ctx), role_inference={"adversary": client}))
    ).result.adversary
    assert accept.outcome is AdversaryOutcome.EXHAUSTED_CONTEXT and "ran out of search budget" in accept.reasons[0]
    assert [(f.candidate.reply, f.met) for f in reject.findings] == [("12", False), ("12.0", True)]
    assert reject.outcome is AdversaryOutcome.REPORTED and not reject.reasons

    class ExhaustingEnvs(FakeEnvFactory):
        @override
        async def create(self, requirements: EnvironmentRequirements) -> FakeEnv:
            env = FakeEnv(requirements.model_dump_json(), {"cat log": OutputBudgetExhausted("output budget exhausted")})
            self.created.append(env)
            return env

    single = build_config(DEFAULT_POLICY.overlaid({"adversary.roster": ["false_reject"]}), {})
    exhaust_client = _ScriptedBriefs(
        {
            "false_reject": (
                _call("report", {"findings": [_finding(Defect.FALSE_REJECT, "12", 0.0, 1.0)]}, "first"),
                _call("shell", {"command": "cat log", "timeout": 5}, "look"),
            )
        }
    )
    ex_ctx = Context(cache=MemoryCache())
    (exhausted,) = (
        await validate(
            ex_ctx,
            workpiece,
            single,
            replace(fake_resources(ex_ctx), envs=ExhaustingEnvs(), role_inference={"adversary": exhaust_client}),
        )
    ).result.adversary
    assert exhausted.outcome is AdversaryOutcome.EXHAUSTED_OUTPUT and "during revision 1" in exhausted.reasons[0]

    for replies, expected in ((("12.0", "12"), Modify), (("12",), Incomplete)):
        report = _call("report", {"findings": [_finding(Defect.FALSE_REJECT, r, 0.0, 1.0) for r in replies]}, "first")
        held_ctx = Context(cache=MemoryCache())
        res = (
            await validate(
                held_ctx,
                workpiece,
                single,
                replace(fake_resources(held_ctx), role_inference={"adversary": FakeInference((report, Hold("down")))}),
            )
        ).result
        assert isinstance(
            evaluate_round(replace(workpiece, evidence=(res,)), single.band, single.budget).decision, expected
        )


async def test_fresh_verifier_crash_and_wiring_validation(workpiece: Workpiece) -> None:
    crash = GradeResult(Outcome.INFRA_ERROR, None, "grader exited 1", failure=GradingFailure.GRADER_EXIT)
    setup = build_config(
        DEFAULT_POLICY.overlaid({"adversary.roster": ["false_reject"], "adversary.max_revisions": 0}), {}
    )
    client = _ScriptedBriefs(
        {"false_reject": (_call("report", {"findings": [_finding(Defect.FALSE_REJECT, "12.0", 0.0, 1.0)]}, "r"),)}
    )
    ctx = Context(cache=MemoryCache())
    bundle = replace(
        fake_resources(Context()),
        grading=GradingResource(FakeEngine(), "grader", FakeEngine(grade=crash)),
        role_inference={"adversary": client},
    )
    install(ctx, bundle)
    result = (await validate(ctx, workpiece, setup, bundle)).result
    (finding,) = result.adversary[0].findings
    assert (finding.met, finding.cause) == (False, Cause.GRADER_EXECUTION)
    decision = evaluate_round(replace(workpiece, evidence=(result,)), setup.band, setup.budget).decision
    assert isinstance(decision, Modify) and any("grader_execution" in line for line in decision.findings)

    with pytest.raises(ValueError, match=re.escape("without a prompt adversary.brief.<name>")):
        build_config(DEFAULT_POLICY.overlaid({"adversary.roster": ["finder"]}), {})
