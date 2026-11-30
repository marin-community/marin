# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import override

import pytest
from rolloutengine.models import ConversationRecord, GradedRollout, Model, Rollout, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome

from taskforge.coordinator import _stopped, _validated, advance, apply_decision
from taskforge.effects.cache import MemoryCache, NullCache
from taskforge.effects.context import Context
from taskforge.harness.protocol import Stopped, StopReason
from taskforge.models import (
    Abandon,
    Accept,
    BandOutcome,
    Candidate,
    Cause,
    Citation,
    Completion,
    Confirm,
    Control,
    ControlKind,
    ControlResult,
    Conversation,
    Decided,
    Fallback,
    FindingKind,
    FindingResponse,
    FinishReason,
    Message,
    Modify,
    Response,
    ReviewEnd,
    ReviewFinding,
    RewardBand,
    Role,
    SolveReview,
    Stage,
    Submission,
    Terminal,
    ToolCall,
    TrialResult,
    ValidationResult,
    Workpiece,
)
from taskforge.policy import DEFAULT_POLICY
from taskforge.proposal import TaskProposal
from taskforge.resources.rollouts import Engine, RolloutResource
from taskforge.stages.rules import (
    CONFIRMATION_FAILED,
    CONFIRMATION_REVISION_FAILED,
    combined_trials,
    evaluate_round,
)
from taskforge.stages.validate import confirm, validate
from taskforge.test_support import FakeInference, fake_resources
from taskforge.wiring import build_config, install


def _call(name: str, args: Mapping[str, object], call_id: str) -> Completion:
    return Completion("", (ToolCall(call_id, name, json.dumps(dict(args))),), FinishReason.TOOL_CALLS)


def _submission(label: str = "v0") -> Submission:
    task = arithmetic_task().model_copy(update={"labels": {"rev": label}})
    controls = (
        Control(Candidate("12"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate("9"), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    return Submission(task, controls, label)


def _finding(source: str, quote: str, desc: str) -> ReviewFinding:
    return ReviewFinding(FindingKind.GRADER_DEFECT, desc, f"Fix {desc}", (Citation(source, 0, 0, quote),))


class _ScriptedSolver(Engine):
    """Return scripted per-trial rewards with transcripts, tracking every run_id executed."""

    def __init__(self, rewards: Mapping[int, float]) -> None:
        self.rewards = rewards
        self.calls: list[tuple[int, int]] = []

    @override
    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, run_id: str | None = None) -> GradedRollout:
        assert run_id is not None
        trial, attempt = (int(p) for p in run_id.split(":")[-2:])
        self.calls.append((trial, attempt))
        conv = ConversationRecord(
            messages=({"role": "assistant", "content": f"trial-{trial}-reply"},),
            prompt_token_ids=(),
            response_token_ids=(),
            loss_mask=(),
            logprobs=None,
        )
        return GradedRollout(Rollout(run_id, (conv,), "stop"), GradeResult(Outcome.GRADED, self.rewards[trial]))


@pytest.mark.parametrize("use_cache", [True, False], ids=["memory-cache", "null-cache"])
async def test_three_plus_five_confirm_reuses_cached_base_and_stores_only_added_trials(
    proposal: TaskProposal, use_cache: bool
) -> None:
    sub = _submission()
    setup = build_config(DEFAULT_POLICY.overlaid({"adversary.roster": []}), {})
    # Round 0: 3/3 solved (too_easy); Confirmation slots 3..7: 1/5 solved -> 4/8 in_band.
    rewards = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 0.0}
    solver = _ScriptedSolver(rewards)
    round_review = _call("report", {"findings": [], "accounts": []}, "r0")
    read_base = _call("read_evidence", {"source": "trial/0", "start": 0}, "r_base")
    final_review = _call(
        "report",
        {
            "revise": [],
            "note": [
                {
                    "kind": "grader_defect",
                    "description": "Minor edge note",
                    "edit": "Document edge case",
                    "citations": [{"source": "trial/4", "start": 0, "end": 0, "quote": "trial-4-reply"}],
                }
            ],
            "accounts": [{"trial": t, "attribution": "solver", "reason": "wrong"} for t in (4, 5, 6, 7)],
        },
        "r1",
    )
    review_client = FakeInference((round_review, read_base, final_review))
    ctx = Context(cache=MemoryCache() if use_cache else NullCache())
    base_bundle = fake_resources(ctx)
    bundle = replace(
        base_bundle,
        rollouts=RolloutResource(solver, base_bundle.rollouts.model, "solver"),
        role_inference={"solve_review": review_client},
    )
    install(ctx, bundle)
    session = Conversation((Message(Role.SYSTEM, "sys"),), ())
    wp = Workpiece(proposal, round=2, session=session, submission=sub)

    val = await validate(ctx, wp, setup, bundle)
    wp = replace(wp, evidence=(val.result,))
    pending = evaluate_round(wp, setup.band, setup.budget)
    assert isinstance(pending.decision, Accept) and pending.decision.band is BandOutcome.TOO_EASY
    wp = apply_decision(wp, pending, band=setup.band, policy=setup.policy)
    assert wp.terminal is None and isinstance(wp.decisions[-1], Confirm)

    conf = await confirm(ctx, wp, setup, bundle)
    assert conf.result.confirms == 0
    assert [t.trial for t in conf.result.solver] == [3, 4, 5, 6, 7]
    assert conf.result.controls == ()
    assert solver.calls == [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)]
    assert "trial/0:" in review_client.requests[-2].conversation[1].content
    assert "trial/7:" in review_client.requests[-2].conversation[1].content
    # Final review actually reads base transcript text (even under NullCache via retained rollouts).
    assert any("trial-0-reply" in m.content for m in review_client.requests[-1].conversation)

    wp = _validated(wp, conf)
    assert len(combined_trials(wp, wp.evidence[-1])) == 8
    assert sum(len(r.solver) for r in wp.evidence) == 8
    final_out = evaluate_round(wp, setup.band, setup.budget)
    assert isinstance(final_out.decision, Accept) and final_out.decision.band is BandOutcome.IN_BAND
    assert "Confirmation: 4 of 8 trials solved: in_band" in final_out.decision.reasons
    assert not any("accepted_with: too_easy" in r for r in final_out.decision.reasons)
    assert len(final_out.decision.notes) == 1 and final_out.decision.notes[0].description == "Minor edge note"
    wp = apply_decision(wp, final_out, band=setup.band, policy=setup.policy)
    assert wp.terminal is Terminal.ACCEPTED and wp.accepted_with is None

    # confirmation_k=0 accepts directly without entering CONFIRM.
    no_confirm = build_config(DEFAULT_POLICY.overlaid({"solver.confirmation_k": 0}), {})
    direct_wp, next_stage = advance(
        Workpiece(proposal, round=2, session=session, submission=sub, evidence=(val.result,)),
        Stage.REVIEW,
        pending,
        no_confirm,
    )
    assert direct_wp.terminal is Terminal.ACCEPTED and next_stage is None


def test_final_review_triggers_merged_modify_filters_known_and_retries_failed_fixes(proposal: TaskProposal) -> None:
    sub = _submission("v0")
    setup = build_config(DEFAULT_POLICY, {})
    session = Conversation((Message(Role.SYSTEM, "sys"),), ())
    f_known = _finding("trial/0", "q", "Previously declined finding")
    f_failed = _finding("trial/1", "q", "Fix that failed")
    f_new = _finding("trial/4", "q", "Brand new defect")
    f_note = _finding("trial/5", "q", "Optional note")

    ev0 = ValidationResult(
        sub.digest,
        tuple(TrialResult(i, GradeResult(Outcome.GRADED, float(i == 0))) for i in range(3)),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),),
        (),
        review=SolveReview("v0", ReviewEnd.REPORTED, findings=(f_known, f_failed)),
    )
    ev1 = ValidationResult(
        sub.digest,
        tuple(TrialResult(i, GradeResult(Outcome.GRADED, float(i == 0))) for i in range(3)),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),),
        (),
    )
    conf_ev = ValidationResult(
        sub.digest,
        tuple(TrialResult(i, GradeResult(Outcome.GRADED, float(i < 5))) for i in range(3, 8)),
        (),
        (),
        review=SolveReview("v2", ReviewEnd.REPORTED, findings=(f_known, f_failed, f_new), notes=(f_note,)),
        confirms=1,
    )
    wp = Workpiece(
        proposal,
        round=setup.budget.max_modify_rounds,
        session=session,
        submission=sub,
        evidence=(ev0, ev1, conf_ev),
        decisions=(Confirm(BandOutcome.IN_BAND),),
        responses=(
            FindingResponse(0, f_known, Response.DECLINED, "intentional"),
            FindingResponse(0, f_failed, Response.REVISED),
        ),
    )
    outcome = evaluate_round(wp, setup.band, setup.budget)
    assert isinstance(outcome.decision, Modify) and outcome.decision.final is True and outcome.decision.fallback is None
    assert outcome.decision.review == (f_failed, f_new) and outcome.decision.notes == (f_known, f_note)

    after = apply_decision(wp, outcome, band=setup.band, policy=setup.policy)
    assert after.terminal is None and after.fallback is None and after.round == setup.budget.max_modify_rounds + 1
    assert after.session is not None and "This is final revision 1 of 1." in after.session.messages[-1].content

    abandoned = _stopped(after, Stopped(StopReason.FINISHED, session, "gave up"), band=setup.band, policy=setup.policy)
    assert abandoned.terminal is Terminal.ABANDONED and isinstance(abandoned.decisions[-1], Abandon)
    assert CONFIRMATION_REVISION_FAILED in abandoned.decisions[-1].reasons[0]
    assert any("Brand new defect" in r for r in abandoned.decisions[-1].reasons)


@pytest.mark.parametrize("final_revisions,expect_decision", [(1, Modify), (0, Abandon)])
def test_confirmation_enforces_accept_too_easy_false_and_final_revision_budget(
    proposal: TaskProposal, final_revisions: int, expect_decision: type[Modify] | type[Abandon]
) -> None:
    sub = _submission()
    policy = DEFAULT_POLICY.overlaid({"band.accept_too_easy": False, "budget.final_revisions": final_revisions})
    setup = build_config(policy, {})
    ev0 = ValidationResult(
        sub.digest,
        (
            TrialResult(0, GradeResult(Outcome.GRADED, 1.0)),
            TrialResult(1, GradeResult(Outcome.GRADED, 1.0)),
            TrialResult(2, GradeResult(Outcome.GRADED, 0.0)),
        ),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),),
        (),
    )
    conf_ev = ValidationResult(
        sub.digest,
        tuple(TrialResult(i, GradeResult(Outcome.GRADED, 1.0)) for i in range(3, 8)),
        (),
        (),
        review=SolveReview("v1", ReviewEnd.REPORTED),
        confirms=0,
    )
    wp = Workpiece(
        proposal,
        session=Conversation((Message(Role.SYSTEM, "sys"),), ()),
        submission=sub,
        evidence=(ev0, conf_ev),
        decisions=(Confirm(BandOutcome.IN_BAND),),
    )
    decision = evaluate_round(wp, setup.band, setup.budget).decision
    assert isinstance(decision, expect_decision)
    if isinstance(decision, Modify):
        assert decision.final is True and decision.placement is not None
        assert decision.placement.band is BandOutcome.TOO_EASY
    else:
        assert CONFIRMATION_FAILED in decision.reasons[0] and "band.accept_too_easy is false" in decision.reasons[0]
        assert "7 of 8 trials solved" in decision.reasons[0]
    with pytest.raises(ValueError, match=re.escape("violates band.accepted")):
        apply_decision(wp, Decided(Accept(BandOutcome.TOO_EASY)), band=setup.band, policy=setup.policy)


def test_confirmation_fault_and_exhausted_final_revisions_and_restore_flow(proposal: TaskProposal) -> None:
    sub0, sub1 = _submission("v0"), _submission("v1")
    setup = build_config(DEFAULT_POLICY.overlaid({"budget.final_revisions": 0}), {})
    session = Conversation((Message(Role.SYSTEM, "sys"),), ())
    f_new = _finding("trial/4", "q", "Late defect")
    ev0 = ValidationResult(
        sub0.digest,
        (
            TrialResult(0, GradeResult(Outcome.GRADED, 1.0)),
            TrialResult(1, GradeResult(Outcome.GRADED, 0.0)),
            TrialResult(2, GradeResult(Outcome.GRADED, 1.0)),
        ),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),),
        (),
        review=SolveReview("v0", ReviewEnd.REPORTED, findings=(f_new,)),
    )
    wp = Workpiece(
        proposal,
        round=1,
        session=session,
        submission=sub1,
        evidence=(ev0,),
        fallback=Fallback(sub0, BandOutcome.IN_BAND, 0),
        responses=(FindingResponse(0, f_new, Response.REVISED),),
    )
    restored = _stopped(wp, Stopped(StopReason.FINISHED, session, "done"), band=setup.band, policy=setup.policy)
    assert restored.terminal is None and restored.submission == sub0 and restored.responses[0].discarded is True

    conf_clean = ValidationResult(
        sub0.digest,
        tuple(TrialResult(i, GradeResult(Outcome.GRADED, float(i < 5))) for i in range(3, 8)),
        (),
        (),
        review=SolveReview("v1", ReviewEnd.REPORTED, findings=(f_new,)),
        confirms=0,
        notes=(f_new,),
    )
    # When a final revision remains, a discarded attempted fix on the restored fallback must NOT suppress f_new.
    with_rev = build_config(DEFAULT_POLICY.overlaid({"budget.final_revisions": 1}), {})
    reopened_dec = evaluate_round(replace(restored, evidence=(ev0, conf_clean)), with_rev.band, with_rev.budget)
    assert isinstance(reopened_dec.decision, Modify) and reopened_dec.decision.final is True
    assert reopened_dec.decision.review == (f_new,)
    # Transition Modify(final=True) -> AUTHOR -> VALIDATE -> CONFIRM -> ACCEPTED.
    rev_wp, next_stage = advance(replace(restored, evidence=(ev0, conf_clean)), Stage.REVIEW, reopened_dec, with_rev)
    assert next_stage is Stage.AUTHOR and rev_wp.fallback is None
    sub2 = _submission("v2")
    val_after = ValidationResult(
        sub2.digest,
        (
            TrialResult(0, GradeResult(Outcome.GRADED, 1.0)),
            TrialResult(1, GradeResult(Outcome.GRADED, 0.0)),
            TrialResult(2, GradeResult(Outcome.GRADED, 1.0)),
        ),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),),
        (),
    )
    # An out-of-band placement (too_hard) after Modify(final=True) abandons immediately instead of confirming.
    too_hard_after = ValidationResult(
        sub2.digest,
        tuple(TrialResult(i, GradeResult(Outcome.GRADED, 0.0)) for i in range(3)),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),),
        (),
    )
    abandoned_after_rev = evaluate_round(
        replace(rev_wp, submission=sub2, evidence=(*rev_wp.evidence, too_hard_after)), with_rev.band, with_rev.budget
    ).decision
    assert isinstance(abandoned_after_rev, Abandon) and CONFIRMATION_REVISION_FAILED in abandoned_after_rev.reasons[0]

    rev_wp = replace(rev_wp, submission=sub2, evidence=(*rev_wp.evidence, val_after))
    pend2 = evaluate_round(rev_wp, with_rev.band, with_rev.budget)
    rev_wp, next_stage = advance(rev_wp, Stage.REVIEW, pend2, with_rev)
    assert next_stage is Stage.CONFIRM and isinstance(rev_wp.decisions[-1], Confirm)
    conf2 = ValidationResult(
        sub2.digest,
        tuple(TrialResult(i, GradeResult(Outcome.GRADED, float(i < 5))) for i in range(3, 8)),
        (),
        (),
        review=SolveReview("v2", ReviewEnd.REPORTED),
        confirms=2,
    )
    rev_wp = replace(rev_wp, evidence=(*rev_wp.evidence, conf2))
    done_wp, next_stage = advance(rev_wp, Stage.REVIEW, evaluate_round(rev_wp, with_rev.band, with_rev.budget), with_rev)
    assert done_wp.terminal is Terminal.ACCEPTED and next_stage is None

    accepted = evaluate_round(replace(restored, evidence=(ev0, conf_clean)), setup.band, setup.budget).decision
    assert isinstance(accepted, Accept) and accepted.notes == (f_new,)
    assert any("Confirmed restored submission" in r for r in accepted.reasons)
    assert any("No final revision is left" in r for r in accepted.reasons)

    crash = GradeResult(Outcome.INFRA_ERROR, None, "grader exited 1", failure=GradingFailure.GRADER_EXIT)
    conf_fault = replace(conf_clean, solver=(TrialResult(3, crash, Cause.GRADER_EXECUTION), *conf_clean.solver[1:]))
    abandoned = evaluate_round(replace(restored, evidence=(ev0, conf_fault)), setup.band, setup.budget).decision
    assert isinstance(abandoned, Abandon) and CONFIRMATION_FAILED in abandoned.reasons[0]
