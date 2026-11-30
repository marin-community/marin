# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import PurePosixPath

from pydantic import TypeAdapter
from rolloutengine.models import ConversationRecord, Rollout, RolloutFailure
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import InlineFile, ResourceGroups, TaskResource

from taskforge.coordinator import _submitted, apply_decision
from taskforge.effects.cache import MemoryCache
from taskforge.effects.context import Context
from taskforge.effects.issues import ContextExceeded
from taskforge.harness.loop import AgenticHarness
from taskforge.harness.protocol import SubmitRequest, Submitted, ToolResult
from taskforge.harness.tools.submit import RevisedSubmitTool, SubmitTool
from taskforge.models import (
    CONTROLS,
    Accept,
    Attribution,
    Candidate,
    Citation,
    Completion,
    Control,
    ControlKind,
    ControlResult,
    Conversation,
    Decline,
    EvidenceKind,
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
    Submission,
    ToolCall,
    TrialAccount,
    TrialResult,
    ValidationResult,
    Workpiece,
)
from taskforge.policy import DEFAULT_POLICY
from taskforge.proposal import TaskProposal
from taskforge.resources.env import ReadFile, read_file
from taskforge.stages.rules import evaluate_round
from taskforge.stages.solve_review import (
    build_evidence,
    earlier_reports,
    render_revision_prompt,
    revision_findings,
    revision_submit_tool,
    shipped_notes,
    solve_review,
)
from taskforge.test_support import FakeEnv, FakeEnvFactory, FakeInference, fake_resources
from taskforge.wiring import build_config


def _call(name: str, args: Mapping[str, object], call_id: str) -> Completion:
    return Completion("", (ToolCall(call_id, name, json.dumps(dict(args))),), FinishReason.TOOL_CALLS)


def _submission(*, with_resources: bool = False) -> Submission:
    task = arithmetic_task()
    if with_resources:
        res = ResourceGroups(
            worker=(
                TaskResource(
                    path="workspace/hint.txt",
                    source=InlineFile(content_base64=base64.b64encode(b"line0\nline1\n").decode()),
                ),
            ),
            verifier=(
                TaskResource(
                    path="blob.bin", source=InlineFile(content_base64=base64.b64encode(b"\xff\x00\xfe").decode())
                ),
            ),
        )
        task = task.model_copy(update={"resources": res})
    controls = (
        Control(Candidate("12"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate("9"), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    return Submission(task, controls, "authored")


def _rollout(trial: int, reward: float, content: str, *, interrupted: bool = False) -> tuple[TrialResult, Rollout]:
    grade = GradeResult(Outcome.GRADED, reward)
    conv = ConversationRecord(
        messages=(
            {
                "role": "assistant",
                "reasoning_content": "checking",
                "content": content,
                "tool_calls": [{"id": "c1", "name": "shell"}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ),
        prompt_token_ids=(),
        response_token_ids=(),
        loss_mask=(),
        logprobs=None,
    )
    failure = RolloutFailure("TimeoutError") if interrupted else None
    return TrialResult(trial, grade), Rollout(f"t:{trial}:0", (conv,), "stop", failure=failure)


def _finding(source: str, quote: str, description: str = "Prompt omits rounding rule") -> ReviewFinding:
    return ReviewFinding(
        FindingKind.AMBIGUOUS_PROMPT, description, "Specify integer rounding", (Citation(source, 0, 0, quote),)
    )


def test_evidence_index_includes_trials_resources_interruptions_and_tracks_changes() -> None:
    sub = _submission(with_resources=True)
    t0 = _rollout(0, 1.0, "solved cleanly")
    t1 = _rollout(1, 0.0, "confused by rounding", interrupted=True)
    t2 = (TrialResult(2, GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, "empty")), None)
    ev = build_evidence(sub, (t0, t1, t2), 4000)
    assert {"trial/0", "trial/1", "trial/2", "task/task.json", "task/prompt.md", "task/controls.json"} <= set(ev.sources)
    assert "resource/worker/workspace/hint.txt" in ev.sources and "resource/verifier/blob.bin" in ev.sources
    assert ev.unpassed == frozenset({1, 2})
    assert "[reasoning] checking" in ev.sources["trial/0"].parts[0]
    assert "(reply to c1)" in ev.sources["trial/0"].parts[1]
    assert "[interrupted:" in ev.sources["trial/1"].parts[2]
    assert "no transcript" in ev.sources["trial/2"].summary
    assert not ev.sources["resource/verifier/blob.bin"].parts
    assert build_evidence(sub, (_rollout(0, 1.0, "different text"), t1, t2), 4000).version != ev.version


async def test_machine_less_solve_review_runs_tools_drops_bad_quotes_and_preserves_nudge(proposal: TaskProposal) -> None:
    sub = _submission()
    trials = (_rollout(0, 1.0, "ans 12"), _rollout(1, 0.0, "wrong rounding", interrupted=True))
    ev = build_evidence(sub, trials, 20000)
    setup = build_config(DEFAULT_POLICY, {})
    assert isinstance(setup.solve_review.harness, AgenticHarness) and setup.solve_review.spill is False
    original_nudge = setup.solve_review.harness.nudge
    bad_report = {
        "findings": [
            {
                "kind": "ambiguous_prompt",
                "description": "Unquoted claim",
                "edit": "Fix it",
                "citations": [{"source": "trial/1", "start": 0, "end": 0, "quote": "never appeared"}],
            }
        ],
        "accounts": [{"trial": 1, "attribution": "defect", "reason": "caused by ambiguity"}],
    }
    good_report = {
        "findings": [
            {
                "kind": "ambiguous_prompt",
                "description": "Rounding unspecified",
                "edit": "Specify integer output",
                "citations": [{"source": "trial/1", "start": 0, "end": 0, "quote": "wrong rounding"}],
            }
        ],
        "accounts": [{"trial": 1, "attribution": "defect", "reason": "ambiguous format"}],
    }
    client = FakeInference(
        (
            _call("list_evidence", {}, "c1"),
            _call("read_evidence", {"source": "trial/1", "start": 0}, "c2"),
            _call("search_evidence", {"pattern": "rounding"}, "c3"),
            _call("report", bad_report, "c4"),
            _call("report", good_report, "c5"),
        )
    )
    ctx = Context(cache=MemoryCache())
    bundle = replace(fake_resources(ctx), role_inference={"solve_review": client})
    result = await solve_review(ctx, setup, bundle, proposal, sub, trials)
    assert isinstance(bundle.envs, FakeEnvFactory) and not bundle.envs.created
    assert setup.solve_review.harness.nudge == original_nudge
    assert f"Evidence version: {ev.version}" in client.requests[0].conversation[1].content
    assert client.requests[4].conversation[-1].content.startswith("Invalid report:")
    assert result.end is ReviewEnd.REPORTED and result.evidence == ev.version
    assert len(result.findings) == 1 and result.findings[0].description == "Rounding unspecified"
    assert len(result.missing) == 1 and result.missing[0].kind is EvidenceKind.TRANSCRIPTS


async def test_solve_review_skips_without_transcripts_and_records_no_report_on_exhaustion(
    proposal: TaskProposal,
) -> None:
    sub = _submission()
    setup = build_config(DEFAULT_POLICY, {})
    ctx = Context(cache=MemoryCache())
    empty = (TrialResult(0, GradeResult(Outcome.GRADED, 1.0)), Rollout("t:0:0", (), "stop"))
    client = FakeInference((ContextExceeded("window full"),))
    bundle = replace(fake_resources(ctx), role_inference={"solve_review": client})
    skipped = await solve_review(ctx, setup, bundle, proposal, sub, (empty,))
    assert skipped.end is ReviewEnd.SKIPPED and not client.requests
    assert skipped.missing[0].kind is EvidenceKind.TRANSCRIPTS

    no_report = await solve_review(ctx, setup, bundle, proposal, sub, (_rollout(0, 0.0, "attempted"),))
    assert no_report.end is ReviewEnd.NO_REPORT and no_report.missing[0].kind is EvidenceKind.SOLVE_REVIEW


async def test_shared_revision_builder_aligns_prompt_indices_with_revised_submit_tool() -> None:
    sub = _submission()
    f0 = _finding("trial/1", "wrong rounding", "Rounding unspecified")
    f1 = _finding("trial/1", "wrong rounding", "Minor formatting note")
    decision = Modify(("1 of 3 trials solved: in_band.",), review=(f0,), notes=(f1,), final=True)
    prompt = render_revision_prompt(decision, DEFAULT_POLICY, final_ordinal=1, final_budget=1)
    assert "0. [ambiguous_prompt] Rounding unspecified" in prompt
    assert "1. [ambiguous_prompt] Minor formatting note" in prompt
    assert "This is final revision 1 of 1." in prompt

    base = SubmitTool(lambda _s: (), "/workspace/task.json", "/workspace/controls.json")
    tool = revision_submit_tool(base, decision)
    assert isinstance(tool, RevisedSubmitTool) and tool.findings == revision_findings(decision) == (f0, f1)
    assert revision_submit_tool(base, Modify(("only placement",))) is base

    env = FakeEnv("img", {})
    await env.write(PurePosixPath("/workspace/task.json"), sub.task.model_dump_json().encode())
    await env.write(PurePosixPath("/workspace/controls.json"), CONTROLS.dump_json(sub.controls))
    ctx = Context(cache=MemoryCache())
    ctx.handle(ReadFile, lambda event: read_file(event, env, notify=ctx.notify))
    adapter = TypeAdapter(tool.args_type)
    assert isinstance(await tool.run(ctx, adapter.validate_python({"notes": "n"})), SubmitRequest)
    oob = await tool.run(ctx, adapter.validate_python({"declined": [{"finding": 2, "reason": "oob"}]}))
    assert isinstance(oob, ToolResult) and "0..1" in oob.content
    dup = await tool.run(
        ctx, adapter.validate_python({"declined": [{"finding": 1, "reason": "a"}, {"finding": 1, "reason": "b"}]})
    )
    assert isinstance(dup, ToolResult) and "at most once" in dup.content
    ok = await tool.run(
        ctx, adapter.validate_python({"notes": "kept", "declined": [{"finding": 1, "reason": "intentional"}]})
    )
    assert isinstance(ok, SubmitRequest) and ok.submission.declined == (Decline(f1, "intentional"),)


def test_review_turns_accept_into_modify_records_responses_and_formats_earlier_reports(proposal: TaskProposal) -> None:
    sub = _submission()
    f0 = _finding("trial/1", "wrong rounding", "Rounding unspecified")
    f_stale = _finding("trial/9", "gone", "Stale finding")
    rev = SolveReview("v1", ReviewEnd.REPORTED, findings=(f0,), accounts=(TrialAccount(1, Attribution.DEFECT, "bad"),))
    ev_rec = ValidationResult(
        sub.digest,
        (TrialResult(0, GradeResult(Outcome.GRADED, 1.0)), TrialResult(1, GradeResult(Outcome.GRADED, 0.0))),
        (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),),
        (),
        review=rev,
    )
    setup = build_config(DEFAULT_POLICY.overlaid({"solver.confirmation_k": 0}), {})
    session = Conversation((Message(Role.SYSTEM, "sys"),), ())
    wp = Workpiece(proposal, session=session, submission=sub, evidence=(ev_rec,))

    d0 = evaluate_round(wp, setup.band, setup.budget)
    assert isinstance(d0.decision, Modify) and d0.decision.review == (f0,) and d0.decision.fallback == sub.digest
    after_mod = apply_decision(wp, d0, band=setup.band, policy=setup.policy)
    assert after_mod.responses == (FindingResponse(0, f0, Response.REQUESTED),)
    after_sub = _submitted(after_mod, Submitted(replace(sub, declined=(Decline(f0, "by design"),)), session))
    assert after_sub.responses == (FindingResponse(0, f0, Response.DECLINED, "by design"),)
    report_text = earlier_reports(after_sub)
    assert "Solve-review of validation record 0" in report_text and "the author declined it: by design" in report_text

    d_spent = evaluate_round(replace(wp, round=setup.budget.max_modify_rounds), setup.band, setup.budget)
    assert isinstance(d_spent.decision, Accept) and d_spent.decision.notes == (f0,)
    queued_confirm = apply_decision(
        replace(wp, round=setup.budget.max_modify_rounds), d_spent, band=setup.band, policy=DEFAULT_POLICY
    )
    assert "recorded as a note on the acceptance" in earlier_reports(queued_confirm)

    index = build_evidence(sub, (_rollout(0, 1.0, "ok"), _rollout(1, 0.0, "wrong rounding")), 4000)
    assert shipped_notes(index, (f0, f0, f_stale)) == (f0,)
