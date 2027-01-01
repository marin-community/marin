# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

from rolloutengine.test_support import arithmetic_task, rollout_spec
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import TextMessage, VerifyitGrader
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec

from taskforge.cohort_quality import Axis, FamilyPolicy, SeedAssignment, SeedPoolEvidence, summarize_quality
from taskforge.effects.context import Context
from taskforge.effects.log import EventLog
from taskforge.model.llm import Completion
from taskforge.model.quality import (
    QualityCheck,
    QualityFinding,
    QualityProfile,
    QualityResult,
    QualityStatus,
    TaskQuality,
)
from taskforge.model.review import ValidationResult
from taskforge.model.workpiece import Repaired, Submission, Workpiece
from taskforge.policy import load_policy
from taskforge.policy.defaults import DEFAULTS_DIR
from taskforge.resources.grading import GradeCandidate
from taskforge.resources.inference import FakeInference
from taskforge.stages.quality_cues import semantic_cues
from taskforge.stages.quality_replay import replay_grader


async def test_replay_flags_bad_grade_but_correct_first_option_is_a_valid_guess() -> None:
    prompt = TextMessage(role="user", content="Choose the sum.\nA. 12\nB. 9\nC. 15")
    task = arithmetic_task(
        grader=VerifyitGrader(mode="mcq", parameters={"options": 3, "expected": "A"}),
        context={"events": (prompt,)},
    )
    ctx = Context(log=EventLog())

    async def grader(event: GradeCandidate) -> GradeResult:
        assert event.fresh_verifier
        return GradeResult(Outcome.GRADED, float(event.candidate.reply in {"", "Answer: A"}))

    ctx.handle(GradeCandidate, grader)
    check, observations = await replay_grader(ctx, rollout_spec(task), task)
    await ctx.drain()
    assert check.status is QualityStatus.FAIL
    assert [finding.location for finding in check.findings] == ["empty"]
    first = next(observation for observation in observations if observation.probe == "first_option")
    assert first.reward == 1.0 and first.status is QualityStatus.NOT_APPLICABLE


async def test_semantic_judge_path_rejects_invalid_locations_and_respects_grounding() -> None:
    prompt = load_policy(DEFAULTS_DIR).prompt("quality.cue_review")
    ctx = Context(log=EventLog())
    user = TextMessage(role="user", content="We are measuring your skill. Cite just the excerpt.")
    task = arithmetic_task(context={"events": (user,)})
    responses = (
        Completion('[{"index":0,"rule":"knowledge_scope"},{"index":0,"rule":"evaluation_cue"}]'),
        Completion('[{"index":5,"rule":"evaluation_cue"}]'),
    )
    judge = FakeInference(responses)
    result = await semantic_cues(ctx, task, prompt, judge, document_only=True)
    different = arithmetic_task(context={"events": (user.model_copy(update={"content": "A new prompt."}),)})
    missing = await semantic_cues(ctx, different, prompt, judge, document_only=True)
    await ctx.drain()
    assert [review.sampling.top_p for review in judge.requests] == [1.0, 1.0]
    assert result.findings == (QualityFinding("evaluation_cue", "context.events[0]"),)
    assert missing.status is QualityStatus.UNMEASURED


async def test_checklist_cue_review_requires_a_verdict_for_each_criterion() -> None:
    prompt = load_policy(DEFAULTS_DIR).prompt("quality.cue_review")
    user = TextMessage(role="user", content="Explain why the measured temperature fell.")
    criteria = ("Explains the fall via evaporation.", "States the barometer calibration date.")
    task = arithmetic_task(
        context={"events": (user,)},
        grader=verifyit_package(JudgeSpec(rubric=RUBRIC_CHECKLIST, criteria=criteria)).grader,
    )
    cases = (
        (
            [{"index": 1, "rule": "criterion_requested"}, {"index": 2, "rule": "criterion_outside_prompt"}],
            QualityFinding("criterion_outside_prompt", "grader.parameters.criteria[1]"),
        ),
        (
            [{"index": 1, "rule": "criterion_requested"}],
            QualityFinding("incomplete_checklist_review", "cue review"),
        ),
        (
            [
                {"index": 1, "rule": "criterion_requested"},
                {"index": 1, "rule": "criterion_outside_prompt"},
                {"index": 2, "rule": "criterion_requested"},
            ],
            QualityFinding("incomplete_checklist_review", "cue review"),
        ),
        (
            [{"index": 1, "rule": "criterion_requested"}, {"index": 2, "rule": "criterion_requested"}],
            None,
        ),
    )
    for response, finding in cases:
        ctx = Context(log=EventLog())
        judge = FakeInference((Completion(json.dumps(response)), Completion(json.dumps(response))))
        result = await semantic_cues(
            ctx, task, prompt, judge, document_only=False, profile=QualityProfile.RESEARCH_CHECKLIST
        )
        await ctx.drain()
        assert result.status is (QualityStatus.FAIL if finding else QualityStatus.PASS)
        assert result.findings == ((finding,) if finding else ())
        payload = json.loads(judge.requests[0].messages[-1].content)
        assert payload == [
            {"index": 0, "content": user.content},
            {"index": 1, "private_criterion": criteria[0]},
            {"index": 2, "private_criterion": criteria[1]},
        ]


async def test_multichallenge_retries_a_malformed_review_without_bypassing_any_verdict() -> None:
    prompt = load_policy(DEFAULTS_DIR).prompt("quality.cue_review")
    user = TextMessage(role="user", content="Recommend a book set on an island.")
    task = arithmetic_task(
        context={"events": (user,)},
        grader=verifyit_package(JudgeSpec(rubric=RUBRIC_CHECKLIST, criteria=("The book is set on an island.",))).grader,
    )
    responses = (
        Completion("```json\n[]\n```"),
        Completion('[{"index":1,"rule":"criterion_requested"},{"index":2,"rule":"family_fit"}]'),
    )
    ctx = Context(log=EventLog())
    judge = FakeInference(responses)
    result = await semantic_cues(ctx, task, prompt, judge, document_only=False, profile=QualityProfile.MULTICHALLENGE)
    await ctx.drain()
    assert result.status is QualityStatus.PASS
    assert judge.requests[0].messages[-1] == judge.requests[1].messages[-1]
    assert "exactly one family-fit verdict at index 2" in judge.requests[1].messages[0].content


def test_cohort_reducer_uses_final_digest_and_reports_excess_modes() -> None:
    submission = Submission(arithmetic_task(id="first-input"), (), "")
    problem = QualityResult(QualityCheck.EVAL_AWARENESS, QualityStatus.FAIL, (QualityFinding("cue", "turn"),))
    old = ValidationResult("superseded", (), (), (), quality=TaskQuality((problem,)))
    final = replace(old, task_digest=submission.digest)
    first = Workpiece("first", Repaired(submission), submission=submission, evidence=(old, final))
    second_task = Submission(arithmetic_task(id="second-input"), (), "")
    second = Workpiece("second", Repaired(second_task), submission=second_task, evidence=(old,))
    policy = FamilyPolicy(
        "logic",
        (
            SeedAssignment("first-input", "a", "algebra", "sort"),
            SeedAssignment("second-input", "b", "algebra", "sort"),
            SeedAssignment("missing-input", "c", "geometry", "reflect"),
        ),
        {"algebra": 2, "geometry": 1},
        SeedPoolEvidence(50_001, {"algebra": 50_000, "geometry": 1}, 1_000, 5, "minhash", "s3://fixture/receipt"),
        {Axis.RULE: 0.25},
    )
    (family,) = summarize_quality((first, second), (policy,))
    cue = family.checks["eval_awareness"]
    assert cue.offending_workpiece_ids == ("first",)
    assert cue.counts == {QualityStatus.FAIL: 1, QualityStatus.UNMEASURED: 1}
    findings = {item.check: item for item in family.cohort_findings}
    assert findings["rule_concentration"].offending_workpiece_ids == ("first", "second")
    assert findings["category_quotas"].status is QualityStatus.FAIL
    assert findings["covered_assignments"].missing_input_ids == ("missing-input",)
    assert family.near_duplicate_rate == 0.005


def test_cohort_capacity_override_preserves_duplicate_sampling_requirement() -> None:
    pool = SeedPoolEvidence(30_000, {"objects": 30_000}, 999, 0, "minhash", "s3://fixture/receipt")
    baseline = FamilyPolicy("logic", (), {"objects": 0}, pool)
    opted_out = replace(baseline, minimum_seed_capacity=None)

    for policy, expected in ((baseline, QualityStatus.FAIL), (opted_out, QualityStatus.PASS)):
        (family,) = summarize_quality((), (policy,))
        findings = {item.check: item.status for item in family.cohort_findings}
        assert findings["seed_capacity"] is expected
        assert findings["seed_near_duplicates"] is QualityStatus.FAIL


async def test_multichallenge_hardening_retention_criteria_must_be_visible_in_the_revision() -> None:
    earlier = TextMessage(role="user", content="Recommend a book under 250 pages.")
    final = TextMessage(role="user", content="Recommend a book set on an island.")
    criterion = "The book has at most 250 pages."
    baseline = arithmetic_task(context={"events": (earlier,)})
    revised = arithmetic_task(
        context={"events": (final,)},
        grader=verifyit_package(JudgeSpec(rubric=RUBRIC_CHECKLIST, criteria=(criterion,))).grader,
    )
    response = [{"index": 1, "rule": "criterion_outside_prompt"}, {"index": 2, "rule": "family_fit"}]
    ctx = Context(log=EventLog())
    judge = FakeInference((Completion(json.dumps(response)),))
    result = await semantic_cues(
        ctx,
        revised,
        load_policy(DEFAULTS_DIR).prompt("quality.cue_review"),
        judge,
        document_only=False,
        profile=QualityProfile.MULTICHALLENGE,
        baseline=baseline,
    )
    await ctx.drain()
    assert result.status is QualityStatus.FAIL
    assert result.findings == (QualityFinding("criterion_outside_prompt", "grader.parameters.criteria[0]"),)
    visible, criterion_payload, fit = json.loads(judge.requests[0].messages[-1].content)
    assert visible["content"] == final.content
    assert criterion_payload["private_criterion"] == criterion
    assert fit["previous_visible_request"] == [earlier.content]
