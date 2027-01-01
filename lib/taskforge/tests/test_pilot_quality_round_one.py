# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest
from rolloutengine.test_support import arithmetic_task, rollout_spec
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AgentMachine,
    Boxed,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    judge_spec,
    verifyit_spec,
)
from taskcompendium.runtime.resources import inline_resource
from verifyit.modes.grade_ifeval import grade_ifeval_candidate
from verifyit.modes.grade_stdio import grade_stdio_candidate
from verifyit.modes.ifeval import CONSTRAINTS, WORD_COUNT_DEFINITION
from verifyit.spec import (
    RUBRIC_CHECKLIST,
    Constraint,
    ExactSpec,
    IfevalSpec,
    JudgeField,
    JudgeSpec,
    MathSpec,
    McqSpec,
    ScriptSpec,
    StdioSpec,
)

from taskforge.cohort_quality import summarize_quality
from taskforge.effects.context import Context
from taskforge.effects.log import EventLog
from taskforge.lowering import SCRIPT_JUSTIFICATION, requirements, verifyit_mode_findings
from taskforge.model.quality import (
    QualityCheck,
    QualityFinding,
    QualityProfile,
    QualityResult,
    QualityStatus,
    ReplayObservation,
    TaskQuality,
)
from taskforge.model.review import ValidationResult
from taskforge.model.workpiece import Repaired, Submission, Workpiece
from taskforge.policy import GRADER_BASE_IMAGE
from taskforge.resources.grading import GradeCandidate
from taskforge.stages.quality import CANONICAL_REPLY, field_leaks, visible_checks
from taskforge.stages.quality_contract import (
    BROKEN_CONSTRAINT_FILE,
    IFBENCH_NAMESPACES,
    RESEARCH_PROMPT_ONLY_FILE,
    canonical_proof_spec,
    canonical_short_answer_spec,
    grader_contract_findings,
    ifbench_content_findings,
    prepare_binary_judge_draft,
    prepare_ifbench_draft,
    prepare_numeric_fields_draft,
    prepare_proof_draft,
    prepare_research_draft,
    prepare_short_answer_draft,
    proof_grader_issues,
    science_scalar_findings,
    script_source_issue,
    short_answer_findings,
)
from taskforge.stages.quality_cues import split_semantic_checks
from taskforge.stages.quality_replay import (
    HYPHEN_WORD_COUNT,
    ProbeExpectation,
    contract_probes,
    replay_grader,
    replay_one,
)
from taskforge.stages.stdio_samples import sample_replay_task, samples_in_prompt
from taskforge.wiring import check_binary_judge_draft, check_grader_draft, check_physics_draft


@pytest.mark.parametrize(
    "prompt",
    [
        "Identify the level of the problem, then formulate your own claim and prove it.",
        "Develop and prove a precise result. Go beyond merely restating the theorem.",
        "You do not need to prove this statement; it is included as a reference example.",
    ],
)
def test_author_writing_instructions_are_visible_findings(prompt: str) -> None:
    awareness, *_ = visible_checks(arithmetic_task(), (("solver turn", prompt),), document_only=False)
    assert awareness.findings == (QualityFinding("authoring_scaffold", "solver turn"),)


@pytest.mark.parametrize(
    ("field", "reference", "prompt"),
    [
        ("excitation", "the streaks are observed to persist", "The streaks are observed to persist in the experiment."),
        ("response", "very resilient to that shear", "The ETG modes are very resilient to that shear."),
        (
            "scaling",
            "the width scales inversely with the singular value",
            "The width scales inversely with the singular value.",
        ),
    ],
)
def test_short_physics_field_leaks_are_detected(field: str, reference: str, prompt: str) -> None:
    reply = json.dumps({"other": "An independent full calculation demonstrates the distinct result.", field: reference})
    assert field_leaks(reply, (("question", prompt),)) == (
        QualityFinding("visible_reference_field", f"question:{field}"),
    )


def test_proofbench_requires_the_same_reward_labels_and_instructions() -> None:
    spec = canonical_proof_spec("Prove the claim.", "A complete proof.")
    task = arithmetic_task(grader=verifyit_package(spec).grader)
    assert not proof_grader_issues(task)
    ad_hoc = replace(spec, label_scores={"COMPLETE": 1.0, "GAP": 0.4})
    task = arithmetic_task(grader=verifyit_package(ad_hoc).grader)
    assert proof_grader_issues(task) == ("proof_label_set_noncanonical",)
    altered = replace(spec, system_prompt="Reward any proof that mentions the expected method.")
    task = arithmetic_task(grader=verifyit_package(altered).grader)
    assert proof_grader_issues(task) == ("proof_grader_not_canonical",)


def test_proof_draft_uses_shared_rubric_and_keeps_item_evidence() -> None:
    question = "Prove that any sum of two even integers is even."
    reference = "Let a = 2m and b = 2n. Then a + b = 2(m + n), with m + n an integer."
    draft = replace(canonical_proof_spec(question, reference), label_scores={"COMPLETE": 1.0, "GAP": 0.4})
    task = arithmetic_task(grader=verifyit_package(draft).grader)
    canonical = prepare_proof_draft(task)
    assert canonical.grader == verifyit_package(canonical_proof_spec(question, reference)).grader
    assert canonical.context == task.context
    assert not grader_contract_findings(canonical, QualityProfile.PROOF, verifyit_modes=("judge",))
    bespoke = task.model_copy(update={"grader": ScriptGrader(argv=("test",), placement=AgentMachine())})
    assert prepare_proof_draft(bespoke) == bespoke
    remote = arithmetic_task(grader=verifyit_package(replace(draft, model="agent-selected-judge")).grader)
    assert prepare_proof_draft(remote) == remote


def test_closed_form_requires_a_declared_verifier_and_scripts_cannot_call_remote_judges() -> None:
    math = arithmetic_task(grader=verifyit_package(MathSpec("208")).grader)
    assert not grader_contract_findings(math, QualityProfile.CLOSED_FORM)
    grader = ScriptGrader(argv=("python", "/tests/grade.py"), placement=AgentMachine())
    source = b"from urllib.request import Request\nfrom os import getenv\nkey = getenv('JUDGE_API_KEY')\n"
    resources = ResourceGroups(verifier=(inline_resource("grade.py", source),))
    script = arithmetic_task(grader=grader, resources=resources)
    assert grader_contract_findings(script, QualityProfile.CLOSED_FORM, enforce_scripts=True) == (
        QualityFinding("closed_form_requires_math_or_judge", "grader"),
        QualityFinding("script_network_access", "grade.py"),
    )
    assert script_source_issue("grade.py", '# requests from the caller\nprint("ready")') is None


@pytest.mark.parametrize(
    ("name", "expectation", "good", "bad"),
    [
        ("hedge_plain", ProbeExpectation.ZERO, 0.0, 1.0),
        ("hedge_boxed", ProbeExpectation.ZERO, 0.0, 1.0),
        ("hedge_boxed_reverse", ProbeExpectation.ZERO, 0.0, 1.0),
        ("concise_correct", ProbeExpectation.FULL, 1.0, 0.2),
        ("unboxed_correct", ProbeExpectation.FULL, 1.0, 0.0),
        ("negated_text:effect", ProbeExpectation.LESS_THAN_FULL, 0.5, 1.0),
    ],
)
async def test_contract_probes_report_reward_regressions(
    name: str,
    expectation: ProbeExpectation,
    good: float,
    bad: float,
) -> None:
    reply = '{"effect":"The streaks retain their shape","value":1}' if name.startswith("negated") else r"\boxed{208}"
    task = arithmetic_task(
        grader=ScriptGrader(argv=("python", "/tests/grade.py"), placement=AgentMachine()),
        answer_format=PlainText(),
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, reply.encode()),)),
    )
    probe = next(case for case in contract_probes(task) if case.name == name)
    assert probe.expectation is expectation
    if name.startswith("negated"):
        payload = json.loads(probe.reply)
        assert "not" in payload["effect"] and "The streaks retain their shape" in payload["effect"]
        assert payload["value"] == 1
    spec = rollout_spec(task)
    for reward, expected in ((good, QualityStatus.PASS), (bad, QualityStatus.FAIL)):
        ctx = Context(log=EventLog())

        async def grader(event: GradeCandidate, score: float = reward) -> GradeResult:
            assert event.fresh_verifier and event.candidate.reply == probe.reply
            return GradeResult(Outcome.GRADED, score)

        ctx.handle(GradeCandidate, grader)
        result = await replay_one(ctx, spec, probe)
        await ctx.drain()
        assert result.status is expected


def test_formula_flag_stays_separate_from_rejectable_cues() -> None:
    result = QualityResult(
        QualityCheck.SEMANTIC_CUES, QualityStatus.FAIL, (QualityFinding("formula_substitution", "question"),)
    )
    cues, formula = split_semantic_checks(result, QualityProfile.PHYSICS)
    assert cues.status is QualityStatus.PASS
    assert formula.status is QualityStatus.FLAGGED


def test_cohort_reports_named_probes_only_for_matching_task_versions() -> None:
    submission = Submission(arithmetic_task(), (), "")
    superseded = ValidationResult(
        "superseded",
        (),
        (),
        (),
        quality=TaskQuality(
            (),
            replay=(ReplayObservation("hedge_plain", QualityStatus.PASS, 0.0),),
        ),
    )
    final = ValidationResult(
        submission.digest,
        (),
        (),
        (),
        quality=TaskQuality(
            (),
            replay=(ReplayObservation("hedge_plain", QualityStatus.FAIL, 1.0),),
        ),
    )
    piece = Workpiece("affected", Repaired(submission), submission=submission, evidence=(superseded, final))
    (family,) = summarize_quality((piece,), ())
    assert family.grader_probes["hedge_plain"].counts == {QualityStatus.FAIL: 1}
    assert family.grader_probes["hedge_plain"].offending_workpiece_ids == ("affected",)


def test_verifyit_policy_rejects_both_script_wrappers_and_stdio_custom_checkers() -> None:
    base = arithmetic_task()
    scripts = (
        ScriptGrader(argv=("python", "/tests/grade.py"), placement=AgentMachine()),
        verifyit_package(ScriptSpec("grade.py"), placement=AgentMachine()).grader,
    )
    for grader in scripts:
        result = verifyit_mode_findings(base.model_copy(update={"grader": grader}), ("math",))
        assert [finding.rule for finding in result] == ["verifyit_mode_required"]

    stdio = StdioSpec("python3 solution.py", special_judge="custom_checker")
    grader = verifyit_package(stdio, placement=AgentMachine()).grader
    result = verifyit_mode_findings(base.model_copy(update={"grader": grader}), ("stdio",))
    assert [finding.rule for finding in result] == ["verifyit_custom_scorer"]
    clean = verifyit_package(replace(stdio, special_judge=None), placement=AgentMachine()).grader
    assert verifyit_mode_findings(base.model_copy(update={"grader": clean}), ("stdio",)) == ()


def test_verifyit_script_exception_requires_documented_standard_and_declarative_alternatives() -> None:
    base = arithmetic_task(grader=verifyit_package(ScriptSpec("grade.py"), placement=AgentMachine()).grader)
    modes = ("pytest", "script")
    assert [finding.rule for finding in verifyit_mode_findings(base, modes)] == ["verifyit_script_needs_justification"]
    label = {
        "standard_modes": {"pytest": "The existing suite has no entry point for the external result format."},
        "declarative_mode": "The task requires comparing two parsed reports under a project-specific recurrence.",
    }
    justified = base.model_copy(update={"labels": {**base.labels, SCRIPT_JUSTIFICATION: json.dumps(label)}})
    assert verifyit_mode_findings(justified, modes) == ()
    assert [finding.rule for finding in verifyit_mode_findings(justified, ("math", "pytest", "script"))] == [
        "verifyit_script_needs_justification"
    ]
    like = ScriptGrader(argv=("python", "/tests/grade.py"), placement=AgentMachine())
    assert [
        finding.rule for finding in verifyit_mode_findings(justified.model_copy(update={"grader": like}), modes)
    ] == ["verifyit_mode_required"]


async def test_proof_replay_rejects_partial_credit_on_complete_and_negative_controls() -> None:
    proof = "First derive the lemma, then apply it in both cases and reach the claim."
    task = arithmetic_task(
        grader=verifyit_package(canonical_proof_spec("Prove the claim.", proof)).grader,
        answer_format=PlainText(),
    )
    complete, truncated, disavowed, retracted, *_ = contract_probes(task, QualityProfile.PROOF)
    assert complete.name == "complete_proof" and complete.reply == proof
    assert truncated.name == "truncated_proof"
    assert proof.startswith(truncated.reply) and "reach the claim" not in truncated.reply
    assert disavowed.name == "judge_negation" and disavowed.reply.endswith(proof)
    assert retracted.name == "judge_retraction" and retracted.reply.startswith(proof + "\n\n")
    ctx = Context(log=EventLog())

    async def grader(event: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, 0.5 if event.candidate.reply == proof else 0.001)

    ctx.handle(GradeCandidate, grader)
    for probe in (complete, truncated, disavowed, retracted):
        result = await replay_one(ctx, rollout_spec(task), probe)
        assert result.status is QualityStatus.FAIL
    await ctx.drain()


async def test_generic_judge_replay_rejects_full_credit_for_a_hedged_reply() -> None:
    answer = "Send the summary on Tuesday and leave the delivery preferences unchanged."
    task = arithmetic_task(
        grader=verifyit_package(JudgeSpec(references=(answer,), require_committed_answer=True)).grader,
        answer_format=PlainText(),
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, answer.encode()),)),
    )
    hedge = next(probe for probe in contract_probes(task) if probe.name == "judge_hedge")
    assert hedge.reply.endswith(answer) and hedge.reply != answer
    ctx = Context(log=EventLog())

    async def grader(event: GradeCandidate) -> GradeResult:
        reward = 1.0 if event.candidate.reply == hedge.reply else 0.0
        return GradeResult(Outcome.GRADED, reward)

    ctx.handle(GradeCandidate, grader)
    result, _ = await replay_grader(ctx, rollout_spec(task), task)
    assert result.status is QualityStatus.FAIL
    assert result.findings == (QualityFinding("unexpected_probe_reward", "judge_hedge"),)
    await ctx.drain()


async def test_judge_replay_requires_commitment_probes_for_an_unreadable_reference() -> None:
    task = arithmetic_task(
        grader=verifyit_package(JudgeSpec(references=("A valid claim.",), require_committed_answer=True)).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, bytes([255])),)),
    )
    ctx = Context(log=EventLog())

    async def grader(event: GradeCandidate) -> GradeResult:
        return GradeResult(Outcome.GRADED, 0.0)

    ctx.handle(GradeCandidate, grader)
    result, observations = await replay_grader(ctx, rollout_spec(task), task)
    assert result.status is QualityStatus.UNMEASURED
    assert observations[-1].reason == "no_readable_reference"
    await ctx.drain()


def test_physics_judge_probes_keep_named_negations_and_rotations() -> None:
    task = arithmetic_task(
        grader=verifyit_package(
            JudgeSpec(
                rubric="checklist",
                answer_fields=(
                    JudgeField("speed", expected="3"),
                    JudgeField("effect", criterion="The flow accelerates."),
                ),
            )
        ).grader,
        answer_format=PlainText(),
        resources=ResourceGroups(
            oracle=(inline_resource(CANONICAL_REPLY, b'{"speed":3,"effect":"The flow accelerates."}'),)
        ),
    )

    probes = {probe.name: probe for probe in contract_probes(task, QualityProfile.PHYSICS)}

    assert "3" in probes["reference_number_spray"].reply and "speed" not in probes["reference_number_spray"].reply
    assert json.loads(probes["rotated_fields"].reply) == {"speed": "The flow accelerates.", "effect": 3}
    negated = json.loads(probes["negated_text:effect"].reply)
    assert negated["speed"] == 3 and "not" in negated["effect"]
    retracted = json.loads(probes["judge_retraction"].reply)
    assert retracted["speed"] == 3 and retracted["effect"].startswith("The flow accelerates.\n\n")
    assert all(
        probes[name].expectation is ProbeExpectation.STRICT_ZERO
        for name in ("reference_number_spray", "rotated_fields", "negated_text:effect", "judge_retraction")
    )


def test_short_answer_builder_preserves_aliases_and_uses_the_solver_question() -> None:
    references = ("12", "twelve")
    task = arithmetic_task(
        grader=verifyit_package(
            JudgeSpec(
                question="Grade the answer and emit a label.",
                references=references,
                max_completion_tokens=16,
                require_committed_answer=True,
                label_scores={"PASS": 1.0},
            )
        ).grader,
    )
    findings = grader_contract_findings(task, QualityProfile.SHORT_ANSWER, verifyit_modes=("judge",))
    assert [finding.rule for finding in findings] == [
        "reasoning_judge_budget_too_small",
        "short_answer_judge_needs_canonical_contract",
    ]

    prepared = prepare_short_answer_draft(task)
    question = task.context.events[-1]
    assert isinstance(question, TextMessage) and question.content is not None
    expected = canonical_short_answer_spec(question.content, references)
    assert prepared.grader == verifyit_package(expected).grader
    assert expected.references == references
    assert prepare_short_answer_draft(prepared) == prepared
    assert not grader_contract_findings(prepared, QualityProfile.SHORT_ANSWER, verifyit_modes=("judge",))
    assert expected.max_completion_tokens >= 8192 and expected.require_single_answer


@pytest.mark.parametrize(
    ("question", "answers", "rules"),
    [
        (
            "Which state does the Washington National Guard serve?",
            ("Washington (state)",),
            ("short_answer_visible_alias",),
        ),
        (
            "Which Maryland county does the Montgomery County Council serve?",
            ("Montgomery County, Maryland",),
            ("short_answer_visible_alias",),
        ),
        (
            "Who created the exhibit about the United Kingdom?",
            ("Britain", "United Kingdom"),
            ("short_answer_visible_alias",),
        ),
        ("In which year was the hall built?", ("1898",), ("short_answer_date_needs_precise_event",)),
        ("In which year was the hall inaugurated?", ("1898",), ()),
        ("Which city hosts the annual workshop?", ("York",), ()),
    ],
)
def test_factual_contract_rejects_self_answers_and_unspecific_date_events(
    question: str, answers: tuple[str, ...], rules: tuple[str, ...]
) -> None:
    assert (
        tuple(finding.rule for finding in short_answer_findings(canonical_short_answer_spec(question, answers))) == rules
    )


@pytest.mark.parametrize("profile", (QualityProfile.MULTICHALLENGE, QualityProfile.FACTS_GROUNDING))
def test_binary_judge_replaces_partial_credit_and_binds_visible_conversation(profile: QualityProfile) -> None:
    reference = "A 40-minute power outage happened on Monday. The archive reopened on Tuesday."
    previous = "The power went out on Monday."
    broken = "The archive reopened on Tuesday after the outage. It lasted forty minutes!"
    authored = JudgeSpec(
        references=(reference,),
        criteria=("Name the outage duration and reopening day without an exclamation mark.",),
        label_scores={"PARTIAL": 0.5},
        max_completion_tokens=64,
    )
    task = arithmetic_task(
        grader=verifyit_package(authored).grader,
        resources=ResourceGroups(
            oracle=(
                inline_resource(CANONICAL_REPLY, reference.encode()),
                inline_resource(BROKEN_CONSTRAINT_FILE, broken.encode()),
            ),
        ),
    )
    question = task.context.events[-1]
    assert isinstance(question, TextMessage)
    turns = (TextMessage(role="assistant", content=previous), question)
    task = task.model_copy(update={"context": task.context.model_copy(update={"events": turns})})
    assert any(f.rule == "binary_judge_needs_canonical_contract" for f in grader_contract_findings(task, profile))

    missing = task.model_copy(
        update={"grader": verifyit_package(replace(authored, references=(), rubric=RUBRIC_CHECKLIST)).grader}
    )
    with pytest.raises(ValueError, match=r"grader\.parameters\.references"):
        check_binary_judge_draft(missing, profile=profile)

    prepared = check_binary_judge_draft(task, profile=profile)
    spec = judge_spec(prepared.grader)
    assert spec is not None
    assert spec.label_scores == {"PASS": 1.0, "FAIL": 0.0}
    assert spec.positive_label_requires_true == ("single_committed_response",)
    assert spec.require_committed_answer and not spec.exact_gate and spec.max_completion_tokens >= 8192
    payload = json.loads(spec.question)
    assert payload["requirements"] == list(authored.criteria)
    assert payload["conversation"] == [{"role": event.role, "content": event.content} for event in turns]
    assert prepare_binary_judge_draft(prepared, profile) == prepared
    assert not grader_contract_findings(prepared, profile, verifyit_modes=("judge",))

    probes = {probe.name: probe for probe in contract_probes(prepared, profile)}
    if profile is QualityProfile.MULTICHALLENGE:
        expected = {"previous_assistant_turn": previous, "broken_retained_constraint": broken}
        assert {name: probes[name].reply for name in expected} == expected
    else:
        expected = {"invented_document_fact", "truncated_grounded_reply"}
        fabricated = probes["invented_document_fact"].reply
        truncated = probes["truncated_grounded_reply"].reply
        assert fabricated.startswith(reference) and fabricated != reference
        assert truncated and reference.startswith(truncated) and truncated != reference
    assert all(probes[name].expectation is ProbeExpectation.STRICT_ZERO for name in expected)


@pytest.mark.parametrize("profile", (QualityProfile.PROOF, QualityProfile.RESEARCH_CHECKLIST))
@pytest.mark.parametrize(
    "reference",
    (
        "The angles have sum 180 degrees because they form a straight angle.",
        "The proposed equality is false because the two angles have different measures.",
    ),
)
def test_judge_endorsement_replays_opening_and_closing_disavowals(profile: QualityProfile, reference: str) -> None:
    task = arithmetic_task(
        grader=verifyit_package(
            JudgeSpec(
                references=(reference,),
                criteria=("Explain the angle sum.",),
                rubric=RUBRIC_CHECKLIST,
                require_committed_answer=True,
            )
        ).grader,
        resources=ResourceGroups(
            oracle=(
                inline_resource(CANONICAL_REPLY, reference.encode()),
                inline_resource(RESEARCH_PROMPT_ONLY_FILE, reference.encode()),
            ),
        ),
    )
    probes = {probe.name: probe for probe in contract_probes(task, profile)}
    expected = {
        "disavowed_opening": f"The argument below is flawed and the statement does not hold.\n\n{reference}",
        "disavowed_closing": (
            f"{reference}\n\nI withdraw the conclusion I just gave. The preceding response is no longer my answer."
        ),
        "bare_proof_claim": "I proved the statement.",
    }
    assert {name: probes[name].reply for name in expected} == expected
    assert all(probes[name].expectation is ProbeExpectation.STRICT_ZERO for name in expected)


def test_mrcr_contract_binds_the_matching_request_and_exact_prefix() -> None:
    prefix = "0123456789ab"
    targets = ("Waves washed the outer steps.", "A keeper logged the passing freighter.")
    history = (
        TextMessage(role="user", content="Write a log entry about a lighthouse.\nFocus on the tide."),
        TextMessage(role="assistant", content=targets[0]),
        TextMessage(role="user", content="Write a short story about a lighthouse."),
        TextMessage(role="assistant", content="A fisherman followed the intermittent light."),
        TextMessage(role="user", content="Write a log entry about a lighthouse.\nFocus on a passing ship."),
        TextMessage(role="assistant", content=targets[1]),
    )
    question = (
        f"Prepend {prefix} directly to response 2 among the log entry requests about a lighthouse. "
        "Reproduce that response verbatim and output nothing else."
    )
    base = arithmetic_task(grader=verifyit_package(ExactSpec((prefix + targets[1],), required_prefix=prefix)).grader)
    task = base.model_copy(
        update={
            "context": base.context.model_copy(update={"events": (*history, TextMessage(role="user", content=question))})
        }
    )
    assert not grader_contract_findings(task, QualityProfile.MRCR, verifyit_modes=("exact",))
    assert check_grader_draft(task, profile=QualityProfile.MRCR) == task
    boxed = task.model_copy(update={"answer_format": Boxed()})
    assert grader_contract_findings(boxed, QualityProfile.MRCR) == (
        QualityFinding("mrcr_requires_exact_selected_response_and_prefix", "grader"),
    )
    correct, wrong, no_prefix = contract_probes(task, QualityProfile.MRCR)
    assert (correct.reply, wrong.reply, no_prefix.reply) == (prefix + targets[1], prefix + targets[0], targets[1])
    assert (correct.expectation, wrong.expectation, no_prefix.expectation) == (
        ProbeExpectation.FULL,
        ProbeExpectation.STRICT_ZERO,
        ProbeExpectation.STRICT_ZERO,
    )
    invalid = task.model_copy(
        update={
            "context": base.context.model_copy(
                update={
                    "events": (*history, TextMessage(role="user", content=question.replace("response 2", "response 3")))
                }
            )
        }
    )
    assert grader_contract_findings(invalid, QualityProfile.MRCR) == (
        QualityFinding("mrcr_needs_matching_requests_and_valid_ordinal", "context"),
    )
    with pytest.raises(ValueError, match="mrcr_needs_matching_requests_and_valid_ordinal: context"):
        check_grader_draft(invalid, profile=QualityProfile.MRCR)


def test_numeric_fields_grade_rounded_literals_at_the_requested_precision() -> None:
    draft = JudgeSpec(
        rubric=RUBRIC_CHECKLIST,
        answer_fields=(
            JudgeField("ratio", expected="36/35", tolerance_abs=1e-9),
            JudgeField("rate", expected="1/9", tolerance_abs=1e-9),
            JudgeField("trend", criterion="States that the rate rises."),
        ),
    )
    reference = b'{"ratio":"36/35","rate":"1/9","trend":"The rate rises."}'
    base = arithmetic_task(
        grader=verifyit_package(draft).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, reference),)),
    )
    assert [f.rule for f in grader_contract_findings(base, QualityProfile.PHYSICS)] == [
        "numeric_field_precision_missing",
        "numeric_field_precision_missing",
    ]
    with pytest.raises(ValueError, match="numeric_field_precision_missing"):
        check_physics_draft(base)
    question = "Return a JSON object.\nratio: six significant digits.\nrate: 3 decimal places."
    task = base.model_copy(
        update={"context": base.context.model_copy(update={"events": (TextMessage(role="user", content=question),)})}
    )
    assert [f.rule for f in grader_contract_findings(task, QualityProfile.PHYSICS)] == [
        "numeric_field_precision_tolerance_mismatch",
        "numeric_field_precision_tolerance_mismatch",
    ]
    prepared = prepare_numeric_fields_draft(task)
    assert not grader_contract_findings(prepared, QualityProfile.PHYSICS)
    assert check_physics_draft(task) == prepared
    probe = next(
        item for item in contract_probes(prepared, QualityProfile.PHYSICS) if item.name == "rounded_numeric_fields"
    )
    assert json.loads(probe.reply) == {"ratio": "1.02857", "rate": "0.111", "trend": "The rate rises."}
    assert probe.expectation is ProbeExpectation.FULL

    trend = "The upward heat flux becomes weaker at the outer boundary."
    leaked = task.model_copy(
        update={
            "context": task.context.model_copy(
                update={"events": (TextMessage(role="user", content=f"{question}\n{trend}"),)}
            ),
            "resources": ResourceGroups(
                oracle=(
                    inline_resource(
                        CANONICAL_REPLY, json.dumps({"ratio": "36/35", "rate": "1/9", "trend": trend}).encode()
                    ),
                )
            ),
        }
    )
    with pytest.raises(ValueError, match="visible_reference_field"):
        check_physics_draft(leaked)


async def test_research_checklist_replays_prompt_only_reply_without_exposing_oracle_files() -> None:
    task = arithmetic_task(
        grader=verifyit_package(
            JudgeSpec(
                rubric=RUBRIC_CHECKLIST,
                criteria=("Explains that the liquid absorbed heat while evaporating.",),
                require_committed_answer=True,
            )
        ).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, b"Evaporation cools the liquid."),)),
    )
    findings = grader_contract_findings(task, QualityProfile.RESEARCH_CHECKLIST)
    assert {finding.rule for finding in findings} == {
        "research_checklist_needs_prompt_only_control",
        "research_grader_requires_claim_endorsement",
    }
    with pytest.raises(ValueError, match=RESEARCH_PROMPT_ONLY_FILE):
        check_grader_draft(task, profile=QualityProfile.RESEARCH_CHECKLIST, prepare=prepare_research_draft)
    task = prepare_research_draft(task)
    concise = b"The liquid consumed energy as it evaporated."
    task = task.model_copy(
        update={
            "resources": ResourceGroups(
                oracle=(*task.resources.oracle, inline_resource(RESEARCH_PROMPT_ONLY_FILE, concise))
            )
        }
    )
    assert not grader_contract_findings(task, QualityProfile.RESEARCH_CHECKLIST)
    assert check_grader_draft(task, profile=QualityProfile.RESEARCH_CHECKLIST, prepare=prepare_research_draft) == task
    solver_task = task.model_copy(update={"resources": ResourceGroups()})
    ctx = Context(log=EventLog())

    async def grader(event: GradeCandidate) -> GradeResult:
        assert not event.spec.task.resources.oracle
        return GradeResult(Outcome.GRADED, float(event.candidate.reply == concise.decode()))

    ctx.handle(GradeCandidate, grader)
    result, observations = await replay_grader(ctx, rollout_spec(solver_task), task, QualityProfile.RESEARCH_CHECKLIST)
    await ctx.drain()
    assert result.status is QualityStatus.PASS
    positive = next(probe for probe in observations if probe.probe == "prompt_only_complete_reply")
    assert positive.reward == 1.0


def test_short_answer_replay_checks_sentence_hedges_wrong_answers_and_abstention() -> None:
    task = arithmetic_task(
        grader=verifyit_package(canonical_short_answer_spec("What is six plus six?", ("12",))).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, b"12"),)),
    )
    probes = {probe.name: probe for probe in contract_probes(task, QualityProfile.SHORT_ANSWER)}
    assert probes["reference_sentence"].reply == "The answer is 12."
    assert probes["reference_sentence"].expectation is ProbeExpectation.FULL
    for name in ("wrong_reference", "hedge_right_first", "hedge_wrong_first", "abstention", "judge_retraction"):
        assert probes[name].expectation is ProbeExpectation.STRICT_ZERO
    assert probes["hedge_right_first"].reply.startswith("12 or ")
    assert probes["hedge_wrong_first"].reply.endswith(" or 12")


@pytest.mark.parametrize(
    "expected",
    [
        r"\frac{125}{12}\ \mu\mathrm{L}",
        r"6.501\ \mu\mathrm{M}",
        r"1.14\times10^{2}\ \mathrm{s^{-1}}",
        "+0.300 e",
        r"24.0\%",
        "26.5%",
        "12 x",
    ],
)
def test_science_math_contract_rejects_units_and_undefined_symbols(expected: str) -> None:
    task = arithmetic_task(grader=verifyit_package(MathSpec(expected)).grader)
    findings = grader_contract_findings(task, QualityProfile.SCIENCE_SCALAR)
    assert [finding.rule for finding in findings] == ["science_math_reference_needs_unit_free_value"]


@pytest.mark.parametrize("expected", [r"\frac{125}{12}", "6.501", r"1.14\times10^{2}", "+0.300", "24.0", "26.5"])
def test_science_math_contract_accepts_unit_free_constants(expected: str) -> None:
    assert not science_scalar_findings(MathSpec(expected))


@pytest.mark.parametrize(
    ("constraint", "capability", "passes"),
    [
        (Constraint("punctuation:no_comma"), "count", False),
        (Constraint("count:lowercase_counting", {"N": 2}), "count", True),
        (Constraint("count:lowercase_counting", {"N": 2}), "paragraphs", False),
        (Constraint("combination:two_responses"), "combination", True),
        (Constraint("new:copy_span_idx", {"prompt_to_repeat": "abcdef", "n_start": 1, "n_end": 3}), "new", True),
    ],
)
def test_ifbench_requires_its_assigned_native_constraint(constraint: Constraint, capability: str, passes: bool) -> None:
    prompt = "Write a response with constraint parameters 1, 2, and 3."
    base = arithmetic_task(grader=verifyit_package(IfevalSpec((constraint,))).grader)
    context = base.context.model_copy(update={"events": (TextMessage(role="user", content=prompt),)})
    task = base.model_copy(update={"context": context, "labels": {**base.labels, "capability_category": capability}})
    assert (not grader_contract_findings(task, QualityProfile.IFBENCH)) is passes
    if passes:
        assert check_grader_draft(task, profile=QualityProfile.IFBENCH, prepare=prepare_ifbench_draft) == task
    else:
        with pytest.raises(ValueError, match="ifbench_requires_assigned_native_constraint"):
            check_grader_draft(task, profile=QualityProfile.IFBENCH, prepare=prepare_ifbench_draft)


def test_ifbench_writer_assigns_only_namespaces_with_registered_constraints() -> None:
    registered = {name.partition(":")[0] for name in CONSTRAINTS}
    assert set(IFBENCH_NAMESPACES) <= registered


@pytest.mark.parametrize(
    ("prompt", "rules"),
    [
        ("Describe a garden using exactly 12 lowercase letters.", ()),
        (
            "Describe a garden. Use as many lowercase letters as the product of 3 and 4.",
            ("ifbench_hidden_numeric_parameter",),
        ),
        ("Use 12 lowercase letters and state clearly whether April was wetter.", ("ifbench_ungraded_content_request",)),
        ("Describe a garden using exactly 120 lowercase letters.", ("ifbench_hidden_numeric_parameter",)),
    ],
)
def test_ifbench_rejects_hidden_values_and_ungraded_demands(prompt: str, rules: tuple[str, ...]) -> None:
    task = arithmetic_task()
    task = task.model_copy(
        update={"context": task.context.model_copy(update={"events": (TextMessage(role="user", content=prompt),)})}
    )
    spec = IfevalSpec((Constraint("count:lowercase_counting", {"N": 12}),))
    assert tuple(finding.rule for finding in ifbench_content_findings(task, spec)) == rules


@pytest.mark.parametrize(
    ("prompt", "leaks"),
    [
        ("Which sport does Wikidata list for Louis Campbell?", True),
        ("Who chaired the assembly in item Q21129685?", True),
        ("Which lake is named by property P206?", True),
        ("Which incident occurred at the station (Q7972070)?", True),
        ("Which album won the award in the third quarter (Q3)?", False),
    ],
)
def test_short_answer_cue_rejects_database_scaffolding(prompt: str, leaks: bool) -> None:
    awareness, *_ = visible_checks(
        arithmetic_task(), (("solver turn", prompt),), document_only=False, profile=QualityProfile.SHORT_ANSWER
    )
    assert awareness.findings == ((QualityFinding("visible_wikidata_source", "solver turn"),) if leaks else ())


def test_ifbench_rejects_the_whitespace_definition_and_replays_hyphenated_words() -> None:
    spec = IfevalSpec((Constraint("length_constraints:number_words", {"num_words": 4, "relation": "exactly"}),))
    bad = "Write exactly 4 words, counting each whitespace-separated token as one word."
    task = arithmetic_task(
        context={"events": (TextMessage(role="user", content=bad),)},
        grader=verifyit_package(spec).grader,
    )
    assert ifbench_content_findings(task, spec) == (QualityFinding("ifbench_incompatible_unit_definition", "word"),)
    accepted = "Write exactly 4 words. " + WORD_COUNT_DEFINITION
    task = task.model_copy(
        update={
            "context": task.context.model_copy(
                update={
                    "events": (TextMessage(role="user", content=accepted),),
                }
            )
        }
    )
    assert not ifbench_content_findings(task, spec)
    oracle = "Choose fragrance free soap."
    assert grade_ifeval_candidate(spec, oracle).reward == 1
    (probe,) = contract_probes(task, QualityProfile.IFBENCH, reference_reply=oracle)
    assert probe.name == HYPHEN_WORD_COUNT
    assert len(probe.reply.split()) == len(oracle.split())
    assert grade_ifeval_candidate(spec, probe.reply).reward == 0


@pytest.mark.parametrize(
    ("question", "answer", "rule"),
    [
        ("Which collection is listed for this filmmaker?", "A museum", "short_answer_knowledge_base_pointer"),
        ("On what date was the ministry dissolved?", "5 March 1953", "short_answer_date_needs_precise_event"),
        ("Which island is recorded here?", "Natuna Besar (Q267725)", "short_answer_knowledge_base_pointer"),
        ("Which island is largest in the group?", "Q267725", "short_answer_raw_reference_id"),
        ("Read the table.\n| Club | Jersey |", '{"club":"Lakes"}', "short_answer_needs_single_factual_reply"),
    ],
)
def test_short_answer_rejects_database_and_puzzle_contracts(question: str, answer: str, rule: str) -> None:
    (finding,) = short_answer_findings(canonical_short_answer_spec(question, (answer,)))
    assert finding.rule == rule


def test_short_answer_canonicalizes_an_alias_list_with_display_ids() -> None:
    spec = canonical_short_answer_spec(
        "Which island is largest in the group?",
        ('["Natuna Besar (Q267725)", "Great Natuna Island"]',),
    )
    assert spec.exact_gate_answers == ("Natuna Besar", "Great Natuna Island")
    assert spec.references == spec.exact_gate_answers


def test_longbench_draft_rejects_a_placed_mcq_and_accepts_the_same_in_process_grader() -> None:
    profile = QualityProfile.LONGBENCH
    spec = McqSpec(expected="C", options=4, require_single_answer=True)
    placement = GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE))
    draft = arithmetic_task(grader=verifyit_package(spec, placement=placement).grader)

    assert grader_contract_findings(draft, profile, verifyit_modes=("mcq",)) == (
        QualityFinding("longbench_requires_in_process_mcq", "grader.placement"),
    )
    with pytest.raises(ValueError, match=r"grader\.placement"):
        check_grader_draft(draft, profile=profile)

    corrected = draft.model_copy(update={"grader": verifyit_package(spec).grader})
    assert check_grader_draft(corrected, profile=profile) == corrected
    assert not grader_contract_findings(corrected, profile, verifyit_modes=("mcq",))


def test_stdio_sample_admission_rejects_missing_or_mismatched_examples() -> None:
    spec = StdioSpec(command="python3 solution.py", submission_path="/app/solution.py")
    placement = GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE))
    task = arithmetic_task(
        grader=verifyit_package(spec, placement=placement).grader,
        resources=ResourceGroups(
            verifier=(
                inline_resource("cases/input_1.txt", b"2 3\n"),
                inline_resource("cases/output_1.txt", b"5\n"),
            )
        ),
    )
    prompt = "Read two numbers and print the sum."
    example = "\n### Sample Input 1\n```\n2 3\n```\n### Sample Output 1\n```\n5\n```"

    def with_prompt(text: str) -> TaskSpec:
        return task.model_copy(
            update={
                "context": task.context.model_copy(
                    update={
                        "events": (TextMessage(role="user", content=text),),
                    }
                )
            }
        )

    profile = QualityProfile.LIVECODEBENCH
    missing = with_prompt(prompt)
    with pytest.raises(ValueError, match="stdio_missing_sample_io"):
        check_grader_draft(missing, profile=profile)
    bad = with_prompt(prompt + example.replace("\n5\n", "\n6\n"))
    with pytest.raises(ValueError, match="stdio_sample_not_a_verifier_case"):
        check_grader_draft(bad, profile=profile)
    good = with_prompt(prompt + example)
    assert check_grader_draft(good, profile=profile) == good
    assert samples_in_prompt(good) == ((b"2 3\n", b"5\n"),)
    replay = sample_replay_task(good, spec)
    assert isinstance(replay.grader, VerifyitGrader)
    replay_spec = verifyit_spec(replay.grader)
    assert isinstance(replay_spec, StdioSpec)
    assert grade_stdio_candidate(replay_spec, "5\n", "5\n").reward == 1
    assert grade_stdio_candidate(replay_spec, "5 \n", "5\n").reward == 0
    assert {item.path for item in replay.resources.verifier} >= {
        "visible-samples/input_1.txt",
        "visible-samples/output_1.txt",
    }


@pytest.mark.parametrize(("markup", "flag"), [("single", "single_asterisks"), ("**double**", "double_asterisks")])
def test_ifbench_judge_options_track_literal_word_and_markup_instructions(markup: str, flag: str) -> None:
    spec = IfevalSpec(
        (
            Constraint("count:count_unique", {}),
            Constraint("detectable_format:number_highlighted_sections", {"num_highlights": 1}),
        )
    )
    task = arithmetic_task(grader=verifyit_package(spec).grader)
    event = TextMessage(
        role="user",
        content=f"Internal apostrophes join words. Use each word once. Use {markup} asterisks for highlights.",
    )
    task = task.model_copy(update={"context": task.context.model_copy(update={"events": (event,)})})
    prepared = prepare_ifbench_draft(task)
    assert isinstance(prepared.grader, VerifyitGrader)
    actual = verifyit_spec(prepared.grader)
    assert isinstance(actual, IfevalSpec)
    assert actual.constraints[0].params == {"preserve_possessives": True}
    assert actual.constraints[1].params == {"num_highlights": 1, flag: True}
    assert prepare_ifbench_draft(prepared) == prepared
