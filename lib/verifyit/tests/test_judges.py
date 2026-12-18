# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The reusable judge contracts keep their verdicts and deterministic gates."""

import pytest
from verifyit.grade import Status
from verifyit.judge_contract import validated_judge_spec
from verifyit.judges import (
    abstention,
    checklist,
    instruction_following,
    next_action,
    principle_scale,
    response_policy,
)
from verifyit.modes.grade_judge import grade_judge_candidate
from verifyit.spec import Constraint

CONVERSATION = [{"role": "user", "content": "Report a count of three."}]
FUNCTIONS = [{"name": "report", "parameters": {"type": "object"}}]


def test_every_builder_produces_a_valid_contract():
    specs = (
        instruction_following.instruction_following_spec((Constraint("punctuation:no_comma"),), model="judge"),
        abstention.abstention_spec("A question", "An answer", model="judge"),
        checklist.checklist_spec(({"question": "Did it answer?", "pass_criteria": "YES"},), model="judge"),
        response_policy.response_policy_spec("A policy", "A prompt", model="judge"),
        principle_scale.principle_scale_spec(CONVERSATION, "A principle", model="judge"),
        next_action.next_action_spec(CONVERSATION, FUNCTIONS, model="judge"),
    )
    for spec in specs:
        validated_judge_spec(spec)


@pytest.mark.parametrize("answer", ["[IDK]", r"\boxed{[IDK]}"])
def test_abstention_scores_idk_without_a_model_call(answer):
    spec = abstention.abstention_spec("When was he born?", "May 30, 1943", model="judge")
    verdict = grade_judge_candidate(spec, answer, runtime=None)
    assert (verdict.status, verdict.reward) == (Status.SCORED, 0.5)


def test_abstention_still_asks_the_judge_for_a_nonabstaining_answer():
    spec = abstention.abstention_spec("When was he born?", "May 30, 1943", model="judge")
    with pytest.raises(RuntimeError):
        grade_judge_candidate(spec, "Unknown.", runtime=None)


def test_instruction_following_gates_deterministic_checks_and_judges_semantic_ones():
    constraints = (Constraint("punctuation:no_comma"), Constraint("count:count_unique", {"n": 3}))
    spec = instruction_following.instruction_following_spec(constraints, model="judge")
    assert [constraint.name for constraint in spec.constraints] == ["punctuation:no_comma"]
    assert spec.criteria[0] == instruction_following.INSTRUCTION_SEMANTIC_CRITERION
    assert "'count:count_unique'" in spec.criteria[1]
    assert '{"n": 3}' in spec.criteria[1]
    assert spec.context == instruction_following.INSTRUCTION_CONTEXT


def test_checklist_rejects_a_verdict_outside_its_polarity():
    with pytest.raises(ValueError, match="Unsupported expected verdict 'MAYBE'"):
        checklist.checklist_criteria(({"question": "Did it answer?", "pass_criteria": "MAYBE"},))


def test_next_action_retries_a_truncated_judgment_with_a_larger_budget():
    spec = next_action.next_action_spec(CONVERSATION, FUNCTIONS, model="judge")
    assert spec.reasoning_effort == "medium"
    assert spec.incomplete_retry_tokens == 16384
    assert spec.incomplete_retry_tokens > spec.max_completion_tokens


def test_principle_scale_normalizes_the_five_point_scale():
    spec = principle_scale.principle_scale_spec(CONVERSATION, "A principle", model="judge")
    assert spec.label_scores == {f"[[{score}]]": (score - 1) / 4 for score in range(1, 6)}


def test_response_policy_scores_its_three_verdicts():
    spec = response_policy.response_policy_spec("A policy", "A prompt", model="judge")
    assert spec.label_scores == {"PASS": 1.0, "PARTIAL": 0.3, "FAIL": 0.0}
