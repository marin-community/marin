"""IFEval rollout grading scores the same constraints the preflight resolves."""

import pytest
from rolloutengine.models import ModelTurn
from taskcompendium.grading_result import Outcome
from verifyit.adapters.open_instruct_ifeval import normalize_ground_truth

from skyrl_gym.answer_tasks import grade_ifeval

CASES = [
    (
        {"func_name": "verify_paragraph_count", "N": 2},
        "First.\n***\nSecond.",
        "First.\n\nSecond.",
    ),
    (
        {"func_name": "verify_bullet_points", "N": 2},
        "**Items:**\n* One\n* Two\n* * *",
        "**Items:**\n* One\n* * *",
    ),
    (
        {"func_name": "validate_sections", "N": 2, "section_splitter": "SECTION"},
        "<<Guide to SECTION 1>>\nSECTION 1\nFirst body.\nSECTION 2\nSecond body.",
        "<<Guide to SECTION 1>>\nSECTION 1\nFirst body.",
    ),
    (
        {"func_name": "validate_highlighted_sections", "N": 2},
        "**First** and **second**.",
        "**Only one**.",
    ),
]


@pytest.mark.parametrize(("descriptor", "passing", "failing"), CASES)
def test_ifeval_rollout_rewards_compliant_replies_and_rejects_ignored_constraints(descriptor, passing, failing):
    ground_truth = normalize_ground_truth(descriptor)
    extras = {"reward_model": {"ground_truth": ground_truth}}
    for reply, reward in ((passing, 1.0), (failing, 0.0)):
        result = grade_ifeval(ModelTurn({}, (), (), None, "stop", text=reply), {}, extras)
        assert result.reward == reward


def test_ifeval_rollout_reports_invalid_constraints_as_verifier_errors():
    turn = ModelTurn({}, (), (), None, "stop", text="Any response")
    extras = {"reward_model": {"ground_truth": {"func_name": "validate_choice", "options": []}}}
    result = grade_ifeval(turn, {}, extras)
    assert result.reward == 0.0
    assert result.grade is not None
    assert result.grade.status is Outcome.INFRA_ERROR
