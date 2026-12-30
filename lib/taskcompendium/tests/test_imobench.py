# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""IMO-Bench autograder verdicts through the judge transport."""

import pytest
from verifyit.grade import GradingInfraError, Status
from verifyit.modes.grade_judge import JudgeConnection, grade_judge_candidate

from taskcompendium.importers.imobench import answer_judge_spec, proof_judge_spec


@pytest.fixture
def connection(judge_server, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    return JudgeConnection(
        f"http://127.0.0.1:{judge_server.server_port}/v1", "fixture-key", default_model="fixture-judge"
    )


@pytest.mark.parametrize(
    "reply,reward",
    [
        ("<thinking>\n1. **Golden Answer:** 3\n4. **Conclusion:** Correct\n</thinking>\n\\boxed{Correct}", 1.0),
        ("<thinking>Conclusion: Incorrect</thinking> \\boxed{incorrect}", 0.0),
        ("\\boxed{Correct}", 1.0),
        ("The candidate misses a second solution.\n\\boxed{Incorrect}", 0.0),
    ],
)
def test_answer_grader_scores_boxed_verdict(judge_server, connection, reply, reward):
    judge_server.reply = reply
    verdict = grade_judge_candidate(answer_judge_spec("Find all $N$.", "$N=3$"), "So $N = 3$.", connection=connection)
    assert verdict.status is Status.SCORED
    assert verdict.reward == reward
    assert "temperature" not in judge_server.requests[-1]


@pytest.mark.parametrize(
    "reply",
    [
        "\\boxed{Correct}\nThe candidate misses a second solution.\n\\boxed{Incorrect}",
        "\\boxed{Incorrect}\nLet me check the remaining case.",
        "The candidate misses a second solution.",
    ],
)
def test_answer_grader_rejects_conflicting_or_missing_final_verdict(judge_server, connection, reply):
    judge_server.reply = reply
    spec = answer_judge_spec("Find all $N$.", "$N=3$")
    with pytest.raises(GradingInfraError):
        grade_judge_candidate(spec, "So $N = 3$.", connection=connection)


@pytest.mark.parametrize("points", [7, 6, 1, 0])
def test_proof_grader_scores_final_points_line_out_of_seven(judge_server, connection, points):
    judge_server.reply = f"The key lemma is proved.\n\n<points>{points} out of 7</points>"
    spec = proof_judge_spec("Prove $f(x)=0$.", "Set $x=0$.", "(Partial)\n 1. Proved $f(\\{0\\})=\\{0\\}$.")
    verdict = grade_judge_candidate(spec, "Proof.", connection=connection)
    assert verdict.status is Status.SCORED
    assert verdict.reward == pytest.approx(points / 7)
    assert "temperature" not in judge_server.requests[-1]
    prompt = judge_server.requests[-1]["messages"][-1]["content"]
    assert "**SPECIFIC GRADING GUIDELINES**\n(Partial)\n 1. Proved $f(\\{0\\})=\\{0\\}$.\n" in prompt


def test_proof_grader_without_a_points_line_is_not_scored(judge_server, connection):
    judge_server.reply = "The proof is complete, so it earns 7 points."
    with pytest.raises(GradingInfraError):
        grade_judge_candidate(proof_judge_spec("P", "S", "G"), "Proof.", connection=connection)


@pytest.mark.parametrize(
    ("reply", "expected_points"),
    [
        ("I will use the <points> tag.\n\n  <points>6 out of 7</points></answer>", 6),
        ("Complete proof.\n<points>7 out of 7</points>\n</answer>", 7),
        ("Minor gap.\n<points>6 out of 7</points></reply>\n", 6),
        ("Partial progress.\n<answer><points>1 out of 7</points></answer>", 1),
        ("No progress.\n<points>0 out of 7</points>\n</response>", 0),
    ],
)
def test_proof_grader_accepts_closing_wrapper_tags_after_points(judge_server, connection, reply, expected_points):
    judge_server.reply = reply
    verdict = grade_judge_candidate(proof_judge_spec("P", "S", "G"), "Proof.", connection=connection)
    assert verdict.status is Status.SCORED
    assert verdict.reward == pytest.approx(expected_points / 7)


def test_proof_grader_rejects_trailing_prose_after_points(judge_server, connection):
    judge_server.reply = "Draft.\n<points>7 out of 7</points>\nActually, wait."
    with pytest.raises(GradingInfraError):
        grade_judge_candidate(proof_judge_spec("P", "S", "G"), "Proof.", connection=connection)


@pytest.mark.parametrize("first_score", ["7 out of 7", "<b>7 out of 7</b>"])
def test_proof_grader_rejects_multiple_points_blocks(judge_server, connection, first_score):
    judge_server.reply = f"Looks complete.\n<points>{first_score}</points>\nWait, a gap.\n<points>1 out of 7</points>"
    with pytest.raises(GradingInfraError):
        grade_judge_candidate(proof_judge_spec("P", "S", "G"), "Proof.", connection=connection)
