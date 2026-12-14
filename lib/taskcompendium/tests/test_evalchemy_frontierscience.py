# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.grade import GradingInfraError
from verifyit.modes.grade_judge import BASE_URL_ENV
from verifyit.spec import JudgeSpec

from taskcompendium.importers.evalchemy.frontierscience import _RESEARCH_PROMPT
from taskcompendium.importers.evalchemy.scorers.frontierscience import grade_research


@pytest.mark.parametrize(
    ("reply", "points", "passed", "corrected"),
    [
        ("Partial credit\nPOINTS: 2.25 + 4.5\nVERDICT: 6.75", 6.75, 0, False),
        ("POINTS: 7\nVERDICT: 7", 7.0, 1, False),
        ("POINTS: 5 + 5\nVERDICT: 10", 10.0, 1, False),
        ("POINTS: 0 + 0\nVERDICT: 0", 0.0, 0, False),
        # Arithmetic errors in VERDICT (including out-of-range claimed totals) are overridden by the sum of POINTS.
        ("POINTS: 0 + 0 + 1 + 1 + 1 + 1 + 0 + 1 + 0 + 1\nVERDICT: 7", 6.0, 0, True),
        ("POINTS: 0 + 0 + 1 + 1 + 1 + 1 + 0 + 1 + 0 + 1 = 7\nVERDICT: 7", 6.0, 0, True),
        ("POINTS: 1.25 + 1.5 + 1 + 1.5 + 0.5 + 0.5 + 0 + 0.5 + 0\nVERDICT: 7.75", 6.75, 0, True),
        ("POINTS: 3 + 4.5\nVERDICT: 6.5", 7.5, 1, True),
        ("POINTS: 4 + 5\nVERDICT: 11", 9.0, 1, True),
        # Invalid or missing POINTS / VERDICT lines raise GradingInfraError.
        ("VERDICT: 7", None, None, False),
        ("POINTS: 10.001\nVERDICT: 10", None, None, False),
        ("POINTS: 6 + 5\nVERDICT: 10", None, None, False),
        ("POINTS: -1\nVERDICT: 0", None, None, False),
        ("POINTS: 1 + bad\nVERDICT: 1", None, None, False),
        ("POINTS: 1 + 2\nExtra note\nVERDICT: 3", None, None, False),
        ("POINTS: 1\nPOINTS: 2\nVERDICT: 2", None, None, False),
        ("POINTS: 7\n**VERDICT: 7**", None, None, False),
        ("POINTS: 7\nVERDICT: 7/10", None, None, False),
        ("POINTS: 6\nVERDICT: 6\nVERDICT: 7", None, None, False),
        ("POINTS: 7\nVERDICT: 7\nexplanation", None, None, False),
    ],
)
def test_research_verdict(judge_server, monkeypatch, reply, points, passed, corrected):
    monkeypatch.setenv(BASE_URL_ENV, f"http://127.0.0.1:{judge_server.server_port}/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    judge_server.reply = reply
    judge = JudgeSpec(
        question="Find x.",
        references=("x = {2}",),
        prompt_template=_RESEARCH_PROMPT,
        model="fixture",
    )
    if points is None:
        with pytest.raises(GradingInfraError):
            grade_research(judge, "Two.")
    else:
        result = grade_research(judge, "Two.")
        assert result.reward == passed
        assert result.detail["metrics"] == {"pass_rate": passed, "rubric_points": points}
        assert result.detail.get("arithmetic_corrected", False) is corrected
        assert result.detail["points_terms"]
    [request] = judge_server.requests
    content = request["messages"][0]["content"]
    assert "The problem: Find x." in content
    assert "The rubric: x = {2}" in content
    assert "The attempted answer: Two." in content


def test_blank_research_final_scores_zero_without_a_judge():
    result = grade_research(JudgeSpec(), "  ")
    assert result.reward == 0
    assert result.detail["metrics"] == {"pass_rate": 0, "rubric_points": 0}
