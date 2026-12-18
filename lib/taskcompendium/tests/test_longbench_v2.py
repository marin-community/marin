# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.grade import Status

from taskcompendium.importers.evalchemy.scorers.longbench_v2 import grade_longbench_v2


# Labeled from the answer the reply states; the gold letter is B.
@pytest.mark.parametrize(
    "response,reward",
    [
        pytest.param("The correct answer is (B)", 1.0, id="requested-form"),
        pytest.param("The correct answer is B.", 1.0, id="bare-letter"),
        pytest.param("**The correct answer is (B)**", 1.0, id="markdown-emphasis"),
        pytest.param("Reasoning first.\n\nThe correct answer is (B) Rachael.", 1.0, id="letter-then-choice-text"),
        pytest.param("<think>The correct answer is (A)?</think>\n\nThe correct answer is (B)", 1.0, id="inline-think"),
        pytest.param("Therefore, the correct answer is (B).", 1.0, id="lowercase-sentence"),
        pytest.param("THE CORRECT ANSWER IS (B)", 1.0, id="uppercase-sentence"),
        pytest.param("The correct answer is: B", 1.0, id="colon"),
        pytest.param("The answer is **(B) Rachael**", 1.0, id="answer-is-without-correct"),
        pytest.param("The correct answer is Choice B", 1.0, id="next-word-choice"),
        pytest.param("The correct answer is option (B).", 1.0, id="next-word-option"),
        pytest.param("The report covers three phases.\n\n(B)", 1.0, id="final-line-parenthesized-letter"),
        pytest.param("The report covers three phases.\n\nB", 1.0, id="final-line-letter"),
        pytest.param("Reasoning.\n\nFINAL ANSWER: B", 1.0, id="final-answer-line"),
        pytest.param("Final answer: (A)\n\nOn reflection, final answer: (B)", 1.0, id="last-final-answer"),
        pytest.param("The correct answer is (B).\n\nFINAL ANSWER: A", 1.0, id="sentence-before-final-answer"),
        pytest.param("The correct answer is (C)", 0.0, id="wrong-letter"),
        pytest.param("I believe it is B", 0.0, id="no-answer-sentence"),
        pytest.param("", 0.0, id="empty"),
        pytest.param("The correct answer is (insert answer here)", 0.0, id="restated-instruction"),
        pytest.param("The correct answer is (A). On reflection, The correct answer is (B)", 0.0, id="first-statement"),
        pytest.param("The correct answer is Rachael", 0.0, id="choice-text-only"),
        pytest.param("The correct answer is Because of X.", 0.0, id="next-word-starts-with-letter"),
        pytest.param("the correct answer is b", 0.0, id="lowercase-letter"),
        pytest.param("Option B looks wrong.\n\nI am not sure.", 0.0, id="letter-mid-reply"),
        pytest.param("Between A and B, I pick B", 0.0, id="final-line-with-other-text"),
    ],
)
def test_longbench_v2_grades_the_stated_answer(response, reward):
    result = grade_longbench_v2("B", response)
    assert result.status == Status.SCORED
    assert result.reward == reward
    assert result.detail["answer_extraction_errors"] == ([] if result.detail["model_answer"] else ["failed_to_parse"])
