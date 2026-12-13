# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from taskcompendium.importers.evalchemy.scorers.choices import extract_gpqa_answer


@pytest.mark.parametrize(
    ("response", "letter"),
    [
        ("\\boxed{C}", "C"),
        (
            "The correct answer is D) A = trans-diol, B = ether.\n\nThe diol undergoes rearrangement of a vicinal diol.",
            "D",
        ),
        ("Option B fails, so the answer is (C). It forms a ring.", "C"),
        ("A and B fail, which leaves D", "D"),
        ("C.", "C"),
    ],
    ids=["boxed", "letter_then_article_a", "letter_then_prose", "no_trigger_takes_last", "bare_letter"],
)
def test_gpqa_takes_the_letter_after_the_answer_trigger(response, letter):
    assert extract_gpqa_answer(response) == letter
