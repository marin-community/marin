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
        ("The desired answer is a count of signals, which is 8 (Option C).\n\n\\boxed{C}", "C"),
        ("Option C is close, so the answer is C.\n\nOn reflection the final response is A.\n\n\\boxed{A}", "A"),
        ("Option C is close, so the answer is C.\n\n\\boxed{\\mathrm{B}}", "B"),
    ],
    ids=[
        "boxed",
        "letter_then_article_a",
        "letter_then_prose",
        "no_trigger_takes_last",
        "bare_letter",
        "box_after_trigger_with_article",
        "box_overrides_earlier_trigger",
        "mathrm_box_overrides_earlier_trigger",
    ],
)
def test_gpqa_answer_extraction(response, letter):
    assert extract_gpqa_answer(response) == letter
