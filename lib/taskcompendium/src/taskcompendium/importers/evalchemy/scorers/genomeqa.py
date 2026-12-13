# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""GenomeQA final-answer parsing and equal-cell scoring."""

import re

from verifyit.grade import Reward, scored
from verifyit.modes.grade_mcq import WRAPPERS, answer_letters

MACRO_METRIC = "genomeqa_macro"
# A final line that leads with the chosen letter: "B", "B. No", "Option B — text", "**B**", or a Chinese "回答" line.
LEADING_LETTER = re.compile(r"^(?:(?i:option)\s+|(?:回答|答案)\s*[:\uff1a]\s*)?([A-Z])(?:[.:]|\s+[-\u2013\u2014]|$)")


def _final_line_answer(selected: str) -> str:
    lines = [line for line in selected.splitlines() if line.strip()]
    if not lines:
        return ""
    final = WRAPPERS.sub("", lines[-1]).strip()
    match = LEADING_LETTER.match(final)
    return match.group(1) if match else final


def grade_genomeqa(expected: str, options: str, cell_weight: float, response: str) -> Reward:
    # The upstream prompt puts a choice after the last heading, sometimes as a bare letter.
    selected = response.rsplit("### Answer", 1)[-1].strip()
    declarations = answer_letters(selected)
    candidate = (declarations[-1] if declarations else _final_line_answer(selected)).upper()
    answer = candidate if candidate in tuple(options) else ""
    correct = float(answer == expected)
    return scored(
        correct,
        metrics={
            "accuracy": correct,
            MACRO_METRIC: correct,
            "unanswered": float(not answer),
        },
        metric_weights={MACRO_METRIC: cell_weight},
        genomeqa_parsing={"answer": answer},
    )
