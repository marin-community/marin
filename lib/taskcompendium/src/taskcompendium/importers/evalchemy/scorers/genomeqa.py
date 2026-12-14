# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""GenomeQA final-answer parsing and equal-cell scoring."""

import re

from verifyit.grade import Reward, scored

MACRO_METRIC = "genomeqa_macro"
ANSWER_WRAPPER = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
ANSWER_LINE = re.compile(r"Answer:\s*([A-D])", re.IGNORECASE)
STANDALONE_LETTER = re.compile(r"(?<![a-zA-Z])([A-D])(?![a-zA-Z])")


def extract_final_option(text: str, options: str) -> str:
    """Return the chosen option letter, or "" when none is found.

    Ports ``extract_final_option`` from ai4nucleome/GenomeQA run.py at 7ccc230e, the commit the prompt is pinned to:
    keep the text inside ``<answer>`` tags if present, then the text after the last ``### Answer``; take the first
    ``Answer: X``, else the last standalone capital A-D.
    """
    content = text.strip()
    wrapped = ANSWER_WRAPPER.search(content)
    if wrapped:
        content = wrapped.group(1).strip()
    section = content.split("### Answer")[-1]
    explicit = ANSWER_LINE.search(section)
    if explicit and explicit.group(1).upper() in options:
        return explicit.group(1).upper()
    letters = [letter for letter in STANDALONE_LETTER.findall(section) if letter in options]
    return letters[-1] if letters else ""


def grade_genomeqa(expected: str, options: str, cell_weight: float, response: str) -> Reward:
    answer = extract_final_option(response, options)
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
