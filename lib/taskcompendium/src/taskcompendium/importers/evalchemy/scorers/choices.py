# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""GPQA and MMLU-Pro extraction from Marin's Evalchemy fork.

GPQA's extraction was adapted there from QwenLM/Qwen2.5-Math (Apache-2.0).
These protocols deliberately differ: GPQA takes the first A-D after the last
"answer is" or "choice is", and otherwise the last A-D anywhere, while MMLU-Pro
prioritizes the first answer marker before its case-sensitive fallback.
"""

import re

from verifyit.adapters.completion import final_text
from verifyit.grade import Reward, scored

GPQA_ANSWER_TRIGGERS = re.compile("choice is|answer is")


def extract_gpqa_answer(response: str) -> str:
    """Qwen2.5-Math's ``choice_answer_clean`` without its few-shot first-paragraph split.

    Text after a trigger is upper-cased like the rest, so an article "a" or a label such as
    "A = ..." after the chosen letter would otherwise become the last match.
    """
    parts = GPQA_ANSWER_TRIGGERS.split(response.strip("\n"))
    after_trigger = len(parts) > 1
    text = parts[-1].strip("\n").rstrip(".").rstrip("/").strip(" ").lstrip(":")
    matches = re.findall(r"\b(A|B|C|D)\b", text.upper())
    if matches:
        answer = matches[0] if after_trigger else matches[-1]
    else:
        answer = text.strip().strip(".")
    return answer.rstrip(".").rstrip("/")


def extract_mmlu_answer(response: str) -> str | None:
    text = final_text(response)
    for pattern in (r"answer is \(?([A-J])\)?", r"Answer:\s*([A-J])"):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    match = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    return match.group(0) if match else None


def grade_gpqa_answer(expected: str, response: str) -> Reward:
    answer = extract_gpqa_answer(response)
    return scored(float(answer == expected), extracted=answer, expected=expected)


def grade_mmlu_answer(expected: str, response: str) -> Reward:
    answer = extract_mmlu_answer(response)
    return scored(float(answer == expected), extracted=answer, expected=expected)


def grade_bbh_cot(document: dict, response: str) -> Reward:
    matches = re.findall(r"(?<=the answer is )(.*)(?=.)", response)
    answer = matches[0] if matches else "[invalid]"
    value = float(answer == document["target"])
    return scored(value, metrics={"exact_match,get-answer": value}, extracted=answer)
