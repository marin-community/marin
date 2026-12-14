# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""GPQA and MMLU-Pro extraction from Marin's Evalchemy fork.

GPQA's extraction was adapted there from QwenLM/Qwen2.5-Math (Apache-2.0).
These protocols deliberately differ: GPQA takes the last boxed A-D, else the
first A-D after the last "answer is" or "choice is", else the last A-D anywhere,
while MMLU-Pro prioritizes the first answer marker before its case-sensitive
fallback.
"""

import re

from verifyit.adapters.completion import final_text
from verifyit.grade import Reward, scored

GPQA_ANSWER_TRIGGERS = re.compile("choice is|answer is")
GPQA_BOXED_LETTER = re.compile(r"\\boxed\{\s*(?:\\(?:text|mathrm)\{)?\(?([A-D])\)?")


def extract_gpqa_answer(response: str) -> str:
    """Return the last boxed A-D, else the first A-D after the last answer trigger, else the last A-D.

    The prompt asks for the letter in ``\\boxed{}``. Without a box this follows Qwen2.5-Math's
    ``choice_answer_clean`` minus its few-shot first-paragraph split. With no A-D it returns the
    stripped text after the last trigger, or the whole stripped reply if no trigger appears.
    """
    boxed = GPQA_BOXED_LETTER.findall(response)
    if boxed:
        return boxed[-1]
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
