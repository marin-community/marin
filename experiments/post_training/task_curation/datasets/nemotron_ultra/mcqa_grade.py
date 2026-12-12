# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a Nemotron Ultra multiple-choice reply with the vendored NeMo Gym scorer and print the reward.

The row's ``grading_mode`` or template regex selects how the scorer reads the chosen letter.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/tests")

from skyrl_gym.envs.nemotron_ultra.answer_extraction import final_answer_text
from skyrl_gym.envs.nemotron_ultra.mcqa import grade_mcqa

RIMA_DATASET = "ultra_sft_step3200_stem_mcqa_cot_rima_new"


def normalized_option(text: str) -> str:
    """Normalize math delimiters, text units and numeric radicals for literal comparison."""
    text = text.strip()
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1]
    text = re.sub(r"\\text\{([A-Za-z]+)\}", r"\1", text).replace(r"\ ", " ")
    # A Unicode radical followed by a numeral represents that complete radicand.
    return re.sub(r"√([0-9]+(?:\.[0-9]+)?)", r"\\sqrt{\1}", text)


def score_answer(answer: str, contract: dict) -> tuple[float, dict]:
    """Accept an unadorned final selection on the brace and asterisk RiMA templates."""
    reward, detail = grade_mcqa(answer, contract)
    if contract.get("dataset") != RIMA_DATASET:
        return reward, detail

    # Only relax the decoration around the selected letter on these two row templates.
    pattern = (contract.get("template_metadata") or {}).get("output_regex")
    last_line = answer.strip().rsplit("\n", 1)[-1].strip()
    if pattern == r"Answer Choice:\s*{([A-Za-z])}":
        match = re.fullmatch(r"Answer Choice:[ \t]*([A-Za-z])", last_line, re.IGNORECASE | re.ASCII)
    elif pattern == r"Answer:\s*\*([A-Za-z])\*":
        match = re.fullmatch(r"Answer:[ \t]*([A-Za-z])(?:[ \t]*:[ \t]*(.+))?", last_line, re.IGNORECASE | re.ASCII)
    else:
        return reward, detail
    if match is None:
        return reward, detail

    letter = match[1].upper()
    options = {key: value for option in contract["options"] for key, value in option.items() if value is not None}
    declarations = re.findall(r"^[ \t]*Answer(?: Choice)?:", answer, re.MULTILINE | re.IGNORECASE | re.ASCII)
    if letter not in options or len(declarations) != 1 or detail["extracted_answer"] not in (None, letter):
        return 0.0, {**detail, "extracted_answer": None}
    if match.lastindex == 2 and normalized_option(match[2]) != normalized_option(options[letter]):
        return 0.0, {**detail, "extracted_answer": None}
    return float(letter == detail["expected_answer"]), {**detail, "extracted_answer": letter}


def main() -> None:
    contract = json.loads(Path("/tests/config.json").read_text())["contract"]
    answer = final_answer_text(Path("/app/answer.txt").read_text())
    reward, detail = score_answer(answer, contract)
    print(json.dumps(detail, default=str), file=sys.stderr)
    print(reward)


if __name__ == "__main__":
    main()
