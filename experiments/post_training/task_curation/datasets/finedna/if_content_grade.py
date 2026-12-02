# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineDNA instruction content reward adapted from Carbon-X at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
from pathlib import Path
from typing import Any

import nltk
from verifiable_instructions.instructions_registry import INSTRUCTION_DICT


def score(reply: str, instruction_id_list: list[str], kwargs: list[dict[str, Any] | None]) -> float:
    """Score the released all-constraints content check on a completion."""
    # Missing staged data is a grader provisioning error, including when the checker catches LookupError.
    nltk.data.find("tokenizers/punkt_tab/english/")
    if not instruction_id_list or len(instruction_id_list) != len(kwargs):
        raise ValueError("FineDNA requires paired instruction IDs and arguments")
    if not reply.strip():
        return 0.0
    followed = []
    for identifier, arguments in zip(instruction_id_list, kwargs, strict=True):
        instruction = INSTRUCTION_DICT[identifier](identifier)
        try:
            instruction.build_description(**{k: v for k, v in (arguments or {}).items() if v is not None})
            if identifier == "count:count_unique":
                words = [word for word in nltk.word_tokenize(reply) if any(char.isalnum() for char in word)]
                passed = len(words) == len(set(words))
            else:
                passed = instruction.check_following(reply)
        except Exception:
            # Carbon-X treats an exception in a released instruction check as an unmet constraint.
            passed = False
        followed.append(passed)
    return float(all(followed))


if __name__ == "__main__":
    reference = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), reference["instruction_id_list"], reference["kwargs"]))
