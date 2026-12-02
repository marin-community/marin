# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineDNA MCQ reward, adapted from huggingface/carbon at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
from pathlib import Path

FINAL_ANSWER = re.compile(r"(?im)^answer[ \t]*:[ \t]*([a-z])[ \t]*\.?\s*\Z")


def score(reply: str, expected: str) -> float:
    """Score the final answer line only when the reply contains preceding text."""
    match = FINAL_ANSWER.search(reply)
    if match is None or not reply[: match.start()].strip():
        return 0.0
    return float(match[1].upper() == expected.strip().upper())


if __name__ == "__main__":
    config = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), config["answer_text"]))
