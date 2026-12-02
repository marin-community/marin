# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Variant label accuracy adapted from huggingface/carbon at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
from pathlib import Path

FINAL_ANSWER = re.compile(r"<answer>([^<]*)</answer>\s*\Z", re.DOTALL)


def score(reply: str, answer_text: str) -> float:
    match = FINAL_ANSWER.search(reply)
    if match is None or not reply[: match.start()].strip():
        return 0.0
    expected = answer_text.removeprefix("<answer>").removesuffix("</answer>").strip().casefold()
    return float(match[1].strip().casefold() == expected)


if __name__ == "__main__":
    reference = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), **reference))
