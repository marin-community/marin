# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SeqRecQA position reward adapted from huggingface/carbon at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
from pathlib import Path

DNA_TAG = re.compile(r"</?dna>", re.IGNORECASE)
DIFFERENCE = re.compile(r"([0-9]+)\s*:?\s*([ACGT])")


def score(reply: str, answer_text: str, task_type: str) -> float:
    _, opening, suffix = reply.rstrip().rpartition("<answer>")
    if not opening or not suffix.endswith("</answer>"):
        return 0.0
    candidate = DNA_TAG.sub("", suffix.removesuffix("</answer>")).strip().upper()
    if task_type == "diff":
        difference = DIFFERENCE.fullmatch(candidate)
        if difference is None:
            return 0.0
        position = difference[1].lstrip("0") or "0"
        answer = f"{position} {difference[2]}"
    else:
        answer = "".join(candidate.split())
    return float(bool(answer) and answer == answer_text)


if __name__ == "__main__":
    reference = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), **reference))
