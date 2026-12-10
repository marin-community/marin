# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SeqRecQA position reward adapted from huggingface/carbon at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
from pathlib import Path

DNA_TAG = re.compile(r"</?dna>", re.IGNORECASE)
DIFFERENCE = re.compile(r"(\d+)\W*([ACGT])")


def score(reply: str, answer_text: str, task_type: str, requires_tags: bool) -> float:
    _, opening, suffix = reply.rstrip().rpartition("<answer>")
    if opening and suffix.endswith("</answer>"):
        candidate = suffix.removesuffix("</answer>")
    elif requires_tags or opening:
        return 0.0
    else:
        candidate = reply
    answer = "".join(DNA_TAG.sub("", candidate).split()).upper()
    if task_type == "diff":
        difference = DIFFERENCE.fullmatch(answer)
        if difference is None:
            return 0.0
        answer = f"{int(difference[1])} {difference[2]}"
    return float(bool(answer) and answer == answer_text)


if __name__ == "__main__":
    reference = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), **reference))
