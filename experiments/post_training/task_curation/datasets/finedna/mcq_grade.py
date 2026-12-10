# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Marin's GenomeQA reward, adapted from huggingface/carbon at 4ca3ce3e5c55e5821d6068bac5c6e3806027a26f."""

import json
import re
from pathlib import Path

FINAL_ANSWER = re.compile(r"answer[ \t]*:[ \t]*([a-z])[ \t]*\.?", re.IGNORECASE)


def score(reply: str, expected: str) -> float:
    """Accept the keyed letter alone or on a final Answer: line, with optional preceding text."""
    reply = reply.rstrip()
    match = FINAL_ANSWER.fullmatch(reply.rpartition("\n")[2])
    candidate = match[1] if match else reply.lstrip()
    return float(candidate.upper() == expected.strip().upper())


if __name__ == "__main__":
    config = json.loads(Path("/tests/config.json").read_text())
    print(score(Path("/app/answer.txt").read_text(), config["answer_text"]))
