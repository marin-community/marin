# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a BinPrey reply: does the predicted state agree with the state the silicon produced?

``/tests/config.json`` carries the row's measured states: ``inputs`` before the instruction and
``outputs`` after it, both as JSON objects of register name to hexadecimal value. The reply is the last
fenced block, or the whole message when it has none.

The reward is one when the reply states every value the instruction changed - including ``flags`` - and
no value it reports contradicts the measurement. Registers the row records unchanged may be omitted or
repeated; a repeated register must hold the measured value. Diagnostics go to stderr so stdout carries
only the reward.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

REWARD = 1.0
PENALTY = 0.0
FENCE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\n(.*?)```", re.DOTALL)
FLAGS = "flags"


def _normalize(value: Any) -> str:
    text = str(value).strip().lower()
    return text[2:] if text.startswith("0x") else text


def _state(text: Any) -> dict[str, str] | None:
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return {str(key).strip().lower(): _normalize(value) for key, value in parsed.items()}


def submitted_state(reply: str) -> dict[str, str] | None:
    """The reply's JSON state: the last fenced block, else the whole reply stripped of fences."""
    blocks = FENCE.findall(reply)
    return _state(blocks[-1].strip() if blocks else reply.replace("```", "").strip())


def disagreement(reply: str, before: dict[str, str], after: dict[str, str]) -> str | None:
    """Why ``reply`` disagrees with the measured transition, or ``None`` when it agrees."""
    reported = submitted_state(reply)
    if reported is None:
        return "reply is not one JSON object"
    required = {register: value for register, value in after.items() if before.get(register) != value}
    if FLAGS in after:
        required[FLAGS] = after[FLAGS]
    for register, value in required.items():
        if reported.get(register) != value:
            return f"{register}: measured {value}, replied {reported.get(register)}"
    for register, value in reported.items():
        measured = after.get(register, before.get(register))
        if measured is None:
            return f"{register}: not part of the measured state"
        if value != measured:
            return f"{register}: measured {measured}, replied {value}"
    return None


def main() -> int:
    config = json.loads(Path("/tests/config.json").read_text(encoding="utf-8"))
    reply = Path("/app/answer.txt").read_text(encoding="utf-8", errors="replace")
    before = _state(config["inputs"])
    after = _state(config["outputs"])
    if before is None or after is None:
        print("config.json carries no readable measured state", file=sys.stderr)
        print(PENALTY)
        return 0
    reason = disagreement(reply, before, after)
    if reason is not None:
        print(reason, file=sys.stderr)
        print(PENALTY)
        return 0
    print(REWARD)
    return 0


if __name__ == "__main__":
    sys.exit(main())
