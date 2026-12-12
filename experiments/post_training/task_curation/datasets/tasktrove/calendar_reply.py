# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the IF calendar reply for the archived verifier in the grader machine."""

import json
import os
import sys
from pathlib import Path


def surrounding_prose(text: str) -> bool:
    """Accept whitespace or prose without a separate JSON value or fence."""
    if not text.strip():
        return True
    if any(mark in text for mark in "[]{}`"):
        return False
    # A scalar on a separate line is another JSON submission.
    try:
        json.loads(text, parse_int=str)
    except json.JSONDecodeError:
        return True
    return False


def calendar_payload(reply: str) -> str:
    """Take a list on its own lines, allowing plain prose on either side."""
    start, end = reply.find("["), reply.rfind("]")
    if start < 0 or end < start:
        return reply
    before, after = reply[:start], reply[end + 1 :]
    if before.strip() and not before.rstrip(" \t").endswith("\n"):
        return reply
    if after.strip() and not after.lstrip(" \t\r").startswith("\n"):
        return reply
    if not surrounding_prose(before) or not surrounding_prose(after):
        return reply
    # Keep everything between the outermost brackets so the source parser
    # rejects multiple schedules, extra JSON values, and malformed interiors.
    return reply[start : end + 1]


if __name__ == "__main__":
    answer = Path(sys.argv[1])
    if answer.is_file():
        reply = answer.read_text(errors="replace")
        payload = calendar_payload(reply)
        if payload != reply:
            answer.write_text(payload)
    os.execvp(sys.argv[2], sys.argv[2:])
