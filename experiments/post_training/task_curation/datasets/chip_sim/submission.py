# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The numeric submission contract shared by the physics-simulator graders.

A task publishes a simulation contract and asks for one number. The reply carries it in a single
JSON object, ``{"value": <number>}``, inside a fenced block or on its own; the grader recomputes the
observable and scores the distance against the contract's tolerance. A reply that names no finite
number scores zero, never an error, so an unparseable submission is a failed task rather than an
infrastructure fault.
"""

import json
import math
import re
from typing import Any

MAX_SUBMISSION_BYTES = 65536
"""The largest reply this contract reads; longer text is not a numeric answer."""

FENCED = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n(.*?)```", re.DOTALL)
"""A fenced block, with or without a language tag, as chat replies and prompts write one."""

BARE_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _finite_number(candidate: Any) -> float | None:
    """The finite float a JSON value names, rejecting booleans, strings and non-finite values."""
    if isinstance(candidate, bool) or not isinstance(candidate, int | float):
        return None
    try:
        value = float(candidate)
    except OverflowError:
        # A JSON integer can exceed the float range, and the conversion raises rather than
        # returning an infinity; an out-of-range answer scores zero like any other non-number.
        return None
    return value if math.isfinite(value) else None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object with a repeated key cannot name one value, so it names none."""
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"Repeated key {key!r}")
        document[key] = value
    return document


def _candidate_numbers(text: str) -> list[float]:
    """The numbers a JSON document names under ``value``, or the document's own bare number."""
    stripped = text.strip()
    try:
        document = json.loads(stripped, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, ValueError):
        match = BARE_NUMBER.fullmatch(stripped)
        return [float(match.group())] if match else []
    if isinstance(document, dict) and "value" in document:
        number = _finite_number(document["value"])
        return [] if number is None else [number]
    number = _finite_number(document)
    return [] if number is None else [number]


def submitted_value(reply: str) -> float | None:
    """The single finite number a reply submits, or None when it submits none or several.

    Fenced blocks are read before the surrounding text, and the last block carrying a value wins, as
    a model that revises itself in a trailing block intends.
    """
    if len(reply.encode("utf-8", errors="replace")) > MAX_SUBMISSION_BYTES:
        return None
    for text in reversed([match.group(1) for match in FENCED.finditer(reply)] or [reply]):
        numbers = _candidate_numbers(text)
        if len(numbers) == 1:
            return numbers[0]
        if len(numbers) > 1:
            return None
    return None


def observable_reward(submitted: float | None, expected: float, tolerance: float) -> float:
    """One when the submission is within ``tolerance`` of the recomputed observable, else zero."""
    if not math.isfinite(expected):
        raise ValueError("The grader recomputed a non-finite observable")
    if submitted is None:
        return 0.0
    return 1.0 if abs(submitted - expected) <= tolerance else 0.0
