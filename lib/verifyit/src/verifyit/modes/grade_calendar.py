# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode calendar: grade a JSON event schedule against the expected events.

The task stages an object mapping each event id to its duration and time window (and optionally an
ordering constraint) as the contract. The answer must contain the first JSON list of event objects
in the reply, exactly one event per expected id, with no two events overlapping and every event
satisfying its own window and constraint. An empty expected schedule accepts any reply, and a
contract the mode cannot read or whose constraint it does not understand is a task defect.
"""

import json
import re
from pathlib import Path
from typing import Any

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_contract, read_output, scored
from verifyit.spec import CalendarSpec

CLOCK = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$")
HOUR_MINUTES = 60
HALF_DAY_MINUTES = 12 * HOUR_MINUTES
AFTERNOON_START = 12
CONSTRAINT_PREFIXES = ("before ", "after ", "between ", "at ")


def time_to_minutes(value: str) -> int:
    """Minutes after midnight for ``HH:MM`` or a clock hour with ``am``/``pm``, as in ``10am``."""
    match = CLOCK.fullmatch(value.strip()) if isinstance(value, str) else None
    if match is None:
        raise InvalidTask(f"invalid schedule time {value!r}")
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    suffix = match.group(3)
    if minute >= HOUR_MINUTES or (suffix is None and match.group(2) is None):
        raise InvalidTask(f"invalid schedule time {value!r}")
    if suffix is not None:
        if not 1 <= hour <= 12:
            raise InvalidTask(f"invalid schedule time {value!r}")
        hour = hour % AFTERNOON_START + (AFTERNOON_START if suffix == "pm" else 0)
    if hour >= 24:
        raise InvalidTask(f"invalid schedule time {value!r}")
    return hour * HOUR_MINUTES + minute


def first_json_list(text: str) -> list[Any] | None:
    """The first complete JSON list of objects in ``text``, or ``None``.

    A list that does not parse is skipped, so a schedule quoted in prose cannot win over the real
    one; a list with a nested structure is scanned by bracket depth.
    """
    start: int | None = None
    stack: list[str] = []
    in_string = False
    escaped = False
    for index, character in enumerate(text):
        if start is None:
            if character == "[":
                start = index
                stack.append(character)
            continue
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
            continue
        if character in "[{":
            stack.append(character)
            continue
        if character not in "]}":
            continue
        expected = "[" if character == "]" else "{"
        if not stack or stack[-1] != expected:
            start = None
            stack.clear()
            continue
        stack.pop()
        if stack:
            continue
        candidate = text[start : index + 1]
        start = None
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list) and any(isinstance(item, dict) for item in parsed):
            return parsed
    return None


def conflicts(events: list[dict[str, Any]], event: dict[str, Any]) -> bool:
    start = time_to_minutes(event["start_time"])
    end = start + event["duration"]
    for other in events:
        if other is event:
            continue
        other_start = time_to_minutes(other["start_time"])
        other_end = other_start + other["duration"]
        if not (end <= other_start or start >= other_end):
            return True
    return False


def satisfies(event: dict[str, Any], expected: dict[str, Any]) -> bool:
    if event["duration"] != expected["duration"]:
        return False
    start = time_to_minutes(event["start_time"])
    end = start + event["duration"]
    if start < time_to_minutes(expected["min_time"]) or end > time_to_minutes(expected["max_time"]):
        return False
    constraint = expected.get("constraint")
    if constraint is None:
        return True
    if constraint.startswith("before "):
        return end <= time_to_minutes(constraint.removeprefix("before "))
    if constraint.startswith("after "):
        return start >= time_to_minutes(constraint.removeprefix("after "))
    if constraint.startswith("between "):
        low, high = constraint.removeprefix("between ").split(" and ")
        return start >= time_to_minutes(low) and end <= time_to_minutes(high)
    if constraint.startswith("at "):
        return start == time_to_minutes(constraint.removeprefix("at "))
    raise InvalidTask(f"unknown calendar constraint {constraint!r}")


def validate_contract(contract: dict[str, Any]) -> None:
    if not isinstance(contract, dict):
        raise InvalidTask("calendar contract must be an object keyed by event id")
    for event_id, expected in contract.items():
        if not isinstance(expected, dict):
            raise InvalidTask(f"calendar contract event {event_id!r} must be an object")
        for field in ("duration", "min_time", "max_time"):
            if field not in expected:
                raise InvalidTask(f"calendar contract event {event_id!r} is missing {field}")
        if type(expected["duration"]) is not int or expected["duration"] <= 0:
            raise InvalidTask(f"calendar contract event {event_id!r} has an invalid duration")
        time_to_minutes(expected["min_time"])
        time_to_minutes(expected["max_time"])
        constraint = expected.get("constraint")
        if constraint is not None and (
            not isinstance(constraint, str) or not constraint.startswith(CONSTRAINT_PREFIXES)
        ):
            raise InvalidTask(f"unknown calendar constraint {constraint!r}")
        if isinstance(constraint, str):
            if constraint.startswith("between "):
                low, _, high = constraint.removeprefix("between ").partition(" and ")
                time_to_minutes(low)
                time_to_minutes(high)
            elif constraint.startswith(("before ", "after ", "at ")):
                time_to_minutes(constraint.split(" ", 1)[1])


def grade_schedule(answer: str, expected: dict[str, Any]) -> Reward:
    """Score one reply against the expected schedule, failing closed on an unusable reply."""
    events = first_json_list(answer)
    if not events:
        return scored(0.0, reason="no_json_list")
    by_id = {str(event["event_id"]): event for event in events}
    if len(by_id) != len(expected):
        return scored(0.0, reason="different_number_of_events", events=len(by_id), expected=len(expected))
    if any(conflicts(events, event) for event in events):
        return scored(0.0, reason="conflicting_events")
    if any(not satisfies(by_id[event_id], expected[event_id]) for event_id in expected):
        return scored(0.0, reason="constraint_violated")
    return scored(1.0, reason="pass")


def validate_calendar(spec: CalendarSpec) -> None:
    empty_output_policy(spec)
    path = Path(spec.contract)
    if not spec.contract or path.is_absolute() or ".." in path.parts:
        raise InvalidTask("calendar contract must be a path under the tests directory")


def grade(spec: CalendarSpec, tests_dir: Path, workspace: Path) -> Reward:
    validate_calendar(spec)
    contract = read_contract(spec, tests_dir)
    validate_contract(contract)
    if not contract:
        return scored(1.0, reason="pass")
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    try:
        return grade_schedule(text, contract)
    except InvalidTask as error:
        # The contract is already validated, so this is the reply's own malformed event.
        return scored(0.0, reason="invalid_response", error=str(error))
    except (KeyError, TypeError, ValueError) as error:
        return scored(0.0, reason="invalid_response", error=str(error))
