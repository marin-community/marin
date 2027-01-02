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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_contract, read_output, scored
from verifyit.spec import CalendarSpec

CLOCK = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$")
HOUR_MINUTES = 60
AFTERNOON_START = 12
CONSTRAINT_PREFIXES = ("before ", "after ", "between ", "at ")


@dataclass(frozen=True)
class Event:
    """One scheduled event decoded from the reply."""

    event_id: str
    start: int
    duration: int


@dataclass(frozen=True)
class Constraint:
    """A contract constraint: its kind and the minute bounds it compares against."""

    kind: str
    low: int
    high: int | None = None


@dataclass(frozen=True)
class ExpectedEvent:
    """One event's requirements from the contract."""

    duration: int
    min_time: int
    max_time: int
    constraint: Constraint | None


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

    A list that does not parse is skipped, and so is a list with no object: the first list of
    objects that parses wins, even when earlier prose quotes a schedule. A list with nested
    structures is scanned by bracket depth.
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


def parse_events(items: list[Any]) -> list[Event]:
    """Decode the reply's event objects, raising ``InvalidTask`` for a malformed one."""
    events = []
    for item in items:
        if not isinstance(item, dict) or "event_id" not in item:
            raise InvalidTask("a schedule event must be an object with an event_id")
        duration = item.get("duration")
        if type(duration) is not int or duration <= 0:
            raise InvalidTask("a schedule event must have a positive integer duration")
        events.append(
            Event(
                event_id=str(item["event_id"]),
                start=time_to_minutes(item.get("start_time")),
                duration=duration,
            )
        )
    return events


def parse_constraint(constraint: Any) -> Constraint:
    """Decode a contract constraint into its kind and bounds."""
    if not isinstance(constraint, str) or not constraint.startswith(CONSTRAINT_PREFIXES):
        raise InvalidTask(f"unknown calendar constraint {constraint!r}")
    if constraint.startswith("between "):
        low, _, high = constraint.removeprefix("between ").partition(" and ")
        return Constraint("between", time_to_minutes(low), time_to_minutes(high))
    kind, value = constraint.split(" ", 1)
    return Constraint(kind, time_to_minutes(value))


def conflicts(events: list[Event]) -> bool:
    """Whether any two events overlap."""
    for index, event in enumerate(events):
        end = event.start + event.duration
        for other in events[index + 1 :]:
            other_end = other.start + other.duration
            if not (end <= other.start or event.start >= other_end):
                return True
    return False


def satisfies(event: Event, expected: ExpectedEvent) -> bool:
    if event.duration != expected.duration:
        return False
    end = event.start + event.duration
    if event.start < expected.min_time or end > expected.max_time:
        return False
    constraint = expected.constraint
    if constraint is None:
        return True
    if constraint.kind == "before":
        return end <= constraint.low
    if constraint.kind == "after":
        return event.start >= constraint.low
    if constraint.kind == "between":
        return constraint.high is not None and event.start >= constraint.low and end <= constraint.high
    return event.start == constraint.low


def parse_contract(contract: dict[str, Any]) -> dict[str, ExpectedEvent]:
    """Decode and validate the contract, raising ``InvalidTask`` for an unusable one."""
    if not isinstance(contract, dict):
        raise InvalidTask("calendar contract must be an object keyed by event id")
    expected = {}
    for event_id, item in contract.items():
        if not isinstance(item, dict):
            raise InvalidTask(f"calendar contract event {event_id!r} must be an object")
        duration = item.get("duration")
        if type(duration) is not int or duration <= 0:
            raise InvalidTask(f"calendar contract event {event_id!r} has an invalid duration")
        constraint = item.get("constraint")
        expected[str(event_id)] = ExpectedEvent(
            duration=duration,
            min_time=time_to_minutes(item.get("min_time")),
            max_time=time_to_minutes(item.get("max_time")),
            constraint=None if constraint is None else parse_constraint(constraint),
        )
    return expected


def grade_schedule(answer: str, expected: dict[str, ExpectedEvent]) -> Reward:
    """Score one reply's schedule against the contract.

    A reply with no list scores zero; a malformed event raises ``InvalidTask``, which the mode turns
    into a zero because only the contract can make the task itself unusable.
    """
    items = first_json_list(answer)
    if not items:
        return scored(0.0, reason="no_json_list")
    events = parse_events(items)
    by_id = {event.event_id: event for event in events}
    if len(by_id) != len(events):
        return scored(0.0, reason="duplicate_events")
    if len(by_id) != len(expected):
        return scored(0.0, reason="different_number_of_events", events=len(by_id), expected=len(expected))
    if by_id.keys() != expected.keys():
        # An event id the contract does not hold is a wrong schedule, not a task defect.
        return scored(0.0, reason="unexpected_event_ids", event_ids=sorted(by_id))
    if conflicts(events):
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
    contract = parse_contract(read_contract(spec, tests_dir))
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
