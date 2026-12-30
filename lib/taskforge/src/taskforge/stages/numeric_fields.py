# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive named numeric answer tolerances from the visible precision."""

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from types import MappingProxyType

from taskcompendium.models import TaskSpec, TextMessage
from verifyit.numeric import numeric_literal
from verifyit.spec import JudgeField, JudgeSpec

PRECISION = re.compile(
    r"(?P<count>[1-9][0-9]*|zero|one|two|three|four|five|six|seven|eight|nine)\s+"
    r"(?P<kind>decimal places?|significant (?:digits?|figures?))",
    re.IGNORECASE,
)
NUMBERS: Mapping[str, int] = MappingProxyType(
    {word: index for index, word in enumerate("zero one two three four five six seven eight nine".split())}
)


def field_precision(task: TaskSpec, field: JudgeField) -> tuple[int, bool] | None:
    """Read a field-specific line or a declared precision applying to all numeric fields."""
    field_name = re.escape(field.name)
    named = re.compile(rf"(?<!\w){field_name}(?!\w)", re.IGNORECASE)
    for event in reversed(task.context.events):
        if not isinstance(event, TextMessage) or event.role != "user":
            continue
        for line in event.content.splitlines():
            matches = list(PRECISION.finditer(line))
            if len(matches) != 1:
                continue
            if not named.search(line) and not re.search(r"\ball numeric (?:fields|values|answers)\b", line, re.I):
                continue
            match = matches[0]
            count = match["count"].lower()
            digits = int(count) if count.isdecimal() else NUMBERS[count]
            significant = match["kind"].lower().startswith("significant")
            if not 0 <= digits <= 18 or (significant and digits == 0):
                return None
            return digits, significant
    return None


def numeric_field_contract(task: TaskSpec, field: JudgeField) -> tuple[JudgeField, str] | None:
    """Return the precision-derived verifier field and corresponding rounded literal."""
    precision = field_precision(task, field)
    if precision is None:
        return None
    digits, significant = precision
    try:
        scalar = numeric_literal(field.expected)
    except ValueError:
        return None
    with localcontext() as context:
        context.prec = max(80, len(str(abs(scalar.numerator))) + digits + 2)
        value = Decimal(scalar.numerator) / Decimal(scalar.denominator)
        place = value.adjusted() + 1 - digits if significant and value else -digits
        quantum = Decimal(1).scaleb(place)
        rounded = format(value.quantize(quantum, rounding=ROUND_HALF_EVEN), "f")
    if significant:
        return replace(field, tolerance_abs=0.0, tolerance_rel=float(Decimal("0.5").scaleb(1 - digits))), rounded
    return replace(field, tolerance_abs=float(Decimal("0.5").scaleb(-digits)), tolerance_rel=0.0), rounded


def rounded_numeric_reply(task: TaskSpec, spec: JudgeSpec, reply: str) -> str | None:
    """Render the canonical reply at the solver-visible precision."""
    try:
        values = json.loads(reply)
    except ValueError:
        return None
    if not isinstance(values, dict):
        return None
    for field in spec.answer_fields:
        if field.expected:
            if (contract := numeric_field_contract(task, field)) is None:
                return None
            values[field.name] = contract[1]
    return json.dumps(values, ensure_ascii=False)
