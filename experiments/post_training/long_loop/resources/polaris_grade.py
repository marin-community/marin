# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade final assistant text without Polaris's lossy expression normalization."""

import json
import re
from decimal import Decimal
from itertools import permutations
from pathlib import Path
from typing import NamedTuple

from polaris_answer_extract import BOXED, collapse_whitespace, extract_boxed, last_line, strip_math_delimiters
from polaris_final_text import final_answer_text
from verifyit.grade import InvalidTask
from verifyit.modes.grade_math import grade_math_candidate
from verifyit.spec import MathSpec

FINAL_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z]|\\\[|\\boxed\{|\$\$|\*\*)")
FINAL_CLAIM = re.compile(
    r"\b(?:is(?: equal to)?|are|equals|must (?:be|equal)|measures|we (?:get|obtain)|"
    r"has (?:a )?(?:length|radius|area|volume|height|width|diameter|measure)(?: of)?)\s+",
    re.IGNORECASE,
)
OPENING_ANSWER = re.compile(r"^(?:the\s+.+?\s+(?:is|equals)\s+|answer:\s*)", re.IGNORECASE)
FINAL_EXPRESSION = re.compile(r"^(?:[+\-\d.(√]|\\(?:frac|dfrac|sqrt|boxed)\b|\\\(|\\\[|\$|[A-Za-z]\s*[=^])")
NEGATION = re.compile(r"\b(?:not|never|incorrect|wrong|false)\b", re.IGNORECASE)
ALTERNATIVE = re.compile(r"\b(?:or|either)\b", re.IGNORECASE)
ALTERNATIVE_CLAIM = re.compile(r"\b(?:or|either)\s+(?:the\s+)?(?:final\s+)?(?:answer|result)\b", re.IGNORECASE)
PENDING_ALTERNATIVE = re.compile(r"\b(?:or|either)\s*$", re.IGNORECASE)
CONDITION = re.compile(r"\b(?:if|unless|assuming|provided that|depending on|except)\b", re.IGNORECASE)
CONDITIONAL_PREFIX = re.compile(r"^(.+?)(?:,\s*|\s+then\s+)(\S.*)$", re.IGNORECASE)
PROCEDURAL_CONDITION = re.compile(
    r"(?:if we (?:put everything together|substitute back|simplify)|unless I (?:have )?made an error)",
    re.IGNORECASE,
)
CASE_ALTERNATIVE = re.compile(r"\b(?:otherwise|alternatively|else)\b", re.IGNORECASE)
INCOMPLETE_CONDITION = re.compile(r"\b(?:if|unless|assuming|that|the|a|an|we|and|or)\s*$", re.IGNORECASE)
UNITS = frozenset({"mm", "cm", "m", "km", "mg", "g", "kg", "s", "min", "h", "mile", "points", "ft", "in", "yd"})
UNIT_ALIASES = {
    "millimeter": "mm",
    "millimetre": "mm",
    "centimeter": "cm",
    "centimetre": "cm",
    "meter": "m",
    "metre": "m",
    "kilometer": "km",
    "kilometre": "km",
    "milligram": "mg",
    "gram": "g",
    "kilogram": "kg",
    "sec": "s",
    "second": "s",
    "minute": "min",
    "hr": "h",
    "hour": "h",
    "foot": "ft",
    "feet": "ft",
    "inch": "in",
    "inches": "in",
    "yard": "yd",
    "miles": "mile",
    "unit": "units",
    "point": "points",
}
UNIT_EXPONENT = r"(?:\^(?:[23]|\{[23]\})|[²³])"
INCH_SYMBOL = re.compile(
    rf"\b(?:square|cubic)\s+in\b|\bin{UNIT_EXPONENT}|\d\s+in\.|\\(?:text|mathrm)\{{\s*in\s*\}}",
    re.IGNORECASE,
)
MEASUREMENT_REQUEST = re.compile(r"\b(?:in|how many)\s+(square|cubic)\s+([a-z]+)", re.IGNORECASE)
QUANTITY = re.compile(r"(.+?)\s+([a-z]+)(?:\s+(?:long|wide|high|tall|deep))?", re.IGNORECASE)
COUNT_NOUN = re.compile(r"(.+?)\s+([a-z]+(?: [a-z]+){0,4})", re.IGNORECASE)
COUNT_TOTAL = re.compile(r"\s+(?:in total|in all|altogether|overall)$", re.IGNORECASE)
COUNT_QUESTION = r"(?:how many|(?:find|compute|determine|give|what is)\s+the number of)"
RATIO_TAIL = re.compile(
    r"(.+?)\s+times the (?:radius|diameter|length|height|width|area|volume)(?: of .+)?", re.IGNORECASE
)
RATIO_QUESTION = re.compile(
    r"\b(?:ratio|scale|how many times|how much (?:larger|smaller)|compared to|relative to)\b", re.IGNORECASE
)
CLOCK = re.compile(r"([01]?\d|2[0-3])\s*:\s*([0-5]\d)")
CLOCK_QUESTION = re.compile(r"\b(?:time|clock|hour|when|(?:depart|arriv|leav)\w*|set out)\b", re.IGNORECASE)
CLOCK_CLAIM = re.compile(r"\b(?:sets? out|leaves?|departs?|arrives?|starts?|finishes?) at\s+(.+)", re.IGNORECASE)
LENGTH_UNITS = frozenset({"mm", "cm", "m", "km", "ft", "in", "yd", "mile", "units"})
POWER_UNIT = re.compile(
    r"(?P<value>.+?)(?:\s*\\(?:text|mathrm)\{\s*(?P<latex>[a-z]+)\s*\}|\s+(?P<bare>[a-z]+))"
    rf"\s*(?P<exponent>{UNIT_EXPONENT})"
)
WRITTEN_DIMENSION = re.compile(r"(.+?)\s+(square|cubic)\s+([a-z]+)", re.IGNORECASE)
DIMENSIONS = {"square": 2, "cubic": 3, "²": 2, "³": 3}
MIDNIGHT_UNIT = r"\bseconds? after midnight"
AFTER_MIDNIGHT = re.compile(rf"{MIDNIGHT_UNIT}\b", re.IGNORECASE)
MIDNIGHT_OFFSET = re.compile(rf"(.+?)\s+{MIDNIGHT_UNIT}", re.IGNORECASE)
UNICODE_ROOT = re.compile(r"√([0-9]+(?:\.[0-9]+)?)(?![\w.])")
DEGREES = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:°|\^\s*(?:\\circ|\{\s*\\circ\s*\}))$")
DEGREES_AS_RADIANS = r"\\frac{\1\\pi}{180}"
DOLLAR_AMOUNT = re.compile(r"\\\$\s*(?:\d{1,3}(?:,(?:\\!)?\d{3})+|\d+)(?:\.\d+)?")
APPROXIMATE_DOLLAR_ASSIGNMENT = re.compile(rf"([A-Za-z])\s*(?:\\approx|≈)\s*({DOLLAR_AMOUNT.pattern})")
LEADING_PRODUCT = re.compile(r"^([+-]?\d+(?:\.\d+)?)(?=\()")
BULLET = re.compile(r"^[-*•]\s+")
PART = re.compile(r"^(?:part\s+)?\(([1-9]\d*|[ab])\)(?:\s*:\s*|\s+)", re.IGNORECASE)
PART_ORDERS = (("1", "2"), ("a", "b"))
PART_SEPARATOR = re.compile(r"(?<!\\);")
REQUESTED_PART = re.compile(
    r"\b(?:answer(?:\s+to)?|solve|complete)\s+(?:only\s+)?part\s+\(?([1-9]\d*|[ab])\b", re.IGNORECASE
)
REQUESTED_ORDER = re.compile(
    r"\b(?:find|determine|give|what is|which is)\s+(?:the\s+)?"
    r"(?:(?P<higher>larger|greater|largest|greatest|maximum)|smaller|smallest|least|minimum)"
    r"\s+(?:possible\s+)?(?:value|root|solution|integer|number)\b",
    re.IGNORECASE,
)
REQUESTED_MULTIPLE = re.compile(r"\b(?:answer|find|give|list|determine)\s+(?:all|both|the two)\b", re.IGNORECASE)
NUMBER_PAIR = re.compile(r"(.+?)\s+and\s+(.+)", re.IGNORECASE)
ORDERED_DECIMAL = re.compile(r"[+-]?\d+(?:\.\d+)?")
NAMED_GROUP = r"[a-z]+ of (?:model|type|class) [a-z0-9]+"
NAMED_COUNT = re.compile(rf"(\d+)\s+({NAMED_GROUP})", re.IGNORECASE)
COUNT_REQUEST = re.compile(rf"\b{COUNT_QUESTION}\s+({NAMED_GROUP})\b([^?.]*)", re.IGNORECASE)
CONCLUSION = re.compile(r"^(?:therefore|thus|hence|so)(?:,\s*|\s+)", re.IGNORECASE)
ANSWER_PREFIX = re.compile(
    r"^(?:\*\*)?(?:the )?(?:final )?(?:answer|result|value)(?:\s*:\s*|\s+is\s+)(?:\*\*\s+)?", re.IGNORECASE
)
DISPLAY_ANSWER_PREFIX = re.compile(
    r"^\\text\{\s*(?:the\s+)?(?:final\s+)?(?:answer|result|value)(?:\s+is\b|\s*:)\s*\}\s*" r"(?:(?:\\qquad|\\quad)\s*)?",
    re.IGNORECASE,
)
EXTREMUM = re.compile(r"^((?:local )?(minimum|maximum) value)\s*:\s*(.+)$", re.IGNORECASE)
EXTREMUM_LOCATION = re.compile(r"(\\\(.*?\\\)|\$[^$]+\$)\s+at\s+(.+)", re.IGNORECASE)
LOCATION_REQUEST = re.compile(r"\b(?:where (?:is|are|does|do|will)|at what|locations?|coordinates?)\b", re.IGNORECASE)
VARIABLE_ASSIGNMENT = re.compile(r"([A-Za-z])\s*=\s*([^=]+)")
BARE_VARIABLE_QUESTION = re.compile(
    r"\b(?:find|compute|determine|solve for)\s+([A-Za-z])(?=\s*(?:[?.!,]|$))", re.IGNORECASE
)
PROOF_END = re.compile(r"(?:This completes the proof\.|,\s*which completes the proof\.?|Q\.E\.D\.)\s*$", re.IGNORECASE)
DISPLAY = re.compile(r"\\\[(?:(?!\\[\[\]]).)*\\\]|\$\$(?:\\.|[^\\$])*\$\$", re.DOTALL)
DISPLAY_DELIMITER = re.compile(r"\\[\[\]]|\$\$")
INLINE_MATH = re.compile(r"\\\((?:\\[^()]|[^\\$])+\\\)|(?<!\\)\$(?!\$)(?:\\.|[^\\$])+\$(?!\$)")
PRESENTATION_DELIMITER = re.compile(r"(?<!\\)\$|\*\*|\\[()\[\]]")
BOX_SUFFIX = re.compile(r"\s*(?:\\[)\]]|\$\$?)?\s*\.?\s*")
BOX_CONDITION = re.compile(rf"(\s*(?:\\[)\]]|\$\$?)?(?:\*\*)?)\s*,?\s*({CONDITION.pattern}\s+\S.*)", re.IGNORECASE)
INCOMPLETE_EXPRESSION = re.compile(r"(?:\.\.|[=+\-*/^<>]|\\(?:cdot|times))$")
EXPLANATION = re.compile(r"\*{0,2}(?:justification|explanation|proof)\*{0,2}:\s*", re.IGNORECASE)
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+(?:\.\d+)?)?")
RESTATEMENT = re.compile(rf"({INLINE_MATH.pattern})\s+\(i\.e\.,\s*({NUMBER.pattern})\)", re.IGNORECASE)
ANSWER_UPDATE = re.compile(
    r"\b(?:answer|result|maximum|minimum)(?:\s+(?:count|value|number))?\s+(?:is|equals)\s+",
    re.IGNORECASE,
)
SIGNED_CHANGE = re.compile(
    r"\b(?P<direction>decrease|increase)(?:s|d)?\s+by\s+"
    r"(?P<number>[+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s+points?)?[.!]?\s*$",
    re.IGNORECASE,
)
FIND_VARIABLE = re.compile(r"\bfind\s+(?:\\\(\s*|\$\s*)([A-Za-z])\s*(?:\\\)|\$)", re.IGNORECASE)
ASSIGNMENTS = re.compile(r"\s*[A-Za-z]\s*=\s*[^,;\n]+(?:[,;]\s*[A-Za-z]\s*=\s*[^,;\n]+)*\s*")
CHOICE_LABEL = re.compile(r"\\textbf\{\s*\(([A-Z])\)\s*\}\s*")
CHOICE_PADDING = re.compile(r"(?:\\qquad|\\quad|\\[ ,;:!]|\$|~|\s)+$")
CHOICE_PREFIX = re.compile(r"^(?:~|\\[ ,;:!]|\\(?=[+\-\d])|\s)+")
CHOICE_ANSWER = re.compile(r"\(([A-Z])\)\s*")
DIGIT_PUZZLE = re.compile(
    r"Let (?P<left>[A-Z]{2}), multiplied by (?P<factor>[A-Z]), equal (?P<product>[A-Z]{2})\. "
    r"If (?P=product) is subtracted from (?P<minuend>[A-Z]{2}), the result is (?P<difference>[A-Z]{2})\. "
    r"Each letter represents a distinct digit \(1, 2, 3, 4, 5, 6, 7, 8, or 9\)\. "
    r"The digit 0 does not appear in the problem\."
)
DIGIT_WORDS = ("left", "factor", "product", "minuend", "difference")
DIGIT_ASSIGNMENTS = re.compile(r"[A-Z]\s*=\s*\d(?:\s*[,;\n]\s*[A-Z]\s*=\s*\d)*")
DIGIT_DIFFERENCE = re.compile(r"(\d{2})\s*-\s*(\d{2})\s*=\s*(\d{2})")


class Box(NamedTuple):
    content: str
    start: int
    end: int


class Measurement(NamedTuple):
    value: str
    unit: str
    power: int


def digit_assignment_reward(answer: str, problem: str) -> float | None:
    """Check complete digit constraints; return None for other prompt grammars."""
    plain_problem = problem.replace("$", "").replace(r"\(", "").replace(r"\)", "")
    puzzle = DIGIT_PUZZLE.fullmatch(" ".join(plain_problem.split()))
    if puzzle is None:
        return None
    letters = set("".join(puzzle[word] for word in DIGIT_WORDS))
    if len(letters) != 9:
        return None
    final = strip_math_delimiters(final_answer_text(answer).strip().removesuffix(".")).replace("\N{MINUS SIGN}", "-")
    if DIGIT_ASSIGNMENTS.fullmatch(final):
        pairs = re.findall(r"([A-Z])\s*=\s*(\d)", final)
        bindings = {letter: int(digit) for letter, digit in pairs}
        if len(pairs) != 9 or len(bindings) != 9 or set(bindings) != letters:
            return 0.0
    elif equation := DIGIT_DIFFERENCE.fullmatch(final):
        bindings = {
            letter: int(digit)
            for word, number in zip(("minuend", "product", "difference"), equation.groups(), strict=True)
            for letter, digit in zip(puzzle[word], number, strict=True)
        }
    else:
        return 0.0
    if len(set(bindings.values())) != len(bindings) or not set(bindings.values()) <= set(range(1, 10)):
        return 0.0
    missing = sorted(letters - set(bindings))
    remaining = sorted(set(range(1, 10)) - set(bindings.values()))
    solutions = 0
    # The subtraction form binds six digits, so at most six completions are checked.
    for digits in permutations(remaining):
        assignment = bindings | dict(zip(missing, digits, strict=True))
        values = {word: int("".join(str(assignment[letter]) for letter in puzzle[word])) for word in DIGIT_WORDS}
        if (
            values["left"] * values["factor"] == values["product"]
            and values["minuend"] - values["product"] == values["difference"]
        ):
            solutions += 1
    return float(solutions == 1)


def choice_values(problem: str) -> dict[str, str]:
    """Read the explicitly labelled choices without consulting the answer key."""
    labels = list(CHOICE_LABEL.finditer(problem))
    result = {}
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(problem)
        if label[1] in result:
            raise InvalidTask("Polaris question repeats a choice label")
        result[label[1]] = choice_content(problem[label.end() : end])
    return result


def choice_content(value: str) -> str:
    return CHOICE_PREFIX.sub("", CHOICE_PADDING.sub("", value)).replace("{-}", "-")


def normalize_notation(text: str) -> str:
    """Normalize degree marks, dollar amounts, radicals and implicit products."""
    if DOLLAR_AMOUNT.fullmatch(text):
        return text.removeprefix(r"\$").replace(r"\!", "").replace(",", "").strip()
    text = text.replace("π", r"\pi")
    text = DEGREES.sub(r"\1", text)
    text = UNICODE_ROOT.sub(r"\\sqrt{\1}", text)
    return LEADING_PRODUCT.sub(r"\1\\cdot", text)


def canonical_unit(unit: str) -> str:
    unit = unit.lower()
    singular = unit.removesuffix("s")
    if unit in UNITS or unit == "units":
        return unit
    return UNIT_ALIASES.get(unit, UNIT_ALIASES.get(singular, unit))


def question_units(problem: str) -> set[str]:
    units = {canonical_unit(word) for word in re.findall(r"\b[a-z]+\b", problem.lower()) if word != "in"} & UNITS
    if INCH_SYMBOL.search(problem):
        units.add("in")
    return units


def measurement(text: str) -> Measurement | None:
    """Read a quantity with an explicit square or cubic unit annotation."""
    if written := WRITTEN_DIMENSION.fullmatch(text):
        value, dimension, unit = written.groups()
        unit = canonical_unit(unit)
        power = DIMENSIONS[dimension.lower()]
    elif symbolic := POWER_UNIT.fullmatch(text):
        value = symbolic["value"]
        unit = symbolic["latex"] or symbolic["bare"]
        unit = canonical_unit(unit)
        if not symbolic["latex"] and unit not in LENGTH_UNITS:
            return None
        exponent = symbolic["exponent"]
        power = int(exponent.strip("^{}")) if exponent.startswith("^") else DIMENSIONS[exponent]
    else:
        return None
    value = presentation_text(value)
    if value and not PRESENTATION_DELIMITER.search(value):
        return Measurement(value, unit, power)
    return None


def measurement_matches(actual: Measurement, expected: Measurement | None, problem: str) -> bool:
    if expected:
        return actual.unit == expected.unit and actual.power == expected.power
    if actual.unit not in LENGTH_UNITS:
        return False
    requested_units = {
        (DIMENSIONS[dimension.lower()], canonical_unit(unit)) for dimension, unit in MEASUREMENT_REQUEST.findall(problem)
    }
    if requested_units:
        return requested_units == {(actual.power, actual.unit)}
    objective = "area" if actual.power == 2 else "volume"
    if not re.search(rf"\b{objective}\b", problem, re.IGNORECASE):
        return False
    units = LENGTH_UNITS.intersection(question_units(problem))
    return actual.unit == "units" or not units or units == {actual.unit}


def clock_reward(candidate: str, reference: str, problem: str) -> float | None:
    """Compare clock readings for time questions, or defer other claims."""
    if not (
        (expected_clock := CLOCK.fullmatch(reference))
        and CLOCK_QUESTION.search(problem)
        and not RATIO_QUESTION.search(problem)
    ):
        return None
    actual_clock = CLOCK.fullmatch(candidate)
    return float(
        actual_clock is not None and tuple(map(int, actual_clock.groups())) == tuple(map(int, expected_clock.groups()))
    )


def answer_reward(candidate: str, reference: str, problem: str = "") -> float:
    """Compare complete answers, including restatements and explicit dimensions."""
    reference = presentation_text(reference)
    if restatement := RESTATEMENT.fullmatch(candidate):
        return min(answer_reward(presentation_text(value), reference, problem) for value in restatement.groups())
    clock = clock_reward(candidate, reference, problem)
    if clock is not None:
        return clock
    expected_measurement = measurement(reference)
    actual_measurement = measurement(candidate)
    if actual_measurement:
        if not measurement_matches(actual_measurement, expected_measurement, problem):
            return 0.0
        candidate = actual_measurement.value
    if expected_measurement:
        reference = expected_measurement.value
    return expression_reward(candidate, reference)


def expression_reward(candidate: str, reference: str) -> float:
    if reference.isalpha() and len(reference) > 1:
        return float(literal_claim_matches(candidate, reference))
    expected = normalize_notation(reference)
    actual = normalize_notation(candidate)
    reward = grade_math_candidate(MathSpec(expected=expected), actual).reward
    if reward:
        return reward
    if r"\pi" in actual and DEGREES.fullmatch(reference):
        expected = DEGREES.sub(DEGREES_AS_RADIANS, reference)
    elif r"\pi" in expected and DEGREES.fullmatch(candidate):
        actual = DEGREES.sub(DEGREES_AS_RADIANS, candidate)
    else:
        return 0.0
    return grade_math_candidate(MathSpec(expected=expected), actual).reward


def math_reference(reference: str, choices: dict[str, str], problem: str) -> tuple[str, str | None]:
    """Read the reference value and its choice label, checking the declared choice."""
    if BOXED in reference:
        boxed = extract_boxed(reference)
        if boxed is None:
            raise InvalidTask("Polaris reference contains an incomplete box")
        reference = boxed
    label = CHOICE_LABEL.match(reference)
    if label is None:
        return reference, None
    value = choice_content(reference[label.end() :])
    if label[1] not in choices:
        raise InvalidTask("Polaris reference names an undeclared choice")
    choice = choices[label[1]]
    if not choice or (value and value != choice and answer_reward(value, choice, problem) != 1.0):
        raise InvalidTask("Polaris reference label and choice content disagree")
    return value or choice, label[1]


def submitted_choice_label(text: str) -> re.Match[str] | None:
    return CHOICE_ANSWER.match(text) or CHOICE_LABEL.match(text)


def choice_candidate(candidate: str, reference: str, label: str | None, choices: dict[str, str]) -> str | None:
    """Resolve a submitted label, returning None if it conflicts with the key."""
    if label is None:
        return choices.get(candidate, candidate)
    text = presentation_text(candidate)
    labelled = submitted_choice_label(text)
    submitted = labelled[1] if labelled else text
    if labelled is None and submitted not in choices:
        return candidate
    if submitted != label:
        return None
    return (choice_content(text[labelled.end() :]) if labelled else "") or reference


def last_box(text: str) -> Box | None:
    """Read the final box, returning None when it is absent or unterminated."""
    boxed = extract_boxed(text)
    if boxed is None:
        return None
    start = text.rfind(BOXED)
    body = start + len(BOXED)
    closing = re.match(rf"\s*{re.escape(boxed)}\s*\}}", text[body:])
    assert closing is not None
    return Box(boxed, start, body + closing.end())


def flattened_math(final: str) -> str | None:
    """Keep multiline displays and the last box intact during line selection."""
    if DISPLAY_DELIMITER.search(DISPLAY.sub("", final)):
        return None
    final = DISPLAY.sub(lambda display: " ".join(display[0].splitlines()), final)
    box_start = final.rfind(BOXED)
    if box_start >= 0 and "\n" in final[box_start:]:
        box = last_box(final)
        if box is None:
            return None
        final = final[: box.start] + " ".join(final[box.start : box.end].splitlines()) + final[box.end :]
    return final


def requested_assignment(final: str, problem: str) -> str:
    if not ASSIGNMENTS.fullmatch(final):
        return final
    targets = list(FIND_VARIABLE.finditer(problem))
    if not targets:
        return final
    pairs = re.findall(r"([A-Za-z])\s*=\s*([^,;\n]+)", final)
    assignments = dict(pairs)
    return assignments.get(targets[-1][1], "") if len(assignments) == len(pairs) else ""


def final_candidate(final: str, problem: str) -> str | None:
    """Read one final claim without consulting the reference."""
    final = requested_assignment(final, problem)
    final = flattened_math(PROOF_END.sub("", final).strip())
    if not final:
        return None
    line = last_line(final)
    if not line:
        return None
    previous = last_line(final.rpartition("\n")[0])
    if previous and PENDING_ALTERNATIVE.search(previous):
        return None
    if previous and BOXED in previous and CONDITION.match(line):
        line = f"{previous.removesuffix('.')} {line}"
    sentence = FINAL_SENTENCE.split(line)[-1]
    leading, separator, explanation = final.partition("\n\n")
    if separator and NUMBER.fullmatch(strip_math_delimiters(leading)) and EXPLANATION.match(explanation):
        updates = [value for value in FINAL_SENTENCE.split(line) if ANSWER_UPDATE.search(value)]
        sentence = updates[-1] if updates else leading
    # A direct opening answer may be followed by a proof containing other numbers.
    # Select its claim before mathematical comparison; the reference never chooses it.
    opening_sentences = FINAL_SENTENCE.split(final.splitlines()[0])
    opening_answers = [value for value in opening_sentences if OPENING_ANSWER.match(value)]
    if (
        opening_answers
        and not FINAL_EXPRESSION.match(presentation_text(strip_claim_prefixes(line, problem)))
        and not ANSWER_PREFIX.match(presentation_text(strip_claim_prefixes(sentence, problem)))
        and not CONCLUSION.match(sentence)
    ):
        sentence = opening_answers[-1]
    return claim_value(sentence, problem)


def claim_value(sentence: str, problem: str) -> str | None:
    """Remove presentation and claim framing before checking the complete value."""
    sentence = presentation_text(strip_claim_prefixes(presentation_text(sentence), problem))
    sentence = DISPLAY_ANSWER_PREFIX.sub("", sentence)
    sentence = unconditional_claim(sentence)
    if not sentence or NEGATION.search(sentence) or CASE_ALTERNATIVE.search(sentence):
        return None
    frames = list(FINAL_CLAIM.finditer(sentence))
    frame = ANSWER_PREFIX.match(sentence) or (frames[-1] if frames else None)
    candidate = sentence[frame.end() :] if frame else sentence
    if ALTERNATIVE.search(candidate) or candidate.count(BOXED) > 1 or ALTERNATIVE_CLAIM.search(sentence):
        return None
    if frame and BOXED in sentence[: frame.start()] and ALTERNATIVE.search(sentence[: frame.start()]):
        return None
    return prose_claim_value(candidate, sentence, problem) or formatted_value(candidate, problem)


def prose_claim_value(candidate: str, sentence: str, problem: str) -> str | None:
    if clock := CLOCK_CLAIM.search(candidate):
        value = presentation_text(clock[1])
        if CLOCK.fullmatch(value):
            return value
    change = SIGNED_CHANGE.search(sentence)
    if change and re.search(r"\bchange\b", problem, re.IGNORECASE):
        number = change["number"]
        return f"-({number})" if change["direction"].lower().startswith("decrease") else number
    return None


def unconditional_claim(sentence: str) -> str | None:
    """Keep boxed values and answers framed by routine calculation commentary."""
    if CONDITION.match(sentence):
        prefix = CONDITIONAL_PREFIX.fullmatch(sentence)
        if prefix is None:
            return None
        condition, claim = prefix.groups()
        if not complete_condition(condition) or ANSWER_UPDATE.search(condition):
            return None
        if BOXED not in claim and not PROCEDURAL_CONDITION.fullmatch(condition):
            return None
        sentence = claim
    if BOXED in sentence and (box := last_box(sentence)):
        if suffix := BOX_CONDITION.fullmatch(sentence[box.end :]):
            condition = suffix[2]
            if (
                not complete_condition(condition)
                or ALTERNATIVE.search(INLINE_MATH.sub("", condition))
                or ANSWER_UPDATE.search(condition)
            ):
                return None
            sentence = sentence[: box.end] + suffix[1]
    return sentence


def complete_condition(condition: str) -> bool:
    return not (
        BOXED in condition
        or CASE_ALTERNATIVE.search(condition)
        or INCOMPLETE_CONDITION.search(condition)
        or INCOMPLETE_EXPRESSION.search(condition)
        or PRESENTATION_DELIMITER.search(INLINE_MATH.sub("", condition))
        or any(INCOMPLETE_EXPRESSION.search(presentation_text(span[0])) for span in INLINE_MATH.finditer(condition))
    )


def formatted_value(candidate: str, problem: str) -> str | None:
    """Read a complete formatted value or a standalone choice label."""
    candidate = presentation_text(CONCLUSION.sub("", presentation_text(candidate)))
    label = submitted_choice_label(candidate)
    if label:
        value = candidate[label.end() :]
        if not value:
            return f"({label[1]})"
        candidate = presentation_text(value)
    value = complete_value(candidate, problem)
    if value is not None and label:
        return f"({label[1]}) {value}"
    return value


def complete_value(candidate: str, problem: str) -> str | None:
    """Normalize the whole value and reject incomplete math."""
    if BOXED in candidate:
        box = last_box(candidate)
        if box is None or not BOX_SUFFIX.fullmatch(candidate[box.end :]):
            return None
        candidate = box.content
    candidate = re.sub(r"^(?:exactly|precisely)\s+|^as follows:\s*", "", candidate, flags=re.IGNORECASE)
    if candidate.startswith("- "):
        magnitude = presentation_text(candidate[2:])
        if NUMBER.fullmatch(magnitude):
            candidate = f"-({magnitude})"
    candidate = extremum_value(presentation_text(candidate), problem)
    if not measurement(candidate):
        candidate = requested_named_count(candidate, problem) or normalize_quantity(candidate, problem)
    if not candidate or INCOMPLETE_EXPRESSION.search(candidate):
        return None
    if PRESENTATION_DELIMITER.search(candidate) and not (RESTATEMENT.fullmatch(candidate) or measurement(candidate)):
        selected = requested_number(candidate, problem)
        return selected if selected and selected != candidate else None
    return candidate


def measured_quantity(candidate: str, problem: str) -> str | None:
    """Read a unit-bearing value. Return empty text on mismatch or None for other formats."""
    if (offset := MIDNIGHT_OFFSET.fullmatch(candidate)) and AFTER_MIDNIGHT.search(problem):
        value = presentation_text(offset[1])
        return value if NUMBER.fullmatch(value) else ""
    quantity = QUANTITY.fullmatch(candidate)
    if quantity:
        formatted, unit = quantity.groups()
        value = presentation_text(formatted)
        if NUMBER.fullmatch(value) or INLINE_MATH.fullmatch(formatted):
            unit = canonical_unit(unit)
            if unit in UNITS:
                return value if question_units(problem) == {unit} else ""
    return None


def normalize_quantity(candidate: str, problem: str) -> str:
    quantity = measured_quantity(candidate, problem)
    if quantity is not None:
        return quantity
    if (ratio := RATIO_TAIL.fullmatch(candidate)) and RATIO_QUESTION.search(problem) and not CONDITION.search(candidate):
        if INLINE_MATH.fullmatch(ratio[1]) or NUMBER.fullmatch(ratio[1]):
            return presentation_text(ratio[1])
    if count := COUNT_NOUN.fullmatch(COUNT_TOTAL.sub("", candidate)):
        value, noun = count.groups()
        if NUMBER.fullmatch(value) or INLINE_MATH.fullmatch(value):
            if noun.lower() == "ways" or re.search(rf"\b{COUNT_QUESTION}\s+{re.escape(noun)}\b", problem, re.IGNORECASE):
                return presentation_text(value)
        if " " not in noun and NUMBER.fullmatch(presentation_text(value)):
            return ""
    return candidate


def presentation_text(text: str) -> str:
    text = text.strip()
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    if DISPLAY.fullmatch(text):
        return presentation_text(text[2:-2])
    if INLINE_MATH.fullmatch(text):
        fence = 2 if text.startswith(r"\(") else 1
        return presentation_text(text[fence:-fence])
    if text.startswith("**") and text.endswith("**") and text.count("**") == 2:
        return presentation_text(text[2:-2])
    return text


def strip_claim_prefixes(line: str, problem: str) -> str:
    unbulleted = BULLET.sub("", line)
    # A leading hyphen can be a minus sign on a bare mathematical expression.
    if (
        not line.startswith("-")
        or unbulleted.startswith("**")
        or any(prefix.match(unbulleted) for prefix in (CONCLUSION, ANSWER_PREFIX, EXTREMUM, PART))
    ):
        line = unbulleted
    part = PART.match(line)
    # A numeric prefix followed by bare math can be an implicit product.
    if part and (part[1].isdigit() or not CHOICE_LABEL.search(problem)):
        value = line[part.end() :]
        if (
            part[0].rstrip().endswith(":")
            or line.lower().startswith("part ")
            or value.startswith((r"\(", r"\[", "$", "**"))
            or ANSWER_PREFIX.match(value)
            or CONCLUSION.match(value)
        ):
            line = value
    return CONCLUSION.sub("", line)


def extremum_value(claim: str, problem: str) -> str:
    """Separate a requested extremum value from a supplementary location."""
    extremum = EXTREMUM.fullmatch(claim)
    if extremum is None:
        return claim
    _, objective, value = extremum.groups()
    objectives = set(re.findall(r"\b(?:minimum|maximum)\b", problem.lower()))
    if objectives != {objective.lower()}:
        return ""
    if claim.lower().startswith("local ") and re.search(r"\b(?:global|absolute)\b", problem, re.IGNORECASE):
        return ""
    location = EXTREMUM_LOCATION.fullmatch(value)
    if location:
        if LOCATION_REQUEST.search(problem):
            return ""
        position = VARIABLE_ASSIGNMENT.fullmatch(strip_math_delimiters(location[2]))
        if not position or not NUMBER.fullmatch(position[2]):
            return ""
        value = location[1]
    return presentation_text(value)


def assignment_value(candidate: str, reference: str, problem: str) -> str:
    """Read a requested variable assignment or an approximate dollar amount."""
    assignment = VARIABLE_ASSIGNMENT.fullmatch(candidate)
    target = FIND_VARIABLE.search(problem) or BARE_VARIABLE_QUESTION.search(problem)
    if DOLLAR_AMOUNT.fullmatch(reference) and (amount := APPROXIMATE_DOLLAR_ASSIGNMENT.fullmatch(candidate)):
        return amount[2] if target is None or amount[1] == target[1] else ""
    if assignment and target and "=" not in reference:
        return presentation_text(assignment[2]) if assignment[1] == target[1] else ""
    return candidate


def literal_claim_matches(candidate: str, reference: str) -> bool:
    expected = normalize_notation(presentation_text(reference))
    actual = normalize_notation(candidate)
    if expected.isalpha() and len(expected) > 1:
        return actual.casefold() == expected.casefold()
    return bool(actual) and collapse_whitespace(actual) == collapse_whitespace(expected)


def trailing_structured_lines(lines: list[str]) -> list[str]:
    index = len(lines)
    while index and (BULLET.match(lines[index - 1]) or PART.match(lines[index - 1])):
        index -= 1
    return lines[index:]


def requested_named_count(value: str, problem: str) -> str | None:
    """Read a named count only when the question singles out that group."""
    items = value.split(",")
    if len(items) != 2 or REQUESTED_MULTIPLE.search(problem):
        return None
    counts = [NAMED_COUNT.fullmatch(item.strip()) for item in items]
    requests = COUNT_REQUEST.findall(problem)
    if not all(counts) or len(requests) != 1:
        return None
    group, remainder = requests[0]
    if re.search(r"\b(?:and|or|both)\b", remainder, re.IGNORECASE):
        return None
    values = [count[1] for count in counts if count and count[2].casefold() == group.casefold()]
    return values[0] if len(values) == 1 else None


def part_label(line: str) -> re.Match[str] | None:
    return PART.match(BULLET.sub("", line))


def requested_part_text(lines: list[str], problem: str) -> str | None:
    """Read the requested part or named count. Return empty text for missing or repeated parts."""
    requests = {part.lower() for part in REQUESTED_PART.findall(problem)}
    if len(requests) > 1 or REQUESTED_MULTIPLE.search(problem):
        return None
    labelled = [part_label(line) for line in lines]
    if not labelled or not all(labelled):
        return None
    if not requests:
        counts = [
            count
            for part in labelled
            if part and (count := requested_named_count(presentation_text(part.string[part.end() :]), problem))
        ]
        return counts[0] if len(counts) == 1 else None
    values = [part.string[part.end() :] for part in labelled if part and part[1].lower() in requests]
    return values[0] if len(values) == 1 else ""


def requested_number(candidate: str, problem: str) -> str:
    """Read the requested number in a pair. Leave other claims intact and reject ties with empty text."""
    if not (pair := NUMBER_PAIR.fullmatch(candidate)) or REQUESTED_MULTIPLE.search(problem):
        return candidate
    values = [presentation_text(value) for value in pair.groups()]
    if not all(ORDERED_DECIMAL.fullmatch(value) for value in values):
        return candidate
    requests = list(REQUESTED_ORDER.finditer(problem))
    if len(requests) != 1:
        return candidate
    values.sort(key=Decimal)
    if Decimal(values[0]) == Decimal(values[1]):
        return ""
    return values[-1] if requests[0]["higher"] else values[0]


def structured_answer_reward(lines: list[str], reference: str, problem: str) -> float | None:
    """Score ordered parts and reject ambiguous lists. Defer single claims with None."""
    if len(lines) < 2:
        return None
    lines_without_bullets = [BULLET.sub("", line) for line in lines]
    parts = [part_label(line) for line in lines]
    if not all(part or BULLET.match(line) for line, part in zip(lines, parts, strict=True)):
        return None
    expected = PART_SEPARATOR.split(reference)
    if len(expected) == 1:
        values = [line.removesuffix(".").rstrip() for line in lines_without_bullets]
        if any(parts) or all(
            NUMBER.fullmatch(line) or line.isalpha() or presentation_text(line) != line or line.startswith(BOXED)
            for line in values
        ):
            return answer_reward("", reference)
        return None
    labels = tuple(part[1].lower() if part else "" for part in parts)
    if labels not in PART_ORDERS or len(expected) != len(labels):
        return 0.0
    for value in expected:
        answer_reward("", presentation_text(value))
    return float(
        all(
            literal_claim_matches(claim_value(PART.sub("", line), problem) or "", value)
            for line, value in zip(lines_without_bullets, expected, strict=True)
        )
    )


def score(answer: str, contract: dict[str, str]) -> float:
    problem = contract["problem"]
    constraint_reward = digit_assignment_reward(answer, problem)
    if constraint_reward is not None:
        return constraint_reward
    try:
        return score_final_answer(final_answer_text(answer), problem, contract["answer"])
    except InvalidTask:
        # An invalid contract for a labelled choice task earns zero without masking the rollout group.
        if CHOICE_LABEL.search(contract["answer"]):
            return 0.0
        raise


def score_final_answer(final: str, problem: str, key: str) -> float:
    choices = choice_values(problem)
    reference, label = math_reference(key, choices, problem)
    lines = [line.strip() for line in final.splitlines() if line.strip()]
    structured_lines = trailing_structured_lines(lines)
    if label is None and not PART_SEPARATOR.search(reference):
        part = requested_part_text(structured_lines, problem)
        if part is not None:
            final = part
            lines = [part]
            structured_lines = []
        elif len(structured_lines) == 1 and REQUESTED_MULTIPLE.search(problem):
            if part_label(structured_lines[0]):
                return answer_reward("", reference)
    structured_reward = structured_answer_reward(structured_lines, reference, problem)
    if structured_reward is not None:
        return structured_reward
    if len(lines) > 1 and all(NUMBER.fullmatch(presentation_text(line)) for line in lines):
        return answer_reward("", reference)
    candidate = choice_candidate(final_candidate(final, problem) or "", reference, label, choices)
    if candidate is None:
        return answer_reward("", reference)
    candidate = assignment_value(candidate, reference, problem)
    candidate = requested_number(candidate, problem)
    reward = answer_reward(candidate, reference, problem)
    return reward or float(len(lines) == 1 and literal_claim_matches(candidate, reference))


def main() -> None:
    print(score(Path("/app/answer.txt").read_text(), json.loads(Path("/tests/config.json").read_text())))


if __name__ == "__main__":
    main()
