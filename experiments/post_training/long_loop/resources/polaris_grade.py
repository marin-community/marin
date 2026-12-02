# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade final assistant text without Polaris's lossy expression normalization."""

import json
import re
from itertools import permutations
from pathlib import Path

from polaris_answer_extract import BOXED, extract_boxed, last_line, strip_math_delimiters
from polaris_final_text import final_answer_text
from verifyit.grade import InvalidTask
from verifyit.modes.grade_math import grade_math_candidate
from verifyit.spec import MathSpec

FINAL_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
FINAL_CLAIM = re.compile(r"\b(?:is|equals)\s+|^answer:\s*", re.IGNORECASE)
OPENING_ANSWER = re.compile(r"^(?:the\s+.+?\s+(?:is|equals)\s+|answer:\s*)", re.IGNORECASE)
FINAL_EXPRESSION = re.compile(r"^(?:[+\-\d.(√]|\\(?:frac|dfrac|sqrt|boxed)\b|\\\(|\\\[|\$|[A-Za-z]\s*[=^])")
NEGATION = re.compile(r"\b(?:not|never|incorrect|wrong|false)\b", re.IGNORECASE)
ALTERNATIVE = re.compile(r"\b(?:or|either)\b", re.IGNORECASE)
UNITS = frozenset({"mm", "cm", "m", "km", "mg", "g", "kg", "s", "sec", "min", "h", "hr", "mile", "miles"})
QUANTITY = re.compile(r"(.+?)\s+([a-z]+)")
UNICODE_ROOT = re.compile(r"√([0-9]+(?:\.[0-9]+)?)(?![\w.])")
DEGREES = re.compile(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:°|\^(?:\\circ|\{\\circ\}))")
LEADING_PRODUCT = re.compile(r"^([+-]?\d+(?:\.\d+)?)(?=\()")
BULLET = re.compile(r"^[-*•]\s+")
PART = re.compile(r"^\(([12ab])\)\s+", re.IGNORECASE)
PART_ORDERS = (("1", "2"), ("a", "b"))
CONCLUSION = re.compile(r"^(?:therefore|thus|hence|so)(?:,\s*|\s+)", re.IGNORECASE)
ANSWER_PREFIX = re.compile(r"^(?:the )?(?:final )?answer(?:\s*:\s*|\s+is\s+)", re.IGNORECASE)
EXTREMUM = re.compile(r"^((?:local )?(minimum|maximum) value)\s*:\s*(.+)$", re.IGNORECASE)
EXTREMUM_LOCATION = re.compile(r"(\\\(.*?\\\)|\$[^$]+\$)\s+at\s+(.+)", re.IGNORECASE)
VARIABLE_ASSIGNMENT = re.compile(r"([A-Za-z])\s*=\s*([^=]+)")
BARE_VARIABLE_QUESTION = re.compile(
    r"\b(?:find|compute|determine|solve for)\s+([A-Za-z])(?=\s*(?:[?.!,]|$))", re.IGNORECASE
)
PROOF_END = re.compile(r"(?:This completes the proof\.|Q\.E\.D\.)\s*$", re.IGNORECASE)
DISPLAY = re.compile(r"\\\[(.*?)\\\]", re.DOTALL)
EXPLANATION = re.compile(r"\*{0,2}(?:justification|explanation|proof)\*{0,2}:\s*", re.IGNORECASE)
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+(?:\.\d+)?)?")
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
CHOICE_PADDING = re.compile(r"(?:\\qquad|\\quad|\$|\s)+$")
CHOICE_PREFIX = re.compile(r"^(?:~|\\[ ,;:!]|\s)+")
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
        value = CHOICE_PADDING.sub("", problem[label.end() : end]).strip()
        if label[1] in result:
            raise InvalidTask("Polaris question repeats a choice label")
        result[label[1]] = choice_content(value)
    return result


def choice_content(value: str) -> str:
    return CHOICE_PREFIX.sub("", value).strip().replace("{-}", "-")


def normalize_notation(text: str) -> str:
    """Preserve operators and grouping while spelling supported notation in LaTeX."""
    angle = DEGREES.fullmatch(text)
    if angle:
        return rf"\frac{{{angle[1]}\pi}}{{180}}"
    text = UNICODE_ROOT.sub(r"\\sqrt{\1}", text)
    return LEADING_PRODUCT.sub(r"\1\\cdot", text)


def answer_reward(candidate: str, reference: str) -> float:
    """Compare categorical words literally and mathematical answers symbolically."""
    if reference.isalpha() and len(reference) > 1:
        return float(candidate.strip().casefold() == reference.casefold())
    return grade_math_candidate(MathSpec(expected=normalize_notation(reference)), normalize_notation(candidate)).reward


def math_reference(reference: str, choices: dict[str, str]) -> tuple[str, str | None]:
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
    if not choice or (value and value != choice and answer_reward(value, choice) != 1.0):
        raise InvalidTask("Polaris reference label and choice content disagree")
    return value or choice, label[1]


def choice_candidate(candidate: str, reference: str, label: str | None, choices: dict[str, str]) -> str | None:
    """Resolve a submitted label and retain any value submitted with it."""
    if label is None:
        return choices.get(candidate, candidate)
    text = presentation_text(candidate)
    labelled = CHOICE_ANSWER.match(text) or CHOICE_LABEL.match(text)
    submitted = labelled[1] if labelled else text
    if labelled is None and submitted not in choices:
        return candidate
    if submitted != label:
        return None
    return (choice_content(text[labelled.end() :]) if labelled else "") or reference


def final_candidate(final: str, problem: str) -> str | None:
    """Read one final claim without consulting the reference or earlier reasoning."""
    targets = list(FIND_VARIABLE.finditer(problem))
    if targets and ASSIGNMENTS.fullmatch(final):
        pairs = re.findall(r"([A-Za-z])\s*=\s*([^,;\n]+)", final)
        assignments = dict(pairs)
        if len(assignments) != len(pairs):
            return None
        final = assignments.get(targets[-1][1], "")
    final = PROOF_END.sub("", final).strip()
    line = last_line(final)
    if not line:
        return None
    sentence = FINAL_SENTENCE.split(line)[-1]
    displays = list(DISPLAY.finditer(final))
    display = displays[-1] if displays and not final[displays[-1].end() :].strip() else None
    if display:
        sentence = display[1].strip()
    leading, separator, explanation = final.partition("\n\n")
    if separator and NUMBER.fullmatch(strip_math_delimiters(leading)) and EXPLANATION.match(explanation):
        updates = [value for value in FINAL_SENTENCE.split(line) if ANSWER_UPDATE.search(value)]
        sentence = updates[-1] if updates else leading
    # A direct opening answer may be followed by a proof containing other numbers.
    # Select its claim before mathematical comparison; the reference never chooses it.
    opening_sentences = FINAL_SENTENCE.split(final.splitlines()[0])
    opening_answers = [value for value in opening_sentences if OPENING_ANSWER.match(value)]
    if opening_answers and not FINAL_EXPRESSION.match(line) and not display:
        sentence = opening_answers[-1]
    if NEGATION.search(sentence) or ALTERNATIVE.search(sentence) or sentence.count(BOXED) > 1:
        return None
    change = SIGNED_CHANGE.search(sentence)
    if change and re.search(r"\bchange\b", problem, re.IGNORECASE):
        number = change["number"]
        return f"-({number})" if change["direction"].lower().startswith("decrease") else number
    claims = list(FINAL_CLAIM.finditer(sentence))
    candidate = sentence[claims[-1].end() :] if claims else sentence
    if BOXED in candidate:
        candidate = presentation_text(candidate)
        boxed = extract_boxed(candidate)
        if not boxed or not re.search(
            rf"{re.escape(BOXED)}\s*{re.escape(boxed)}\s*\}}\s*(?:\\[)\]]|\$\$?)?\s*\.?$", candidate
        ):
            return None
        candidate = boxed
    candidate = strip_math_delimiters(candidate.strip().removesuffix("."))
    candidate = re.sub(r"^(?:exactly|precisely)\s+", "", candidate, flags=re.IGNORECASE)
    if candidate.startswith("- "):
        magnitude = presentation_text(candidate[2:])
        if NUMBER.fullmatch(magnitude):
            candidate = f"-({magnitude})"
    return normalize_quantity(candidate, problem)


def normalize_quantity(candidate: str, problem: str) -> str:
    quantity = QUANTITY.fullmatch(candidate)
    if quantity:
        value, unit = quantity.groups()
        value = strip_math_delimiters(value)
        if NUMBER.fullmatch(value):
            problem_units = UNITS.intersection(re.findall(r"\b[a-z]+\b", problem.lower()))
            return value if problem_units == {unit} else ""
    return candidate


def presentation_text(text: str) -> str:
    text = text.strip().removesuffix(".").rstrip()
    if text.startswith("**") and text.endswith("**") and text.count("**") == 2:
        text = text[2:-2].strip().removesuffix(".")
    return strip_math_delimiters(text)


def normalized_claim(line: str, problem: str) -> str:
    """Strip presentation wrappers from a complete claim for literal comparison."""
    if NEGATION.search(line) or ALTERNATIVE.search(line):
        return ""
    unbulleted = BULLET.sub("", line)
    # A leading hyphen can be a minus sign on a bare mathematical expression.
    if not line.startswith("-") or any(
        prefix.match(unbulleted) for prefix in (CONCLUSION, ANSWER_PREFIX, EXTREMUM, PART)
    ):
        line = unbulleted
    part = PART.match(line)
    # A numeric prefix followed by bare math can be an implicit product.
    if part and line[part.end() :].startswith((r"\(", r"\[", "$", "**")):
        line = line[part.end() :]
    claim = presentation_text(ANSWER_PREFIX.sub("", CONCLUSION.sub("", line)))
    return normalize_quantity(extremum_value(claim, problem), problem)


def extremum_value(claim: str, problem: str) -> str:
    """Separate a requested extremum value from a supplementary location."""
    extremum = EXTREMUM.fullmatch(claim)
    if extremum is None:
        return claim
    target, objective, value = extremum.groups()
    objectives = set(re.findall(r"\b(?:minimum|maximum)\b", problem.lower()))
    if target.lower() not in problem.lower() or objectives != {objective.lower()}:
        return ""
    location = EXTREMUM_LOCATION.fullmatch(value)
    if location:
        if re.search(r"\b(?:where|at what|location|coordinates?)\b", problem, re.IGNORECASE):
            return ""
        position = VARIABLE_ASSIGNMENT.fullmatch(strip_math_delimiters(location[2]))
        if not position or not NUMBER.fullmatch(position[2]):
            return ""
        value = location[1]
    return presentation_text(value)


def assignment_value(candidate: str, reference: str, problem: str) -> str:
    """Resolve a single assignment when the question names its target variable."""
    assignment = VARIABLE_ASSIGNMENT.fullmatch(candidate)
    target = FIND_VARIABLE.search(problem) or BARE_VARIABLE_QUESTION.search(problem)
    if assignment and target and "=" not in reference:
        return presentation_text(assignment[2]) if assignment[1] == target[1] else ""
    return candidate


def same_claim(candidate: str, reference: str) -> bool:
    expected = normalize_notation(presentation_text(reference))
    actual = normalize_notation(candidate)
    if expected.isalpha() and len(expected) > 1:
        return actual.casefold() == expected.casefold()
    return bool(actual) and " ".join(actual.split()) == " ".join(expected.split())


def multipart_reward(lines: list[str], reference: str, problem: str) -> float | None:
    """Match two parts labelled (1)/(2) or (a)/(b) to an ordered two-part key."""
    if len(lines) < 2:
        return None
    lines_without_bullets = [BULLET.sub("", line) for line in lines]
    parts = [PART.match(line) for line in lines_without_bullets]
    if not all(part or BULLET.match(line) for line, part in zip(lines, parts, strict=True)):
        return None
    expected = re.split(r"(?<!\\);", reference)
    if len(expected) == 1:
        return answer_reward("", reference)
    labels = tuple(part[1].lower() if part else "" for part in parts)
    if labels not in PART_ORDERS or len(expected) != len(labels):
        return 0.0
    for value in expected:
        answer_reward("", presentation_text(value))
    return float(
        all(
            same_claim(normalized_claim(PART.sub("", line), problem), value)
            for line, value in zip(lines_without_bullets, expected, strict=True)
        )
    )


def score(answer: str, contract: dict[str, str]) -> float:
    problem = contract["problem"]
    constraint_reward = digit_assignment_reward(answer, problem)
    if constraint_reward is not None:
        return constraint_reward
    choices = choice_values(problem)
    reference, label = math_reference(contract["answer"], choices)
    final = final_answer_text(answer)
    lines = [line.strip() for line in final.splitlines() if line.strip()]
    multipart = multipart_reward(lines, reference, problem)
    if multipart is not None:
        return multipart
    if len(lines) > 1 and all(NUMBER.fullmatch(presentation_text(line)) for line in lines):
        return answer_reward("", reference)
    candidate = choice_candidate(final_candidate(final, problem) or "", reference, label, choices)
    if candidate is None:
        return answer_reward("", reference)
    reward = answer_reward(assignment_value(candidate, reference, problem), reference)
    if reward or len(lines) != 1:
        return reward
    return float(same_claim(assignment_value(normalized_claim(lines[0], problem), reference, problem), reference))


def main() -> None:
    print(score(Path("/app/answer.txt").read_text(), json.loads(Path("/tests/config.json").read_text())))


if __name__ == "__main__":
    main()
