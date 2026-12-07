# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Targeted repairs for Reasoning Gym 0.1.25 scorers.

Repairs beyond the eval-gated set (issue #12693): propositional_logic grades by entailment,
numeric-reference datasets compare exact values, trailing punctuation does not fail emoji_mystery,
and datasets whose pinned scorers pay wrong-answer floors score wrong replies 0.
"""

import ast
import builtins
import json
import keyword
import math
import re
import types
from collections import Counter
from collections.abc import Callable
from fractions import Fraction

import sympy

from verifyit.grade import InvalidTask
from verifyit.numeric import NumericCandidateError, extract_numeric_candidate, numeric_literal

MAX_EXPRESSION_LENGTH = 256
GAME_OF_LIFE = "game_of_life"
# A coin_flip reply within this fraction of the reference probability is correct: the question asks for no precision,
# and a reply rounded to four significant figures is within it.
COIN_FLIP_RELATIVE_DENOMINATOR = 1_000
# Datasets whose references are single numeric values but whose pinned scorers compare strings or
# substrings, so an equal value in another notation ('4.0' for '4') scores below 1.
NUMERIC_EQUIVALENCE_DATASETS = frozenset(
    {
        "aiw",
        "base_conversion",
        "basic_arithmetic",
        "binary_alternation",
        "count_bits",
        "count_primes",
        "gcd",
        "largest_island",
        "lcm",
        "leg_counting",
        "maze",
        "number_sequence",
        "rotten_oranges",
        "simple_equations",
        "simple_geometry",
    }
)
# Datasets whose pinned scorers pay a small positive reward for answers they judge wrong. Graders
# fail closed, so a reply the scorer does not accept scores 0.
WRONG_ANSWER_FLOOR_DATASETS = frozenset(
    {
        "advanced_geometry",
        "calendar_arithmetic",
        "countdown",
        "cryptarithm",
        "gsm_symbolic",
        "graph_color",
        "power_function",
        "rubiks_cube",
        "rush_hour",
        "tsumego",
    }
)
# Trailing characters the emoji_mystery decoder's sentence never depends on (item: punctuation).
TRAILING_PUNCTUATION = " \t\r\n.,;:!?'\u201d\u2019\uff09)]}"
# A numeric-equivalence dataset whose reference is not a decimal literal (base_conversion hex).
NOT_A_NUMERIC_REFERENCE = -1.0
"""Signals the caller to keep the pinned scorer for a non-decimal reference."""

# The scorers of these tasks pass a reply that is not the exact answer to ``eval``, and give partial credit when it
# is a Python list of the answer's cells. A reply reaches them only in the answer's own form or as a Python literal.
LITERAL_FALLBACK_ANSWERS = {
    "binary_matrix": re.compile(r"[0-9]+(?: [0-9]+)*(?:\n[0-9]+(?: [0-9]+)*)*"),
    "n_queens": re.compile(r"[Q_](?: [Q_])*(?:\n[Q_](?: [Q_])*)*"),
    "spiral_matrix": re.compile(r"[0-9]+(?: [0-9]+)*"),
    "string_insertion": re.compile(r"[A-E]+"),
}
# The scorers of these tasks pass the reply to ``sympy.parse_expr``, which evaluates it as Python. A reply reaches
# them only when it is an arithmetic expression over numbers, SymPy math and names that become new symbols.
EXPRESSION_TASKS = frozenset(
    {"countdown", "intermediate_integration", "polynomial_multiplication", "simple_integration"}
)
EXPRESSION_TOKEN = re.compile(
    r"\s+|(?P<number>(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)|[-+*/^(),]"
)
# A Python comment ends at the first carriage return or line feed.
PYTHON_COMMENT = re.compile(r"#[^\r\n]*")


def _is_sympy_math(value: object) -> bool:
    if isinstance(value, sympy.Basic) or (isinstance(value, type) and issubclass(value, sympy.Basic)):
        return True
    return isinstance(value, types.FunctionType) and value.__module__.startswith("sympy.functions.")


def _parse_expr_non_math_names() -> frozenset[str]:
    """Names ``sympy.parse_expr`` binds to something other than SymPy math.

    It evaluates a reply with SymPy's exports and Python's builtin functions in scope, ``max`` and ``min`` replaced by
    ``Max`` and ``Min``; a name bound there keeps its binding, and any other name becomes a new ``Symbol`` or undefined
    ``Function``. SymPy math is an expression class or value, or a function of ``sympy.functions`` such as ``sqrt``.
    ``abs`` and ``pow`` stay allowed: on SymPy values they compute ``Abs`` and powers.
    """
    bound = {name: getattr(sympy, name) for name in sympy.__all__}
    bound.update((name, value) for name, value in vars(builtins).items() if isinstance(value, types.BuiltinFunctionType))
    bound.update(max=sympy.Max, min=sympy.Min)
    return frozenset(name for name, value in bound.items() if not _is_sympy_math(value)) - {"abs", "pow"}


PARSE_EXPR_NON_MATH_NAMES = _parse_expr_non_math_names()


def _puzzle24_value(node: ast.expr) -> tuple[Fraction, list[int]]:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value), [node.value]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        value, numbers = _puzzle24_value(node.operand)
        return (-value if isinstance(node.op, ast.USub) else value), numbers
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div):
        left, left_numbers = _puzzle24_value(node.left)
        right, right_numbers = _puzzle24_value(node.right)
        if isinstance(node.op, ast.Add):
            value = left + right
        elif isinstance(node.op, ast.Sub):
            value = left - right
        elif isinstance(node.op, ast.Mult):
            value = left * right
        else:
            value = left / right
        return value, left_numbers + right_numbers
    raise ValueError("puzzle24 answers must use integer literals and arithmetic operators")


def _score_puzzle24(answer: str, entry: dict) -> float:
    given_numbers = entry["metadata"].get("numbers")
    if (
        not isinstance(given_numbers, list)
        or len(given_numbers) != 4
        or any(type(number) is not int for number in given_numbers)
    ):
        raise InvalidTask("puzzle24 entry requires four integer numbers")
    if len(answer) > MAX_EXPRESSION_LENGTH:
        return 0.0
    try:
        value, used_numbers = _puzzle24_value(ast.parse(answer, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return 0.0
    return float(Counter(used_numbers) == Counter(given_numbers) and value == 24)


def _score_coin_flip(answer: str, entry: dict) -> float:
    try:
        expected = Fraction(entry["answer"].replace(",", ""))
    except (AttributeError, ValueError, ZeroDivisionError) as error:
        raise InvalidTask("coin_flip reference probability is malformed") from error
    if len(answer) > MAX_EXPRESSION_LENGTH:
        return 0.0
    try:
        candidate = Fraction(answer.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return 0.0
    if not 0 <= candidate <= 1:
        return 0.0
    return float(abs(candidate - expected) <= abs(expected) / COIN_FLIP_RELATIVE_DENOMINATOR)


def _score_numeric_equivalence(answer: str, entry: dict) -> float:
    """Compare one exact numeric value; a reference that is not numeric keeps its pinned scorer."""
    reference = entry["answer"]
    if not isinstance(reference, str):
        raise InvalidTask(f"{entry['metadata']['source_dataset']} entry requires a string reference answer")
    try:
        expected = numeric_literal(reference.strip())
    except ValueError:
        # A reference like base_conversion's hexadecimal '35b' is not a decimal literal.
        return NOT_A_NUMERIC_REFERENCE
    try:
        return float(extract_numeric_candidate(answer) == expected)
    except NumericCandidateError:
        return 0.0


def _propositional_formula(text: str):
    """Parse one propositional formula into sympy logic, rejecting unknown grammar."""
    from reasoning_gym.logic.propositional_logic import Expression, Operator  # noqa: PLC0415
    from sympy import Symbol  # noqa: PLC0415
    from sympy.logic.boolalg import And, Equivalent, Implies, Not, Or  # noqa: PLC0415

    def convert(expression) -> object:
        if expression.operator is None:
            # The pinned parser leaves free text as a bare operand; only variables are formulas.
            name = expression.left
            if not isinstance(name, str) or not re.fullmatch(r"[A-Z]", name):
                raise ValueError("propositional formulas require single uppercase variables")
            return Symbol(name)
        left = convert(expression.left)
        if expression.operator is Operator.NOT:
            return Not(left)
        right = convert(expression.right)
        if expression.operator is Operator.AND:
            return And(left, right)
        if expression.operator is Operator.OR:
            return Or(left, right)
        if expression.operator is Operator.IMPLIES:
            return Implies(left, right)
        if expression.operator is Operator.IFF:
            return Equivalent(left, right)
        raise ValueError(f"unknown propositional operator {expression.operator}")

    return convert(Expression.from_string(text))


def _score_propositional_logic(answer: str, entry: dict) -> float:
    """Pass iff the premises entail a non-trivial conclusion (issue marin#12693).

    The task asks to infer a correct conclusion, so any entailed formula passes — not only the
    recorded example. A tautology (true under every assignment) and a bare restatement of the
    full premise conjunction are trivial and fail. Vacuous entailment from contradictory premises
    is sound and stands.
    """
    from sympy import S, simplify  # noqa: PLC0415
    from sympy.logic.boolalg import And, Not  # noqa: PLC0415
    from sympy.logic.inference import satisfiable  # noqa: PLC0415

    metadata = entry["metadata"]
    premises = metadata.get("premises")
    if not isinstance(premises, list) or not premises or not all(isinstance(p, str) and p.strip() for p in premises):
        raise InvalidTask("propositional_logic entry requires premise formulas")
    if len(answer) > MAX_EXPRESSION_LENGTH or not answer.strip():
        return 0.0
    try:
        parsed_premises = [_propositional_formula(premise) for premise in premises]
        candidate = _propositional_formula(answer)
    except (ValueError, AttributeError, IndexError, RecursionError, TypeError):
        return 0.0
    conjunction = And(*parsed_premises)
    if satisfiable(And(conjunction, Not(candidate))) is not False:
        # Some model of the premises falsifies the conclusion, so it is not entailed.
        return 0.0
    return float(simplify(candidate) is not S.true and simplify(candidate) != simplify(conjunction))


def _sentence_content(answer: str) -> str:
    return answer.strip().rstrip(".!?").rstrip()


def _score_caesar_cipher(answer: str, entry: dict) -> float:
    expected = _sentence_content(entry["answer"]).split()
    words = _sentence_content(answer).split()
    # A single decoded text has the same word count as the ciphertext.
    if len(words) != len(expected) or not words or not all(word.isalpha() for word in words):
        return 0.0
    return sum(word == reference for word, reference in zip(words, expected, strict=True)) / len(expected)


def _score_word_sorting(answer: str, entry: dict) -> float:
    expected = entry["metadata"]["sorted_words"]
    words = [word.strip() for word in _sentence_content(answer).split(",")]
    if len(words) > len(expected) or not all(words):
        return 0.0
    return sum(word == reference for word, reference in zip(words, expected, strict=False)) / len(expected)


def _score_game_of_life(answer: str, entry: dict) -> float:
    expected = json.loads(entry["answer"])
    try:
        grid = json.loads(answer)
    except ValueError:
        return 0.0
    # Reasoning Gym also accepts a flat reference grid.
    if expected and not isinstance(expected[0], list):
        expected = [expected]
        grid = [grid]
    # The pinned scorer ignores extra rows and cells, and bools compare equal to ints in Python.
    if not isinstance(grid, list) or len(grid) != len(expected):
        return 0.0
    if any(
        not isinstance(row, list)
        or len(row) != len(expected_row)
        or any(isinstance(cell, bool) or not isinstance(cell, int) or cell not in (0, 1) for cell in row)
        for row, expected_row in zip(grid, expected, strict=True)
    ):
        return 0.0
    cells = sum(map(len, expected))
    if not cells:
        return 0.0
    matches = sum(
        cell == reference
        for row, expected_row in zip(grid, expected, strict=True)
        for cell, reference in zip(row, expected_row, strict=True)
    )
    return matches / cells


REPAIRED_SCORERS = types.MappingProxyType(
    {
        "caesar_cipher": _score_caesar_cipher,
        "coin_flip": _score_coin_flip,
        GAME_OF_LIFE: _score_game_of_life,
        "puzzle24": _score_puzzle24,
        "word_sorting": _score_word_sorting,
    }
)


def _is_literal(answer: str) -> bool:
    try:
        ast.literal_eval(answer)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return False
    return True


def _is_expression(answer: str) -> bool:
    position = 0
    while position < len(answer):
        token = EXPRESSION_TOKEN.match(answer, position)
        if token is None:
            return False
        name = token["name"]
        if name is not None and (keyword.iskeyword(name) or name in PARSE_EXPR_NON_MATH_NAMES):
            return False
        position = token.end()
    return True


def _evaluates_only_data(dataset: str, answer: str) -> bool:
    """Whether the task's scorer can receive ``answer`` without running any of it as code."""
    if dataset in LITERAL_FALLBACK_ANSWERS:
        return LITERAL_FALLBACK_ANSWERS[dataset].fullmatch(answer) is not None or _is_literal(answer)
    if dataset in EXPRESSION_TASKS:
        return _is_expression(answer)
    return True


def score_reasoning_gym_reply(dataset: str, answer: str, entry: dict, upstream: Callable[[str, dict], float]) -> float:
    """Score with targeted fixes while retaining unaffected upstream scorers.

    An upstream scorer that evaluates text as code receives a reply only when evaluating it cannot run code.
    """
    if scorer := REPAIRED_SCORERS.get(dataset):
        return scorer(answer, entry)
    if dataset == "complex_arithmetic":
        # The pinned scorer's min(1, exp(-distance)) turns NaN distance into full reward.
        normalized = answer.replace(" ", "").lower().replace("i", "j").replace("+j", "+1j").replace("-j", "-1j")
        try:
            parsed = complex(normalized)
        except ValueError:
            return 0.0
        if not math.isfinite(parsed.real) or not math.isfinite(parsed.imag):
            return 0.0
        score = upstream(answer, entry)
        return score if math.isfinite(score) else 0.0
    if dataset == "emoji_mystery":
        reference = entry["answer"]
        if not isinstance(reference, str) or not reference:
            raise InvalidTask("emoji_mystery entry requires a reference answer")
        # The pinned scorer pays 0.01 for any length mismatch, including a missing trailing period;
        # the sentence's content never depends on trailing punctuation.
        trimmed = answer.rstrip(TRAILING_PUNCTUATION)
        expected = reference.rstrip(TRAILING_PUNCTUATION)
        if not trimmed:
            return 0.0
        if trimmed == expected:
            return 1.0
        if len(trimmed) != len(expected):
            return 0.0
        # Same length after trimming: keep the scorer's per-character partial credit.
        score = upstream(trimmed, {**entry, "answer": expected})
        return min(score, 1.0)
    if dataset == "game_of_life_halting":
        reference = entry["answer"]
        if not isinstance(reference, str) or reference.strip().casefold() not in {"true", "false"}:
            raise InvalidTask("game_of_life_halting reference answer must be True or False")
        expected = reference.strip().casefold()
        candidate = answer.strip().casefold()
        return float(candidate in {"true", "false"} and candidate == expected)
    if dataset == "propositional_logic":
        return _score_propositional_logic(answer, entry)
    if dataset in NUMERIC_EQUIVALENCE_DATASETS:
        score = _score_numeric_equivalence(answer, entry)
        if score != NOT_A_NUMERIC_REFERENCE:
            return score
    if dataset in EXPRESSION_TASKS:
        # ``sympy.parse_expr`` skips comments, so the gate and the scorer see the reply without them.
        answer = PYTHON_COMMENT.sub("", answer)
    if not _evaluates_only_data(dataset, answer):
        # Scored as the empty reply, which none of these scorers parses: 0.0, or the 0.01 that countdown gives any
        # reply it cannot parse.
        answer = ""
    if dataset in WRONG_ANSWER_FLOOR_DATASETS:
        # The pinned scorers pay small positive floors for replies they judge wrong; graders fail closed.
        return float(upstream(answer, entry) == 1.0)
    return upstream(answer, entry)
