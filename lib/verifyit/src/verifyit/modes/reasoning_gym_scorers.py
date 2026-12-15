# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Targeted repairs for Reasoning Gym 0.1.25 scorers."""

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
from reasoning_gym.games.rush_hour import BOARD_SIZE, Board
from reasoning_gym.logic.knights_knaves import KnightsKnavesDataset

from verifyit.grade import InvalidTask

MAX_EXPRESSION_LENGTH = 256
GAME_OF_LIFE = "game_of_life"
# A coin_flip reply within this fraction of the reference probability is correct: the question asks for no precision,
# and a reply rounded to four significant figures is within it.
COIN_FLIP_RELATIVE_DENOMINATOR = 1_000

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
# The move syntax of the pinned ``Board.perform_moves``.
RUSH_HOUR_MOVE = re.compile(r"([A-Z])([+-])(\d+)")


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
# A reply that wraps the question in one of these classes earns full reward without solving it: the integration
# scorers differentiate the reply, which turns an unevaluated ``Integral`` back into the integrand, and ``Poly``
# expands the product it wraps.
UNEVALUATED_INTEGRAL = re.compile(r"\bIntegral\b")
TASK_SOLVING_CLASSES = {
    "intermediate_integration": UNEVALUATED_INTEGRAL,
    "polynomial_multiplication": re.compile(r"\b(?:Pure)?Poly\b"),
    "simple_integration": UNEVALUATED_INTEGRAL,
}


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


def _score_rush_hour(answer: str, entry: dict) -> float:
    if not answer:
        return 0.0
    board = Board(entry["metadata"]["board_config"])
    # From open-thought/reasoning-gym#579: ``Board.move`` moves a blocked car as far as it can, or ignores the move,
    # so a sequence with illegal moves can still end solved. Every move must go its full distance.
    for target, sign, number in RUSH_HOUR_MOVE.findall(answer):
        steps = int(number) if sign == "+" else -int(number)
        index = ord(target) - ord("A")
        if index >= len(board._pieces) or steps == 0:
            return 0.01
        piece = board._pieces[index]
        # A longer move cannot go its full distance, and ``Board.move`` would try every one of its steps.
        if piece.fixed or abs(steps) > BOARD_SIZE - piece.size:
            return 0.01
        before = piece.position
        board.move(target, steps)
        if piece.position - before != steps * piece.stride:
            return 0.01
    return 1.0 if board.solved else 0.01


REPAIRED_SCORERS = types.MappingProxyType(
    {
        "caesar_cipher": _score_caesar_cipher,
        "coin_flip": _score_coin_flip,
        GAME_OF_LIFE: _score_game_of_life,
        "puzzle24": _score_puzzle24,
        "rush_hour": _score_rush_hour,
        "word_sorting": _score_word_sorting,
    }
)


def _formula_text(formula: str) -> str:
    """Ignore spaces and redundant outer parentheses, preserving operator and operand order."""
    formula = re.sub(r"\s+", "", formula)
    while formula.startswith("(") and formula.endswith(")"):
        depth = 0
        for position, character in enumerate(formula):
            depth += (character == "(") - (character == ")")
            if depth == 0 and position != len(formula) - 1:
                return formula
        if depth != 0:
            return formula
        formula = formula[1:-1]
    return formula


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

    An upstream scorer that evaluates text as code receives a reply only when evaluating it cannot run code. A reply
    that wraps the question in ``Integral`` or ``Poly`` scores 0.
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
    if dataset == "game_of_life_halting":
        reference = entry["answer"]
        if not isinstance(reference, str) or reference.strip().casefold() not in {"true", "false"}:
            raise InvalidTask("game_of_life_halting reference answer must be True or False")
        expected = reference.strip().casefold()
        candidate = answer.strip().casefold()
        return float(candidate in {"true", "false"} and candidate == expected)
    if dataset == "knights_knaves":
        # From open-thought/reasoning-gym#574: a reply that gives one person both roles always matches one of them,
        # so it is scored only when it gives each expected person exactly one role.
        assignments = KnightsKnavesDataset._normalize_answer(answer)
        names = {name for name, _ in assignments}
        expected = {name for name, _ in KnightsKnavesDataset._normalize_answer(entry["answer"])}
        if names != expected or len(assignments) != len(names):
            return 0.0
    if dataset == "propositional_logic":
        expected = entry["metadata"].get("example_answer")
        if not isinstance(expected, str) or not expected.strip():
            raise InvalidTask("propositional_logic entry requires an example answer")
        if len(answer) > MAX_EXPRESSION_LENGTH:
            return 0.0
        return float(bool(answer.strip()) and _formula_text(answer) == _formula_text(expected))
    if dataset in EXPRESSION_TASKS:
        # ``sympy.parse_expr`` skips comments, so the gate and the scorer see the reply without them.
        answer = PYTHON_COMMENT.sub("", answer)
    if not _evaluates_only_data(dataset, answer):
        # Scored as the empty reply, which none of these scorers parses: 0.0, or the 0.01 that countdown gives any
        # reply it cannot parse.
        answer = ""
    if dataset in TASK_SOLVING_CLASSES and TASK_SOLVING_CLASSES[dataset].search(answer):
        return 0.0
    return upstream(answer, entry)
