# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Targeted repairs for Reasoning Gym 0.1.25 scorers.

The ``propositional_logic`` scorer grades "a correct conclusion" by entailment: a reply scores the
full reward only when it parses as a formula over the entry's atoms, the premises are satisfiable,
the premises entail it by truth table, it is not a tautology, and it is not a trivial consequence --
it states no premise and no proper subset of the premises already entails it. Everything else,
including an ambiguous or unparseable reply, scores 0.
"""

import ast
import builtins
import json
import keyword
import math
import re
import types
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

import sympy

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


# The generator's propositional notation; only these characters and single uppercase letters form a formula.
AND = "∧"
OR = "\u2228"
IMPLIES = "→"
IFF = "↔"
NOT = "¬"
FORMULA_CHARACTERS = frozenset({AND, OR, IMPLIES, IFF, NOT, "(", ")"})

type Formula = FormulaAtom | FormulaTree


@dataclass(frozen=True)
class FormulaAtom:
    """A propositional atom, one uppercase letter."""

    name: str


@dataclass(frozen=True)
class FormulaTree:
    """A connective over subformulas. Only ``¬`` may lack a right operand."""

    operator: str
    left: Formula
    right: Formula | None = None


def _parse_formula(text: str) -> Formula:
    """Parse a propositional formula in the generator's notation, or raise ``ValueError``.

    Atoms are single uppercase letters; ∧ binds tightest, then \u2228 (logical OR), then →, then ↔;
    every binary operator chains left-associatively, matching the pinned generator's parser exactly.
    """
    tokens: list[str] = []
    for character in text:
        if character.isspace():
            continue
        if "A" <= character <= "Z" or character in FORMULA_CHARACTERS:
            tokens.append(character)
        else:
            raise ValueError(f"a propositional formula cannot contain {character!r}")
    parser = _FormulaParser(tokens)
    formula = parser.iff()
    if parser.position != len(tokens):
        raise ValueError("a propositional formula has unexpected trailing tokens")
    return formula


class _FormulaParser:
    """Recursive descent over formula tokens; each binary level chains left-associatively."""

    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.position = 0

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def iff(self) -> Formula:
        left = self.implication()
        while self.peek() == IFF:
            self.position += 1
            left = FormulaTree(IFF, left, self.implication())
        return left

    def implication(self) -> Formula:
        left = self.disjunction()
        while self.peek() == IMPLIES:
            self.position += 1
            left = FormulaTree(IMPLIES, left, self.disjunction())
        return left

    def disjunction(self) -> Formula:
        left = self.conjunction()
        while self.peek() == OR:
            self.position += 1
            left = FormulaTree(OR, left, self.conjunction())
        return left

    def conjunction(self) -> Formula:
        left = self.negation()
        while self.peek() == AND:
            self.position += 1
            left = FormulaTree(AND, left, self.negation())
        return left

    def negation(self) -> Formula:
        if self.peek() == NOT:
            self.position += 1
            return FormulaTree(NOT, self.negation())
        return self.primary()

    def primary(self) -> Formula:
        token = self.peek()
        if token == "(":
            self.position += 1
            formula = self.iff()
            if self.peek() != ")":
                raise ValueError("a propositional formula has an unclosed parenthesis")
            self.position += 1
            return formula
        if token is not None and "A" <= token <= "Z":
            self.position += 1
            return FormulaAtom(token)
        raise ValueError("a propositional formula expects an atom or an opening parenthesis")


def _formula_atoms(formula: Formula) -> frozenset[str]:
    if isinstance(formula, FormulaAtom):
        return frozenset((formula.name,))
    atoms = _formula_atoms(formula.left)
    if formula.right is not None:
        atoms |= _formula_atoms(formula.right)
    return atoms


def _evaluate_formula(formula: Formula, assignment: Mapping[str, bool]) -> bool:
    if isinstance(formula, FormulaAtom):
        return assignment[formula.name]
    left = _evaluate_formula(formula.left, assignment)
    if formula.operator == NOT:
        return not left
    right = formula.right
    assert right is not None
    right_value = _evaluate_formula(right, assignment)
    if formula.operator == AND:
        return left and right_value
    if formula.operator == OR:
        return left or right_value
    if formula.operator == IMPLIES:
        return not left or right_value
    assert formula.operator == IFF, formula.operator
    return left == right_value


def _assignments(atoms: Iterable[str]) -> Iterator[dict[str, bool]]:
    """Every true/false assignment over ``atoms``, in sorted-atom order."""
    names = sorted(atoms)
    for bits in product((False, True), repeat=len(names)):
        yield dict(zip(names, bits, strict=True))


def _entails(formulas: Sequence[Formula], conclusion: Formula) -> bool:
    """Whether every assignment making all of ``formulas`` true makes ``conclusion`` true."""
    atoms: set[str] = set()
    for formula in (*formulas, conclusion):
        atoms |= _formula_atoms(formula)
    for assignment in _assignments(atoms):
        if all(_evaluate_formula(formula, assignment) for formula in formulas) and not _evaluate_formula(
            conclusion, assignment
        ):
            return False
    return True


def _is_tautology(formula: Formula) -> bool:
    return all(_evaluate_formula(formula, assignment) for assignment in _assignments(_formula_atoms(formula)))


def _deduplicate_premises(premises: Sequence[Formula]) -> list[Formula]:
    """Of premises that are logically equivalent, keep the first."""
    unique: list[Formula] = []
    for premise in premises:
        if not any(_entails((premise,), kept) and _entails((kept,), premise) for kept in unique):
            unique.append(premise)
    return unique


def _is_trivial_conclusion(deduplicated: Sequence[Formula], reply: Formula) -> bool:
    """Whether the reply follows from the premises without combining them.

    A conclusion that restates one premise, or that a proper subset of the premises already entails,
    takes no inference over what the reply's writer already had. A constant reply of either shape
    earns full reward on every entry whose premises entail it, so neither scores.
    """
    if any(_entails((premise,), reply) and _entails((reply,), premise) for premise in deduplicated):
        return True
    return len(deduplicated) > 1 and any(
        _entails([kept for index, kept in enumerate(deduplicated) if index != dropped], reply)
        for dropped in range(len(deduplicated))
    )


def _propositional_entry_formulas(entry: dict) -> tuple[list[Formula], list[str]]:
    """The parsed premises and atom list of a propositional_logic entry, or ``InvalidTask``.

    The entry also records one correct conclusion as its example answer; the conversion contract and
    the golden control both require it, so an entry without one is malformed even though grading by
    entailment does not read it.
    """
    metadata = entry["metadata"]
    example = metadata.get("example_answer")
    if not isinstance(example, str) or not example.strip():
        raise InvalidTask("propositional_logic entry requires an example answer")
    premise_texts = metadata.get("premises")
    if (
        not isinstance(premise_texts, list)
        or not premise_texts
        or not all(isinstance(text, str) and text.strip() for text in premise_texts)
    ):
        raise InvalidTask("propositional_logic entry requires premise formulas")
    atoms = metadata.get("variables")
    if not isinstance(atoms, list) or not all(
        isinstance(atom, str) and len(atom) == 1 and "A" <= atom <= "Z" for atom in atoms
    ):
        raise InvalidTask("propositional_logic entry requires its atom list")
    try:
        premises = [_parse_formula(text) for text in premise_texts]
    except (ValueError, RecursionError) as error:
        raise InvalidTask("propositional_logic premise is not a propositional formula") from error
    if not set().union(*(_formula_atoms(premise) for premise in premises)) <= set(atoms):
        raise InvalidTask("propositional_logic premise names an atom outside the entry's atom list")
    return premises, atoms


def _score_propositional_logic(answer: str, entry: dict) -> float:
    """Score a reply to "infer a correct conclusion from the premises", failing closed."""
    premises, atoms = _propositional_entry_formulas(entry)
    if len(answer) > MAX_EXPRESSION_LENGTH:
        return 0.0
    try:
        reply = _parse_formula(answer)
    except (ValueError, RecursionError):
        return 0.0
    if not _formula_atoms(reply) <= set(atoms):
        return 0.0
    premise_atoms: set[str] = set()
    for premise in premises:
        premise_atoms |= _formula_atoms(premise)
    # From premises that no assignment satisfies, every formula follows, so no reply carries signal.
    if not any(
        all(_evaluate_formula(premise, assignment) for premise in premises) for assignment in _assignments(premise_atoms)
    ):
        return 0.0
    if not _entails(premises, reply) or _is_tautology(reply):
        return 0.0
    if _is_trivial_conclusion(_deduplicate_premises(premises), reply):
        return 0.0
    return 1.0


REPAIRED_SCORERS = types.MappingProxyType(
    {
        "caesar_cipher": _score_caesar_cipher,
        "coin_flip": _score_coin_flip,
        GAME_OF_LIFE: _score_game_of_life,
        "puzzle24": _score_puzzle24,
        "propositional_logic": _score_propositional_logic,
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
