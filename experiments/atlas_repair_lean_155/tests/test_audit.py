# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The audit attributes a failing reference to a cause, since the cause decides repair or exclusion.

The fixtures are Lean diagnostics verbatim, so they keep the Greek letters Lean prints.
"""

# ruff: noqa: RUF001

import json

import pytest

from experiments.atlas_repair_lean_155.compile_references import Outcome, classify, diagnosed_line
from experiments.atlas_repair_lean_155.pool_rows import (
    is_lean_source,
    prompted_statement,
    statement_text,
    static_defects,
    written_statement,
)

UNKNOWN_IDENTIFIER = """Task.lean:7:2: error: unknown identifier 'Polynomial.roots'
Task.lean:8:0: error: unknown tactic
"""

SYNTAX = "Task.lean:3:12: error: unexpected token ':'; expected command\n"

TYPE_MISMATCH = """Task.lean:5:55: error: application type mismatch
  MeasureTheory.Measure.restrict μ s
argument
  μ
has type
  MeasureTheory.Measure α : Type u_1
but is expected to have type
  MeasureTheory.Measure β : Type u_2
"""

CHECK_FAILED = "Task.lean:9:0: error: the reference declares the axiom sorryAx\n"

OTHER = "Task.lean:4:0: error: maximum recursion depth has been reached\n"


@pytest.mark.parametrize(
    ("output", "outcome", "identifier"),
    [
        (UNKNOWN_IDENTIFIER, Outcome.UNKNOWN_IDENTIFIER, "Polynomial.roots"),
        (SYNTAX, Outcome.SYNTAX, None),
        (TYPE_MISMATCH, Outcome.TYPE_MISMATCH, None),
        (CHECK_FAILED, Outcome.CHECK_FAILED, None),
        (OTHER, Outcome.COMPILE_FAILED, None),
    ],
)
def test_a_diagnostic_is_classified_by_its_first_error(output: str, outcome: Outcome, identifier: str | None):
    classified, _detail, name = classify(output)
    assert classified == outcome
    assert name == identifier


def test_the_first_diagnostic_is_the_one_reported():
    _outcome, detail, _name = classify(UNKNOWN_IDENTIFIER)
    assert detail == "unknown identifier 'Polynomial.roots'"


def test_a_compile_without_a_lean_error_reports_its_output():
    outcome, detail, name = classify("lean: crashed with signal 6")
    assert (outcome, detail, name) == (Outcome.COMPILE_FAILED, "lean: crashed with signal 6", None)


def test_the_diagnosed_line_is_read_from_the_compiled_file():
    source = "import Mathlib\n\ntheorem t : True :=\n  by\n  exact nope\n"
    assert diagnosed_line(source, 5) == "exact nope"
    assert diagnosed_line(source, 99) == ""


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Goedel v3", True),
        ("marcusm117/ProofNet-Verified (fuzzed)", True),
        ("GoedelLM:RL_dataset_V2/lean4_completion", False),
    ],
)
def test_only_the_lean_cohorts_are_selected(source: str, expected: bool):
    assert is_lean_source(source) is expected


def test_a_prefix_without_imports_is_reported_by_the_converter_header_rule():
    assert static_defects("open Nat\n") == ("no_imports",)
    assert static_defects("import Mathlib\n\nopen Nat\n") == ()


LEGACY_PROMPT = (
    "## Lean 4 Theorem Signature\n```lean4\nimport Mathlib\ntheorem statement (must not be weakened):\n"
    "```lean\ntheorem approximation (f : Nat) : f = f := by\n  sorry\n```\n\n## Available Tools\n```json\n[]\n```"
)
WORKSPACE_ENVIRONMENT = json.dumps(
    {
        "setup_commands": [
            "mkdir -p /work",
            "printf '%s' 'aW1wb3J0IE1hdGhsaWIKCnRoZW9yZW0gY29ubmVjdGVkIDogVHJ1ZSA6PSBieQogIHNvcnJ5Cg=='"
            " | base64 -d > /work/Main.lean",
        ]
    }
)


def test_a_legacy_prompt_states_its_statement_with_the_imports_from_their_own_block():
    assert prompted_statement(LEGACY_PROMPT) == (
        "import Mathlib\n\ntheorem approximation (f : Nat) : f = f := by\n  sorry"
    )


def test_a_workspace_row_states_its_statement_in_the_environment_write():
    assert written_statement(WORKSPACE_ENVIRONMENT) == ("import Mathlib\n\ntheorem connected : True := by\n  sorry\n")
    assert written_statement("{}") is None


def test_the_environment_write_wins_over_the_prompt_when_a_row_states_both():
    assert statement_text(LEGACY_PROMPT, WORKSPACE_ENVIRONMENT) == written_statement(WORKSPACE_ENVIRONMENT)
    assert statement_text(LEGACY_PROMPT, "{}") == prompted_statement(LEGACY_PROMPT)


def test_a_prompt_without_a_deferred_proof_states_no_statement():
    assert prompted_statement("## Lean 4 Theorem Signature\nno code here\n") is None
