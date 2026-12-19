# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lean proof sources freeze each statement into the contract the kernel-replay grader checks."""

import errno
import io
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from taskcompendium.models import TextMessage
from taskcompendium.pipeline.controls import control_machine_spec
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets.lean import auxspec, lean_grade, numina, proofs
from experiments.post_training.task_curation.datasets.lean.check_statements import (
    failed_unexpectedly,
    replies_record,
    reply_outcome,
)
from experiments.post_training.task_curation.datasets.lean.eval_overlap import REVIEWED_OVERLAPS, statement_key
from experiments.post_training.task_curation.datasets.lean.lean_grade import (
    DEADLINE_SECONDS,
    EXPORT_BIN,
    OBJECT_FILE,
    PROOF_DATA,
    RM,
    STEP_MARGIN_SECONDS,
    STEP_SECONDS,
    Change,
    Contract,
    GraderFailure,
    GraderSteps,
    Rejected,
    StepResult,
    Stop,
    accepted,
    blank_comments,
    candidate_source,
    changed_declaration,
    copy_untrusted,
    declares_target,
    file_header,
    grade,
    proof_block,
    remove_candidate,
    step_limit,
    verdict_line,
    verify_candidate,
    without_comments,
)
from experiments.post_training.task_curation.datasets.lean.numina import (
    EVAL_OVERLAP,
    FIXED_REPLY_LABEL,
    PASSING_PROOFS,
    REJECTED_FLAGS,
    STATEMENT_FLAG_LABEL,
    STATEMENT_FLAGS,
    UNCOMPILABLE,
    ReplyOutcome,
    StatementFlag,
    human_proof,
    is_human_proof_row,
)
from experiments.post_training.task_curation.datasets.lean.numina import proof_key as numina_proof_key
from experiments.post_training.task_curation.driver import _selected_sources
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task, fixture_context
from experiments.post_training.task_curation.tests.lean_rows import (
    NUMINA,
    NUMINA_ROWS,
    PROOFNET,
    contract,
    numina_inputs,
    numina_row,
    proofnet_row,
    with_passing_proof,
)

ADD_ZERO = Contract(prefix="import Mathlib", statement="theorem t (n : Nat) : n + 0 = n :=", target="t")
AUXSPEC = auxspec.sources()[0].config


@pytest.mark.parametrize("recipe", [PROOFNET, NUMINA, AUXSPEC], ids=["proofnet", "numina", "auxspec"])
def test_lean_controls_request_sized_daytona_snapshots(recipe):
    snapshot = pytest.importorskip("shellbox.backends.daytona.snapshot")
    environment = fixture_context(recipe).grader_environment
    assert environment is not None
    request = snapshot.snapshot_request_for_spec(control_machine_spec(environment, recipe.controls))
    assert (request.resources.memory, request.resources.disk) == (8, 20)


def test_a_proofnet_row_freezes_its_statement_and_shows_it_with_a_sorry_proof():
    task = converted_task(PROOFNET, proofnet_row())
    frozen = contract(task)
    assert frozen["target"] == "Artin_exercise_2_2_9"
    assert frozen["statement"].startswith("theorem Artin_exercise_2_2_9")
    assert frozen["statement"].endswith(":=")
    prompt = task.context.events[0]
    assert isinstance(prompt, TextMessage)
    assert f"{frozen['statement']} by\n  sorry" in prompt.content
    assert "Let $H$ be the subgroup" in prompt.content


def test_helper_declarations_join_the_frozen_prefix():
    helper = "noncomputable def Subgroup.relindex {G : Type*} [Group G] (H K : Subgroup G) : Nat :=\n  H.relIndex K"
    frozen = contract(converted_task(PROOFNET, proofnet_row(helper=helper)))
    assert frozen["prefix"].endswith(helper)


@pytest.mark.parametrize(
    "statement",
    [
        "set_option maxRecDepth 2048 in\ntheorem Artin_exercise_2_2_9 : True := by\n  sorry",
        "set_option maxRecDepth 2048 in theorem Artin_exercise_2_2_9 : True := by\n  sorry",
        "open Real in\ntheorem Artin_exercise_2_2_9 : True := by\n  sorry",
        "@[simp] theorem Artin_exercise_2_2_9 : True := by\n  sorry",
        "/-- A docstring that mentions sorry. -/\ntheorem Artin_exercise_2_2_9 : True := by\n  sorry -- the proof",
        "theorem Artin_exercise_2_2_9 : let n := 1; n = 1 := by\n  sorry",
    ],
    ids=["set_option_newline", "set_option_same_line", "open_in", "attribute", "comments", "inner_assignment"],
)
def test_leading_options_attributes_and_comments_keep_the_target(statement):
    frozen = contract(converted_task(PROOFNET, proofnet_row(formal_stmt=statement)))
    assert frozen["target"] == "Artin_exercise_2_2_9"
    assert frozen["statement"].rstrip().endswith(":=")
    assert "sorry" not in frozen["statement"]


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"formal_stmt": "theorem Artin_exercise_2_2_9 : True := by\n  trivial"}, "no_sorry_proof"),
        ({"formal_stmt": "theorem Artin_exercise_2_2_9 : True := by\n  sorry\n  sorry"}, "no_sorry_proof"),
        ({"formal_stmt": "theorem other_name : True := by\n  sorry"}, "ambiguous_target"),
        ({"formal_stmt": "private theorem Artin_exercise_2_2_9 : True := by\n  sorry"}, "ambiguous_target"),
        (
            {"formal_stmt": "axiom cheat : False\ntheorem Artin_exercise_2_2_9 : True := by\n  sorry"},
            "ambiguous_target",
        ),
        (
            {"formal_stmt": "theorem t : True := by trivial\ntheorem Artin_exercise_2_2_9 : True := by\n  sorry"},
            "ambiguous_target",
        ),
        ({"helper": "lemma helper : True := by\n  sorry"}, "unproved_helper"),
        ({"helper": "lemma helper : True := by\n  admit"}, "unproved_helper"),
        ({"helper": "/-- given -/ axiom helper : False"}, "unproved_helper"),
        ({"helper": "namespace Foo\nend Bar"}, "unbalanced_scopes"),
        ({"helper": "namespace Foo\nsection\nend Foo"}, "unbalanced_scopes"),
        ({"helper": "section Foo\nend"}, "unbalanced_scopes"),
        ({"helper": "namespace _root_.Foo"}, "unsupported_scope"),
        ({"helper": "namespace\n  Foo"}, "unsupported_scope"),
        ({"helper": "mutual\ndef a : Nat := 0\ndef b : Nat := 0"}, "unbalanced_scopes"),
        ({"helper": "namespace Foo", "name": "Bar.Artin_exercise_2_2_9"}, "ambiguous_target"),
        ({"helper": "namespace Foo", "name": "Foo.other"}, "ambiguous_target"),
        ({"header": "module\n\npublic import Mathlib\npublic import SomethingElse"}, "non_mathlib_import"),
        ({"header": "module\n\npublic import Mathlib\nimport all Mathlib.Logic.Basic"}, "imports_private_part"),
        ({"header": "open Nat"}, "no_imports"),
        ({"header": "import Mathlib\nimport SomethingElse"}, "non_mathlib_import"),
        ({"header": "import Mathlib Lean"}, "malformed_header"),
        ({"helper": "def x : Nat := 1\nimport Mathlib.Tactic"}, "malformed_header"),
        ({"formal_stmt": ""}, "missing_input"),
    ],
)
def test_a_statement_the_grader_cannot_freeze_is_a_source_defect(fields, reason):
    result = convert_row(PROOFNET, proofnet_row(**fields))
    assert isinstance(result, ImportRejection)
    assert result.reason == reason


@pytest.mark.parametrize(
    ("helper", "formal_stmt", "name", "target"),
    [
        ("namespace Foo", "theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
        ("namespace Foo.Bar", "theorem t : True := by\n  sorry", "Foo.Bar.t", "Foo.Bar.t"),
        ("namespace Foo\nnamespace Bar\nend Bar", "theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
        ("namespace Foo.Bar\nend Bar", "theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
        ("namespace Foo\nsection S\nvariable (n : Nat)", "theorem t : n = n := by\n  sorry", "Foo.t", "Foo.t"),
        ("namespace Foo\nnoncomputable section", "theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
        ("namespace Foo\nend Foo", "theorem t : True := by\n  sorry", "t", "t"),
        ("namespace Foo\nmutual\ndef a : Nat := 0\nend", "theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
        ("namespace Foo", "theorem Bar.t : True := by\n  sorry", "Foo.Bar.t", "Foo.Bar.t"),
        ("namespace Foo", "theorem _root_.t : True := by\n  sorry", "t", "t"),
        ("namespace Foo", "protected theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
        ("namespace Foo", "theorem t : True := by\n  sorry", "t", "Foo.t"),
        ('namespace Foo\n/- end -/\ndef s : String := "end"', "theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
        ('def q : Char := \'"\'\nnamespace Foo\ndef s := "x"', "theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
        ("def «x namespace B y» : Nat := 1", "theorem t : True := by\n  sorry", "t", "t"),
        ("def h' : Nat := 1\nnamespace Foo\ndef h'' : Char := 'a'", "theorem t : True := by\n  sorry", "Foo.t", "Foo.t"),
    ],
    ids=[
        "namespace",
        "dotted_namespace",
        "closed_inner_namespace",
        "closed_last_component",
        "section_with_variable",
        "noncomputable_section",
        "closed_namespace",
        "mutual_block",
        "dotted_declaration",
        "root_declaration",
        "protected",
        "short_name_given",
        "end_in_comment_and_string",
        "quote_in_character_literal",
        "keyword_in_guillemet_name",
        "primes_and_character_literal",
    ],
)
def test_a_target_inside_namespaces_is_frozen_by_its_fully_qualified_name(helper, formal_stmt, name, target):
    row = proofnet_row(header="import Mathlib", helper=helper, formal_stmt=formal_stmt, name=name)
    frozen = contract(converted_task(PROOFNET, row))
    assert frozen["target"] == target
    expected = 'namespace Foo\n \ndef s : String := "end"' if helper.startswith("namespace Foo\n/- end -/") else helper
    assert frozen["prefix"] == f"import Mathlib\n\n{expected}"


@pytest.mark.parametrize(
    ("header", "prefix"),
    [
        (
            "/- Copyright. -/\nmodule\n\npublic import Mathlib.Tactic\n\n@[expose] public section",
            "import Mathlib.Tactic\n\n@[expose] public section",
        ),
        (
            "module\n\npublic meta import Mathlib.Tactic\nmeta import Mathlib.Logic.Basic",
            "import Mathlib.Tactic\nimport Mathlib.Logic.Basic",
        ),
        ("module public import Mathlib.Tactic\npublic\nmeta import Mathlib", "import Mathlib.Tactic\nimport Mathlib"),
    ],
    ids=["public_import", "meta_import", "one_line_and_split_modifiers"],
)
def test_a_module_file_is_frozen_as_the_plain_file_it_reads_as(header, prefix):
    frozen = contract(converted_task(PROOFNET, proofnet_row(header=header)))
    assert frozen["prefix"] == prefix


def test_the_graded_block_is_the_last_lean_block_then_the_last_block_then_the_reply():
    assert proof_block("Thinking.\n```lean4\nby\n  simp\n```\nDone.") == "by\n  simp"
    assert proof_block("```lean4\nby\n  simp\n```\n```\nno goals\n```") == "by\n  simp"
    assert proof_block("```\nby\n  decide\n```") == "by\n  decide"
    assert proof_block("by\n  simp\n") == "by\n  simp"


def test_a_proof_term_goes_inside_the_declaration_in_parentheses():
    candidate = candidate_source(ADD_ZERO, "by\n  simp")
    assert candidate == "import Mathlib\n\ntheorem t (n : Nat) : n + 0 = n :=\n  (\n    by\n      simp\n  )\n"


def test_a_restated_theorem_replaces_everything_after_the_imports():
    block = "import Mathlib\n\ntheorem t (n : Nat) : n + 0 = n := by\n  simp"
    assert candidate_source(ADD_ZERO, block) == "import Mathlib\n\ntheorem t (n : Nat) : n + 0 = n := by\n  simp\n"


@pytest.mark.parametrize(
    ("block", "restated"),
    [
        ("theorem t (n : Nat) : n + 0 = n := by\n  simp", True),
        ("set_option maxRecDepth 2048 in theorem t (n : Nat) : n + 0 = n := by\n  simp", True),
        ("open Nat in\n@[simp] theorem t (n : Nat) : n + 0 = n := by\n  simp", True),
        ("by\n  /- theorem t : True := trivial -/\n  simp", False),
        ("by\n  simp -- theorem t", False),
        ('by\n  let _msg := "theorem t"\n  simp', False),
        ("by\n  exact other_t", False),
        ("by\n  have «theorem» : True → True := id\n  have t : True := trivial\n  exact «theorem» t", False),
        ("by\n  have «lemma» : True → True := id\n  exact «lemma» trivial", False),
    ],
)
def test_a_reply_restates_the_target_only_with_a_declaration_outside_comments_and_strings(block, restated):
    assert declares_target(block, "t") is restated


@pytest.mark.parametrize(
    ("block", "restated"),
    [
        ("theorem t : True := trivial", True),
        ("theorem B.t : True := trivial", True),
        ("theorem A.B.t : True := trivial", True),
        ("theorem _root_.A.B.t : True := trivial", True),
        ("protected theorem t : True := trivial", True),
        ("theorem «t» : True := trivial", True),
        ("theorem A.«B».t : True := trivial", True),
        ("theorem t.{u} : True := trivial", True),
        ("theorem _root_.t : True := trivial", False),
        ("theorem _root_.B.t : True := trivial", False),
        ("theorem «t u» : True := trivial", False),
        ("theorem C.t : True := trivial", False),
        ("theorem t.u : True := trivial", False),
        ("theorem tt : True := trivial", False),
        ("by\n  exact A.B.t", False),
    ],
)
def test_a_reply_restates_a_namespaced_target_by_its_full_name_or_a_dotted_suffix(block, restated):
    assert declares_target(block, "A.B.t") is restated


NAMESPACED = Contract(prefix="import Mathlib\n\nnamespace A", statement="theorem t : True :=", target="A.t")


def test_a_restated_module_file_compiles_as_a_plain_file_after_the_prefixs_imports():
    block = "module\n\npublic import Mathlib.Tactic\nmeta import Mathlib\n\n@[expose] public section\n\nnamespace A"
    block += "\n\ntheorem t : True := trivial\n\nend A"
    expected = "import Mathlib\n\n@[expose] public section\n\nnamespace A\n\ntheorem t : True := trivial\n\nend A\n"
    assert candidate_source(NAMESPACED, block) == expected


@pytest.mark.parametrize(
    "header",
    [
        "module -- the module system",
        "/- a header comment -/ module",
        "/- one\n  two -/\nmodule",
        "module public import Mathlib.Tactic",
        "module\npublic\nmeta\nimport Mathlib.Tactic",
    ],
    ids=["line_comment", "leading_block_comment", "multiline_comment", "one_line_header", "split_modifiers"],
)
def test_a_restated_module_line_is_dropped_whatever_comments_surround_it(header):
    block = f"{header}\n\npublic import Mathlib\n\nnamespace A\n\ntheorem t : True := trivial\n\nend A"
    expected = "import Mathlib\n\nnamespace A\n\ntheorem t : True := trivial\n\nend A\n"
    assert candidate_source(NAMESPACED, block) == expected


@pytest.mark.parametrize(
    ("body", "compiled"),
    [
        ("theorem A.t : True := by\n  module", None),
        ("theorem A.t : True := by\n  have : True := by\n    module\n  trivial", None),
        ('theorem A.t : True := by\n  let s := "\nimport Foo\nmodule\n"\n  trivial', None),
        ("theorem A.t : True := by\n  /- first -/ skip\n              trivial", None),
        (
            "/- one\n  two -/ theorem A.t : True := by\n  -- a step\n  trivial",
            "         theorem A.t : True := by\n  -- a step\n  trivial",
        ),
    ],
    ids=["module_tactic", "nested_module_tactic", "header_words_in_a_string", "comment_before_tactic", "comments"],
)
def test_a_restated_file_is_compiled_as_written_after_its_header(body, compiled):
    candidate = candidate_source(NAMESPACED, f"module\npublic import Mathlib\n\n{body}")
    assert candidate == f"import Mathlib\n\n{compiled or body}\n"


@pytest.mark.parametrize(
    ("source", "module", "imports", "plain", "first_command"),
    [
        ("import Mathlib\ntheorem t : True := trivial", False, ("Mathlib",), True, "theorem"),
        ("module public import Mathlib.Tactic\n@[expose] public section", True, ("Mathlib.Tactic",), False, "@[expose]"),
        (
            "module\npublic\nimport Mathlib\npublic meta import Mathlib.Tactic\npublic section",
            True,
            ("Mathlib", "Mathlib.Tactic"),
            False,
            "public",
        ),
        ("/- c -/ import Mathlib -- c\n/-- doc -/ def x := 1", False, ("Mathlib",), True, "def"),
        ("import Mathlib\nimport all Mathlib.Tactic\ndef x := 1", False, ("Mathlib", "Mathlib.Tactic"), False, "def"),
        ("theorem t : True := trivial", False, (), True, "theorem"),
    ],
    ids=["plain", "one_line_module", "split_modifiers", "comments", "import_all", "no_header"],
)
def test_the_file_header_is_read_as_lean_reads_it(source, module, imports, plain, first_command):
    header = file_header(source)
    assert (header.module, header.imports, header.plain) == (module, imports, plain)
    assert source[header.end :].startswith(first_command)


def test_a_restated_module_file_with_crlf_line_ends_loses_its_header():
    block = "module\r\npublic import Mathlib\r\n\r\ntheorem A.t : True := trivial\r\n"
    candidate = candidate_source(NAMESPACED, block)
    assert candidate.startswith("import Mathlib\n\n")
    assert "module" not in candidate and "public" not in candidate


def test_comments_end_at_character_literals_and_guillemet_names():
    assert without_comments("def q : Char := '\"' -- c\n", keep_strings=False) == "def q : Char := ' '  \n"
    assert without_comments("λ'\"' -- c", keep_strings=False) == "λ' '  "
    assert without_comments("h℘'\"' -- c", keep_strings=False) == 'h℘\'""'
    assert without_comments("def «a -- b» := h' -- c") == "def «a -- b» := h'  "
    assert without_comments("x := '\\'' /- c -/ 1") == "x := '\\''   1"


def test_comments_can_be_blanked_in_place():
    assert blank_comments('a /- b\n c -/ d -- e\n"f -- g"') == 'a     \n      d     \n"f -- g"'


def test_a_proof_term_stays_inside_the_prefixs_namespace():
    assert (
        candidate_source(NAMESPACED, "trivial")
        == "import Mathlib\n\nnamespace A\n\ntheorem t : True :=\n  (\n    trivial\n  )\n"
    )


def test_a_contract_with_a_module_header_is_a_grader_failure():
    config = {"prefix": "/- c -/\nmodule\n\npublic import Mathlib", "statement": "theorem t : True :=", "target": "t"}
    with pytest.raises(GraderFailure):
        Contract.from_config(config)


def test_a_repeated_exercise_is_left_out():
    result = convert_row(PROOFNET, proofnet_row(index=351))
    assert isinstance(result, ImportRejection)
    assert result.reason == "repeated_exercise"


PROOF_BYTES, REPLY_BYTES = 1 << 16, 1 << 20
SLOW_BLOCKS = {
    "blank_lines": "\n" * PROOF_BYTES,
    "open_in_per_line": "open X in\n" * (PROOF_BYTES // 10),
    "open_in_one_line": "open X in " * (PROOF_BYTES // 10),
    "open_without_in": "open " + "X " * (PROOF_BYTES // 2),
    "set_option_per_line": "set_option a b in\n" * (PROOF_BYTES // 18),
    "attributes_per_line": "@[simp]\n" * (PROOF_BYTES // 8),
    "open_attributes": "@[" * (PROOF_BYTES // 2),
    "spaces_then_import": " " * PROOF_BYTES + "import",
    "indented_lines": " \n" * (PROOF_BYTES // 2),
    "escaped_quotes": '"' + '\\"' * (PROOF_BYTES // 2),
    "quote_backslash": '"\\' * (PROOF_BYTES // 2),
    "open_block_comments": "/-" * (PROOF_BYTES // 2),
    "line_comments": "--\n" * (PROOF_BYTES // 3),
    "theorem_keywords": "theorem " * (PROOF_BYTES // 8),
    "qualified_theorems": "theorem A.B." * (PROOF_BYTES // 12),
    "public_modifiers": "public " * (PROOF_BYTES // 7),
    "public_meta_lines": "public meta \n" * (PROOF_BYTES // 13),
    "module_lines": "module \n" * (PROOF_BYTES // 8),
    "character_quotes": "'\"" * (PROOF_BYTES // 2),
    "open_guillemets": "«" * (PROOF_BYTES // 2),
    "primes": "h'" * (PROOF_BYTES // 2),
    "imports": "import " * (PROOF_BYTES // 7),
    "modifiers": "public meta " * (PROOF_BYTES // 12),
    "guillemet_names": "theorem «t» " * (PROOF_BYTES // 12),
}
"""Proof blocks of the largest graded size shaped to make a backtracking pattern slow."""


@pytest.mark.parametrize("block", list(SLOW_BLOCKS.values()), ids=list(SLOW_BLOCKS))
def test_a_proof_block_is_read_in_linear_time_before_any_step(block):
    start = time.monotonic()
    without_comments(block)
    declares_target(block, "t")
    declares_target(block, "A.B.t")
    candidate_source(ADD_ZERO, block)
    candidate_source(NAMESPACED, block)
    file_header(block)
    blank_comments(block)
    assert time.monotonic() - start < 2


@pytest.mark.parametrize(
    "reply",
    [
        "```lean4\n" * (REPLY_BYTES // 9),
        "```" * (REPLY_BYTES // 3),
        "`" * REPLY_BYTES,
        "\n" * REPLY_BYTES,
        "```" + " " * REPLY_BYTES,
    ],
    ids=["open_fences", "bare_fences", "backticks", "newlines", "fence_then_blanks"],
)
def test_a_reply_is_read_in_linear_time_before_any_step(reply):
    start = time.monotonic()
    proof_block(reply)
    assert time.monotonic() - start < 2


ACCEPTED = {"ok": True, "targets": [{"name": "t", "ok": True, "mode": "prove", "axioms": ["propext"]}]}


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        (ACCEPTED, True),
        ({"ok": False, "targets": [{"name": "t", "ok": False, "mode": "prove", "axioms": []}]}, False),
        ({"ok": True, "targets": [{"name": "t", "ok": True, "mode": "prove", "axioms": ["cheat"]}]}, False),
        ({"ok": True, "targets": [{"name": "t", "ok": True, "mode": "negation", "axioms": []}]}, False),
    ],
    ids=["accepted", "rejected", "other_axiom", "not_proving_mode"],
)
def test_a_well_formed_verdict_scores_only_a_proof_with_the_standard_axioms(verdict, expected):
    assert accepted(verdict, "t") is expected


@pytest.mark.parametrize(
    "verdict",
    [
        [],
        {"ok": True},
        {"ok": True, "targets": [{"name": "t", "ok": True, "axioms": []}]},
        {"ok": True, "targets": [{"name": "t", "ok": "yes", "mode": "prove", "axioms": []}]},
        {"ok": True, "targets": [{"name": "t", "ok": True, "mode": "prove", "axioms": [1]}]},
        {"ok": False, "targets": [{"name": "u", "ok": False, "mode": "prove", "axioms": []}]},
        {"ok": False, "reference_error": True, "error": "bad reference", "targets": []},
    ],
    ids=["not_an_object", "no_targets", "no_mode", "ok_not_boolean", "axiom_not_text", "other_target", "reference"],
)
def test_a_malformed_verdict_is_a_grader_failure(verdict):
    with pytest.raises(GraderFailure):
        accepted(verdict, "t")


def test_the_proofnet_eval_is_left_out_of_default_campaigns():
    proofnet = proofs.sources()[0].name
    assert proofnet not in _selected_sources(())
    assert proofnet in _selected_sources((proofnet,))


def test_root_copies_only_a_regular_file_the_candidate_left_and_never_fails_as_the_grader(tmp_path):
    (tmp_path / "data").write_bytes(b"{}")
    os.mkfifo(tmp_path / "pipe")
    (tmp_path / "folder").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "data")
    assert copy_untrusted(tmp_path / "data", tmp_path / "copy", 16)
    assert (tmp_path / "copy").read_bytes() == b"{}"
    for source in ("missing", "pipe", "folder", "link"):
        assert not copy_untrusted(tmp_path / source, tmp_path / f"{source}.copy", 16)
    assert not copy_untrusted(tmp_path / "data", tmp_path / "no-such-directory" / "copy", 16)
    assert not copy_untrusted(tmp_path / "data", tmp_path / "small", 1)


def test_the_verdict_is_the_last_json_line_even_when_a_name_holds_a_line_separator():
    entry = {"name": "t", "ok": True, "mode": "prove", "axioms": ["propext\u2028"]}
    output = "replaying\n" + json.dumps({"ok": True, "targets": [entry]}, ensure_ascii=False) + "\n"
    assert json.loads(verdict_line(output)) == {"ok": True, "targets": [entry]}
    assert verdict_line("no verdict\n") is None


def auxspec_row(**fields):
    return {
        "task_id": "auxspec-test/is-zero/equivalence",
        "problem_id": "is-zero",
        "family_id": "zero",
        "difficulty": "easy",
        "known_issues": [],
        "split": "train",
        "kind": "equivalence",
        "checker_simp_proves": True,
        "problem_statement": "Check whether a number is zero.",
        "lean_prefix": "import Mathlib\n\ndef checkZero (n : Nat) : Bool := n == 0",
        "lean_statement": "theorem check_iff_spec (n : Nat) : checkZero n ↔ n = 0 :=",
        "lean_target": "check_iff_spec",
        "reference_proof": "```lean4\nby simp [checkZero]\n```",
        **fields,
    }


def test_auxspec_keeps_the_fenced_proof_out_of_the_prompt_and_marks_original_test_problems():
    row = auxspec_row()
    task = converted_task(AUXSPEC, row)
    assert contract(task) == {key: row[f"lean_{key}"] for key in ("prefix", "statement", "target")}
    prompt = task.context.events[0]
    assert isinstance(prompt, TextMessage)
    assert row["lean_statement"] + " by\n  sorry" in prompt.content
    assert "by simp [checkZero]" not in prompt.content
    golden = auxspec.reference_proof(task).event
    assert isinstance(golden, TextMessage)
    assert golden.content == row["reference_proof"]
    assert task.labels == {
        "auxspec.source": "auxspec-test",
        "auxspec.kind": "equivalence",
        "auxspec.family_id": "zero",
        "auxspec.checker_simp": "proved",
    }


def test_auxspec_correctness_has_no_checker_simp_result():
    row = auxspec_row(
        task_id="auxspec-test/is-zero/correctness",
        kind="correctness",
        checker_simp_proves=None,
        lean_statement="theorem is_zero_correct : checkZero 0 :=",
        lean_target="is_zero_correct",
        reference_proof="```lean4\nby rfl\n```",
    )
    task = converted_task(AUXSPEC, row)
    assert task.labels["auxspec.kind"] == "correctness"
    assert "auxspec.checker_simp" not in task.labels


@pytest.mark.parametrize(
    "fields, reason",
    [
        ({"split": "test"}, "unexpected_split"),
        ({"reference_proof": ""}, "missing_input"),
        ({"lean_target": "wrong"}, "ambiguous_target"),
    ],
)
def test_auxspec_rejects_held_out_or_incomplete_rows(fields, reason):
    result = convert_row(AUXSPEC, auxspec_row(**fields))
    assert isinstance(result, ImportRejection)
    assert result.reason == reason


def test_a_numina_row_freezes_its_theorem_and_keeps_the_human_proof_for_the_golden_control(tmp_path, monkeypatch):
    row = with_passing_proof(monkeypatch, numina_row())
    task = converted_task(NUMINA, row, inputs=numina_inputs(tmp_path, row))
    assert contract(task) == {
        "prefix": "import Mathlib",
        "statement": "theorem algebra_1 (n : Nat) : n + 0 = n :=",
        "target": "algebra_1",
    }
    prompt = task.context.events[0]
    assert isinstance(prompt, TextMessage)
    assert "Show that adding zero" in prompt.content
    assert "Nat.add_zero" not in prompt.content
    golden = human_proof(task).event
    assert isinstance(golden, TextMessage)
    assert proof_block(golden.content) == row["formal_ground_truth"]


def test_the_golden_control_drops_the_human_proofs_comments_which_can_hold_code_fences(tmp_path, monkeypatch):
    proof = "import Mathlib\n\n/-! Example:\n```lean\nexample : True := trivial\n```\n-/\n"
    proof += "theorem algebra_1 (n : Nat) : n + 0 = n := by\n  exact Nat.add_zero n"
    row = with_passing_proof(monkeypatch, numina_row(formal_ground_truth=proof))
    task = converted_task(NUMINA, row, inputs=numina_inputs(tmp_path, row))
    golden = human_proof(task).event
    assert isinstance(golden, TextMessage)
    block = proof_block(golden.content)
    assert block.startswith("import Mathlib") and block.endswith("exact Nat.add_zero n")
    assert declares_target(block, "algebra_1")


@pytest.mark.parametrize(
    ("formal_statement", "prefix", "statement"),
    [
        (
            "import Mathlib\nset_option maxHeartbeats 400000 in\ntheorem algebra_1 (n : Nat) : n + 0 = n := by",
            "import Mathlib",
            "set_option maxHeartbeats 400000 in\ntheorem algebra_1 (n : Nat) : n + 0 = n :=",
        ),
        (
            "import Mathlib\nopen Nat\n\n/-- Adding zero. -/\n@[simp] theorem algebra_1 (n : Nat) : n + 0 = n := by",
            "import Mathlib\nopen Nat",
            "@[simp] theorem algebra_1 (n : Nat) : n + 0 = n :=",
        ),
        (
            "import Mathlib\ndef f (n : Nat) : Nat := n + 0\ntheorem algebra_1 (n : Nat) : f n = n := by",
            "import Mathlib\ndef f (n : Nat) : Nat := n + 0",
            "theorem algebra_1 (n : Nat) : f n = n :=",
        ),
    ],
    ids=["set_option_in", "open_docstring_attribute", "helper_definition"],
)
def test_a_numina_statement_freezes_its_last_theorem_after_its_prefix(
    formal_statement, prefix, statement, tmp_path, monkeypatch
):
    row = with_passing_proof(monkeypatch, numina_row(formal_statement=formal_statement))
    frozen = contract(converted_task(NUMINA, row, inputs=numina_inputs(tmp_path, row)))
    assert (frozen["prefix"], frozen["statement"].strip(), frozen["target"]) == (prefix, statement, "algebra_1")


def test_eval_overlap_matches_statements_that_differ_only_in_binder_names_and_spacing():
    ours = statement_key("theorem algebra_1 (a b : Nat) (h0 : a = b) : a ^ 2 = b^2 := by")
    theirs = statement_key("theorem aime_1 (x y : Nat) (h1 : x = y) : x^2 = y ^ 2 := rfl")
    assert ours is not None and ours == theirs
    assert ours != statement_key("theorem aime_2 (x y : Nat) (h1 : x = y) : x ^ 3 = y ^ 3 := by")


def test_the_reviewed_eval_overlaps_are_left_out_of_training():
    assert REVIEWED_OVERLAPS.keys() <= EVAL_OVERLAP


def test_the_fixture_rows_used_as_golden_controls_have_passing_proofs():
    assert all(numina_proof_key(row) in PASSING_PROOFS for row in NUMINA_ROWS)


def test_the_reply_checks_drop_the_fixture_row_with_contradictory_hypotheses_and_label_the_others(tmp_path):
    inputs = numina_inputs(tmp_path)
    contradictory, *kept = NUMINA_ROWS
    rejection = convert_row(NUMINA, contradictory, inputs=inputs)
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "contradictory_hypotheses"
    labels = [converted_task(NUMINA, row, inputs=inputs).labels for row in kept]
    assert labels == [{FIXED_REPLY_LABEL: "not_proved"}, {FIXED_REPLY_LABEL: "proved"}]


def test_a_task_without_a_reply_outcome_fails_conversion(tmp_path, monkeypatch):
    row = with_passing_proof(monkeypatch, numina_row())
    with pytest.raises(ValueError, match="no outcome"):
        convert_row(NUMINA, row, inputs=numina_inputs(tmp_path))


def test_reply_checks_compiled_for_another_reply_fail_conversion(tmp_path, monkeypatch):
    inputs = numina_inputs(tmp_path)
    monkeypatch.setattr(numina, "REPLIES", {**numina.REPLIES, "fixed_reply": "by\n  simp"})
    with pytest.raises(ValueError, match="other replies"):
        convert_row(NUMINA, NUMINA_ROWS[1], inputs=inputs)


@pytest.mark.parametrize("flag", sorted(REJECTED_FLAGS))
def test_a_statement_the_judges_find_vacuous_or_giving_the_answer_away_is_left_out(flag, tmp_path, monkeypatch):
    row = with_passing_proof(monkeypatch, numina_row())
    monkeypatch.setattr(numina, "STATEMENT_FLAGS", {numina_proof_key(row): flag})
    rejection = convert_row(NUMINA, row, inputs=numina_inputs(tmp_path, row))
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == f"judged_{flag}"


@pytest.mark.parametrize("flag", [StatementFlag.WEAKER, StatementFlag.DIFFERENT])
def test_a_statement_the_judges_find_weaker_or_different_keeps_their_verdict_as_a_label(flag, tmp_path, monkeypatch):
    row = with_passing_proof(monkeypatch, numina_row())
    monkeypatch.setattr(numina, "STATEMENT_FLAGS", {numina_proof_key(row): flag})
    task = converted_task(NUMINA, row, inputs=numina_inputs(tmp_path, row))
    assert task.labels == {FIXED_REPLY_LABEL: "not_proved", STATEMENT_FLAG_LABEL: flag}


def test_the_pinned_statement_flags_name_tasks_of_the_recipe():
    assert set(STATEMENT_FLAGS) <= PASSING_PROOFS


@pytest.mark.parametrize(
    ("returncode", "output", "outcome"),
    [
        (0, "", ReplyOutcome.PROVED),
        (0, "Task.lean:7:6: warning: Unused tactic linter: `intros` does nothing", ReplyOutcome.PROVED),
        (0, "Task.lean:3:8: warning: declaration uses 'sorry'", ReplyOutcome.NOT_PROVED),
        (1, "Task.lean:9:6: error: `grind` failed", ReplyOutcome.NOT_PROVED),
        (1, "INTERNAL PANIC: out of memory", ReplyOutcome.UNKNOWN),
        (-9, "", ReplyOutcome.UNKNOWN),
        (None, "", ReplyOutcome.UNKNOWN),
    ],
    ids=["proved", "linter_warning", "sorry", "lean_error", "crash", "killed", "timeout"],
)
def test_a_fixed_reply_compile_reads_as_the_grader_scores_it(returncode, output, outcome):
    result = None if returncode is None else subprocess.CompletedProcess([], returncode, stdout=output, stderr="")
    assert reply_outcome(result) == outcome


def test_only_a_proved_contradiction_drops_a_task_and_every_other_task_keeps_its_fixed_reply_outcome():
    def checked(key: str, contradiction: str, fixed_reply: str) -> dict:
        return {"row": key, "key": key, "status": "checked", "contradiction": contradiction, "fixed_reply": fixed_reply}

    results = [
        checked("a", "proved", "proved"),
        checked("b", "unknown", "not_proved"),
        checked("c", "not_proved", "proved"),
        checked("d", "not_proved", "unknown"),
        {"row": "e", "status": "rejected", "reason": "eval_overlap"},
    ]
    provenance = {"source": "numina", "revision": "r", "sha256": "s", "lean": "l", "mathlib": "m"}
    record = replies_record(provenance, results)
    assert record["contradictory"] == ["a"]
    assert record["contradiction_unknown"] == ["b"]
    assert record["fixed_reply"] == {"proved": ["c"], "not_proved": ["b"], "unknown": ["d"]}


def test_only_rows_with_a_human_statement_and_proof_are_selected():
    assert is_human_proof_row(numina_row(), None)
    assert not is_human_proof_row(numina_row(author="autoformalizer", ground_truth_type=None), None)
    assert not is_human_proof_row(numina_row(ground_truth_type="statement"), None)


OLD_SUM = "theorem algebra_1 (s : Finset Nat) : \u2211 x in s, 0 = 0 := by"


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"uuid": "listed-unported"}, "prime_unported"),
        ({"uuid": "listed-misformalized"}, "prime_misformalized"),
        ({"uuid": min(EVAL_OVERLAP)}, "eval_overlap"),
        ({"uuid": min(UNCOMPILABLE)}, "does_not_compile"),
        ({"formal_statement": f"import Mathlib\n{OLD_SUM}"}, "old_big_operator_syntax"),
        ({"formal_ground_truth": f"import Mathlib\n{OLD_SUM}\n  simp"}, "old_big_operator_syntax"),
        (
            {"formal_ground_truth": "import Mathlib\ntheorem algebra_1 (n : Nat) : n + 0 = n := by\n  native_decide"},
            "unusable_proof",
        ),
        (
            {"formal_ground_truth": "import Mathlib\ntheorem algebra_1 (n : Nat) : n + 0 = n := by\n  sorry"},
            "unusable_proof",
        ),
        (
            {"formal_ground_truth": "import Mathlib\n#eval 1\ntheorem algebra_1 (n : Nat) : n + 0 = n := by\n  simp"},
            "unusable_proof",
        ),
        (
            {
                "formal_statement": (
                    "import Mathlib\nlemma h : True := by sorry\ntheorem algebra_1 (n : Nat) : n + 0 = n := by"
                )
            },
            "unproved_helper",
        ),
        (
            {"formal_statement": "import Mathlib\nimport Aesop\ntheorem algebra_1 (n : Nat) : n + 0 = n := by"},
            "non_mathlib_import",
        ),
        ({"source": "math_test"}, "held_out_split"),
        (
            {
                "formal_statement": (
                    "import Mathlib\nlemma h : True := trivial\ntheorem algebra_1 (n : Nat) : n + 0 = n := by"
                )
            },
            "solved_helper",
        ),
        (
            {"formal_statement": "import Mathlib\n#eval 1\ntheorem algebra_1 (n : Nat) : n + 0 = n := by"},
            "unusable_statement",
        ),
        ({}, "proof_does_not_compile"),
    ],
    ids=[
        "prime_unported",
        "prime_misformalized",
        "eval_overlap",
        "does_not_compile",
        "old_sum_in_statement",
        "old_sum_in_proof",
        "native_decide_proof",
        "sorry_proof",
        "proof_runs_code",
        "unproved_helper",
        "non_mathlib_import",
        "math_test_split",
        "solved_helper",
        "statement_runs_code",
        "proof_not_listed",
    ],
)
def test_a_numina_row_without_a_usable_statement_or_proof_is_rejected(fields, reason, tmp_path):
    inputs = numina_inputs(tmp_path, unported=["listed-unported"], misformalized=["listed-misformalized"])
    result = convert_row(NUMINA, numina_row(**fields), inputs=inputs)
    assert isinstance(result, ImportRejection)
    assert result.reason == reason


@pytest.mark.parametrize(
    ("source", "result", "unexpected"),
    [
        ("proofnet", {"row": 35, "status": "rejected", "reason": "no_sorry_proof"}, False),
        ("proofnet", {"row": 36, "status": "rejected", "reason": "no_sorry_proof"}, True),
        ("numina", {"row": "0:uuid", "status": "rejected", "reason": "eval_overlap"}, False),
        ("numina", {"row": "0:uuid", "status": "fails"}, True),
        ("numina", {"row": "0:uuid", "status": "timeout"}, True),
        ("proofnet", {"row": 1, "status": "validates"}, False),
    ],
    ids=["expected_rejection", "other_rejection", "numina_rejection", "fails", "timeout", "validates"],
)
def test_the_statement_check_fails_on_a_reference_that_does_not_validate(source, result, unexpected):
    assert failed_unexpectedly(source, result) is unexpected


class StubSteps:
    """Runs no command: every step ends as ``result``, and the names of the steps asked for are kept in ``calls``."""

    def __init__(self, result: StepResult) -> None:
        self.result, self.calls = result, []

    def run(self, step, argv, cwd, *, candidate=False, capture=False):
        self.calls.append(step)
        return self.result


def stub_result(tmp_path, exit_code, stopped, output="replaying\n") -> StepResult:
    (tmp_path / "step.log").write_text(output)
    (tmp_path / "step.out").write_text(output)
    return StepResult(exit_code, stopped, tmp_path / "step.log", tmp_path / "step.out")


def test_a_verify_step_that_runs_out_of_its_allowance_scores_zero_and_keeps_its_output(tmp_path):
    steps = StubSteps(stub_result(tmp_path, None, Stop.TIMEOUT, "importing Mathlib\nreplaying t\n"))
    reward, details = verify_candidate(ADD_ZERO, tmp_path / "ref.olean", tmp_path / "proof.json", steps)
    assert (reward, details["status"]) == (0.0, "verify_timeout")
    assert "replaying t" in details["output"]


@pytest.mark.parametrize(
    ("exit_code", "stopped", "output"),
    [(None, Stop.DEADLINE, "replaying\n"), (1, None, "uncaught exception\n"), (0, None, "{not json\n")],
    ids=["deadline", "exit_without_verdict", "malformed_verdict"],
)
def test_a_verify_step_without_a_verdict_is_a_grader_failure(exit_code, stopped, output, tmp_path):
    steps = StubSteps(stub_result(tmp_path, exit_code, stopped, output))
    with pytest.raises(GraderFailure):
        verify_candidate(ADD_ZERO, tmp_path / "ref.olean", tmp_path / "proof.json", steps)


def test_a_verify_step_with_a_verdict_scores_it(tmp_path):
    steps = StubSteps(stub_result(tmp_path, 0, None, f"replaying\n{json.dumps(ACCEPTED)}\n"))
    assert verify_candidate(ADD_ZERO, tmp_path / "ref.olean", tmp_path / "proof.json", steps)[0] == 1.0


@pytest.mark.parametrize(
    ("result", "outcome"),
    [
        ((0, None), None),
        ((None, Stop.TIMEOUT), Rejected),
        ((None, Stop.DEADLINE), GraderFailure),
        ((1, None), GraderFailure),
    ],
    ids=["removed", "too_slow", "deadline", "failed"],
)
def test_the_candidates_files_are_removed_within_their_own_allowance(result, outcome, tmp_path):
    steps = StubSteps(stub_result(tmp_path, *result))
    if outcome is None:
        remove_candidate(tmp_path / "candidate", steps)
    else:
        with pytest.raises(outcome):
            remove_candidate(tmp_path / "candidate", steps)
    assert steps.calls == ["cleanup"]


@pytest.mark.parametrize("step", sorted(STEP_SECONDS))
def test_a_step_is_stopped_at_its_allowance_only_while_the_deadline_leaves_a_margin(step):
    allowance = STEP_SECONDS[step]
    assert step_limit(step, allowance + STEP_MARGIN_SECONDS + 1) == (allowance, Stop.TIMEOUT)
    assert step_limit(step, allowance + STEP_MARGIN_SECONDS - 1) == (allowance + STEP_MARGIN_SECONDS - 1, Stop.DEADLINE)


def test_the_deadline_leaves_every_step_its_whole_allowance():
    assert DEADLINE_SECONDS >= sum(STEP_SECONDS.values()) + STEP_MARGIN_SECONDS + 20


class FinishedProcess:
    """A step's process that has already exited with ``returncode``."""

    def __init__(self, returncode: int = 0) -> None:
        self.returncode, self.pid = returncode, os.getpid()

    def poll(self) -> int:
        return self.returncode

    def wait(self) -> int:
        return self.returncode


def test_every_steps_log_exists_before_the_first_step_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(lean_grade, "WORK", tmp_path)
    steps = GraderSteps(time.monotonic(), "lean", "", 20000)
    assert all((steps.logs / f"{step}.{kind}").is_file() for step in STEP_SECONDS for kind in ("log", "out"))


@pytest.mark.parametrize(("exhausted_by", "status"), [("compile", "export_crashed"), ("export", "rejected")])
def test_a_candidate_that_uses_up_the_free_inodes_is_graded_not_a_grader_failure(
    exhausted_by, status, tmp_path, monkeypatch
):
    """From the end of the candidate's compile or export on, no new file or directory can be made, as when the
    candidate's files have taken every free inode; removing its directory frees them again."""
    monkeypatch.setattr(lean_grade, "WORK", tmp_path)
    monkeypatch.setattr(lean_grade, "stop_candidate", lambda uid: None)
    monkeypatch.setattr(os, "chown", lambda *args: None)
    exhausted, real_open, real_mkdir = [False], io.open, os.mkdir

    def no_new_file(file, mode="r", *args, **kwargs):
        if exhausted[0] and set(mode) & set("wax") and not os.path.exists(file):
            raise OSError(errno.ENOSPC, "No space left on device", str(file))
        return real_open(file, mode, *args, **kwargs)

    def no_new_directory(path, *args, **kwargs):
        if exhausted[0]:
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return real_mkdir(path, *args, **kwargs)

    def run_step(argv, cwd, stdout, **kwargs):
        cwd = Path(cwd)
        if str(EXPORT_BIN) in argv and cwd.name == "reference":
            (cwd / PROOF_DATA).write_text(json.dumps({"constants": [], "exprs": [], "levels": []}))
        elif str(EXPORT_BIN) in argv:
            try:
                (cwd / PROOF_DATA).write_text(json.dumps({"constants": [], "exprs": [], "levels": []}))
            except OSError:
                return FinishedProcess(1)
            exhausted[0] = True
        elif argv[0] == str(RM):
            shutil.rmtree(argv[-1])
            exhausted[0] = False
        elif cwd.name == "verify":
            stdout.write(b'{"ok": false, "targets": [{"name": "t", "ok": false, "mode": "prove", "axioms": []}]}\n')
        else:
            (cwd / OBJECT_FILE).write_text("compiled")
            exhausted[0] = exhausted_by == "compile" and cwd.name == "candidate"
        return FinishedProcess()

    monkeypatch.setattr(io, "open", no_new_file)
    monkeypatch.setattr(os, "mkdir", no_new_directory)
    monkeypatch.setattr(lean_grade.subprocess, "Popen", run_step)
    steps = GraderSteps(time.monotonic(), "lean", "", 20000)
    reward, details = grade(ADD_ZERO, b"```lean4\nby\n  simp\n```", steps)
    assert (reward, details["status"]) == (0.0, status)


class ProofData:
    """Proof data as ``lean-export`` writes it: declarations, and the expression and universe-level tables they
    name by position, built from terms given as the rows ``lean-export`` writes for them."""

    def __init__(self) -> None:
        self.constants: list[dict] = []
        self.expressions: list[list] = []
        self.levels: list[list] = []

    def expression(self, *row: object) -> int:
        self.expressions.append(list(row))
        return len(self.expressions) - 1

    def definition(self, name: str, type_: int, value: int) -> None:
        self.constants.append(
            {
                "name": name.split("."),
                "params": [],
                "kind": "def",
                "type": type_,
                "value": value,
                "hints": ["regular", 1],
                "safety": "safe",
                "all": [],
            }
        )

    def theorem(self, name: str, type_: int, value: int) -> None:
        self.constants.append(
            {"name": name.split("."), "params": [], "kind": "theorem", "type": type_, "value": value, "all": []}
        )

    def data(self) -> dict:
        return {"constants": self.constants, "exprs": self.expressions, "levels": self.levels}


def helper_module(*, first: str = "helper") -> dict:
    """Proof data for ``def helper : Nat := 1`` and ``theorem t : True``, with ``first`` declared first."""
    data = ProofData()
    nat = data.expression("const", ["Nat"], [])
    one = data.expression("nat", 1)
    true = data.expression("const", ["True"], [])
    trivial = data.expression("const", ["trivial"], [])
    declarations = {"helper": lambda: data.definition("helper", nat, one), "t": lambda: data.theorem("t", true, trivial)}
    for name in (first, "t" if first == "helper" else "helper"):
        declarations[name]()
    return data.data()


def mutation(module: dict, declaration: int, **fields: object) -> dict:
    """``module`` with the ``declaration``'s fields replaced."""
    module["constants"][declaration].update(fields)
    return module


@pytest.mark.parametrize(
    ("changed", "field"),
    [
        (lambda module: mutation(module, 0, value=module["constants"][0]["value"] + 1), "value"),
        (lambda module: mutation(module, 0, type=module["constants"][0]["value"]), "type"),
        (lambda module: mutation(module, 0, kind="theorem"), "kind"),
        (lambda module: mutation(module, 0, params=[["u"]]), "params"),
        (lambda module: {**module, "constants": module["constants"][1:]}, "omitted"),
    ],
    ids=["changed_value", "changed_type", "changed_kind", "changed_universes", "omitted"],
)
def test_a_prefix_declaration_the_reply_changes_or_drops_is_a_mismatch(changed, field):
    assert changed_declaration(helper_module(), changed(helper_module()), "t") == Change("helper", field)


@pytest.mark.parametrize("first", ["helper", "t"], ids=["in_order", "reordered"])
def test_a_prefix_declaration_the_reply_keeps_as_the_same_kernel_term_keeps_the_point(first):
    assert changed_declaration(helper_module(), helper_module(first=first), "t") is None


def test_a_prefix_lemma_may_be_proved_differently_but_not_restated():
    def module(statement: str, proof: str) -> dict:
        data = ProofData()
        true, false = data.expression("const", ["True"], []), data.expression("const", ["False"], [])
        statements = {"True": true, "False": false}
        trivial = data.expression("const", ["trivial"], [])
        absurd = data.expression("app", ["const", ["False", "elim"], []], ["const", ["absurd"], []])
        data.theorem("lem", statements[statement], {"trivial": trivial, "absurd": absurd}[proof])
        data.theorem("t", true, trivial)
        return data.data()

    assert changed_declaration(module("True", "trivial"), module("True", "absurd"), "t") is None
    assert changed_declaration(module("True", "trivial"), module("False", "trivial"), "t") == Change("lem", "type")


def test_a_reply_that_adds_a_declaration_keeps_the_point():
    submission = helper_module()
    extra = dict(submission["constants"][0], name=["extra"])
    submission["constants"].append(extra)
    assert changed_declaration(helper_module(), submission, "t") is None


@pytest.mark.parametrize(
    ("proof", "matcher"), [("_proof_1", "match_1"), ("_proof_9", "match_4")], ids=["plain", "renumbered"]
)
def test_a_reply_that_renumbers_the_auxiliary_declarations_keeps_the_point(proof, matcher):
    def module(proof: str, matcher: str) -> dict:
        data = ProofData()
        nat = data.expression("const", ["Nat"], [])
        x = data.expression("bvar", 0)
        true = data.expression("const", ["True"], [])
        data.theorem(proof, true, nat)
        data.definition(matcher, nat, data.expression("lam", ["x"], nat, x, 0))
        data.definition(
            "helper",
            nat,
            data.expression("app", data.expression("const", [matcher], []), data.expression("const", [proof], [])),
        )
        data.theorem("t", true, nat)
        return data.data()

    assert changed_declaration(module("_proof_1", "match_1"), module(proof, matcher), "t") is None


def test_a_reply_that_changes_an_auxiliary_declaration_it_uses_is_a_mismatch():
    def module(matcher: str, identity: bool) -> dict:
        data = ProofData()
        nat = data.expression("const", ["Nat"], [])
        body = data.expression("bvar", 0) if identity else nat
        data.definition(matcher, nat, data.expression("lam", ["x"], nat, body, 0))
        data.definition("helper", nat, data.expression("const", [matcher], []))
        data.theorem("t", data.expression("const", ["True"], []), nat)
        return data.data()

    assert changed_declaration(module("match_1", True), module("match_4", True), "t") is None
    change = changed_declaration(module("match_1", True), module("match_4", False), "t")
    assert change is not None and (change.name, change.field) == ("helper", "value")


@pytest.mark.parametrize(
    "submission", [{}, {"constants": []}, {"constants": [], "exprs": []}, {"exprs": [], "levels": []}]
)
def test_proof_data_that_is_not_what_an_export_wrote_is_not_compared(submission):
    with pytest.raises(ValueError):
        changed_declaration(helper_module(), submission, "t")


def test_a_declaration_name_the_export_could_not_have_written_is_not_compared():
    submission = helper_module()
    submission["constants"][0]["name"] = "helper"
    with pytest.raises(ValueError):
        changed_declaration(helper_module(), submission, "t")
