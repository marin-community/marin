# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lean proof sources freeze each statement into the contract the kernel-replay grader checks."""

import json
import os
import time

import pytest
from taskcompendium.models import TextMessage
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets.lean import proofs
from experiments.post_training.task_curation.datasets.lean.check_statements import failed_unexpectedly
from experiments.post_training.task_curation.datasets.lean.eval_overlap import REVIEWED_OVERLAPS, statement_key
from experiments.post_training.task_curation.datasets.lean.lean_grade import (
    Contract,
    GraderFailure,
    accepted,
    blank_comments,
    candidate_source,
    copy_untrusted,
    declares_target,
    file_header,
    proof_block,
    verdict_line,
    without_comments,
)
from experiments.post_training.task_curation.datasets.lean.numina import (
    EVAL_OVERLAP,
    PASSING_PROOFS,
    UNCOMPILABLE,
    human_proof,
    is_human_proof_row,
)
from experiments.post_training.task_curation.datasets.lean.numina import proof_key as numina_proof_key
from experiments.post_training.task_curation.driver import _selected_sources
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task
from experiments.post_training.task_curation.tests.lean_rows import (
    NUMINA,
    NUMINA_ROWS,
    PROOFNET,
    contract,
    numina_row,
    prime_inputs,
    proofnet_row,
    with_passing_proof,
)

ADD_ZERO = Contract(prefix="import Mathlib", statement="theorem t (n : Nat) : n + 0 = n :=", target="t")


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


def test_a_numina_row_freezes_its_theorem_and_keeps_the_human_proof_for_the_golden_control(tmp_path, monkeypatch):
    row = with_passing_proof(monkeypatch, numina_row())
    task = converted_task(NUMINA, row, inputs=prime_inputs(tmp_path))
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
    task = converted_task(NUMINA, row, inputs=prime_inputs(tmp_path))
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
    frozen = contract(converted_task(NUMINA, row, inputs=prime_inputs(tmp_path)))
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
    inputs = prime_inputs(tmp_path, unported=["listed-unported"], misformalized=["listed-misformalized"])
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
