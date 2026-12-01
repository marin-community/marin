# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lean proof sources freeze each statement into the contract the kernel-replay grader checks."""

import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import pytest
from finestore.rl.curation import SourceUse
from taskcompendium.models import CommandSemantics, EnvironmentRequirements, ScriptGrader, Source, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskforge.sandbox.image_builder import RegistryCredential

from experiments.post_training.task_curation.datasets.environments import LEAN_V4291_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean import (
    check_statements,
    numina,
    numina_ingest,
    proofs,
    renaissance,
    renaissance_ingest,
)
from experiments.post_training.task_curation.datasets.lean.check_statements import (
    failed_unexpectedly,
    replies_record,
    reply_outcome,
)
from experiments.post_training.task_curation.datasets.lean.eval_overlap import statement_key
from experiments.post_training.task_curation.datasets.lean.lean_grade import (
    Contract,
    GraderFailure,
    accepted,
    candidate_source,
    copy_untrusted,
    declares_target,
    proof_block,
    verdict_line,
    without_comments,
)
from experiments.post_training.task_curation.datasets.lean.numina import (
    EVAL_OVERLAP,
    FIXED_REPLY_LABEL,
    REJECTED_FLAGS,
    STATEMENT_FLAG_LABEL,
    STATEMENT_FLAGS,
    UNCOMPILABLE,
    ReplyOutcome,
    StatementFlag,
    human_proof,
    is_human_proof_row,
    passing_proofs,
)
from experiments.post_training.task_curation.datasets.lean.numina import proof_key as numina_proof_key
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.ingest_stages import conversion
from experiments.post_training.task_curation.ingest_stages.environment_build import ROLLOUT_REPOSITORY
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task
from experiments.post_training.task_curation.tests.lean_rows import (
    FIXTURE_PROVENANCE,
    NUMINA,
    NUMINA_ROWS,
    PROOFNET,
    contract,
    numina_inputs,
    numina_row,
    proofnet_row,
    with_passing_proof,
)

ADD_ZERO = Contract(
    prefix="import Mathlib", statement="theorem t (n : Nat) : n + 0 = n :=", target="t", lean_version="4.34.1"
)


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
        ({"helper": "namespace Foo"}, "opens_namespace"),
        ({"header": "import Mathlib\nimport SomethingElse"}, "non_mathlib_import"),
        ({"header": "import Mathlib Lean"}, "non_mathlib_import"),
        ({"formal_stmt": ""}, "missing_input"),
    ],
)
def test_a_statement_the_grader_cannot_freeze_is_a_source_defect(fields, reason):
    result = convert_row(PROOFNET, proofnet_row(**fields))
    assert isinstance(result, ImportRejection)
    assert result.reason == reason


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
    ],
)
def test_a_reply_restates_the_target_only_with_a_declaration_outside_comments_and_strings(block, restated):
    assert declares_target(block, "t") is restated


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
}
"""Proof blocks of the largest graded size shaped to make a backtracking pattern slow."""


@pytest.mark.parametrize("block", list(SLOW_BLOCKS.values()), ids=list(SLOW_BLOCKS))
def test_a_proof_block_is_read_in_linear_time_before_any_step(block):
    start = time.monotonic()
    without_comments(block)
    declares_target(block, "t")
    candidate_source(ADD_ZERO, block)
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


def test_proofnet_eval_waits_for_measurement_before_catalog_publication(monkeypatch):
    # A live exclusion claim would project the claim-only declaration instead of raising;
    # this test pins the no-claim path, where the measurement must exist first.
    monkeypatch.setattr("experiments.post_training.task_curation.source.manual_exclusion_claims", lambda _source_id: ())
    source = proofs.sources()[0]
    assert source.intended_use is SourceUse.EVAL
    with pytest.raises(ValueError, match="complete within-source deduplication census"):
        _ = source.declaration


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
    task = converted_task(NUMINA, row, inputs=numina_inputs(tmp_path, row))
    assert contract(task) == {
        "prefix": "import Mathlib",
        "statement": "theorem algebra_1 (n : Nat) : n + 0 = n :=",
        "target": "algebra_1",
        "lean_version": "4.34.1",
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


@pytest.mark.data_integration
def test_the_fixture_rows_used_as_golden_controls_have_passing_proofs():
    assert all(numina_proof_key(row) in passing_proofs() for row in NUMINA_ROWS)


def test_the_reply_checks_drop_the_fixture_row_with_contradictory_hypotheses_and_label_the_others(tmp_path, monkeypatch):
    with_passing_proof(monkeypatch, NUMINA_ROWS[0])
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
    with_passing_proof(monkeypatch, NUMINA_ROWS[1])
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


@pytest.mark.data_integration
def test_the_pinned_statement_flags_name_tasks_of_the_recipe():
    assert set(STATEMENT_FLAGS) <= passing_proofs()


def _staged_binding_inputs(monkeypatch, tmp_path) -> None:
    """Stub the binding's pinned side-input staging with the fixture rows' replies record."""
    staged = {}
    for name in numina.PRIME_LISTS:
        source = numina.prime_list_source(name)
        directory = tmp_path / name
        directory.mkdir()
        (directory / source.filename).write_bytes(gzip.compress(json.dumps([]).encode()))
        staged[name] = directory
    replies = numina_ingest.numina.replies_source()
    replies_directory = tmp_path / numina_ingest.SIDE_INPUT_REPLIES
    replies_directory.mkdir()
    contradictory, unproved, proved = (numina_proof_key(row) for row in NUMINA_ROWS)
    record = {
        "checked": {**FIXTURE_PROVENANCE, "replies": numina.REPLIES},
        "contradictory": [contradictory],
        "contradiction_unknown": [],
        "fixed_reply": {"proved": [proved], "not_proved": [unproved], "unknown": []},
    }
    (replies_directory / replies.filename).write_text(json.dumps(record))
    staged[numina_ingest.SIDE_INPUT_REPLIES] = replies_directory
    monkeypatch.setattr(numina_ingest, "staged_side_inputs", lambda: staged)


_BINDING_GRADER = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS,
    docker_image="ghcr.io/marin-community/rollout-images@sha256:" + "6" * 64,
)
_BINDING_ROW_SOURCE = Source(dataset="fixture", revision="1", row="0", importer_revision="1")


def test_the_numina_intake_binding_replays_the_campaign_conversion(tmp_path, monkeypatch):
    _staged_binding_inputs(monkeypatch, tmp_path)
    row = with_passing_proof(monkeypatch, NUMINA_ROWS[2])
    converted = numina_ingest.convert(
        RawRow(id=numina_proof_key(row), source=_BINDING_ROW_SOURCE, data=dict(row)),
        ConversionContext({}, _BINDING_GRADER),
    )
    assert isinstance(converted.grader, ScriptGrader)
    assert converted.labels == {FIXED_REPLY_LABEL: "proved"}
    held_out = dict(numina_row(source="math_test"))
    rejection = numina_ingest.convert(
        RawRow(id="held", source=_BINDING_ROW_SOURCE, data=held_out),
        ConversionContext({}, _BINDING_GRADER),
    )
    assert rejection.kind.value == "source_defect"
    assert rejection.reason == "held_out_split"


def test_the_numina_intake_binding_selects_human_proof_rows_only():
    assert numina_ingest.INGEST_CONVERTER.select(numina_row(), None)
    assert not numina_ingest.INGEST_CONVERTER.select(dict(numina_row(author="autoformalizer")), None)
    assert numina_ingest.INGEST_CONVERTER.grader is numina_ingest.LEAN_KERNEL_GRADER_IMAGE
    assert numina_ingest.INGEST_CONVERTER.controls is numina.NUMINA_CONTROLS


def test_the_v4291_mathlib_fetch_sets_the_origin_remote_its_cache_cli_requires():
    fragment = (LEAN_V4291_GRADER_PACKAGES.dockerfile).read_text()
    mathlib_block = fragment.split("RUN git init -q /tmp/prime-envs")[0]
    assert "git remote add origin https://github.com/leanprover-community/mathlib4.git" in mathlib_block
    assert "git fetch -q --depth 1 origin" in mathlib_block


def test_the_v4291_checker_backport_moves_both_call_sites_to_the_v4291_api():
    fragment = (LEAN_V4291_GRADER_PACKAGES.dockerfile).read_text()
    checker_block = fragment.split("RUN git init -q /tmp/prime-envs", 1)[1]
    # The heartbeat-budget argument v4.34.1 added to addDeclCore is dropped, and the
    # replacement is anchored so checker drift fails the build.
    drop_depth = "s/^    match env.addDeclCore 0 defaultMaxRecDepth.toUSize decl none with$/"
    assert drop_depth + "    match env.addDeclCore 0 decl none with/" in checker_block
    assert "grep -c 'match env.addDeclCore 0 decl none with' Main.lean" in checker_block
    # The kernel replay v4.34.1 provides becomes the fold Lean core's own replayConsts
    # performs internally at v4.29.1: dependency-ordered kernel addDeclCore calls, and
    # the replay API is verifiably gone after the sed.
    replace_replay = "s/^  let kenv ← try Kernel.Environment.replay toReplay env.toKernelEnv catch e =>$/"
    assert replace_replay + "  let mut kenv := env.toKernelEnv/" in checker_block
    assert "grep -c 'let mut kenv := env.toKernelEnv' Main.lean" in checker_block
    assert "! grep -q 'Kernel.Environment.replay' Main.lean" in checker_block
    assert "for n in dependencyOrder toReplay toReplay.keysArray do" in checker_block
    assert "match kenv.addDeclCore 0 decl none with" in checker_block
    assert "let some ci := toReplay[n]? | continue" in checker_block
    assert "grep -c 'kenv.addDeclCore 0 decl none' Main.lean" in checker_block


def test_the_family_grader_pins_the_fail_closed_proven_v4291_image():
    # The pin is the built image's digest, resolved as-is by the conversion; the receipt
    # proving the backported checker fails closed in exactly this image is archived at
    # the URI and SHA-256 the constant's docstring names.
    assert renaissance.LEAN_V4291_GRADER_IMAGE.image == (
        "envreg.208261-marin-gpu.coreweave.app/marin-community/rollout-images@sha256:"
        "4c7bceb7a1902722a2ac9e05f8d36a819a19e2f7b506a690ac7e215e5d7dc66c"
    )
    assert renaissance.LEAN_V4291_GRADER_IMAGE.dockerfile is None


def test_a_dockerfile_grader_environment_builds_through_the_iris_builder(monkeypatch, tmp_path):
    fragment = tmp_path / "fragment.Dockerfile"
    fragment.write_text("RUN echo toolchain\n")
    environment = Environment(requirements=("openapi-schema-validator==0.6.3",), dockerfile=fragment)
    captured = {}

    def fake_publish(context, repository, *, controller_url, credential):
        captured["dockerfile"] = (context / "Dockerfile").read_text()
        captured["entries"] = sorted(entry.name for entry in context.iterdir())
        captured["repository"] = repository
        captured["controller_url"] = controller_url
        return "envreg.test/marin-community/rollout-images@sha256:" + "7" * 64

    monkeypatch.setattr(conversion, "publish_with_builder", fake_publish)
    credential = RegistryCredential(registry="envreg.test", user="publisher", password="secret")
    grader = conversion.built_image_grader(
        environment, controller_url="https://controller.example", credential=credential
    )
    assert grader == EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="envreg.test/marin-community/rollout-images@sha256:" + "7" * 64,
    )
    assert "--from=" not in captured["dockerfile"]
    assert "COPY verifyit/ /opt/task-curation/runtime/verifyit" in captured["dockerfile"]
    assert captured["entries"] == sorted({"Dockerfile", "requirements.lock", "verifyit"})
    assert captured["repository"] == ROLLOUT_REPOSITORY
    assert captured["controller_url"] == "https://controller.example"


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
            {"formal_statement": "import Mathlib\nimport Plot\ntheorem algebra_1 (n : Nat) : n + 0 = n := by"},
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


RENAISSANCE_START_FILE = (
    "import Mathlib\n\n/-- A cardinality fact about finite sets. -/\n"
    "theorem card_fact (s : Finset \u2115) :\n    (s.image (fun x : \u2115 => 8 * x + 1)).card = s.card := by\n  sorry\n"
)
RENAISSANCE_TWO_THEOREMS = (
    "import Mathlib\n\n"
    "theorem helper (n : \u2115) : n + 0 = n := by\n  sorry\n\n"
    "theorem target (n : \u2115) : n + 0 = n := by\n  sorry\n"
)


def renaissance_row(**fields):
    """A Renaissance train ``prove`` row shaped like the pinned payload.

    The staged payload carries no split field — the row id's ``-t####`` tail marks the
    train split and ``-e####`` the eval split — so the fixture omits any ``split`` key.
    """
    row = {
        "id": "logic-and-sets-finset_card-d1-t0000",
        "kind": "prove",
        "env": "logic-and-sets",
        "family": "finset_card",
        "msc": "03",
        "difficulty": 1,
        "seed": 0,
        "path": "tasks/logic-and-sets/logic-and-sets-finset_card-d1-t0000",
        "instruction": "Prove a cardinality fact about finite sets.",
        "start_file": RENAISSANCE_START_FILE,
    }
    return {**row, **fields}


def test_a_renaissance_row_freezes_its_statement_at_the_declared_toolchain():
    contract = renaissance.row_contract(renaissance_row())
    assert contract.prefix == "import Mathlib"
    assert contract.statement.endswith(":=")
    assert contract.target == "card_fact"
    assert contract.lean_version == "4.29.1"


def test_a_renaissance_row_with_two_theorems_is_an_unproved_helper_exclusion():
    result = renaissance.row_contract(renaissance_row(start_file=RENAISSANCE_TWO_THEOREMS))
    assert isinstance(result, ImportRejection)
    assert result.reason == "unproved_helper"


def test_a_renaissance_row_defining_a_definition_is_not_a_proving_task():
    result = renaissance.row_contract(renaissance_row(kind="define"))
    assert isinstance(result, ImportRejection)
    assert result.reason == "not_a_proving_task"


def test_a_renaissance_row_with_old_big_operator_syntax_is_left_out():
    statement = "theorem t (s : Finset Nat) : \u2211 x in s, 0 = 0 := by\n  sorry\n"
    result = renaissance.row_contract(renaissance_row(start_file=f"import Mathlib\n\n{statement}"))
    assert isinstance(result, ImportRejection)
    assert result.reason == "old_big_operator_syntax"


def test_a_renaissance_row_without_the_required_inputs_is_left_out():
    result = renaissance.row_contract(renaissance_row(start_file=""))
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_input"


def test_a_renaissance_row_whose_statement_runs_code_is_left_out():
    statement = "run_cmd do\n  return ()\ntheorem t : True := by\n  sorry\n"
    result = renaissance.row_contract(renaissance_row(start_file=f"import Mathlib\n\n{statement}"))
    assert isinstance(result, ImportRejection)
    assert result.reason == "unusable_statement"


def test_the_renaissance_measurement_iterates_rows_with_their_solutions(tmp_path):
    for environment in renaissance.RENAISSANCE_ENVIRONMENTS:
        directory = tmp_path / "data" / environment
        directory.mkdir(parents=True)
        (directory / "train.jsonl").write_text("")
    (tmp_path / "data" / renaissance.RENAISSANCE_ENVIRONMENTS[0] / "train.jsonl").write_text(
        json.dumps(renaissance_row()) + "\n"
    )
    solution = tmp_path / renaissance_row()["path"] / "solution" / "Solution.lean"
    solution.parent.mkdir(parents=True)
    solution.write_text("import Mathlib\n\ntheorem card_fact := by sorry\n")
    rows = list(check_statements.renaissance_rows_with_solutions(tmp_path))
    assert len(rows) == 1
    row_id, data, contract = rows[0]
    assert row_id == "logic-and-sets-finset_card-d1-t0000"
    assert data["solution"].startswith("import Mathlib")
    assert contract.target == "card_fact"


def test_the_renaissance_measurement_digests_a_rows_root_directory(tmp_path, monkeypatch):
    # The renaissance rows argument is a repository checkout directory, not a file: the
    # measurement's provenance digests the tree in the reader's stable order. A
    # directory-rows run reached main() at revision de18f8af53 and crashed on
    # read_bytes() of a directory; this is the regression test.
    for environment in renaissance.RENAISSANCE_ENVIRONMENTS:
        directory = tmp_path / "data" / environment
        directory.mkdir(parents=True)
        (directory / "train.jsonl").write_text("")
    (tmp_path / "data" / renaissance.RENAISSANCE_ENVIRONMENTS[0] / "train.jsonl").write_text(
        json.dumps(renaissance_row()) + "\n"
    )
    solution = tmp_path / renaissance_row()["path"] / "solution" / "Solution.lean"
    solution.parent.mkdir(parents=True)
    solution.write_text("import Mathlib\n\ntheorem card_fact := by sorry\n")
    first = check_statements.rows_digest(tmp_path)
    assert len(first) == 64 and first != hashlib.sha256(b"").hexdigest()
    # Adding a file anywhere under the root changes the digest; so does a rename.
    other = tmp_path / "tasks" / "other" / "solution" / "Solution.lean"
    other.parent.mkdir(parents=True)
    other.write_text("theorem other := by sorry\n")
    assert check_statements.rows_digest(tmp_path) != first
    # A file rows argument (the numina and proofnet shape) still digests its bytes.
    single = tmp_path / "rows.parquet"
    single.write_bytes(b"parquet-bytes")
    assert check_statements.rows_digest(single) == hashlib.sha256(b"parquet-bytes").hexdigest()


def _staged_renaissance_binding(monkeypatch, tmp_path, *, fixed_reply_proved=()):
    """Stub the binding's registry documents and solution staging with one fixture row."""
    row = renaissance_row()
    provenance = {
        "revision": renaissance.RENAISSANCE_REVISION,
        "sha256": "0" * 64,
        "lean": "Lean (version 4.29.1, x86_64-unknown-linux-gnu, fixture)",
        "mathlib": "0" * 40,
    }
    proofs_document = {"checked": dict(provenance), "passing": [row["id"]]}
    replies_document = {
        "checked": {**provenance, "replies": {"fixed_reply": numina.FIXED_REPLY}},
        "fixed_reply": {
            "proved": sorted(fixed_reply_proved),
            "not_proved": [] if fixed_reply_proved else [row["id"]],
            "unknown": [],
        },
    }
    solution = tmp_path / row["path"] / "solution" / "Solution.lean"
    solution.parent.mkdir(parents=True)
    solution.write_text("import Mathlib\n\ntheorem card_fact := by\n  simp\n")
    monkeypatch.setattr(renaissance_ingest, "proofs_document", lambda: proofs_document)
    monkeypatch.setattr(renaissance_ingest, "replies_document", lambda: replies_document)
    monkeypatch.setattr(renaissance_ingest, "solutions_directory", lambda: tmp_path)
    renaissance_ingest.row_outcomes.cache_clear()
    return row


def test_the_renaissance_intake_binding_replays_the_measured_conversion(tmp_path, monkeypatch):
    row = _staged_renaissance_binding(monkeypatch, tmp_path)
    converted = renaissance_ingest.convert(
        RawRow(id=row["id"], source=_BINDING_ROW_SOURCE, data=dict(row)),
        ConversionContext({}, _BINDING_GRADER),
    )
    task = converted.task
    assert isinstance(task.grader, ScriptGrader)
    assert task.tags == ("lean", "proof", "kernel-replay", "lean-v4.29.1")
    assert task.grader.environment.docker_image == _BINDING_GRADER.docker_image
    reply = renaissance_ingest.human_proof(task)
    assert "theorem card_fact := by\n  simp" in reply.event.content


def test_the_renaissance_intake_binding_excludes_trivial_tactic_rows(tmp_path, monkeypatch):
    row = _staged_renaissance_binding(monkeypatch, tmp_path, fixed_reply_proved=(renaissance_row()["id"],))
    rejection = renaissance_ingest.convert(
        RawRow(id=row["id"], source=_BINDING_ROW_SOURCE, data=dict(row)),
        ConversionContext({}, _BINDING_GRADER),
    )
    assert rejection.kind.value == "source_defect"
    assert rejection.reason == "trivial_tactic"


def test_the_renaissance_intake_binding_excludes_unproved_helpers_as_source_defects(tmp_path, monkeypatch):
    row = _staged_renaissance_binding(monkeypatch, tmp_path)
    two = dict(row, start_file=RENAISSANCE_TWO_THEOREMS)
    rejection = renaissance_ingest.convert(
        RawRow(id="two", source=_BINDING_ROW_SOURCE, data=two),
        ConversionContext({}, _BINDING_GRADER),
    )
    assert rejection.kind.value == "source_defect"
    assert rejection.reason == "unproved_helper"


def test_the_renaissance_intake_binding_selects_train_prove_rows_only():
    assert renaissance_ingest.INGEST_CONVERTER.select(renaissance_row(), None)
    assert not renaissance_ingest.INGEST_CONVERTER.select(dict(renaissance_row(kind="define")), None)
    # The payload carries no split field: the eval split is the row id's ``-e####`` tail.
    eval_row = dict(renaissance_row(id="logic-and-sets-finset_card-d1-e0000"))
    assert not renaissance_ingest.INGEST_CONVERTER.select(eval_row, None)
    assert renaissance_ingest.INGEST_CONVERTER.grader is renaissance.LEAN_V4291_GRADER_IMAGE
    assert renaissance_ingest.INGEST_CONVERTER.controls is renaissance_ingest.RENAISSANCE_CONTROLS


def test_the_renaissance_intake_stages_solutions_from_the_pinned_snapshot(monkeypatch):
    """The staging must call the multi-file API: the single-file call rejects ``allow_patterns``.

    The staging's download is stubbed to materialize the eight ``train`` splits plus
    each prove row's solution, and the test drives the real ``solutions_directory``
    (only the download stubbed, not the staging itself), so a single-file API misuse
    fails here exactly as it failed in-region.
    """
    row = renaissance_row()
    rows = {
        environment: dict(row, path=f"tasks/{environment}/{environment}-finset_card-d1-t0000")
        for environment in renaissance.RENAISSANCE_ENVIRONMENTS
    }

    def stage(**kwargs):
        assert kwargs["repo_id"] == renaissance.RENAISSANCE_REPOSITORY
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["revision"] == renaissance.RENAISSANCE_REVISION
        local_dir = Path(kwargs["local_dir"])
        if kwargs["allow_patterns"] == ["data/*/train.jsonl"]:
            for environment, environment_row in rows.items():
                split = local_dir / "data" / environment / "train.jsonl"
                split.parent.mkdir(parents=True, exist_ok=True)
                split.write_text(json.dumps(environment_row) + "\n")
            return str(local_dir)
        assert sorted(kwargs["allow_patterns"]) == sorted(
            f"{environment_row['path']}/solution/Solution.lean" for environment_row in rows.values()
        )
        for environment_row in rows.values():
            solution = local_dir / environment_row["path"] / "solution" / "Solution.lean"
            solution.parent.mkdir(parents=True, exist_ok=True)
            solution.write_text("import Mathlib\n\ntheorem card_fact := by\n  simp\n")
        return str(local_dir)

    monkeypatch.setattr(renaissance_ingest, "snapshot_download", stage)
    renaissance_ingest.solutions_directory.cache_clear()
    staged = renaissance_ingest.solutions_directory()
    for environment_row in rows.values():
        assert (staged / environment_row["path"] / "solution" / "Solution.lean").read_text() == (
            "import Mathlib\n\ntheorem card_fact := by\n  simp\n"
        )
    renaissance_ingest.solutions_directory.cache_clear()
