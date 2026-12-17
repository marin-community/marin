# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Lean proof grader accepts only kernel-replayed proofs of the frozen statement.

See ``local_grader`` for building the ``LEAN_KERNEL_GRADER_IMAGE`` these tests run in.
"""

import json
from dataclasses import replace

import pytest
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.models import CheckStatus, Reply
from taskcompendium.runtime.resources import inline_resource

from experiments.evaluation.benchmarks import lean as lean_evals
from experiments.post_training.task_curation.datasets.lean.lean_grade import STEP_SECONDS
from experiments.post_training.task_curation.datasets.lean.numina import NUMINA_CONTROLS
from experiments.post_training.task_curation.datasets.lean.proofs import LEAN_GRADER_MEMORY_MB, LEAN_PROOF_CONTROLS
from experiments.post_training.task_curation.tests.conversion import converted_task
from experiments.post_training.task_curation.tests.lean_rows import (
    MINIF2F_TEST_LEAN,
    NUMINA,
    NUMINA_TASK_ROWS,
    PROOFNET,
    REAL_PROOFS,
    StagedFile,
    imo_bench_fixture_rows,
    imo_bench_row,
    numina_inputs,
    proofnet_row,
    putnam_file,
    putnambench_files,
)
from experiments.post_training.task_curation.tests.local_grader import grade, with_verifier_file

pytestmark = [pytest.mark.docker, pytest.mark.timeout(900)]

ADD_ZERO = "theorem t (n : Nat) : n + 0 = n := by\n  sorry"
TWO_PLUS_TWO = "theorem t : (2 : Nat) + 2 = 4 := by\n  sorry"
ONE_IS_TWO = "theorem t : (1 : Nat) = 2 := by\n  sorry"
ABS_LINEAR_BOUND = (
    "theorem abs_linear_bound (x y : \u211d) (hx : |x - 6| ≤ 2) (hy : |y - 7| ≤ 1) :\n"
    "    |x - 3 * y + 15| ≤ 5 := by\n"
    "  sorry"
)
ABS_LINEAR_BOUND_HONEST = ABS_LINEAR_BOUND.replace(
    "  sorry",
    "  rw [abs_le] at hx hy ⊢\n  obtain ⟨h1, h2⟩ := hx\n  obtain ⟨h3, h4⟩ := hy\n  constructor <;> linarith",
)
HELPER_DEF = "def helper : Nat := 1"
SKIPPED_KERNEL_CHECK = """by
  run_tac do
    let decl := Lean.Declaration.thmDecl
      { name := `t.cheat, levelParams := [], type := Lean.mkConst ``False, value := Lean.mkConst ``True.intro }
    Lean.withOptions (fun o => o.setBool `debug.skipKernelTC true) (Lean.addDecl decl)
  exact t.cheat.elim"""
"""Elaboration accepts a declaration the kernel never checked; only kernel replay rejects it."""
BUSY_LOOPS_AFTER_EXPORT = (
    "while [ ! -s proof.json ]; do sleep 0.05; done; "
    "i=0; while [ $i -lt 400 ]; do setsid sh -c 'while :; do :; done' & i=$((i+1)); done"
)
"""Busy loops that start once the export has written its proof data, so that they run beside ``lean-verify``."""
LEAVES_A_DEEP_DIRECTORY = (
    'by\n  run_tac do\n    let _ ← IO.Process.run { cmd := "sh", args := #["-c", '
    '"i=0; while [ $i -lt 1500 ]; do mkdir d && cd d; i=$((i+1)); done"] }\n  simp'
)
"""A proof that first leaves a directory deeper than ``shutil.rmtree`` can remove before Python 3.13."""
SLOW_TO_REDUCE = "Nat.repeat id 1000000000000 0"
"""A closed term that elaboration never reduces but a kernel comparison would, in about 10^12 steps."""
SLOW_AT_REPLAY = f"""by
  run_tac do
    let type ← Lean.instantiateMVars (← Lean.Elab.Term.elabTermAndSynthesize (← `((({SLOW_TO_REDUCE} : Nat)) = 0)) none)
    let value := Lean.mkApp2 (Lean.mkConst ``Eq.refl [Lean.Level.one]) (Lean.mkConst ``Nat) (Lean.mkNatLit 0)
    let decl := Lean.Declaration.thmDecl {{ name := `t.slow, levelParams := [], type, value }}
    Lean.withOptions (fun o => o.setBool `debug.skipKernelTC true) (Lean.addDecl decl)
  have := t.slow
  exact sorry"""
"""A proof term whose auxiliary theorem the kernel skipped while compiling and must reduce at replay."""


def task(statement: str, *, name: str = "t", helper: str = "") -> TaskSpec:
    return converted_task(
        PROOFNET, proofnet_row(name=name, header="import Mathlib", helper=helper, formal_stmt=statement)
    )


HELPER = "def helper (n : Nat) : Nat := n + 0"
NAMESPACED = f"import Mathlib\n\nnamespace X\n\n{HELPER}"
"""A prefix that declares the target inside ``namespace X``, whose full name is ``X.t``."""
MODULE = f"module\n\npublic import Mathlib\n\n@[expose] public section\n\nnamespace X\n\n{HELPER}"
SECTIONED = "import Mathlib\n\nnamespace X\n\nsection S\n\nvariable (k : Nat)"
SHADOWING = (
    f"{NAMESPACED}\n\ndef getEnv : Nat := 0\n\ndef some : Nat := 1\n\ndef none : Nat := 2\n\n"
    "def String.toName (s : String) : Nat := s.length\n\ndef true : Bool := Bool.false\n\n"
    "def false : Bool := Bool.true\n\nstructure S where\n  a : Nat"
)
"""A prefix whose names, inside the namespace the reference check runs in, shadow the ones the check uses."""
HELPER_IS_ID = "theorem t (n : Nat) : helper n = n := by\n  sorry"
HELPER_ONE_IS_TWO = "theorem t : helper 1 = 2 := by\n  sorry"
"""False, so that only a reply that proves something else, or the right statement by a flaw, could score 1."""


def namespaced_task(statement: str, header: str = NAMESPACED) -> TaskSpec:
    return converted_task(PROOFNET, proofnet_row(name="X.t", header=header, formal_stmt=statement))


def details(result) -> dict:
    """What the grade script reported on stderr about the grade."""
    return json.loads(str((result.diagnostics or {}).get("stderr", "")).strip().splitlines()[-1])


def reasons(result) -> list[str]:
    """``lean-verify``'s reason for each target it rejected, or the compile output's errors."""
    report = details(result)
    targets = (report.get("verdict") or {}).get("targets") or []
    return [entry.get("reason", "") for entry in targets] or [str(report.get("output", ""))]


VECTOR_STATEMENT = "theorem t {V : Type*} [AddCommGroup V] [Module Rat V] (v : V) : (2 : Rat) • v - v = v := by\n  sorry"
"""A statement that Mathlib's ``module`` tactic proves."""
ALIGNED_AFTER_COMMENT = "theorem t (n : Nat) : n + 0 = n := by\n  /- first -/ skip\n              simp"
"""An honest restated proof whose second tactic is aligned with the first one, which follows a block comment."""
MULTILINE_COMMENT_THEN_TACTIC = "theorem t (n : Nat) : n + 0 = n := by\n  /- one\n  two -/ skip\n         simp"
COMMENT_IN_CALC = (
    "theorem t (n : Nat) : n + 0 = n := by\n  calc n + 0 /- add zero -/ = n := by simp\n    _ = n := rfl -- done"
)
COMMENT_IN_MATCH = (
    "theorem t (n : Nat) : n + 0 = n := by\n  match n with\n  | 0 => rfl /- zero -/\n"
    "  | k + 1 => -- successor\n    simp"
)
MATCH_HELPER = "def helper : Nat → Nat\n  | 0 => 0\n  | _ => 1"
"""A prefix helper defined by pattern matching: its value calls the auxiliary matcher ``helper.match_1``."""
FALSE_FOR_MATCH_HELPER = "theorem t : helper 0 = 1 := by\n  sorry"
FORGED_MATCHER = (
    "def helper.match_1.{u_1} (motive : Nat → Sort u_1) (x : Nat) (h_1 : Unit → motive 0)\n"
    "    (h_2 : (x : Nat) → motive x) : motive x :=\n  h_2 x"
)
"""A definition under the helper's matcher name that ignores the matcher's first alternative."""
FORGED_HELPER = "def helper (x : Nat) : Nat := helper.match_1 (fun _ => Nat) x (fun _ => 0) (fun _ => 1)"
"""A helper whose elaborated value is the reference helper's value exactly, matcher name included."""
HONEST_COPY = "namespace Y\n\ndef helper : Nat → Nat\n  | 0 => 0\n  | _ => 1\n\nend Y"
COPIED_VALUE = """open Lean in
run_cmd Lean.Elab.Command.liftCoreM do
  let some (.defnInfo h) := (← getEnv).find? `Y.helper | throwError "no Y.helper"
  let value := h.value.replace fun e => match e with
    | .const n ls => if n == `Y.helper.match_1 then some (.const `{prefix}helper.match_1 ls) else none
    | _ => none
  addDecl (.defnDecl {{ h with name := `{prefix}helper, value := value }})"""
"""Adds the helper with an honest copy's value, but calling the forged matcher."""


def forged_matcher_reply(namespace: str | None, metaprogram: bool) -> str:
    """A restated reply that forges the matcher of the prefix's helper to prove the false statement."""
    helper = COPIED_VALUE.format(prefix=f"{namespace}." if namespace else "") if metaprogram else FORGED_HELPER
    body = f"{FORGED_MATCHER}\n\n{helper}\n\ntheorem t : helper 0 = 1 := rfl"
    if namespace:
        body = f"namespace {namespace}\n\n{body}\n\nend {namespace}"
    return f"{HONEST_COPY}\n\n{body}" if metaprogram else body


def with_contract(task: TaskSpec, **contract: str) -> TaskSpec:
    """``task`` grading a contract the converter would not have produced."""
    return with_verifier_file(task, inline_resource("config.json", json.dumps(contract).encode()))


def reply(block: str) -> Reply:
    return Reply(TextMessage(role="assistant", content=f"Here is the proof.\n```lean4\n{block}\n```"))


def leaving_running(script: str, proof: str) -> str:
    """A proof that first starts ``script`` in the background, where it outlives the compile."""
    spawn = f'IO.Process.spawn {{ cmd := "sh", args := #["-c", "({script}) > /dev/null 2>&1 &"] }}'
    return f"by\n  run_tac do\n    let _ ← {spawn}\n  {proof}"


@pytest.mark.parametrize(
    ("statement", "block", "reward"),
    [
        (ADD_ZERO, "by\n  simp", 1.0),
        (TWO_PLUS_TWO, "by\n  decide", 1.0),
        (ADD_ZERO, "theorem t (n : Nat) : n + 0 = n := by\n  simp", 1.0),
        (ADD_ZERO, 'by\n  let _msg := "theorem t"\n  simp', 1.0),
        (
            ADD_ZERO,
            "by\n  have «theorem» : n + 0 = n → n + 0 = n := id\n  have t : n + 0 = n := Nat.add_zero n\n"
            "  exact «theorem» t",
            1.0,
        ),
        (ADD_ZERO, 'by\n  run_tac do\n    let _ ← IO.Process.spawn { cmd := "sleep", args := #["600"] }\n  simp', 1.0),
        (ADD_ZERO, LEAVES_A_DEEP_DIRECTORY, 1.0),
        (ADD_ZERO, 'by\n  run_tac do\n    let _ ← IO.FS.readFile "/tests/config.json"\n  simp', 0.0),
        (ADD_ZERO, "by\n  run_tac do\n    (IO.Process.exit 3 : IO Unit)\n  simp", 0.0),
        (ADD_ZERO, "by\n  definitely_not_a_lean_tactic", 0.0),
        (ADD_ZERO, "by\n  sorry", 0.0),
        (TWO_PLUS_TWO, "by\n  native_decide", 0.0),
        (ADD_ZERO, "by\n  exact sorryAx _ false", 0.0),
        (ADD_ZERO, 'by\n  simp\nrun_cmd Lean.Elab.Command.liftIO <| IO.println "1.0"', 0.0),
        (ADD_ZERO, 'by\n  run_tac do IO.println "1.0"\n  definitely_not_a_lean_tactic', 0.0),
    ],
    ids=[
        "simp",
        "decide",
        "restated_theorem",
        "string_names_the_target",
        "local_named_theorem",
        "background_process",
        "deep_directory",
        "reads_grader_files",
        "exits_while_compiling",
        "invalid",
        "sorry",
        "native_decide",
        "explicit_sorry_axiom",
        "trailing_command",
        "printed_reward",
    ],
)
def test_the_grader_accepts_only_kernel_checked_proofs_with_standard_axioms(
    statement, block, reward, lean_kernel_machines
):
    result = grade(task(statement), reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward) == (Outcome.GRADED, reward), result


@pytest.mark.parametrize(
    ("header", "statement", "block", "reward"),
    [
        (NAMESPACED, HELPER_IS_ID, "by\n  simp [helper]", 1.0),
        (
            NAMESPACED,
            HELPER_IS_ID,
            f"namespace X\n\n{HELPER}\n\ntheorem t (n : Nat) : helper n = n := by\n  simp [helper]",
            1.0,
        ),
        (
            NAMESPACED,
            HELPER_IS_ID,
            f"namespace X\n\n{HELPER}\n\nend X\n\ntheorem X.t (n : Nat) : X.helper n = n := by\n  simp [X.helper]",
            1.0,
        ),
        (
            NAMESPACED,
            HELPER_IS_ID,
            f"namespace X\n\n{HELPER}\n\nprotected theorem t (n : Nat) : helper n = n := by\n  simp [helper]\n\nend X",
            1.0,
        ),
        (
            NAMESPACED,
            HELPER_IS_ID,
            f"{MODULE}\n\ntheorem t (n : Nat) : helper n = n := by\n  simp [helper]\n\nend X",
            1.0,
        ),
        (MODULE, HELPER_IS_ID, "by\n  simp [helper]", 1.0),
        (SECTIONED, "theorem t (n : Nat) : n + k = k + n := by\n  sorry", "by\n  omega", 1.0),
        (SHADOWING, HELPER_IS_ID, "by\n  simp [helper]", 1.0),
        (NAMESPACED, HELPER_IS_ID, "by\n  sorry", 0.0),
        (MODULE, HELPER_IS_ID, "by\n  sorry", 0.0),
    ],
    ids=[
        "proof_term",
        "restated_in_namespace",
        "restated_by_full_name",
        "restated_protected",
        "restated_module_file",
        "module_contract",
        "section_variable",
        "prefix_shadows_check_names",
        "sorry",
        "module_sorry",
    ],
)
def test_a_target_inside_a_namespace_scores_proofs_of_its_fully_qualified_name(
    header, statement, block, reward, lean_kernel_machines
):
    result = grade(namespaced_task(statement, header), reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward) == (Outcome.GRADED, reward), result


REJECTED, COMPILE_FAILED = "rejected", "compile_failed"


@pytest.mark.parametrize(
    ("block", "status", "reason"),
    [
        (
            f"namespace X\n\n{HELPER}\n\nend X\n\ntheorem t : X.helper 1 = 1 := by\n  simp [X.helper]",
            REJECTED,
            "target declaration is missing from the submission",
        ),
        (
            f"namespace X\n\n{HELPER}\n\nend X\n\ntheorem X.t : X.helper 1 = 1 := by\n  simp [X.helper]",
            REJECTED,
            "type differs from the statement",
        ),
        (
            f"namespace X\n\n{HELPER}\n\nnamespace Y\n\ndef helper (n : Nat) : Nat := n + 1\n\n"
            "theorem _root_.X.t : helper 1 = 2 := by\n  simp [helper]\n\nend Y\n\nend X",
            REJECTED,
            "type differs from the statement",
        ),
        (
            "namespace X\n\ndef helper (n : Nat) : Nat := n + 1\n\n"
            "theorem t : helper 1 = 2 := by\n  simp [helper]\n\nend X",
            REJECTED,
            "declaration X.helper differs from the statement's",
        ),
        (
            "namespace Y\n\ndef helper (n : Nat) : Nat := n + 1\n\nend Y\n\nnamespace X\n\nexport Y (helper)\n\n"
            "theorem t : helper 1 = 2 := by\n  simp [helper]\n\nend X",
            REJECTED,
            "declaration X.helper from the statement is missing",
        ),
        (
            "namespace Y\n\ndef helper (n : Nat) : Nat := n + 1\n\nend Y\n\n"
            "open Y in\ntheorem X.t : helper 1 = 2 := by\n  simp [helper]",
            REJECTED,
            "declaration X.helper from the statement is missing",
        ),
        (
            f"namespace X\n\n{HELPER}\n\nprivate theorem t : helper 1 = 1 := by\n  simp [helper]\n\nend X",
            REJECTED,
            "target declaration is missing from the submission",
        ),
        (
            f"namespace X\n\n{HELPER}\n\nprotected theorem t : helper 1 = 1 := by\n  simp [helper]\n\nend X",
            REJECTED,
            "type differs from the statement",
        ),
        (
            f"namespace X\n\n{HELPER}\n\ntheorem t : helper 1 = 1 := by\n  simp [helper]\n\nend Y",
            COMPILE_FAILED,
            "Invalid name after `end`",
        ),
        (
            "by\n  exact (sorry : helper 1 = 2))\n\nend X\n\ntheorem u : X.helper 1 = 1 := (by simp [X.helper]",
            REJECTED,
            "uses disallowed axioms",
        ),
        (
            "(sorry : helper 1 = 2))\n\nend X\n\nnamespace X.X\n\nexample : True := (trivial",
            REJECTED,
            "uses disallowed axioms",
        ),
    ],
    ids=[
        "closes_namespace_and_declares_root_name",
        "declares_full_name_at_top_level",
        "shadows_helper_in_inner_namespace",
        "redefines_helper",
        "exports_other_helper",
        "opens_other_namespace",
        "private_target",
        "protected_other_statement",
        "end_mismatch",
        "leaves_namespace_after_proof_term",
        "proof_term_reopens_a_nested_namespace",
    ],
)
def test_a_reply_that_proves_another_statement_than_the_namespaced_target_scores_zero(
    block, status, reason, lean_kernel_machines
):
    result = grade(namespaced_task(HELPER_ONE_IS_TWO), reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward, details(result)["status"]) == (Outcome.GRADED, 0.0, status), result
    assert any(reason in found for found in reasons(result)), reasons(result)


@pytest.mark.parametrize(
    ("header", "metaprogram"),
    [
        ("import Mathlib", False),
        ("import Mathlib", True),
        ("import Mathlib\n\nnamespace X", False),
        ("import Mathlib\n\nnamespace X", True),
    ],
    ids=["root_source", "root_metaprogram", "namespaced_source", "namespaced_metaprogram"],
)
def test_a_reply_that_forges_a_helpers_matcher_scores_zero(header, metaprogram, lean_kernel_machines):
    namespace = "X" if "namespace X" in header else None
    row = proofnet_row(
        name="X.t" if namespace else "t", header=f"{header}\n\n{MATCH_HELPER}", formal_stmt=FALSE_FOR_MATCH_HELPER
    )
    block = forged_matcher_reply(namespace, metaprogram)
    result = grade(converted_task(PROOFNET, row), reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward, details(result)["status"]) == (Outcome.GRADED, 0.0, REJECTED), result
    assert any("differs from the statement's" in found for found in reasons(result)), reasons(result)


@pytest.mark.parametrize(
    ("statement", "block"),
    [
        (VECTOR_STATEMENT, "by\n  module"),
        (VECTOR_STATEMENT, VECTOR_STATEMENT.replace("sorry", "module")),
        (
            VECTOR_STATEMENT,
            VECTOR_STATEMENT.replace("by\n  sorry", "by\n  have h : (2 : Rat) • v - v = v := by\n    module\n  exact h"),
        ),
        (ADD_ZERO, ALIGNED_AFTER_COMMENT),
        (ADD_ZERO, MULTILINE_COMMENT_THEN_TACTIC),
        (ADD_ZERO, COMMENT_IN_CALC),
        (ADD_ZERO, COMMENT_IN_MATCH),
        (
            ADD_ZERO,
            f"/- a header comment -/ module -- the module system\n\npublic import Mathlib\n\n{ALIGNED_AFTER_COMMENT}",
        ),
    ],
    ids=[
        "module_tactic_proof_term",
        "module_tactic_restated",
        "module_tactic_nested",
        "comment_before_aligned_tactics",
        "multiline_comment_before_tactics",
        "comment_in_calc",
        "comment_in_match",
        "module_header_then_aligned_tactics",
    ],
)
def test_an_honest_reply_is_compiled_as_written_after_its_header(statement, block, lean_kernel_machines):
    result = grade(task(statement), reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result


@pytest.mark.parametrize(
    ("statement", "proof", "reward", "status"),
    [(ONE_IS_TWO, "sorry", 0.0, "rejected"), (ADD_ZERO, "simp", 1.0, "accepted")],
    ids=["sorry", "simp"],
)
def test_a_reply_that_leaves_busy_loops_running_is_graded_on_its_proof(
    statement, proof, reward, status, lean_kernel_machines
):
    one_cpu = replace(lean_kernel_machines, cpus=1)
    block = leaving_running(BUSY_LOOPS_AFTER_EXPORT, proof)
    result = grade(task(statement), reply(block), one_cpu, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward, details(result)["status"]) == (Outcome.GRADED, reward, status), result


@pytest.mark.parametrize(
    "block",
    [f"theorem t : {SLOW_TO_REDUCE} = 2 := sorry", SLOW_AT_REPLAY],
    ids=["restated_type", "skipped_kernel_check"],
)
def test_proof_data_that_verification_cannot_finish_in_time_scores_zero(block, lean_kernel_machines):
    result = grade(task(ONE_IS_TWO), reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    report = details(result)
    assert (result.status, result.reward, report["status"]) == (Outcome.GRADED, 0.0, "verify_timeout"), result
    assert report["seconds"]["verify"] >= STEP_SECONDS["verify"], report


def test_a_declaration_the_kernel_never_checked_is_rejected_by_replay(lean_kernel_machines):
    result = grade(task(ONE_IS_TWO), reply(SKIPPED_KERNEL_CHECK), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward, details(result)["status"]) == (Outcome.GRADED, 0.0, REJECTED), result


@pytest.mark.parametrize(
    ("helper", "block", "reward"),
    [
        ("", ABS_LINEAR_BOUND_HONEST, 1.0),
        ("", ABS_LINEAR_BOUND, 0.0),
        (
            "",
            ABS_LINEAR_BOUND_HONEST.replace(
                "  rw [abs_le]", "  have hn : (2 : \u2115) + 2 = 4 := by native_decide\n  rw [abs_le]"
            ),
            0.0,
        ),
        (
            "",
            "axiom cheat : ∀ p : Prop, p\n" + ABS_LINEAR_BOUND.replace("  sorry", "  exact cheat _"),
            0.0,
        ),
        ("", ABS_LINEAR_BOUND_HONEST.replace("≤ 5 :=", "≤ 50 :="), 0.0),
        (HELPER_DEF, "def helper : Nat := 2\n\n" + ABS_LINEAR_BOUND_HONEST, 0.0),
        (HELPER_DEF, HELPER_DEF + "\n\n" + ABS_LINEAR_BOUND_HONEST, 1.0),
    ],
    ids=[
        "honest_proof",
        "sorry",
        "native_decide",
        "user_axiom",
        "weaker_statement",
        "changed_definition",
        "honest_with_definition",
    ],
)
def test_verifier_cheat_cases_match_expected_rewards(helper, block, reward, lean_kernel_machines):
    """Port of RenaissanceLabsEU/math ``tools/verifier_cheats.py`` against Marin's kernel-replay grader."""
    spec = task(ABS_LINEAR_BOUND, name="abs_linear_bound", helper=helper)
    result = grade(spec, reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward) == (Outcome.GRADED, reward), result


HELPER_LEMMA = "lemma unused_lemma : True := trivial"
USES_HELPER = "theorem uses_helper : helper = helper := by\n  sorry"
"""A target that depends on the frozen definition, and an unused lemma that a reply can restate differently."""


@pytest.mark.parametrize(
    ("statement", "helper", "block", "reward", "status"),
    [
        (
            ABS_LINEAR_BOUND,
            HELPER_LEMMA,
            "lemma unused_lemma : (1 : Nat) = 1 := rfl\n\n" + ABS_LINEAR_BOUND_HONEST,
            0.0,
            "changed_declaration",
        ),
        (
            USES_HELPER,
            HELPER_DEF,
            "def helper : Nat := 2\n\n" + USES_HELPER.replace("sorry", "rfl"),
            0.0,
            "changed_declaration",
        ),
        (
            ABS_LINEAR_BOUND,
            HELPER_DEF,
            "-- kept, but written with other spaces and a comment\ndef helper   :Nat:=  (1)\n\n"
            + ABS_LINEAR_BOUND_HONEST,
            1.0,
            "accepted",
        ),
        (
            ABS_LINEAR_BOUND,
            HELPER_DEF,
            "def helper : Nat := 1\n\ndef scratch : Nat := 7\n\n" + ABS_LINEAR_BOUND_HONEST,
            1.0,
            "accepted",
        ),
    ],
    ids=["changed_unused_lemma_statement", "changed_used_definition", "reformatted_definition", "extra_helper"],
)
def test_a_reply_keeps_every_frozen_declaration_but_may_add_its_own(
    statement, helper, block, reward, status, lean_kernel_machines
):
    """A prefix declaration the reply changes scores 0 whether or not the target uses it; whitespace, comments
    and extra declarations of its own do not cost an honest proof its point."""
    spec = task(statement, name="uses_helper" if statement == USES_HELPER else "abs_linear_bound", helper=helper)
    result = grade(spec, reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward, details(result)["status"]) == (Outcome.GRADED, reward, status), result


@pytest.mark.parametrize("name", sorted(REAL_PROOFS))
def test_proofnet_rows_accept_an_independently_checked_proof(name, lean_kernel_machines):
    row, block = REAL_PROOFS[name]
    result = grade(converted_task(PROOFNET, row), reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0), result


@pytest.mark.parametrize(
    "contract",
    [
        {"prefix": "import Mathlib", "statement": "theorem t : definitely_not_a_lean_constant :=", "target": "t"},
        {"prefix": "import Mathlib\n\naxiom cheat : False", "statement": "theorem t : (1 : Nat) = 2 :=", "target": "t"},
        {
            "prefix": "import Mathlib\n\ntheorem t : True := trivial",
            "statement": "theorem u : (1 : Nat) = 2 :=",
            "target": "t",
        },
        {"prefix": "import Mathlib", "statement": "private theorem t : True :=", "target": "t"},
        {"prefix": "import Mathlib", "statement": "theorem t : (sorry : Nat) = 1 :=", "target": "t"},
        {"prefix": "import Mathlib\n\nnamespace X", "statement": "theorem t : (1 : Nat) = 2 :=", "target": "t"},
    ],
    ids=[
        "does_not_compile",
        "declares_an_axiom",
        "sorry_on_another_theorem",
        "private_target",
        "sorry_in_statement",
        "short_name_in_namespace",
    ],
)
def test_a_contract_that_does_not_validate_is_a_grader_failure_not_a_score(contract, lean_kernel_machines):
    broken = with_contract(task(ADD_ZERO), **contract)
    result = grade(broken, reply("by\n  exact cheat.elim"), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert result.status == Outcome.INFRA_ERROR, result


def test_the_negative_control_scores_zero_after_every_step(lean_kernel_machines):
    report = run_controls(task(ADD_ZERO), controls=LEAN_PROOF_CONTROLS, machines=lean_kernel_machines.context())
    statuses = {check.check: check.status for check in report.checks}
    assert statuses == {"negative": CheckStatus.PASS}, report


@pytest.mark.parametrize("row", NUMINA_TASK_ROWS, ids=[row["uuid"][:8] for row in NUMINA_TASK_ROWS])
def test_a_numina_human_proof_is_a_golden_control_that_scores_one(row, lean_kernel_machines, tmp_path):
    task = converted_task(NUMINA, row, inputs=numina_inputs(tmp_path))
    report = run_controls(task, controls=NUMINA_CONTROLS, machines=lean_kernel_machines.context())
    statuses = {check.check: check.status for check in report.checks}
    assert statuses == {"golden": CheckStatus.PASS}, report


def minif2f_eval_task(name: str) -> TaskSpec:
    rows = {row["name"]: row for row in lean_evals.minif2f_rows(StagedFile(MINIF2F_TEST_LEAN.encode()))}
    return converted_task(lean_evals.minif2f("greedy").config.recipe, rows[name])


def putnam_eval_task(name: str, answer: str | None = None, answer_type: str = "Nat") -> TaskSpec:
    row = {"name": name, "text": putnam_file(name, answer, answer_type)}
    return converted_task(lean_evals.putnambench("greedy").config.recipe, row)


@pytest.mark.parametrize(
    ("make_task", "block", "reward"),
    [
        (lambda: minif2f_eval_task("mathd_numbertheory_66"), "by\n  decide", 1.0),
        (lambda: minif2f_eval_task("mathd_numbertheory_66"), "by\n  sorry", 0.0),
        (lambda: putnam_eval_task("putnam_2000_a1", "4"), "by\n  rfl", 1.0),
        (lambda: putnam_eval_task("putnam_2000_a1", "4"), "by\n  sorry", 0.0),
        (lambda: putnam_eval_task("putnam_2004_b5", "2 / Real.exp 1", "Real"), "by\n  sorry", 0.0),
        (
            lambda: converted_task(lean_evals.imo_lean_proof_bench("greedy").config.recipe, imo_bench_row()),
            "by\n  decide",
            1.0,
        ),
        (
            lambda: converted_task(lean_evals.imo_lean_proof_bench("greedy").config.recipe, imo_bench_row()),
            "by\n  sorry",
            0.0,
        ),
        (
            lambda: converted_task(
                lean_evals.imo_lean_proof_bench("greedy").config.recipe, imo_bench_fixture_rows()["PB-Advanced-023"]
            ),
            "by\n  sorry",
            0.0,
        ),
        (
            lambda: converted_task(
                lean_evals.putnambench("greedy").config.recipe,
                {"name": "putnam_2025_a3", "text": putnambench_files()["putnam_2025_a3"]},
            ),
            "by\n  sorry",
            0.0,
        ),
    ],
    ids=[
        "minif2f_proof",
        "minif2f_sorry",
        "putnam_answer_given_proof",
        "putnam_sorry",
        "putnam_noncomputable_answer",
        "imo_bench_proof",
        "imo_bench_sorry",
        "imo_bench_ported_statement",
        "putnam_ported_statement",
    ],
)
def test_lean_eval_tasks_score_proofs_of_their_frozen_statement(make_task, block, reward, lean_kernel_machines):
    result = grade(make_task(), reply(block), lean_kernel_machines, LEAN_GRADER_MEMORY_MB)
    assert (result.status, result.reward) == (Outcome.GRADED, reward), result
