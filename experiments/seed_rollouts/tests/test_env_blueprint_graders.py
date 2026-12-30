# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The held sources' graders read their reference from the row and grade the answer the task asks for."""

import base64
import json
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.rollouts.shard_sizing import TARGET_TASKS_PER_SHARD
from pydantic import TypeAdapter
from taskcompendium.models import Grader

from experiments.seed_rollouts.env_blueprints import release, verilog
from experiments.seed_rollouts.env_blueprints.graders import latex_figure, sources, svg_figure
from experiments.seed_rollouts.env_blueprints.graders.lean_workspace import lean_workspace_row


def test_extract_takes_the_last_code_block():
    answer = "Here is one:\n\n```latex\n\\frac{1}{2}\n```\n\nAnd another:\n\n```latex\nx^{2}+y^{2}\n```\n"
    assert latex_figure.extract(answer, "expression") == "x^{2}+y^{2}"


def test_extract_strips_math_delimiters_from_a_bare_expression():
    assert latex_figure.extract("  $\\alpha+\\beta$  ", "expression") == "\\alpha+\\beta"


def test_document_rewraps_a_standalone_reference_under_the_environment_preamble():
    reference = (
        "\\documentclass[border=5pt]{standalone}\n\\usepackage{tikz}\n\\begin{document}\n"
        "\\begin{tikzpicture}\\draw (0,0)--(1,1);\\end{tikzpicture}\n\\end{document}"
    )
    document = latex_figure.document(reference, "figure")
    assert document.startswith("\\documentclass{article}\n\\pagestyle{empty}\n")
    assert "\\usepackage{tkz-euclide}" in document
    assert "\\begin{tikzpicture}\\draw (0,0)--(1,1);\\end{tikzpicture}" in document
    assert "standalone" not in document


def test_document_wraps_a_bare_expression_as_math():
    document = latex_figure.document("x^{2}", "expression")
    assert "\\begin{document}\n\\[x^{2}\\]\n\\end{document}" in document


def test_svg_canvas_reads_viewbox_then_width_and_height():
    assert svg_figure.canvas('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 240"/>') == (480.0, 240.0)
    assert svg_figure.canvas('<svg width="480" height="480"/>') == (480.0, 480.0)
    assert svg_figure.canvas("<svg/>") is None


def test_verilog_companion_join_requires_the_same_driven_ports_parameters_and_order():
    prompt = """```systemverilog
module tb;
  counter #(.WIDTH(4)) dut (.input_value(in), .output_value(out));
  initial begin
    in = 0; in = 1;
    in = 3; in = 2;
  end
endmodule
```"""
    companion = """```
module checking_tb;
  counter #(.WIDTH(4)) device (.output_value(readback), .input_value(data));
  initial begin
    data = 0; data = 1;
    data = 3; data = 2;
  end
endmodule
```"""
    expected = verilog.stimulus(prompt, "counter", "tb")
    observed = verilog.stimulus(companion, "counter", "checking_tb")
    different_width = verilog.stimulus(companion.replace(".WIDTH(4)", ".WIDTH(3)"), "counter", "checking_tb")
    different_order = verilog.stimulus(
        companion.replace("data = 3; data = 2;", "data = 2; data = 3;"), "counter", "checking_tb"
    )
    assert expected and observed and different_width and different_order
    assert verilog.same_stimulus(expected, observed)
    assert not verilog.same_stimulus(expected, different_width)
    assert not verilog.same_stimulus(expected, different_order)


def test_verilog_matches_testbenches_that_drive_stimulus_through_tasks():
    bench = """module tb;
wire [7:0] sample;
wire ready;
device dut(.sample(sample), .ready(ready));
initial begin
  drive(8'h16, 1'b0);
  drive(8'h82, 1'b1);
  drive(8'hf0, 1'b0);
  drive(8'hc4, 1'b1);
end
endmodule
"""
    aliased = bench.replace("module tb;", "module companion;").replace(".sample(sample)", ".sample(data)")
    expected = verilog.stimulus(bench, "device", "tb")
    observed = verilog.stimulus(aliased, "device", "companion")
    other = verilog.stimulus(aliased.replace("8'h16", "8'h23"), "device", "companion")
    assert expected and observed and other
    assert verilog.same_stimulus(expected, observed)
    assert not verilog.same_stimulus(expected, other)


def test_verilog_source_coordinates_distinguish_same_named_interfaces():
    netlist = """(* src = "dut.sv:2.8" *)
module counter(a, b, c, q);
  (* src = "dut.sv:3.9" *)
  input a;
  (* src = "dut.sv:3.12" *)
  input b;
  (* src = "dut.sv:3.15" *)
  input c;
  (* src = "dut.sv:4.10" *)
  output q;
  (* src = "dut.sv:5.14-5.19" *)
  wire _01_;
endmodule
"""
    released = """// Source header
module counter(a, b, c, q);
  input a, b, c;
  output q;
  assign q = a & b & c;
endmodule
"""
    locations = verilog.source_locations(netlist, "counter")
    assert locations is not None
    assert verilog.has_source_locations(released.splitlines(), locations)
    different_layout = released.replace("a, b, c;", "b, a, c;")
    different_logic = released.replace("assign q = a & b & c;", "assign q = 1;")
    assert not verilog.has_source_locations(different_layout.splitlines(), locations)
    assert not verilog.has_source_locations(different_logic.splitlines(), locations)


def test_verilog_companion_sources_collapse_comments_and_keep_different_logic_ambiguous():
    first = "module counter; assign q = a & b; endmodule"
    second = "module counter;/* Shared circuit */ assign q=a&b;endmodule"
    assert verilog.unique_companion_source({first, second}) == min(first, second)
    assert verilog.unique_companion_source({first, second.replace("a&b", "a|b")}) is None
    assert verilog.unique_companion_source({first, second.replace("Shared circuit", "synthesis translate_off")}) is None


def test_svg_extract_prefers_an_svg_element_over_prose():
    answer = 'Here it is:\n```svg\n<svg width="10" height="10"><rect/></svg>\n```\nDone.'
    assert svg_figure.extract(answer) == '<svg width="10" height="10"><rect/></svg>'


def test_a_svg_without_a_canvas_scores_zero():
    reward, detail = svg_figure.score("no drawing at all", {}, workdir=None)
    assert reward == 0.0
    assert detail["reason"] == "no_svg"


def test_composition_states_heavy_atoms_in_hill_order():
    pytest.importorskip("rdkit")
    counts = sources.heavy_atoms("CCO")
    assert sources.composition(counts) == "C2O"


def test_the_smiles_grader_states_the_composition_it_graded_against():
    pytest.importorskip("rdkit")
    built = sources.smiles_grader({"smiles": "CCO"})
    assert built is not None
    grader, prompt = built
    assert grader["mode"] == "smiles"
    assert grader["parameters"] == {"heavy_atom_formula": "C2O", "require_canonical": True}
    assert prompt.endswith("heavy-atom composition: C2O")


def test_the_tikz_grader_drops_the_reference_code_from_the_task_text():
    built = sources.tikz_grader({"prompt": "Draw a square.", "code": "\\begin{tikzpicture}\\end{tikzpicture}"})
    assert built is not None
    grader, repaired = built
    assert repaired == "Create the TikZ diagram this specification describes.\n\nDraw a square."
    assert "\\begin{tikzpicture}" not in repaired
    assert json.loads(grader["env"]["VERIFY_TASK_CONFIG"])["reference"].startswith("\\begin{tikzpicture}")


def test_the_svg_grader_holds_the_drawing_to_the_reference_canvas():
    built = sources.svg_workspace_row({"svg": '<svg width="480" height="480"><rect/></svg>'}, "Draw a rectangle.")
    assert built is not None
    grader = built["grader"]
    config = json.loads(grader["env"]["VERIFY_TASK_CONFIG"])
    assert config["canvas"] == [480.0, 480.0]
    assert config["forbid_text"] is True
    assert built["output_paths"] == [config["answer_path"]]
    assert "/tests/" + built["verifier_resources"][0]["path"] == config["reference_path"]


@pytest.mark.parametrize("prefix, suffix", [("", ""), ("<|start|><|user|>\n", "<|eot|>\n<|assistant|>\n")])
def test_the_alea_grader_binds_gold_without_showing_the_training_answer(prefix, suffix):
    prompt = f'{prefix}What is the area of this circle?\n<svg><circle r="20"/></svg>\n{suffix}'
    area = sources.alea_grader(
        {
            "task": "area",
            "meta": json.dumps({"gold": {"area": 1256.64}}),
            "text": f"{prompt}The area is 1256.64.<|eot|>",
            "prompt_chars": len(prompt),
        }
    )
    assert area is not None
    grader, task = area
    assert grader["parameters"]["expected"] == "1256.64"
    assert task == 'What is the area of this circle?\n<svg><circle r="20"/></svg>'


def test_a_lean_row_serializes_a_grader_the_runtime_accepts():
    task = "## Lean 4 Statement\n```lean4\nimport Mathlib\n\ntheorem demo (n : Nat) : n + 0 = n := by sorry\n```"
    row = lean_workspace_row("project-numina/Kimina-Prover-Promptset", task)
    assert row is not None
    grader = TypeAdapter(Grader).validate_json(json.dumps(row["grader"]))
    assert grader.kind == "script"
    assert grader.answer_path is None
    assert grader.placement.kind == "grader_machine"
    assert grader.placement.environment.docker_image.startswith("ghcr.io/marin-community/rollout-images@sha256:")
    assert [resource["path"] for resource in row["verifier_resources"]] == [
        "lean_grade.py",
        "lean_workspace_grade.py",
        "config.json",
    ]
    assert row["output_paths"] == ["/work/Main.lean"]
    assert row["answer_type"] == "file"
    seeded = base64.b64encode(b"import Mathlib\n\ntheorem demo (n : Nat) : n + 0 = n := by\n  sorry\n").decode()
    assert seeded in row["environment"]["setup_commands"][1]
    assert "/work/Main.lean" in row["environment"]["setup_commands"][1]


def test_goedel_legacy_mathlib_notation_matches_the_workspace_contract():
    task = """```lean4
import Mathlib
open BigOperators

theorem demo (U : Subspace \u211d \u211d) :
  (∑ n in Finset.range 2, n) = Module.finrank \u211d U - FiniteDimensional.finrank \u211d U + 1 := by
  sorry
```"""
    row = lean_workspace_row("GoedelLM:RL_dataset_V2/lean4_completion", task)
    assert row is not None
    config = row["verifier_resources"][-1]["source"]["content_base64"]
    statement = json.loads(base64.b64decode(config))["statement"]
    assert "∑ n ∈ Finset.range 2" in statement
    assert statement.count("Module.finrank") == 2
    assert "(U : Submodule \u211d \u211d)" in statement
    assert statement in row["task"]


def test_goedel_legacy_complex_abs_matches_the_workspace_contract():
    task = """```lean4
import Mathlib

theorem demo (z : Complex) : Complex.abs z = Complex.abs z := by sorry
```"""
    row = lean_workspace_row("GoedelLM:RL_dataset_V2/lean4_revision", task)

    assert row is not None
    config = json.loads(base64.b64decode(row["verifier_resources"][-1]["source"]["content_base64"]))
    statement = config["statement"]
    assert statement == "theorem demo (z : Complex) : (‖·‖ : Complex → Real) z = (‖·‖ : Complex → Real) z :="
    assert statement in row["task"]


def test_goedel_keeps_documented_helper_in_frozen_prefix():
    task = """```lean4
import Mathlib

/-- A constant used by the target.
theorem example_in_documentation : True := by trivial
-/
def offset : Nat := 7

/-- The constant is positive. -/
theorem offset_positive : offset > 0 := by
  sorry
```"""
    row = lean_workspace_row("GoedelLM:RL_dataset_V2/lean4_completion", task)
    assert row is not None
    config = json.loads(base64.b64decode(row["verifier_resources"][-1]["source"]["content_base64"]))
    assert "def offset : Nat := 7" in config["prefix"]
    assert config["statement"] == "theorem offset_positive : offset > 0 :="
    assert config["target"] == "offset_positive"


@pytest.mark.parametrize(
    "signature",
    [
        "Lean 4 theorem: theorem example_result : True := by sorry",
        "Lean 4 theorem: `theorem example_result : True := by sorry`",
        "Lean 4 Theorem Signature: `theorem example_result : True := by sorry`\n\nComplete the proof.",
        "Formal statement: theorem example_result : True := by sorry",
    ],
)
def test_proofnet_freezes_inline_theorem_signatures(signature):
    row = lean_workspace_row("marcusm117:ProofNet-Verified (fuzzed)", "Informal statement: True.\n" + signature)
    assert row is not None
    config = json.loads(base64.b64decode(row["verifier_resources"][-1]["source"]["content_base64"]))
    assert config["statement"] == "theorem example_result : True :="
    assert config["target"] == "example_result"


def test_goedel_v3_prompt_removes_prior_agent_work():
    task = """## Lean 4 Theorem Signature
```lean4
import Mathlib
theorem add_swap (n m : Nat) : n + m = m + n := by sorry
```

## Available Tools
Copied tool definitions

<summary>
Proof found: exact Nat.add_comm n m
</summary>
Continue the task from where you left off."""
    row = lean_workspace_row("Goedel v3", task)
    assert row is not None
    prompt = row["task"]
    assert "theorem add_swap (n m : Nat) : n + m = m + n := by" in prompt
    assert "lean -j1 Main.lean" in prompt
    for copied in ("## Available Tools", "Nat.add_comm", "<summary>", "where you left off"):
        assert copied not in prompt


def test_kimina_prompt_removes_official_solution_and_updates_sum_binder():
    task = """## Lean 4 Statement
```lean4
import Mathlib
/- Sum the integers below one.
## Solution

## Official
Evaluate the only summand as zero. -/
theorem sum_below_one : (∑ n in Finset.range 1, n) = 0 := by sorry
```"""
    row = lean_workspace_row("project-numina/Kimina-Prover-Promptset", task)
    assert row is not None
    config = json.loads(base64.b64decode(row["verifier_resources"][-1]["source"]["content_base64"]))
    assert "∑ n ∈ Finset.range 1" in config["statement"]
    assert "∑ n ∈ Finset.range 1" in row["task"]
    assert "Evaluate the only summand" not in row["task"]


@pytest.mark.parametrize("name", ["exercise₁", "exercise!"])
def test_goedellm_preserves_the_full_target_name(name):
    task = f"## Lean 4 Statement\n```lean4\nimport Mathlib\ntheorem {name} : True := by sorry\n```"
    row = lean_workspace_row("GoedelLM:RL_dataset_V2/lean4_completion", task)
    assert row is not None
    config = json.loads(base64.b64decode(row["verifier_resources"][-1]["source"]["content_base64"]))
    assert config["target"] == name
    assert config["statement"] == f"theorem {name} : True :="


def test_kimina_repairs_the_supplied_helper_without_solving_a_target():
    helper = """theorem algebra_85978_1 :
    ∃ (x y : Fin 3 → \u211d) (a : Fin 3 → Fin 3 → \u211d)
    (ha : ∀ i j, a i j = Real.sin (x i - y j)), Matrix.det a = 0 := by sorry"""
    source = "project-numina/Kimina-Prover-Promptset"
    task = f"## Lean 4 Statement\n```lean4\nimport Mathlib\n{helper}\n```"
    own_row = lean_workspace_row(source, task)
    assert own_row is not None
    assert helper in own_row["task"]

    helper_task = task.removesuffix("\n```") + "\ntheorem algebra_85978_2 : True := by sorry\n```"
    dependent_row = lean_workspace_row(source, helper_task)
    assert dependent_row is not None
    config = json.loads(base64.b64decode(dependent_row["verifier_resources"][-1]["source"]["content_base64"]))
    assert "Matrix.det (0 : Matrix (Fin 3) (Fin 3) \u211d)" in config["prefix"]
    assert config["target"] == "algebra_85978_2"


def test_requeued_key_removes_only_the_superseded_prompt_variant():
    shard = {"task_ids": ["same-task", "same-task", "other-task"], "task_keys": ["leaky", "clean", "other"]}
    assert release.drop_requeued_keys(shard, frozenset({"leaky"}))
    assert shard["task_ids"] == ["same-task", "other-task"]
    assert shard["task_keys"] == ["clean", "other"]
    assert not release.drop_requeued_keys(shard, frozenset({"clean", "other"}))


def test_release_excludes_keys_from_unselected_sources(tmp_path):
    source = tmp_path / "prior.parquet"
    destination = tmp_path / "release.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"SOURCE": "already-queued", "POOL_TASK_KEY": "valid"},
                {"SOURCE": "already-queued", "POOL_TASK_KEY": "excluded"},
                {"SOURCE": "unrelated", "POOL_TASK_KEY": "untouched"},
            ]
        ),
        source,
    )
    release.production_rows(str(source), str(destination), {}, frozenset(), frozenset({"excluded"}))
    assert pq.read_table(destination)["POOL_TASK_KEY"].to_pylist() == ["valid", "untouched"]


@pytest.mark.parametrize("proof_opener", [":= by\n  -- Prove the stated theorem.", ":="])
def test_kimina_uses_final_theorem_after_proved_helper_and_embedded_markdown(proof_opener):
    task = f"""## Lean 4 Statement
```lean4
import Mathlib

/-
```
An example of the statement's input.
```
-/
lemma helper : 1 > 0 := Nat.one_pos

theorem example_result : 1 > 0 {proof_opener}
```"""
    row = lean_workspace_row("project-numina/Kimina-Prover-Promptset", task)
    assert row is not None
    config = json.loads(base64.b64decode(row["verifier_resources"][-1]["source"]["content_base64"]))
    assert "lemma helper : 1 > 0 := Nat.one_pos" in config["prefix"]
    assert config["statement"] == "theorem example_result : 1 > 0 :="
    assert config["target"] == "example_result"


def test_release_samples_different_first_tasks_without_losing_teacher_coverage():
    pairs = [(f"task-{index:03d}", f"key-{index:03d}") for index in range(TARGET_TASKS_PER_SHARD + 4)]
    shards = release.release_shards({"example/source": pairs}, version="v21", pool="pool.parquet", revision="revision")
    first = [shard["task_keys"][0] for shard in shards if shard["shard_id"].endswith("__000")]
    expected_teachers = release.placements().keys()
    assert len(set(first)) == len(first) == len(expected_teachers)

    by_teacher = defaultdict(list)
    for shard in shards:
        by_teacher[shard["teacher"]].extend(zip(shard["task_ids"], shard["task_keys"], strict=True))
    assert by_teacher.keys() == expected_teachers
    assert all(sorted(queued) == pairs for queued in by_teacher.values())


def test_image_release_uses_verified_teachers_and_preserves_text_placements():
    chart = "vinod-anbalagan/chart-reasoning-verified"
    receipts = {
        "/serve/teacher-deepseek-west": ("deepseek-v4.1-flash-1214", "cw-us-west-01a"),
        "/serve/teacher-hy4": ("hy4-nvfp4-h100", "cw-us-west-01a"),
        "/serve/teacher-deepseek": ("deepseek-v4.1-flash-1214", "cw-rno2a"),
    }
    image_slots = release.image_release_slots(
        {
            "routes": {
                endpoint: {"teacher": teacher, "region": region, "text_ok": True, "image_ok": True, "evidence": "probe"}
                for endpoint, (teacher, region) in receipts.items()
            }
        }
    )
    shards = release.release_shards(
        {chart: [("chart-task", "chart-key")], "example/text": [("text-task", "text-key")]},
        version="v64",
        pool="pool.parquet",
        revision="revision",
        image_slots=image_slots,
    )
    assert {shard["teacher"]: shard["region"] for shard in shards if shard["source"] == chart} == {
        "deepseek-v4.1-flash-1214": "cw-rno2a",
    }
    assert {shard["teacher"] for shard in shards if shard["source"] == "example/text"} == release.placements().keys()
