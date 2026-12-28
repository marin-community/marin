# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from experiments.post_training.task_curation.datasets.chip_sim.ibex_sva import ibex_sva_grade as grade
from experiments.post_training.task_curation.datasets.chip_sim.ibex_sva import records
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

BUNDLE = """\
module prim_secded_22_16_assert_fpv (
  input        clk_i,
  input        rst_ni,
  input [15:0] data_i,
  input [15:0] data_o,
  input [21:0] encoded_o,
  input [5:0]  syndrome_o,
  input [1:0]  err_o,
  input [21:0] error_inject_i
);
  `ASSUME_FPV(MaxTwoErrors_M, $countones(error_inject_i) <= 2)
  `ASSERT(SingleErrorDetect_A, $countones(error_inject_i) == 1 |-> err_o[0])
endmodule
"""
DECODER = """\
module prim_secded_22_16_dec (
  input        [21:0] data_i,
  output logic [15:0] data_o,
  output logic [5:0]  syndrome_o,
  output logic [1:0]  err_o
);
  always_comb begin
    syndrome_o = 6'h0;
    data_o[0]  = (syndrome_o == 6'h32) ^ data_i[0];
    data_o[1]  = (syndrome_o == 6'h23) ^ data_i[1];
    err_o[0] = ^syndrome_o;
    err_o[1] = (|syndrome_o) & (~err_o[0]);
  end
endmodule
"""
PRIM = Path("vendor/lowrisc_ip/ip/prim")


def _tree(tmp_path: Path) -> Path:
    (tmp_path / PRIM / "fpv" / "vip").mkdir(parents=True)
    (tmp_path / PRIM / "fpv" / "vip" / "prim_secded_22_16_assert_fpv.sv").write_text(BUNDLE)
    (tmp_path / PRIM / "fpv" / "tb").mkdir()
    (tmp_path / PRIM / "fpv" / "tb" / "prim_secded_22_16_tb.sv").write_text("module prim_secded_22_16_tb; endmodule\n")
    (tmp_path / PRIM / "fpv" / "vip" / "prim_secded_39_32_assert_fpv.sv").write_text(BUNDLE.replace("22_16", "39_32"))
    rtl = tmp_path / PRIM / "rtl"
    rtl.mkdir()
    (rtl / "prim_secded_22_16_enc.sv").write_text("module prim_secded_22_16_enc; endmodule\n")
    (rtl / "prim_secded_22_16_dec.sv").write_text(DECODER)
    for macro in records.MACROS:
        (rtl / macro).write_text("// macro\n")
    return tmp_path


def test_each_bundle_inside_the_width_limit_becomes_one_row(tmp_path):
    rows = records.read_records(_tree(tmp_path))
    assert [row["id"] for row in rows] == ["prim_secded_22_16"]
    row = rows[0]
    assert row["module"] == "prim_secded_22_16_assert_fpv"
    assert "input [21:0] error_inject_i" in row["prompt"]
    assert "n == 1" in row["prompt"]
    # The properties are described, not copied: the assertion names stay in the hidden reference.
    assert "SingleErrorDetect_A" not in row["prompt"]
    assert row["decoder"] == DECODER


def test_both_mutants_change_exactly_the_property_they_break(tmp_path):
    rows = records.read_records(_tree(tmp_path))
    mutants = dict(rows[0]["mutants"])
    assert set(mutants) == {"uncorrected_first_data_bit", "missing_double_error_flag"}
    assert "data_o[0] = data_i[0];" in mutants["uncorrected_first_data_bit"]
    assert "data_o[1]  = (syndrome_o == 6'h23) ^ data_i[1];" in mutants["uncorrected_first_data_bit"]
    assert "err_o[1] = 1'b0;" in mutants["missing_double_error_flag"]
    assert "err_o[0] = ^syndrome_o;" in mutants["missing_double_error_flag"]


def test_a_decoder_without_its_correction_line_is_refused():
    with pytest.raises(ValueError, match="first-bit correction lines"):
        records.uncorrected(DECODER.replace("data_o[0]", "data_o[7]"))


def test_the_harness_drives_the_testbench_and_the_assertion_module_with_free_error_injection(tmp_path):
    config = records.config(records.read_records(_tree(tmp_path))[0])
    text = grade.harness(config)
    assert "module harness(input clk_i);" in text
    assert "reg [15:0] data_i;" in text
    assert "reg [21:0] error_inject_i;" in text
    assert "wire [15:0] data_o;" in text
    assert "assign rst_ni = 1'b1;" in text
    assert "prim_secded_22_16_tb dut(" in text
    assert "prim_secded_22_16_assert_fpv check(" in text


def test_a_macro_property_implication_becomes_an_immediate_expression():
    text = "`ASSERT(SingleErrorDetect_A, $countones(error_inject_i) == 1 |-> err_o[0])"
    assert grade.rewrite_implications(text) == (
        "`ASSERT(SingleErrorDetect_A, !($countones(error_inject_i) == 1) || (err_o[0]))"
    )
    # A comma or arrow inside the antecedent does not split the macro's argument list.
    nested = "`ASSERT(Named_A, (a, b) |-> (c |-> d))"
    assert grade.rewrite_implications(nested) == "`ASSERT(Named_A, !((a, b)) || ((c |-> d)))"
    assert grade.rewrite_implications("`ASSUME_FPV(M_M, $countones(x) <= 2)") == ("`ASSUME_FPV(M_M, $countones(x) <= 2)")


def test_an_empty_submission_scores_zero(tmp_path):
    config = records.config(records.read_records(_tree(tmp_path))[0])
    assert grade.grade(config, [{"role": "assistant", "content": ""}], tmp_path / "work") is False


def test_the_source_is_runnable_for_training_under_its_license_policy():
    source = all_sources()["lowRISC:ibex/secded-sva"]
    assert source.name in runnable_sources()
    assert source.intended_use.value == "train"
    source.require_license()
