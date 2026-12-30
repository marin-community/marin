# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from experiments.post_training.task_curation.datasets.chip_sim.riscv_formal import records
from experiments.post_training.task_curation.datasets.chip_sim.riscv_formal import (
    riscv_formal_grade as grade,
)
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

REFERENCE = """\
module rvfi_insn_add (
  output spec_valid
);
  assign spec_valid = rvfi_valid && 1'b1;
endmodule
"""


def _tree(tmp_path: Path, names: tuple[str, ...] = ("add", "sub")) -> Path:
    isa = tmp_path / "insns" / "isa_rv32i.txt"
    isa.parent.mkdir(parents=True)
    isa.write_text("\n".join(names) + "\n")
    for name in names:
        (isa.parent / f"insn_{name}.v").write_text(REFERENCE.replace("add", name))
    return tmp_path


def test_each_listed_instruction_becomes_a_row_and_the_reference_stays_hidden(tmp_path):
    rows = records.read_records(_tree(tmp_path))
    assert [row["id"] for row in rows] == ["rv32i:add", "rv32i:sub"]
    assert [row["module"] for row in rows] == ["rvfi_insn_add", "rvfi_insn_sub"]
    assert rows[0]["reference"] == REFERENCE
    # The prompt states the interface, encoding and semantics but never the reference implementation.
    assert "assign spec_valid" not in rows[0]["prompt"]
    assert "rvfi_insn_add" in rows[0]["prompt"]
    assert "opcode [6:0] = 0110011" in rows[0]["prompt"]
    assert "rvfi_insn[6:0] == 7'b0110011" in rows[0]["encoding"]


def test_an_instruction_the_source_cannot_describe_fails_the_read(tmp_path):
    with pytest.raises(ValueError, match="does not describe"):
        records.read_records(_tree(tmp_path, ("add", "vector_dot")))


def test_the_table_describes_the_whole_rv32i_listing():
    assert len(records.instructions()) == 37
    assert {instruction.name for instruction in records.instructions()} == set(records.INSTRUCTION_BY_NAME)
    assert {instruction.name: instruction.assume for instruction in records.instructions()}["srai"] == (
        "rvfi_insn[6:0] == 7'b0010011 && rvfi_insn[14:12] == 3'b101 && "
        "rvfi_insn[31:26] == 6'b010000 && !rvfi_insn[25]"
    )
    for name in ("sll", "srl", "sra"):
        semantics = records.INSTRUCTION_BY_NAME[name].semantics
        assert "rvfi_rs2_rdata[4:0]" in semantics
        assert "rvfi_insn[24:20]" not in semantics
    for name in ("addi", "slti", "sltiu", "xori", "ori", "andi"):
        semantics = records.INSTRUCTION_BY_NAME[name].semantics
        assert "{{20{rvfi_insn[31]}}, rvfi_insn[31:20]}" in semantics
        assert "$signed(rvfi_insn[31:20])" not in semantics


def test_the_reference_module_is_renamed_so_the_miter_holds_both():
    config = {"module": "rvfi_insn_add", "reference": REFERENCE}
    assert grade.renamed_reference(config).startswith("module golden_rvfi_insn_add")
    with pytest.raises(ValueError, match="does not declare"):
        grade.renamed_reference({"module": "rvfi_insn_lw", "reference": REFERENCE})


def test_the_miter_assumes_the_encoding_and_asserts_every_output():
    config = {"module": "rvfi_insn_add", "encoding": "rvfi_insn[6:0] == 7'b0110011"}
    text = grade.miter(config)
    assert "assume (rvfi_insn[6:0] == 7'b0110011);" in text
    assert text.count("assert (g_") == len(grade.OUTPUTS)
    assert "golden_rvfi_insn_add gold(" in text
    assert "rvfi_insn_add cand(" in text


def test_the_submission_parser_takes_the_last_verilog_block_that_defines_the_module():
    text = """Here is a sketch.
```verilog
module unrelated;
endmodule
```
And the model:
```verilog
module rvfi_insn_add(...);
endmodule
```
"""
    assert grade.submission(text, "rvfi_insn_add").startswith("module rvfi_insn_add")
    assert grade.submission("no code", "rvfi_insn_add") == ""


@pytest.mark.parametrize(
    "text",
    [
        "module rvfi_insn_add(); assume (0); endmodule",
        'module rvfi_insn_add(); `include "evil.svh" endmodule',
        "module golden_rvfi_insn_add(); endmodule",
        "module rvfi_insn_add(); reg a = $anyconst; endmodule",
    ],
)
def test_a_submission_that_could_weaken_the_proof_is_not_acceptable(text):
    assert not grade.acceptable(text, "rvfi_insn_add")


def test_a_plain_module_is_acceptable():
    assert grade.acceptable("module rvfi_insn_add(); assign spec_valid = 1'b1; endmodule", "rvfi_insn_add")


def test_the_source_is_runnable_for_training_under_its_license_policy():
    source = all_sources()["YosysHQ:riscv-formal/rv32i"]
    assert source.name in runnable_sources()
    assert source.intended_use.value == "train"
    source.require_license()
