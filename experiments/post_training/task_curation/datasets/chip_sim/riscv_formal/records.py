# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Records derived from YosysHQ/riscv-formal's RV32I instruction models.

Each record is one instruction of ``insns/isa_rv32i.txt``. The upstream ``insns/insn_<name>.v``
module is the reference semantics that riscv-formal's ``rvfi_insn_check`` proves a core against;
this module states the same contract as a prompt and keeps the upstream file as the hidden
reference the grader's miter proof compares a submission with.

Only the standard library is imported here: the same reader runs inside the chip image during
in-region grader validation, where the task-curation package and its dependencies are absent.
"""

from dataclasses import dataclass
from pathlib import Path

REPO = "YosysHQ/riscv-formal"
COMMIT = "c992aa61fdfe0846c5ed90324c596202a1c69b76"
ARCHIVE_URL = f"https://github.com/{REPO}/archive/{COMMIT}.tar.gz"
ISA_FILE = "insns/isa_rv32i.txt"
XLEN = 32
ILEN = 32

DEFINES = f"""\
`define RISCV_FORMAL_XLEN {XLEN}
`define RISCV_FORMAL_ILEN {ILEN}
"""

INTERFACE = """\
module {module} (
  input  rvfi_valid,
  input  [31:0] rvfi_insn,
  input  [31:0] rvfi_pc_rdata,
  input  [31:0] rvfi_rs1_rdata,
  input  [31:0] rvfi_rs2_rdata,
  input  [31:0] rvfi_mem_rdata,
  output spec_valid,
  output spec_trap,
  output [4:0]  spec_rs1_addr,
  output [4:0]  spec_rs2_addr,
  output [4:0]  spec_rd_addr,
  output [31:0] spec_rd_wdata,
  output [31:0] spec_pc_wdata,
  output [31:0] spec_mem_addr,
  output [3:0]  spec_mem_rmask,
  output [3:0]  spec_mem_wmask,
  output [31:0] spec_mem_wdata
);
"""

PREAMBLE = """\
You are implementing one instruction model for the riscv-formal formal verification suite, in the
RV32I (32-bit integer) configuration. The model is the executable specification that riscv-formal's
`rvfi_insn_check` compares a processor core against, so it must describe the instruction exactly.

Write a single combinational SystemVerilog module. It is read with `` `define RISCV_FORMAL_XLEN 32 ``
and `` `define RISCV_FORMAL_ILEN 32 ``; literal 32-bit widths are also fine. Do not use `` `include ``.
The module must use exactly this interface:

```verilog
{interface}```

Contract for every instruction:

- `spec_valid` is 1: the harness only instantiates the model for an instruction word with this
  instruction's encoding, and `rvfi_valid` is 1.
- `spec_rs1_addr`, `spec_rs2_addr` and `spec_rd_addr` are the instruction's register fields, or 0
  for a register field the instruction does not use.
- `spec_rd_wdata` is the value written to `rd`, and 0 when `rd` is register 0.
- `spec_pc_wdata` is the next program counter, 32-bit wrapping arithmetic.
- `spec_trap` is 1 only for an instruction-address-misaligned exception; this configuration has
  no compressed instructions, so an address whose bits [1:0] are nonzero is misaligned.
- `spec_mem_addr`, `spec_mem_rmask`, `spec_mem_wmask` and `spec_mem_wdata` describe the data-memory
  access, and are 0 when the instruction performs none. Unaligned accesses are legal here: the
  address is the computed address with no rounding, a load's read mask is `(1 << size_bytes) - 1`,
  a store's write mask is `(1 << size_bytes) - 1`, and the store data is `rvfi_rs2_rdata` in full.
- A load's result is read from `rvfi_mem_rdata`, whose low bytes hold the addressed data; sign or
  zero extend it as the instruction requires.
- Do not use `assume`, `restrict`, `$anyconst` or `$anyseq`; the proof must hold for every input.

Reply with one fenced ```verilog block containing the module, and nothing that changes the meaning
of the contract. Do not restate the module in prose.
"""


@dataclass(frozen=True)
class Instruction:
    """One RV32I instruction model's spec for the prompt and the grader's encoding assumption."""

    name: str
    encoding: str
    assume: str
    semantics: str


IMM_I = "{{20{rvfi_insn[31]}}, rvfi_insn[31:20]}"
IMM_S = "{{20{rvfi_insn[31]}}, rvfi_insn[31:25], rvfi_insn[11:7]}"
IMM_B = "{{19{rvfi_insn[31]}}, rvfi_insn[31], rvfi_insn[7], rvfi_insn[30:25], rvfi_insn[11:8], 1'b0}"
IMM_J = "{{11{rvfi_insn[31]}}, rvfi_insn[31], rvfi_insn[19:12], rvfi_insn[20], rvfi_insn[30:21], 1'b0}"

R_TYPE = {
    "add": ("000", "0000000", "spec_rd_wdata = rvfi_rs1_rdata + rvfi_rs2_rdata"),
    "sub": ("000", "0100000", "spec_rd_wdata = rvfi_rs1_rdata - rvfi_rs2_rdata"),
    "sll": ("001", "0000000", "spec_rd_wdata = rvfi_rs1_rdata << rvfi_rs2_rdata[4:0]"),
    "slt": (
        "010",
        "0000000",
        "spec_rd_wdata = ($signed(rvfi_rs1_rdata) < $signed(rvfi_rs2_rdata)) ? 1 : 0",
    ),
    "sltu": ("011", "0000000", "spec_rd_wdata = (rvfi_rs1_rdata < rvfi_rs2_rdata) ? 1 : 0"),
    "xor": ("100", "0000000", "spec_rd_wdata = rvfi_rs1_rdata ^ rvfi_rs2_rdata"),
    "srl": ("101", "0000000", "spec_rd_wdata = rvfi_rs1_rdata >> rvfi_rs2_rdata[4:0]"),
    "sra": ("101", "0100000", "spec_rd_wdata = $signed(rvfi_rs1_rdata) >>> rvfi_rs2_rdata[4:0]"),
    "or": ("110", "0000000", "spec_rd_wdata = rvfi_rs1_rdata | rvfi_rs2_rdata"),
    "and": ("111", "0000000", "spec_rd_wdata = rvfi_rs1_rdata & rvfi_rs2_rdata"),
}
I_TYPE = {
    "addi": ("000", f"spec_rd_wdata = rvfi_rs1_rdata + {IMM_I}"),
    "slti": (
        "010",
        f"spec_rd_wdata = ($signed(rvfi_rs1_rdata) < $signed({IMM_I})) ? 1 : 0",
    ),
    "sltiu": ("011", f"spec_rd_wdata = (rvfi_rs1_rdata < {IMM_I}) ? 1 : 0"),
    "xori": ("100", f"spec_rd_wdata = rvfi_rs1_rdata ^ {IMM_I}"),
    "ori": ("110", f"spec_rd_wdata = rvfi_rs1_rdata | {IMM_I}"),
    "andi": ("111", f"spec_rd_wdata = rvfi_rs1_rdata & {IMM_I}"),
}
SHIFT_TYPE = {
    "slli": ("001", "000000", "spec_rd_wdata = rvfi_rs1_rdata << rvfi_insn[24:20]"),
    "srli": ("101", "000000", "spec_rd_wdata = rvfi_rs1_rdata >> rvfi_insn[24:20]"),
    "srai": ("101", "010000", "spec_rd_wdata = $signed(rvfi_rs1_rdata) >>> rvfi_insn[24:20]"),
}
LOADS = {
    "lb": ("000", "spec_rd_wdata = {{24{rvfi_mem_rdata[7]}}, rvfi_mem_rdata[7:0]}; spec_mem_rmask = 4'b0001"),
    "lh": ("001", "spec_rd_wdata = {{16{rvfi_mem_rdata[15]}}, rvfi_mem_rdata[15:0]}; spec_mem_rmask = 4'b0011"),
    "lw": ("010", "spec_rd_wdata = rvfi_mem_rdata; spec_mem_rmask = 4'b1111"),
    "lbu": ("100", "spec_rd_wdata = {24'b0, rvfi_mem_rdata[7:0]}; spec_mem_rmask = 4'b0001"),
    "lhu": ("101", "spec_rd_wdata = {16'b0, rvfi_mem_rdata[15:0]}; spec_mem_rmask = 4'b0011"),
}
STORES = {
    "sb": ("000", "spec_mem_wmask = 4'b0001"),
    "sh": ("001", "spec_mem_wmask = 4'b0011"),
    "sw": ("010", "spec_mem_wmask = 4'b1111"),
}
BRANCHES = {
    "beq": ("000", "rvfi_rs1_rdata == rvfi_rs2_rdata"),
    "bne": ("001", "rvfi_rs1_rdata != rvfi_rs2_rdata"),
    "blt": ("100", "$signed(rvfi_rs1_rdata) < $signed(rvfi_rs2_rdata)"),
    "bge": ("101", "$signed(rvfi_rs1_rdata) >= $signed(rvfi_rs2_rdata)"),
    "bltu": ("110", "rvfi_rs1_rdata < rvfi_rs2_rdata"),
    "bgeu": ("111", "rvfi_rs1_rdata >= rvfi_rs2_rdata"),
}

R_ENCODING = "opcode [6:0] = 0110011 (R-type); funct3 = {funct3}; funct7 [31:25] = {funct7}"
I_ENCODING = "opcode [6:0] = 0010011 (I-type); funct3 = {funct3}; imm = signed insn[31:20]"
SHIFT_ENCODING = (
    "opcode [6:0] = 0010011; funct3 = {funct3}; insn[31:26] = {funct6}; " "shamt = insn[24:20]; insn[25] = 0"
)
LOAD_ENCODING = "opcode [6:0] = 0000011 (load); funct3 = {funct3}; imm = signed insn[31:20]"
STORE_ENCODING = "opcode [6:0] = 0100011 (store); funct3 = {funct3}; imm = signed bits insn[31:25] and insn[11:7]"
BRANCH_ENCODING = (
    "opcode [6:0] = 1100011 (branch); funct3 = {funct3}; "
    "imm = signed {{insn[31], insn[7], insn[30:25], insn[11:8], 1'b0}}"
)

ADDRESS_AND_FIELDS = (
    "rs1 address = insn[19:15]; rs2 address = insn[24:20]; rd address = insn[11:7]; "
    "spec_pc_wdata = rvfi_pc_rdata + 4; spec_trap = 0"
)


def instructions() -> tuple[Instruction, ...]:
    """The RV32I model table, in the order the suite lists the instructions."""
    table: list[Instruction] = []
    for name, (funct3, funct7, semantics) in R_TYPE.items():
        table.append(
            Instruction(
                name,
                R_ENCODING.format(funct3=funct3, funct7=funct7),
                f"rvfi_insn[6:0] == 7'b0110011 && rvfi_insn[14:12] == 3'b{funct3} && "
                f"rvfi_insn[31:25] == 7'b{funct7}",
                f"{ADDRESS_AND_FIELDS}\n  rs1 and rs2 are both read; {semantics}",
            )
        )
    for name, (funct3, semantics) in I_TYPE.items():
        table.append(
            Instruction(
                name,
                I_ENCODING.format(funct3=funct3),
                f"rvfi_insn[6:0] == 7'b0010011 && rvfi_insn[14:12] == 3'b{funct3}",
                f"{ADDRESS_AND_FIELDS}; rs2 is not read\n  {semantics}",
            )
        )
    for name, (funct3, funct6, semantics) in SHIFT_TYPE.items():
        table.append(
            Instruction(
                name,
                SHIFT_ENCODING.format(funct3=funct3, funct6=funct6),
                f"rvfi_insn[6:0] == 7'b0010011 && rvfi_insn[14:12] == 3'b{funct3} && "
                f"rvfi_insn[31:26] == 6'b{funct6} && !rvfi_insn[25]",
                f"{ADDRESS_AND_FIELDS}; rs2 is not read; the shift amount is insn[24:20]\n  {semantics}",
            )
        )
    for name, (funct3, semantics) in LOADS.items():
        table.append(
            Instruction(
                name,
                LOAD_ENCODING.format(funct3=funct3),
                f"rvfi_insn[6:0] == 7'b0000011 && rvfi_insn[14:12] == 3'b{funct3}",
                f"spec_mem_addr = rvfi_rs1_rdata + {IMM_I} (no alignment rounding); "
                "rs2 is not read; rd address = insn[11:7]; spec_pc_wdata = rvfi_pc_rdata + 4; "
                "spec_trap = 0; spec_mem_wmask = 0; spec_mem_wdata = 0\n"
                f"  {semantics}; spec_rd_wdata is 0 when rd is register 0",
            )
        )
    for name, (funct3, semantics) in STORES.items():
        table.append(
            Instruction(
                name,
                STORE_ENCODING.format(funct3=funct3),
                f"rvfi_insn[6:0] == 7'b0100011 && rvfi_insn[14:12] == 3'b{funct3}",
                f"spec_mem_addr = rvfi_rs1_rdata + {IMM_S} "
                "(no alignment rounding); rs1 and rs2 are both read; rd is not written; "
                "spec_rd_addr = 0; spec_rd_wdata = 0; spec_mem_rmask = 0; "
                "spec_mem_wdata = rvfi_rs2_rdata; spec_pc_wdata = rvfi_pc_rdata + 4; spec_trap = 0\n"
                f"  {semantics}",
            )
        )
    for name, (funct3, condition) in BRANCHES.items():
        table.append(
            Instruction(
                name,
                BRANCH_ENCODING.format(funct3=funct3),
                f"rvfi_insn[6:0] == 7'b1100011 && rvfi_insn[14:12] == 3'b{funct3}",
                "rs1 address = insn[19:15]; rs2 address = insn[24:20]; rd is not written "
                "(spec_rd_addr = 0, spec_rd_wdata = 0); no memory access (spec_mem_* = 0); "
                f"imm = {IMM_B}\n"
                f"  spec_pc_wdata = ({condition}) ? rvfi_pc_rdata + imm : rvfi_pc_rdata + 4\n"
                "  spec_trap = spec_pc_wdata[1:0] != 0 (an instruction-address-misaligned exception)",
            )
        )
    table.append(
        Instruction(
            "jal",
            "opcode [6:0] = 1101111 (JAL); imm = signed {insn[31], insn[19:12], insn[20], insn[30:21], 1'b0}",
            "rvfi_insn[6:0] == 7'b1101111",
            "rd address = insn[11:7]; rs1 and rs2 are not read; no memory access (spec_mem_* = 0)\n"
            "  spec_rd_wdata = rd != 0 ? rvfi_pc_rdata + 4 : 0\n"
            f"  spec_pc_wdata = rvfi_pc_rdata + imm, imm = {IMM_J}\n"
            "  spec_trap = spec_pc_wdata[1:0] != 0 (an instruction-address-misaligned exception)",
        )
    )
    table.append(
        Instruction(
            "jalr",
            "opcode [6:0] = 1100111 (JALR); funct3 = 000; imm = signed insn[31:20]",
            "rvfi_insn[6:0] == 7'b1100111 && rvfi_insn[14:12] == 3'b000",
            "rd address = insn[11:7]; rs1 is read; rs2 is not read; no memory access (spec_mem_* = 0)\n"
            "  spec_rd_wdata = rd != 0 ? rvfi_pc_rdata + 4 : 0\n"
            f"  spec_pc_wdata = (rvfi_rs1_rdata + imm) & ~32'h1, imm = {IMM_I}\n"
            "  spec_trap = spec_pc_wdata[1:0] != 0 (an instruction-address-misaligned exception)",
        )
    )
    table.append(
        Instruction(
            "lui",
            "opcode [6:0] = 0110111 (LUI)",
            "rvfi_insn[6:0] == 7'b0110111",
            "rd address = insn[11:7]; rs1 and rs2 are not read; no memory access (spec_mem_* = 0)\n"
            "  spec_rd_wdata = rd != 0 ? {insn[31:12], 12'b0} : 0\n"
            "  spec_pc_wdata = rvfi_pc_rdata + 4; spec_trap = 0",
        )
    )
    table.append(
        Instruction(
            "auipc",
            "opcode [6:0] = 0010111 (AUIPC)",
            "rvfi_insn[6:0] == 7'b0010111",
            "rd address = insn[11:7]; rs1 and rs2 are not read; no memory access (spec_mem_* = 0)\n"
            "  spec_rd_wdata = rd != 0 ? rvfi_pc_rdata + {insn[31:12], 12'b0} : 0\n"
            "  spec_pc_wdata = rvfi_pc_rdata + 4; spec_trap = 0",
        )
    )
    return tuple(table)


INSTRUCTION_BY_NAME = {instruction.name: instruction for instruction in instructions()}


def module_name(name: str) -> str:
    return f"rvfi_insn_{name}"


def prompt(instruction: Instruction) -> str:
    """The full solver prompt for one instruction model."""
    return (
        PREAMBLE.format(interface=INTERFACE.format(module=module_name(instruction.name)))
        + f"\nInstruction: `{instruction.name}`\n"
        + f"Encoding: {instruction.encoding}\n"
        + f"Semantics:\n  {instruction.semantics}\n"
        + f"\nThe module is named `{module_name(instruction.name)}`.\n"
    )


def record(instruction: Instruction, reference: str) -> dict:
    """One row: the prompt, and the hidden reference and encoding the grader proves against."""
    return {
        "id": f"rv32i:{instruction.name}",
        "instruction": instruction.name,
        "module": module_name(instruction.name),
        "prompt": prompt(instruction),
        "encoding": instruction.assume,
        "defines": DEFINES,
        "reference": reference,
    }


def read_records(root: Path) -> list[dict]:
    """Every instruction model under one extracted riscv-formal tree."""
    isa = root / ISA_FILE
    if not isa.is_file():
        raise ValueError(f"riscv-formal tree has no {ISA_FILE}: {root}")
    names = [line.strip() for line in isa.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = sorted(set(names) - INSTRUCTION_BY_NAME.keys())
    if missing:
        raise ValueError(f"riscv-formal lists instruction models this source does not describe: {missing}")
    rows = []
    for name in names:
        path = root / "insns" / f"insn_{name}.v"
        rows.append(record(INSTRUCTION_BY_NAME[name], path.read_text(encoding="utf-8")))
    return rows


def config(record_data: dict) -> dict:
    """The grader's hidden configuration for one row."""
    return {
        "module": record_data["module"],
        "encoding": record_data["encoding"],
        "defines": record_data["defines"],
        "reference": record_data["reference"],
    }
