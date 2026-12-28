#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prove a submitted riscv-formal instruction model equivalent to the pinned reference.

The grader writes the reference model, the submission and a miter that drives both with the same
free inputs, then runs SymbiYosys (``sby``) with the ``smtbmc`` engine over z3. The proof asserts
that every specification output matches for every input word with the instruction's encoding, so a
passing proof is a complete equivalence proof for that instruction and a failing proof is a
counterexample. Submissions are read from the final assistant message; an empty or unparsable
submission scores zero.

The script imports only the standard library: it runs in the chip-synthesis grader image.
"""

import json
import re
import subprocess
import sys
import traceback
from pathlib import Path

CONFIG = Path("/tests/config.json")
CONVERSATION = Path("/tests/conversation.json")
PROOF_TIMEOUT = 300
BANNED = re.compile(r"\b(assume|restrict)\b|\$anyconst|\$anyseq|`include\b|\bmodule\s+miter\b")
OUTPUTS = (
    ("spec_valid", ""),
    ("spec_trap", ""),
    ("spec_rs1_addr", "[4:0]"),
    ("spec_rs2_addr", "[4:0]"),
    ("spec_rd_addr", "[4:0]"),
    ("spec_rd_wdata", "[31:0]"),
    ("spec_pc_wdata", "[31:0]"),
    ("spec_mem_addr", "[31:0]"),
    ("spec_mem_rmask", "[3:0]"),
    ("spec_mem_wmask", "[3:0]"),
    ("spec_mem_wdata", "[31:0]"),
)
INPUTS = (
    ("rvfi_insn", "[31:0]"),
    ("rvfi_pc_rdata", "[31:0]"),
    ("rvfi_rs1_rdata", "[31:0]"),
    ("rvfi_rs2_rdata", "[31:0]"),
    ("rvfi_mem_rdata", "[31:0]"),
)


def assistant_text(messages: object) -> str:
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(part.get("text") or part.get("content") or "") for part in content if isinstance(part, dict)
            )
    return ""


def submission(text: str, module: str) -> str:
    """The last Verilog block of the reply that defines ``module``, else the whole reply."""
    blocks = re.findall(r"```(?:verilog|systemverilog|sv)?\s*([\s\S]*?)```", text)
    defining = [block for block in blocks if re.search(rf"\bmodule\s+{re.escape(module)}\b", block)]
    if defining:
        return defining[-1]
    if re.search(rf"\bmodule\s+{re.escape(module)}\b", text):
        return text
    return ""


def acceptable(code: str, module: str) -> bool:
    """Reject submissions whose formal constructs could weaken the proof or hijack the miter."""
    if not code.strip():
        return False
    if BANNED.search(code):
        return False
    if re.search(r"\bmodule\s+golden_", code):
        return False
    return re.search(rf"\bmodule\s+{re.escape(module)}\b", code) is not None


def miter(config: dict) -> str:
    module = config["module"]
    lines = ["module miter(input clk);", "  reg rvfi_valid;"]
    for name, width in INPUTS:
        lines.append(f"  reg {width} {name};")
    for name, width in OUTPUTS:
        lines.append(f"  wire {width} g_{name};")
        lines.append(f"  wire {width} c_{name};")
    golden_connections = ", ".join(
        [".rvfi_valid(rvfi_valid)", *(f".{name}({name})" for name, _ in INPUTS), *(f".{n}(g_{n})" for n, _ in OUTPUTS)]
    )
    candidate_connections = ", ".join(
        [".rvfi_valid(rvfi_valid)", *(f".{name}({name})" for name, _ in INPUTS), *(f".{n}(c_{n})" for n, _ in OUTPUTS)]
    )
    lines.append(f"  golden_{module} gold({golden_connections});")
    lines.append(f"  {module} cand({candidate_connections});")
    lines.append("  always @(posedge clk) begin")
    lines.append("    assume (rvfi_valid);")
    lines.append(f"    assume ({config['encoding']});")
    for name, _ in OUTPUTS:
        lines.append(f"    assert (g_{name} === c_{name});")
    lines.append("  end")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def renamed_reference(config: dict) -> str:
    """The pinned model with its module renamed, so the miter can hold both modules."""
    module = config["module"]
    renamed, count = re.subn(rf"(\bmodule\s+){re.escape(module)}\b", rf"\1golden_{module}", config["reference"], count=1)
    if count != 1:
        raise ValueError(f"the reference model does not declare {module}")
    return renamed


def proof(config: dict, code: str, workdir: Path) -> bool:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "defines.v").write_text(config["defines"], encoding="utf-8")
    (workdir / "reference.v").write_text(renamed_reference(config), encoding="utf-8")
    (workdir / "candidate.v").write_text(code, encoding="utf-8")
    (workdir / "miter.v").write_text(miter(config), encoding="utf-8")
    (workdir / "proof.sby").write_text(
        "[options]\nmode prove\ndepth 2\n[engines]\nsmtbmc z3\n"
        "[files]\ndefines.v\ncandidate.v\nreference.v\nmiter.v\n[script]\n"
        "read -formal -sv defines.v\n"
        "read -formal -sv candidate.v\n"
        "read -formal -sv reference.v\n"
        "read -formal -sv miter.v\n"
        "prep -top miter\n",
        encoding="utf-8",
    )
    try:
        result = subprocess.run(
            ["sby", "-f", "-d", "sby", "proof.sby"],
            cwd=workdir,
            capture_output=True,
            timeout=PROOF_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return False
    output = result.stdout.decode("utf-8", errors="replace") + result.stderr.decode("utf-8", errors="replace")
    return result.returncode == 0 and "DONE (PASS" in output


def grade(config: dict, messages: object, workdir: Path) -> bool:
    code = submission(assistant_text(messages), config["module"])
    if not acceptable(code, config["module"]):
        return False
    return proof(config, code, workdir)


def main() -> int:
    try:
        config = json.loads(CONFIG.read_text())
        messages = json.loads(CONVERSATION.read_text())
    except (OSError, json.JSONDecodeError):
        traceback.print_exc()
        return 1
    reward = grade(config, messages, Path("/tmp/riscv-formal-grade"))
    print("1" if reward else "0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
