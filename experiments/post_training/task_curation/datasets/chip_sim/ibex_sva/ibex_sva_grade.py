#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prove a submitted SECDED assertion bundle on Ibex's shipped RTL and two RTL mutants.

The grader instantiates the shipped formal testbench, the submitted assertion module and every
supporting macro file in one harness, and runs SymbiYosys over smtbmc/z3. A submission scores 1 only
when its assertions pass on the shipped decoder and find a counterexample on both mutants: a
vacuous assertion set passes the mutants too and therefore scores 0.

The script imports only the standard library: it runs in the chip-synthesis grader image.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

CONFIG = Path("/tests/config.json")
CONVERSATION = Path("/tests/conversation.json")
PROOF_TIMEOUT = 300
SYNTAX = re.compile(r"^\s*(?:input|output|inout)\s*(?:\[(?P<width>\d+):0\])?\s*(?P<name>\w+)")
FREED = frozenset({"data_i", "error_inject_i"})
CONSTANT = frozenset({"rst_ni"})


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
    blocks = re.findall(r"```(?:systemverilog|verilog|sv)?\s*([\s\S]*?)```", text)
    defining = [block for block in blocks if re.search(rf"\bmodule\s+{re.escape(module)}\b", block)]
    if defining:
        return defining[-1]
    if re.search(rf"\bmodule\s+{re.escape(module)}\b", text):
        return text
    return ""


def ports(config: dict) -> list[tuple[str, int | None]]:
    """The assertion module's port names and widths, read from the prompt's interface block."""
    found = []
    for line in config["ports"].splitlines():
        match = SYNTAX.match(line)
        if match is not None:
            width = match["width"]
            found.append((match["name"], int(width) + 1 if width is not None else None))
    if not found:
        raise ValueError("the assertion bundle declares no ports")
    return found


def declaration(name: str, width: int | None) -> str:
    kind = "reg" if name in FREED else "wire"
    return f"  {kind} {f'[{width - 1}:0] ' if width else ''}{name};"


def harness(config: dict) -> str:
    lines = ["module harness(input clk_i);"]
    lines.extend(declaration(name, width) for name, width in ports(config) if name != "clk_i")
    lines.append("  assign rst_ni = 1'b1;")
    connections = ", ".join(f".{name}({name})" for name, _ in ports(config))
    lines.append(f"  {config['module'].removesuffix('_assert_fpv')}_tb dut({connections});")
    lines.append(f"  {config['module']} check({connections});")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def proof(config: dict, workdir: Path, decoder: str, candidate: str) -> str:
    workdir.mkdir(parents=True, exist_ok=True)
    for name, text in config["macros"].items():
        (workdir / name).write_text(text, encoding="utf-8")
    (workdir / "testbench.sv").write_text(config["testbench"], encoding="utf-8")
    (workdir / "encoder.sv").write_text(config["encoder"], encoding="utf-8")
    (workdir / "decoder.sv").write_text(decoder, encoding="utf-8")
    (workdir / "candidate.sv").write_text(candidate, encoding="utf-8")
    (workdir / "harness.sv").write_text(harness(config), encoding="utf-8")
    reads = "\n".join(f"read -formal -sv -DYOSYS -DFPV_ON {workdir / name}" for name in config["macros"])
    (workdir / "proof.sby").write_text(
        "[options]\nmode prove\ndepth 3\n[engines]\nsmtbmc z3\n[script]\n"
        f"{reads}\n"
        f"read -formal -sv -DYOSYS -DFPV_ON {workdir / 'testbench.sv'}\n"
        f"read -formal -sv -DYOSYS -DFPV_ON {workdir / 'encoder.sv'}\n"
        f"read -formal -sv -DYOSYS -DFPV_ON {workdir / 'decoder.sv'}\n"
        f"read -formal -sv -DYOSYS -DFPV_ON {workdir / 'candidate.sv'}\n"
        f"read -formal -sv -DYOSYS -DFPV_ON {workdir / 'harness.sv'}\n"
        "prep -top harness\n",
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
        return "error"
    output = result.stdout.decode("utf-8", errors="replace") + result.stderr.decode("utf-8", errors="replace")
    if "Status: FAILED" in output:
        return "failed"
    if result.returncode == 0 and "Status: PASSED" in output:
        return "passed"
    return "error"


def grade(config: dict, messages: object, workdir: Path) -> bool:
    code = submission(assistant_text(messages), config["module"])
    if not re.search(rf"\bmodule\s+{re.escape(config['module'])}\b", code):
        return False
    if proof(config, workdir / "golden", config["decoder"], code) != "passed":
        return False
    for index, (label, decoder) in enumerate(config["mutants"]):
        # Only a counterexample kills a mutant: an undecided proof must not read as one.
        if proof(config, workdir / f"mutant-{index}-{label}", decoder, code) != "failed":
            return False
    return True


def main() -> int:
    try:
        config = json.loads(CONFIG.read_text())
        messages = json.loads(CONVERSATION.read_text())
    except (OSError, json.JSONDecodeError):
        return 1
    reward = grade(config, messages, Path("/tmp/ibex-sva-grade"))
    print("1" if reward else "0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
