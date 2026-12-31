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
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

CONFIG = Path("/tests/config.json")
CONVERSATION = Path("/tests/conversation.json")
PROOF_TIMEOUT = 60
DEBUG = os.environ.get("CHIP_GRADE_DEBUG") == "1"
SYNTAX = re.compile(r"^\s*(?:input|output|inout)\s*(?:\[(?P<width>\d+):0\])?\s*(?P<name>\w+)")
MACRO_CALL = re.compile(r"`(ASSERT|ASSUME|ASSUME_FPV)\s*\(")
FREED = frozenset({"data_i", "error_inject_i"})


def _split_arguments(text: str) -> list[str]:
    """Split a macro argument list at its top-level commas."""
    parts: list[str] = []
    depth = 0
    start = 0
    for index, character in enumerate(text):
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return parts


def _top_level_implication(text: str) -> int:
    depth = 0
    index = 0
    while index < len(text):
        character = text[index]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif depth == 0 and text.startswith("|->", index):
            return index
        index += 1
    return -1


def rewrite_implications(text: str) -> str:
    """Turn a macro property's top-level ``|->`` into an immediate expression.

    SBY defines ``YOSYS``, whose assertion macro bodies are immediate asserts, and Yosys' formal
    frontend does not parse an SVA implication inside one. The property is otherwise unchanged.
    """
    pieces: list[str] = []
    cursor = 0
    for match in MACRO_CALL.finditer(text):
        pieces.append(text[cursor : match.start()])
        depth = 0
        end = match.end() - 1
        while end < len(text):
            if text[end] == "(":
                depth += 1
            elif text[end] == ")":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        arguments = _split_arguments(text[match.end() : end])
        if len(arguments) >= 2:
            split = _top_level_implication(arguments[1])
            if split >= 0:
                antecedent = arguments[1][:split].strip()
                consequent = arguments[1][split + 3 :].strip()
                arguments[1] = f"!({antecedent}) || ({consequent})"
        pieces.append(f"`{match.group(1)}(" + ", ".join(arguments) + ")")
        cursor = end + 1
    pieces.append(text[cursor:])
    return "".join(pieces)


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
    # One preprocessor unit: the macro files, the shipped RTL, the submission and the harness.
    design = "\n".join(
        (
            *config["macros"].values(),
            config["testbench"],
            config["encoder"],
            decoder,
            rewrite_implications(candidate),
            harness(config),
        )
    )
    (workdir / "design.sv").write_text(design, encoding="utf-8")
    files = "\n".join(("design.sv", *config["macros"]))
    (workdir / "proof.sby").write_text(
        "[options]\nmode bmc\ndepth 2\n[engines]\nsmtbmc z3\n"
        f"[files]\n{files}\n[script]\n"
        "read -formal -sv -DFPV_ON design.sv\n"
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
    if "DONE (FAIL" in output:
        if DEBUG:
            print(f"IBEX_FAILED {workdir.name} " + output[-2500:], flush=True)
        return "failed"
    if result.returncode == 0 and "DONE (PASS" in output:
        return "passed"
    if DEBUG:
        print(f"IBEX_PROOF {workdir.name} rc={result.returncode} " + output[-1500:], flush=True)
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
        traceback.print_exc()
        return 1
    reward = grade(config, messages, Path("/tmp/ibex-sva-grade"))
    print("1" if reward else "0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
