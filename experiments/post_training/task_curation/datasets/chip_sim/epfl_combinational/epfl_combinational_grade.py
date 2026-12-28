#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a synthesis recipe on an EPFL benchmark circuit with ABC.

The grader maps the initial binary AIGER netlist to 6-input LUTs to measure its structural label,
runs the submitted ABC commands on a copy, checks the result equivalent to the initial netlist, and
maps the result to compare LUT-6 count or logic depth. A submission scores 1 only when the netlists
are equivalent and the target metric improves by at least the task's percentage.

The script imports only the standard library: it runs in the chip-synthesis grader image.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

CONFIG = Path("/tests/config.json")
CONVERSATION = Path("/tests/conversation.json")
NETLIST = Path("/tests/initial.aig")
ABC = "yosys-abc"
ABC_TIMEOUT = 300
FORBIDDEN = re.compile(r"(^|[;\s])(read|write|source|quit|echo)\w*\b|&")
STATS = re.compile(r"nd\s*=\s*(\d+).*?lev\s*=\s*(\d+)")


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
                str(part.get("text") or part.get("content") or "")
                for part in content
                if isinstance(part, dict)
            )
    return ""


def submission(text: str) -> str:
    """The last fenced block, else the reply itself when it looks like a command script."""
    blocks = re.findall(r"```(?:abc|text|bash|sh)?\s*([\s\S]*?)```", text)
    if blocks:
        return blocks[-1]
    first = text.strip().splitlines()[0] if text.strip() else ""
    return text if first and not first.endswith(".") else ""


def script(text: str) -> str | None:
    """The submitted commands as one ABC command line, or ``None`` when they are not usable."""
    commands = [
        line.strip()
        for line in submission(text).splitlines()
        if line.strip() and not line.strip().startswith(("#", "//"))
    ]
    if not commands or FORBIDDEN.search(" ".join(commands)):
        return None
    return "; ".join(commands)


def abc(commands: str, cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            [ABC, "-c", commands],
            cwd=cwd,
            capture_output=True,
            timeout=ABC_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.decode("utf-8", errors="replace") + result.stderr.decode("utf-8", errors="replace")


def statistics(output: str | None) -> tuple[int, int] | None:
    """The LUT-6 count and level count from the last ABC ``print_stats`` line."""
    if output is None:
        return None
    matches = STATS.findall(output)
    return (int(matches[-1][0]), int(matches[-1][1])) if matches else None


def equivalent(output: str | None) -> bool:
    return output is not None and re.search(r"Networks are equivalent", output) is not None


def grade(config: dict, messages: object, workdir: Path) -> bool:
    workdir.mkdir(parents=True, exist_ok=True)
    commands = script(assistant_text(messages))
    if commands is None:
        return False
    (workdir / "initial.aig").write_bytes(NETLIST.read_bytes())
    baseline = statistics(abc("read_aiger initial.aig; strash; if -K 6; print_stats", workdir))
    if baseline is None:
        raise RuntimeError("ABC could not map the initial netlist")
    candidate = statistics(
        abc(
            f"read_aiger initial.aig; strash; {commands}; strash; write_aiger candidate.aig; "
            "if -K 6; print_stats",
            workdir,
        )
    )
    if candidate is None:
        return False
    cec = abc("read_aiger initial.aig; strash; read_aiger candidate.aig; cec", workdir)
    if not equivalent(cec):
        return False
    index = 0 if config["metric"] == "size" else 1
    percent = int(config["improvement_percent"])
    return candidate[index] <= (baseline[index] * (100 - percent)) // 100


def main() -> int:
    try:
        config = json.loads(CONFIG.read_text())
        messages = json.loads(CONVERSATION.read_text())
    except (OSError, json.JSONDecodeError):
        return 1
    reward = grade(config, messages, Path("/tmp/epfl-combinational-grade"))
    print("1" if reward else "0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
