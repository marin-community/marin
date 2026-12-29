# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a decompile-eval reply: compile the submitted C function with the release's own test harness.

``/tests/config.json`` carries the row's original includes, its test translation unit and the
reference source, which the golden control replies with. The reply is the last fenced code block,
or the whole message when it has none. The harness is the includes, the submission and the test
``main``, compiled with gcc; the reward is one when the harness exits zero and every assertion held.
Compilation diagnostics go to stderr so stdout carries only the reward.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REWARD = 1.0
PENALTY = 0.0
COMPILE_TIMEOUT = 120.0
RUN_TIMEOUT = 60.0
FENCE = re.compile(r"```[ \t]*(?:c|C|h)?[ \t]*\n(.*?)```", re.DOTALL)
SOURCE = "main.c"
BINARY = "harness"


def submitted_source(reply: str) -> str:
    """The last fenced code block, else the whole reply with fenced delimiters removed."""
    blocks = FENCE.findall(reply)
    if blocks:
        return blocks[-1].strip()
    return reply.replace("```", "").strip()


def main() -> int:
    config = json.loads(Path("/tests/config.json").read_text(encoding="utf-8"))
    reply = Path("/app/answer.txt").read_text(encoding="utf-8", errors="replace")
    source = submitted_source(reply)
    if not source:
        print(PENALTY)
        return 0
    harness = "\n".join(part for part in (str(config.get("includes") or ""), source, str(config["test"])) if part)
    with tempfile.TemporaryDirectory(prefix="decompile-eval-") as root:
        program = Path(root) / SOURCE
        program.write_text(harness, encoding="utf-8")
        try:
            build = subprocess.run(
                ("gcc", "-std=c11", "-O0", "-w", "-o", str(Path(root) / BINARY), str(program), "-lm"),
                capture_output=True,
                text=True,
                timeout=COMPILE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            print(f"compile timed out after {COMPILE_TIMEOUT}s", file=sys.stderr)
            print(PENALTY)
            return 0
        if build.returncode != 0:
            print(build.stdout, file=sys.stderr)
            print(build.stderr, file=sys.stderr)
            print(PENALTY)
            return 0
        try:
            run = subprocess.run(
                (str(Path(root) / BINARY),),
                capture_output=True,
                text=True,
                timeout=RUN_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            print(f"harness exceeded {RUN_TIMEOUT}s", file=sys.stderr)
            print(PENALTY)
            return 0
        if run.returncode != 0:
            print(run.stdout, file=sys.stderr)
            print(run.stderr, file=sys.stderr)
            print(f"harness exited {run.returncode}", file=sys.stderr)
            print(PENALTY)
            return 0
    print(REWARD)
    return 0


if __name__ == "__main__":
    sys.exit(main())
