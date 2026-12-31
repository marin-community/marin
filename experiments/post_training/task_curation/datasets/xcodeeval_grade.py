# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a repair or synthesis reply for an xCodeEval problem: 1 when every hidden case passes.

``/tests/config.json`` carries the problem's canonical stdin/stdout cases, as ``unittest_db.json``
publishes them: one input and the list of outputs the problem accepts. ``hidden_cases`` reads them
and then removes the file, so a submitted program cannot read the answers it is graded against.
The reply's last fenced block is compiled once with ``gcc``; a compile failure, a crash, a timeout,
or a mismatched case scores 0.
Comparison uses verifyit's exact stdout policy, so trailing whitespace on a line and blank lines at
either end never change a verdict, while any other difference does.
"""

import json
import subprocess
import tempfile
from pathlib import Path

from verifyit.modes.grade_stdio import grade_stdio_candidate, hide_cases
from verifyit.spec import DEFAULT_OUTPUT, Compare, StdioSpec

FENCE = "```"
COMPILE_TIMEOUT = 60.0
COMPARE = StdioSpec(compare=Compare.EXACT)
CASES_PATH = Path("/tests/config.json")


def hidden_cases(path: Path = CASES_PATH) -> dict:
    """Read the hidden cases and then remove them from disk.

    The submitted program runs as this grader's own user on the same filesystem, so an answer file
    left in ``/tests`` is readable by it: a program could echo an accepted output without solving
    the task. A grader that cannot hide the cases refuses to grade rather than report a false reward.
    """
    config = json.loads(path.read_text())
    hide_cases(path)
    return config


def submission(reply: str) -> str | None:
    """The last fenced code block, or the whole reply when it carries no fence."""
    blocks: list[str] = []
    remainder = reply
    while FENCE in remainder:
        opener = remainder.index(FENCE)
        body_start = remainder.find("\n", opener)
        if body_start < 0:
            break
        closer = remainder.find(FENCE, body_start)
        if closer < 0:
            break
        blocks.append(remainder[body_start + 1 : closer])
        remainder = remainder[closer + len(FENCE) :]
    if blocks:
        return blocks[-1].strip()
    stripped = reply.strip()
    return stripped or None


def run_case(binary: Path, stdin_text: str, timeout: float) -> str | None:
    try:
        completed = subprocess.run(
            [str(binary)],
            input=stdin_text,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def score(reply: str, cases: list[dict], timeout: float) -> float:
    source = submission(reply)
    if source is None:
        return 0.0
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        program = root / "solution.c"
        program.write_text(source, encoding="utf-8")
        binary = root / "solution"
        try:
            built = subprocess.run(
                ["gcc", "-O2", "-std=gnu11", "-o", str(binary), str(program), "-lm"],
                capture_output=True,
                timeout=COMPILE_TIMEOUT,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 0.0
        if built.returncode != 0:
            return 0.0
        for case in cases:
            got = run_case(binary, str(case["input"]), timeout)
            if got is None:
                return 0.0
            if not any(grade_stdio_candidate(COMPARE, got, str(expected)).reward == 1.0 for expected in case["output"]):
                return 0.0
    return 1.0


def main() -> None:
    config = hidden_cases()
    reply = Path(DEFAULT_OUTPUT).read_text()
    print(score(reply, config["test_cases"], float(config["per_case_timeout"])))


if __name__ == "__main__":
    main()
