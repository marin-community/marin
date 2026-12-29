# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a Pascal reply by compiling it with Free Pascal and comparing the program's stdout.

``config.json`` carries the row's ``expected_stdout``, the dialect mode its compiler used, the
reference answer the golden control replays, and the row id. Every fenced Pascal block in the
reply is a source file: a block whose header declares ``unit <Name>;`` or ``program <Name>;`` is
written under that name, so a unit task's unit sits beside its test program. A block with no
header is the program, named by the grader.

The last program block is compiled with the row's dialect mode and run with no input; the reply
scores 1 when the program exits zero and its stdout equals the expected text, with line endings
and a trailing newline normalized. A compile error, a runtime error, a non-zero exit, a timeout or
different output scores 0. A missing compiler, an unknown mode or an unusable configuration is a
harness defect and exits nonzero, never a zero.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CODE_BLOCK = re.compile(r"```(?:pascal|delphi|pas|pp)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FENCED_FALLBACK = re.compile(r"```[a-z0-9+-]*\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
HEADER = re.compile(r"^[ \t]*(program|unit)[ \t]+([A-Za-z_][A-Za-z0-9_.]*)[ \t]*;", re.MULTILINE | re.IGNORECASE)
MODES = frozenset({"objfpc", "delphi"})
COMPILE_TIMEOUT = 120.0
RUN_TIMEOUT = 15.0
OUTPUT_LIMIT_BYTES = 1 << 20
OUTPUT_TAIL = 4000
"""Characters of compiler or output kept in a failure detail."""


class HarnessDefect(Exception):
    """The grader's own compiler, mode or configuration is unusable."""


def candidate_blocks(answer_text: str) -> list[str]:
    """Every fenced Pascal block in the reply, or any fenced block when none is tagged Pascal."""
    blocks = CODE_BLOCK.findall(answer_text)
    if not blocks:
        blocks = FENCED_FALLBACK.findall(answer_text)
    return [block for block in blocks if block.strip()]


def write_sources(blocks: list[str], directory: Path) -> list[Path]:
    """Write each block as a source file, returning the program files in the reply's order."""
    programs: list[Path] = []
    for index, block in enumerate(blocks):
        match = HEADER.search(block)
        if match is None:
            path = directory / f"candidate{index}.pas"
            path.write_text(f"program candidate{index};\n\n{block.strip(chr(10))}\n", encoding="utf-8")
            programs.append(path)
            continue
        kind, name = match.group(1).lower(), match.group(2)
        path = directory / f"{name}.pas"
        path.write_text(block.strip("\n") + "\n", encoding="utf-8")
        if kind == "program":
            programs.append(path)
    return programs


def normalized(text: str) -> str:
    """The text with CRLF line endings unified and trailing newlines dropped."""
    return text.replace("\r\n", "\n").rstrip("\n")


def compile_and_run(program: Path, mode: str, directory: Path) -> tuple[bool, str]:
    """Compile one program in the row's dialect mode and run it, returning success and its stdout or the failure."""
    compiler = shutil.which("fpc")
    if compiler is None:
        raise HarnessDefect("the image provides no fpc compiler")
    executable = directory / "candidate-program"
    try:
        compiled = subprocess.run(
            (compiler, f"-M{mode}", "-O1", "-vw", "-Fu.", f"-o{executable}", str(program)),
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=COMPILE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return False, "the compiler timed out"
    if compiled.returncode != 0 or not executable.is_file():
        return False, f"compile error:\n{(compiled.stdout + compiled.stderr)[-OUTPUT_TAIL:]}"
    try:
        run = subprocess.run(
            (str(executable),),
            cwd=directory,
            capture_output=True,
            timeout=RUN_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return False, "the program timed out"
    output = run.stdout[:OUTPUT_LIMIT_BYTES].decode("utf-8", errors="replace")
    if run.returncode != 0:
        errors = run.stderr[:8000].decode("utf-8", errors="replace")
        return False, f"the program exited {run.returncode}:\n{errors}"
    return True, output


def grade_reply(config: dict, answer: str) -> int:
    """Return 1 when the reply's program prints the expected text, and 0 on any candidate failure."""
    expected = config.get("expected_stdout")
    mode = config.get("mode")
    if not isinstance(expected, str) or not expected.strip():
        raise HarnessDefect("the configuration carries no expected stdout")
    if mode not in MODES:
        raise HarnessDefect(f"unknown dialect mode {mode!r}")
    blocks = candidate_blocks(answer)
    if not blocks:
        return 0
    with tempfile.TemporaryDirectory() as directory:
        programs = write_sources(blocks, Path(directory))
        if not programs:
            return 0
        passed, detail = compile_and_run(programs[-1], mode, Path(directory))
        if not passed:
            print(detail, file=sys.stderr)
            return 0
        matched = normalized(detail) == normalized(expected)
        if not matched:
            print(
                "stdout differs from the expected text:\nexpected:\n"
                + normalized(expected)[:OUTPUT_TAIL]
                + "\nactual:\n"
                + normalized(detail)[:OUTPUT_TAIL],
                file=sys.stderr,
            )
        return 1 if matched else 0


def main(config_path: Path = Path("/tests/config.json"), answer_path: Path = Path("/app/answer.txt")) -> None:
    """Print the reward for a reply using the packaged row configuration."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    answer = answer_path.read_text(encoding="utf-8")
    config_path.unlink()
    stdout = os.dup(1)
    os.dup2(2, 1)  # Compiler and program output cannot corrupt the single reward line.
    try:
        reward = grade_reply(config, answer)
    finally:
        sys.stdout.flush()
        os.dup2(stdout, 1)
        os.close(stdout)
    print(reward)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
