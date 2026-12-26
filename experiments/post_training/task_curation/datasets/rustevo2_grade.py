# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a RustEvo² reply by compiling it with the row's pinned toolchain and running its tests.

``config.json`` carries the row's ``test_program``, the reference solution the golden control
replays, and the toolchain the source validated the row under: a standard-library row names the
rustc release whose API change it targets, and a third-party-crate row names the crate and version
the task exercises. The reply's last fenced Rust block, or the whole reply when it has no fence, is
the candidate function, exactly as the source's own harness reads a completion.

Every retained row is a standard-library API change, compiled with ``rustc --test`` at the release
the row targets, which is the command the release's evaluation ran. The reply is the candidate
function; identical ``use`` lines shared by the reference and its test program are collapsed so the
joined file compiles.
Reward 1 when compilation succeeds and every test passes; a compile error, a failing test, a
timeout or a non-zero exit scores 0. A missing toolchain, vendored project or configuration is a
harness defect and exits nonzero, never a zero.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CODE_BLOCK = re.compile(r"```(?:rust|rs)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
RUSTUP_HOME = Path("/root/.rustup")
DEFAULT_HOST = "x86_64-unknown-linux-gnu"
COMPILE_TIMEOUT = 900.0
RUN_TIMEOUT = 300.0
STD_EDITION = "2015"
"""``rustc`` without ``--edition`` compiles edition 2015, which is what the release's harness ran."""


class HarnessDefect(Exception):
    """The grader's own toolchain, vendored project or configuration is unusable."""


def candidate_code(answer_text: str) -> str:
    """The candidate's last fenced Rust block, or the whole reply when it carries no fence."""
    blocks = CODE_BLOCK.findall(answer_text)
    return (blocks[-1] if blocks else answer_text).strip() + "\n"


USE_LINE = re.compile(r"^\s*use\s[^;]*;\s*$")


def _collapse_repeated_imports(source: str) -> str:
    """Drop ``use`` lines that repeat an earlier identical one, which would not compile twice."""
    seen: set[str] = set()
    kept: list[str] = []
    for line in source.splitlines():
        if USE_LINE.match(line):
            key = " ".join(line.split())
            if key in seen:
                continue
            seen.add(key)
        kept.append(line)
    return "\n".join(kept)


def combined_source(code: str, test_program: str) -> str:
    """The candidate function and the row's test program, as the release's harness joins them.

    A test program that is not already a test module is wrapped in one that imports the function
    above it. Several released reference solutions repeat an identical ``use`` line, which does not
    compile, so repeats inside the reference are collapsed; the test program's own imports are kept
    because a module's imports are scoped to it.
    """
    if "#[cfg(test)]" not in test_program:
        test_program = "#[cfg(test)]\nmod tests {\n    use super::*;\n\n" + test_program + "\n}\n"
    return _collapse_repeated_imports(code.rstrip("\n")) + "\n\n" + test_program.strip("\n") + "\n"


def toolchain_binary(version: str, name: str) -> Path:
    """The installed toolchain's binary, or a harness defect when the image lacks the toolchain."""
    candidates = sorted(RUSTUP_HOME.glob(f"toolchains/{version}*/bin/{name}"))
    if not candidates:
        raise HarnessDefect(f"toolchain {version} does not provide {name}")
    return candidates[0]


def compile_and_test_stdlib(code: str, test_program: str, toolchain: str) -> tuple[bool, str]:
    """Compile the reply as a test binary at the pinned release and run its tests."""
    rustc = toolchain_binary(toolchain, "rustc")
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "candidate.rs"
        source.write_text(combined_source(code, test_program), encoding="utf-8")
        binary = Path(directory) / "candidate-tests"
        compiled = subprocess.run(
            (str(rustc), "--test", "--edition", STD_EDITION, "-o", str(binary), str(source)),
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=COMPILE_TIMEOUT,
            env=_toolchain_env(),
        )
        if compiled.returncode != 0:
            return False, f"compile error:\n{compiled.stderr[-4000:]}"
        tested = subprocess.run(
            (str(binary),),
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT,
            stdin=subprocess.DEVNULL,
            env=_toolchain_env(),
        )
        if tested.returncode != 0:
            return False, f"test failure:\n{(tested.stdout + tested.stderr)[-4000:]}"
        return True, ""


def _toolchain_env() -> dict[str, str]:
    return {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": "/root",
        "RUSTUP_HOME": str(RUSTUP_HOME),
    }


def grade_reply(config: dict, answer: str) -> int:
    """Return 1 when the reply compiles and passes the row's tests, and 0 on any candidate failure."""
    test_program = config.get("test_program")
    if not isinstance(test_program, str) or not test_program.strip():
        raise HarnessDefect("the configuration carries no test program")
    code = candidate_code(answer)
    if not code.strip():
        return 0
    toolchain = config.get("toolchain")
    if not isinstance(toolchain, str) or not toolchain:
        raise HarnessDefect("the row names no toolchain")
    try:
        passed, detail = compile_and_test_stdlib(code, test_program, toolchain)
    except subprocess.TimeoutExpired:
        print("the candidate timed out", file=sys.stderr)
        return 0
    if not passed:
        print(detail, file=sys.stderr)
    return 1 if passed else 0


def main(config_path: Path = Path("/tests/config.json"), answer_path: Path = Path("/app/answer.txt")) -> None:
    """Print the reward for a reply using the packaged row configuration."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    answer = answer_path.read_text(encoding="utf-8")
    config_path.unlink()
    stdout = os.dup(1)
    os.dup2(2, 1)  # Compiler and test output cannot corrupt the single reward line.
    try:
        reward = grade_reply(config, answer)
    finally:
        sys.stdout.flush()
        os.dup2(stdout, 1)
        os.close(stdout)
    print(reward)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
