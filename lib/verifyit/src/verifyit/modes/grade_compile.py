# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode compile: compile a completion of a fixed scaffold with the image's toolchain.

The task supplies the scaffold's prologue and epilogue; the answer supplies the code that completes
it. A completion that restates the prologue is accepted, so a model may write the whole file or only
the hole. The reward is one when the toolchain compiles the assembled program. A compiler timeout,
truncated output or a toolchain that cannot compile the trusted probe is an infrastructure failure:
the grader is unavailable, not the answer wrong.
"""

import re
from pathlib import Path

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.modes.local_lean_sandbox import LocalLeanSandbox
from verifyit.spec import DEFAULT_WORKSPACE, CompileSpec

SUPPORTED_LANGUAGES = frozenset({"lean4"})
FENCE = re.compile(r"```(?:[A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
LEAN_HEALTH_PROBE = "import Mathlib\nexample : True := by trivial\n"
COMPILER_DIAGNOSTIC = re.compile(r"[^\n]+:\d+:\d+: error:")


def last_code_block(text: str) -> str:
    """The last fenced code block in ``text``, or the whole text when there is none."""
    matches = FENCE.findall(text)
    return matches[-1].strip() if matches else text.strip()


def scaffolded_program(spec: CompileSpec, completion: str) -> str:
    """The program the toolchain sees: prologue, completion, epilogue.

    A completion may write only the hole or the whole file: a restated prologue and a repeated
    epilogue are removed, so the program contains each scaffold piece once.
    """
    body = last_code_block(completion)
    prologue = spec.prologue.rstrip()
    if prologue:
        stripped = body.lstrip()
        if stripped.startswith(prologue):
            body = stripped[len(prologue) :].lstrip()
    epilogue = spec.epilogue.rstrip()
    if epilogue and body.rstrip().endswith(epilogue):
        body = body.rstrip()[: -len(epilogue)].rstrip()
    pieces = [piece for piece in (spec.prologue.rstrip(), body, epilogue) if piece]
    return "\n".join(pieces) + "\n"


def lean_compiler(spec: CompileSpec) -> LocalLeanSandbox:
    """The compile sandbox for the spec's (already validated) language."""
    return LocalLeanSandbox(user=65534)


def compiler_status(compiler: dict) -> str:
    """The toolchain's status, refusing a result the grader cannot interpret."""
    status = compiler.get("process_status")
    if status == "timeout":
        raise RuntimeError(f"compiler timed out: {compiler}")
    if status not in {"completed", "failed"}:
        raise RuntimeError(f"compiler returned an unknown status: {compiler}")
    if compiler.get("output_truncated"):
        raise RuntimeError(f"compiler output was truncated: {compiler}")
    if status == "failed" and not COMPILER_DIAGNOSTIC.search(
        str(compiler.get("stdout", "")) + "\n" + str(compiler.get("stderr", ""))
    ):
        raise RuntimeError(f"compiler failed without a diagnostic: {compiler}")
    return status


def validate_compile(spec: CompileSpec) -> None:
    empty_output_policy(spec)
    if spec.language not in SUPPORTED_LANGUAGES:
        raise InvalidTask(f"unsupported compile language {spec.language!r}")
    if not isinstance(spec.prologue, str) or not isinstance(spec.epilogue, str):
        raise InvalidTask("compile scaffold pieces must be text")
    if not isinstance(spec.timeout, int | float) or isinstance(spec.timeout, bool) or spec.timeout <= 0:
        raise InvalidTask("compile timeout must be positive")
    path = Path(spec.output)
    if not spec.output or (path.is_absolute() and not str(path).startswith(DEFAULT_WORKSPACE + "/")):
        raise InvalidTask("compile output must be the task's answer file")


def grade(spec: CompileSpec, _tests_dir: Path, workspace: Path) -> Reward:
    validate_compile(spec)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    sandbox = lean_compiler(spec)
    health = sandbox.execute(LEAN_HEALTH_PROBE, language=spec.language, timeout_seconds=spec.timeout)
    if health.get("process_status") != "completed" or health.get("output_truncated"):
        raise RuntimeError(f"the toolchain could not compile its trusted probe: {health}")
    program = scaffolded_program(spec, text)
    compiler = sandbox.execute(program, language=spec.language, timeout_seconds=spec.timeout)
    status = compiler_status(compiler)
    detail = {"process_status": status, "program": program, "compiler_output": compiler}
    if status == "completed":
        return scored(1.0, **detail)
    return scored(0.0, **detail)
