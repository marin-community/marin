# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode compile: compile a completion of a fixed scaffold with the image's toolchain.

The task supplies the scaffold's prologue and epilogue; the answer supplies the code that completes
it. A completion that restates the prologue is accepted, so a model may write the whole file or only
the hole. The reward is one when the toolchain compiles the assembled program as a proof: Lean
reports ``sorry`` (and its ``admit`` alias) only as a warning, so a completed result that mentions it
scores zero, and a completion that declares its own axiom scores zero. A compiler timeout, a
truncated *compiled* result or a toolchain that cannot compile the trusted probe is an infrastructure
failure: the grader is unavailable, not the answer wrong. A failed result is scored from its
diagnostic even when the compiler output was cut.
"""

import math
import re
from pathlib import Path, PurePosixPath

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.modes.local_lean_sandbox import LocalLeanSandbox, SandboxResponse
from verifyit.spec import DEFAULT_WORKSPACE, CompileSpec

SUPPORTED_LANGUAGES = frozenset({"lean4"})
FENCE = re.compile(r"```(?:[A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
LEAN_HEALTH_PROBE = "import Mathlib\nexample : True := by trivial\n"
COMPILER_DIAGNOSTIC = re.compile(r"[^\n]+:\d+:\d+: error:")
MAX_COMPILER_OUTPUT_CHARACTERS = 65536
"""Lean diagnostics carry the proof path and the goal state, which runs long on Mathlib statements;
the compiler's streams are cut here and not at the sandbox's display default."""
SORRY_OCCURRENCE = re.compile(r"\bsorry\b")
ADMITTED_AXIOM = re.compile(r"(?m)^[ \t]*(?:private[ \t]+|protected[ \t]+)?(?:axiom|constant)[ \t]")
"""A completion may not declare an axiom: Lean accepts it silently, so a proof of a false statement
would compile."""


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


def compiler_status(compiler: SandboxResponse) -> str:
    """The toolchain's status, refusing a result the grader cannot interpret.

    A compiled reply is only ``completed`` when its warnings prove it: ``sorry`` (and its ``admit``
    alias) is a warning, so a completed result whose output mentions it is a proof of nothing. A
    failed result is scored from its diagnostic even when the output was cut; only a truncated
    *completed* result, whose cut could hide that warning, is an infrastructure failure.
    """
    status = compiler["process_status"]
    if status == "timeout":
        raise RuntimeError(f"compiler timed out: {compiler}")
    if status not in {"completed", "failed"}:
        raise RuntimeError(f"compiler returned an unknown status: {compiler}")
    output = compiler["stdout"] + "\n" + compiler["stderr"]
    if compiler["output_truncated"] and status == "completed":
        raise RuntimeError(f"compiler output was truncated: {compiler}")
    if status == "completed":
        return "has_sorry" if SORRY_OCCURRENCE.search(output) else status
    if not COMPILER_DIAGNOSTIC.search(output):
        raise RuntimeError(f"compiler failed without a diagnostic: {compiler}")
    return status


def validate_compile(spec: CompileSpec) -> None:
    empty_output_policy(spec)
    if spec.language not in SUPPORTED_LANGUAGES:
        raise InvalidTask(f"unsupported compile language {spec.language!r}")
    if not isinstance(spec.prologue, str) or not isinstance(spec.epilogue, str):
        raise InvalidTask("compile scaffold pieces must be text")
    if (
        not isinstance(spec.timeout, int | float)
        or isinstance(spec.timeout, bool)
        or not math.isfinite(spec.timeout)
        or spec.timeout <= 0
    ):
        raise InvalidTask("compile timeout must be positive")
    output = PurePosixPath(spec.output) if isinstance(spec.output, str) else None
    workspace = PurePosixPath(DEFAULT_WORKSPACE).parts
    if output is None or not spec.output or ".." in output.parts or output.parts[: len(workspace)] != workspace:
        raise InvalidTask("compile output must be the task's answer file")


def grade(spec: CompileSpec, _tests_dir: Path, workspace: Path) -> Reward:
    validate_compile(spec)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    sandbox = lean_compiler(spec)
    health = sandbox.execute(
        LEAN_HEALTH_PROBE,
        language=spec.language,
        timeout_seconds=spec.timeout,
        max_output_characters=MAX_COMPILER_OUTPUT_CHARACTERS,
    )
    if health["process_status"] != "completed" or health["output_truncated"]:
        raise RuntimeError(f"the toolchain could not compile its trusted probe: {health}")
    if ADMITTED_AXIOM.search(last_code_block(text)):
        return scored(0.0, reason="axiom")
    program = scaffolded_program(spec, text)
    compiler = sandbox.execute(
        program,
        language=spec.language,
        timeout_seconds=spec.timeout,
        max_output_characters=MAX_COMPILER_OUTPUT_CHARACTERS,
    )
    status = compiler_status(compiler)
    detail = {"process_status": status, "program": program, "compiler_output": compiler}
    if status == "completed":
        return scored(1.0, **detail)
    return scored(0.0, **detail)
