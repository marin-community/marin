# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from verifyit.grade import Status
from verifyit.grade import grade as dispatch
from verifyit.modes import grade_compile
from verifyit.modes.local_lean_sandbox import SandboxResponse
from verifyit.spec import CompileSpec, parse_spec, render_spec

SCAFFOLD = CompileSpec(language="lean4", prologue="import Mathlib\ntheorem t : True := ", epilogue="")


@pytest.mark.parametrize(
    ("answer", "program"),
    [
        ("```lean4\nby trivial\n```", "import Mathlib\ntheorem t : True :=\nby trivial\n"),
        ("by trivial", "import Mathlib\ntheorem t : True :=\nby trivial\n"),
        # A completion may restate the scaffold; the repeated prologue is removed.
        (
            "import Mathlib\ntheorem t : True := by trivial",
            "import Mathlib\ntheorem t : True :=\nby trivial\n",
        ),
        ("```lean4\nby\ntrivial\n```", "import Mathlib\ntheorem t : True :=\nby\ntrivial\n"),
    ],
)
def test_the_program_is_the_scaffold_around_the_completion(answer, program):
    assert grade_compile.scaffolded_program(SCAFFOLD, answer) == program


def test_the_epilogue_follows_the_completion_once():
    spec = CompileSpec(language="lean4", prologue="", epilogue="#check t")
    whole = "theorem t : True := by trivial\n#check t"
    assert grade_compile.scaffolded_program(spec, "theorem t : True := by trivial") == (
        "theorem t : True := by trivial\n#check t\n"
    )
    assert grade_compile.scaffolded_program(spec, whole) == "theorem t : True := by trivial\n#check t\n"


@pytest.mark.parametrize("language", ["python", "", None])
def test_an_unsupported_language_is_an_invalid_task(language, tmp_path):
    spec = CompileSpec(language=language)
    assert dispatch(spec, tmp_path, tmp_path).status == Status.INVALID_TASK


@pytest.mark.parametrize("timeout", [0, -1, True, "90"])
def test_a_nonpositive_timeout_is_an_invalid_task(timeout, tmp_path):
    spec = CompileSpec(language="lean4", timeout=timeout)
    assert dispatch(spec, tmp_path, tmp_path).status == Status.INVALID_TASK


@pytest.mark.parametrize(
    "compiler",
    [
        SandboxResponse(process_status="timeout", stdout="", stderr="", output_truncated=False),
        SandboxResponse(process_status="completed", stdout="", stderr="", output_truncated=True),
        SandboxResponse(process_status="failed", stdout="oops", stderr="", output_truncated=False),
        SandboxResponse(process_status="weird", stdout="", stderr="", output_truncated=False),
    ],
)
def test_an_unusable_compiler_result_is_an_infrastructure_failure(compiler):
    with pytest.raises(RuntimeError):
        grade_compile.compiler_status(compiler)


def test_a_compiler_diagnostic_is_a_zero_not_an_infrastructure_failure():
    compiler = SandboxResponse(
        process_status="failed",
        stdout="/lean4/my_project/scratch/a.lean:1:2: error: bad\n",
        stderr="",
        output_truncated=False,
    )
    assert grade_compile.compiler_status(compiler) == "failed"


def test_compile_spec_round_trips():
    assert parse_spec(render_spec(SCAFFOLD)) == SCAFFOLD


@pytest.mark.skipif(not Path("/lean4/my_project").is_dir(), reason="the Lean toolchain image is not available")
def test_a_proof_is_compiled(tmp_path):
    workspace = tmp_path / "app"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("```lean4\nby trivial\n```")
    verdict = grade_compile.grade(SCAFFOLD, tmp_path, workspace)
    assert (verdict.reward, verdict.status) == (1.0, Status.SCORED)
