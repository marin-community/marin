# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from verifyit.grade import InvalidTask, Status
from verifyit.modes import grade_compile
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


def test_the_epilogue_follows_the_completion():
    spec = CompileSpec(language="lean4", prologue="", epilogue="#check t")
    assert grade_compile.scaffolded_program(spec, "theorem t : True := by trivial") == (
        "theorem t : True := by trivial\n#check t\n"
    )


@pytest.mark.parametrize("language", ["python", "", None])
def test_an_unsupported_language_is_a_task_defect(language):
    with pytest.raises(InvalidTask):
        grade_compile.validate_compile(CompileSpec(language=language))


@pytest.mark.parametrize("timeout", [0, -1, True, "90"])
def test_a_nonpositive_timeout_is_a_task_defect(timeout):
    with pytest.raises(InvalidTask):
        grade_compile.validate_compile(CompileSpec(language="lean4", timeout=timeout))


@pytest.mark.parametrize(
    ("compiler", "error"),
    [
        ({"process_status": "timeout"}, "timed out"),
        ({"process_status": "completed", "output_truncated": True}, "truncated"),
        ({"process_status": "failed", "stdout": "oops", "stderr": ""}, "without a diagnostic"),
        ({"process_status": "weird"}, "unknown status"),
    ],
)
def test_an_unusable_compiler_result_is_an_infrastructure_failure(compiler, error):
    with pytest.raises(RuntimeError, match=error):
        grade_compile.compiler_status(compiler)


def test_a_compiler_diagnostic_is_a_zero_not_an_infrastructure_failure():
    compiler = {"process_status": "failed", "stdout": "/lean4/my_project/scratch/a.lean:1:2: error: bad\n"}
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
