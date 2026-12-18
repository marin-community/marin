# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import Grader, GraderMachine, NoGrader, ScriptGrader, StdoutReward
from verifyit.spec import ExactSpec, JudgeSpec, MathSpec, MathType, McqSpec, ScriptSpec

from taskforge.lowering import check_repair_preservation, requirements
from taskforge.policy import GRADER_BASE_IMAGE


def _script_grader(command: str = "echo 1") -> ScriptGrader:
    return ScriptGrader(
        argv=("sh", "-c", command),
        reward=StdoutReward(),
        placement=GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE)),
        timeout=5,
    )


def _check_grader_transition(original: Grader, revised: Grader) -> tuple[str, ...]:
    base = arithmetic_task()
    return check_repair_preservation(
        base.model_copy(update={"grader": original}),
        base.model_copy(update={"grader": revised}),
        min_prompt_token_overlap=0.35,
        max_prompt_length_ratio=2.5,
        max_prompt_length_slack=600,
    )


@pytest.mark.parametrize(
    ("original", "revised", "expected_substrings"),
    [
        pytest.param(
            verifyit_package(MathSpec(expected="12")).grader,
            _script_grader(),
            ("verifyit", "finish"),
            id="verifyit_to_script_rejected",
        ),
        pytest.param(
            verifyit_package(MathSpec(expected="12")).grader,
            verifyit_package(
                ScriptSpec(path="grade.py"),
                placement=GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE)),
            ).grader,
            ("verifyit", "finish"),
            id="verifyit_math_to_verifyit_script_rejected",
        ),
        pytest.param(
            verifyit_package(
                ScriptSpec(path="grade.py"),
                placement=GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE)),
            ).grader,
            verifyit_package(
                ScriptSpec(path="grade_v2.py"),
                placement=GraderMachine(environment=requirements(image=GRADER_BASE_IMAGE)),
            ).grader,
            (),
            id="verifyit_script_to_verifyit_script_allowed",
        ),
        pytest.param(
            verifyit_package(MathSpec(expected="12")).grader,
            NoGrader(reason="dropped grader"),
            ("verifyit", "finish"),
            id="verifyit_to_no_grader_rejected",
        ),
        pytest.param(
            verifyit_package(MathSpec(expected="12")).grader,
            verifyit_package(JudgeSpec(references=("12",), exact_gate=False)).grader,
            ("LLM judge",),
            id="verifyit_to_judge_rejected",
        ),
        pytest.param(
            verifyit_package(MathSpec(expected="12", math_type=MathType.SCALAR)).grader,
            verifyit_package(MathSpec(expected="12, 13", math_type=MathType.SET)).grader,
            (),
            id="verifyit_scalar_to_set_allowed",
        ),
        pytest.param(
            verifyit_package(MathSpec(expected="12", math_type=MathType.SCALAR)).grader,
            verifyit_package(MathSpec(expected="12, 13", math_type=MathType.LIST)).grader,
            (),
            id="verifyit_scalar_to_list_allowed",
        ),
        pytest.param(
            verifyit_package(MathSpec(expected="12")).grader,
            verifyit_package(McqSpec(expected="B")).grader,
            (),
            id="verifyit_math_to_mcq_allowed",
        ),
        pytest.param(
            verifyit_package(MathSpec(expected="12")).grader,
            verifyit_package(ExactSpec(expected=("twelve",))).grader,
            (),
            id="verifyit_math_to_exact_allowed",
        ),
        pytest.param(
            _script_grader("echo 1"),
            _script_grader("python3 -c 'print(1)'"),
            (),
            id="script_to_script_allowed",
        ),
        pytest.param(
            _script_grader("echo 1"),
            verifyit_package(MathSpec(expected="12")).grader,
            (),
            id="script_to_verifyit_allowed",
        ),
        pytest.param(
            verifyit_package(JudgeSpec(references=("12",), exact_gate=False)).grader,
            _script_grader("echo 1"),
            (),
            id="judge_verifyit_to_script_allowed",
        ),
    ],
)
def test_check_repair_preservation_grader_transitions(
    original: Grader, revised: Grader, expected_substrings: tuple[str, ...]
) -> None:
    findings = _check_grader_transition(original, revised)
    if not expected_substrings:
        assert findings == ()
        return
    assert findings
    for substring in expected_substrings:
        assert any(substring in finding for finding in findings), findings
