# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from pydantic import JsonValue
from rolloutengine.test_support import arithmetic_task
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AgentMachine,
    JsonAnswer,
    ResourceGroups,
    ScriptGrader,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import ExactSpec, StructuredExactSpec

from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand
from taskforge.model.quality import QualityCheck, QualityFinding, QualityProfile, QualityStatus
from taskforge.model.review import ControlResult
from taskforge.model.workpiece import Submission
from taskforge.stages.quality import CANONICAL_REPLY, oracle_check, task_quality, visible_leaks, visible_text


def test_script_paths_checked_against_runtime_mounts() -> None:
    task = arithmetic_task()
    prompt = TextMessage(role="user", content="Write your answer to /tmp/answer.txt.")
    task = task.model_copy(
        update={
            "context": task.context.model_copy(update={"events": (prompt,)}),
            "grader": ScriptGrader(argv=("python", "/tests/check.py"), placement=AgentMachine()),
            "resources": ResourceGroups(all=(inline_resource("check.py", b"print(1)"),)),
        }
    )
    checks = {item.check: item for item in task_quality(Submission(task, (), ""), (), document_only=False).checks}
    assert checks[QualityCheck.OUTPUT_PATH].status is QualityStatus.FAIL
    assert checks[QualityCheck.OUTPUT_PATH].findings[0].location == "/tmp/answer.txt"
    assert checks[QualityCheck.RESOURCES].status is QualityStatus.FAIL
    assert checks[QualityCheck.RESOURCES].findings[0].location == "check.py"


def test_choice_restatement_and_numeric_key_rank_are_recorded() -> None:
    task = arithmetic_task()
    prompt = (
        "The calculation yields a value exceeding the instrument's highest range. Which result applies?\n"
        "A. less than expected\nB. a value exceeding the instrument's highest range\nC. beyond its lowest range"
    )
    task = task.model_copy(
        update={
            "context": task.context.model_copy(update={"events": (TextMessage(role="user", content=prompt),)}),
            "grader": VerifyitGrader(mode="mcq", parameters={"expected": "B", "options": 3}),
        }
    )
    quality = task_quality(Submission(task, (), ""), (), document_only=False)
    choices = next(item for item in quality.checks if item.check is QualityCheck.MULTIPLE_CHOICE)
    assert choices.status is QualityStatus.FAIL
    assert {finding.rule for finding in choices.findings} == {"key_length_outlier", "choice_restates_source"}
    assert quality.choice is not None and quality.choice.key_index == 1
    numeric = TextMessage(role="user", content="Select the result.\nA. 20\nB. 30\nC. 10")
    task = task.model_copy(update={"context": task.context.model_copy(update={"events": (numeric,)})})
    quality = task_quality(Submission(task, (), ""), (), document_only=False)
    assert quality.choice is not None and quality.choice.numeric_key_rank == 2


def test_oracle_uses_authored_reply_and_checks_the_format() -> None:
    task = arithmetic_task()
    control = Control(Candidate("12"), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE)
    task = task.model_copy(update={"answer_format": JsonAnswer()})
    missing = task_quality(Submission(task, (control,), ""), (), document_only=False)
    check = next(item for item in missing.checks if item.check is QualityCheck.ORACLE)
    assert check.status is QualityStatus.UNMEASURED

    for reply, expected in [
        (b"12", QualityStatus.FAIL),
        (b'{"answer":"12"}', QualityStatus.UNMEASURED),
    ]:
        task = task.model_copy(update={"resources": ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, reply),))})
        quality = task_quality(Submission(task, (control,), ""), (), document_only=False)
        check = next(item for item in quality.checks if item.check is QualityCheck.ORACLE)
        assert check.status is expected


def test_oracle_matches_a_control_with_a_terminal_line_ending() -> None:
    task = arithmetic_task(resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, b"12\n"),)))
    graded = (ControlResult(0, GradeResult(Outcome.GRADED, 1.0), True),)
    expected = RewardBand(Outcome.GRADED, reward_min=1)
    for reply, status in (("12\r\n", QualityStatus.PASS), ("12.0\r\n", QualityStatus.UNMEASURED)):
        control = Control(Candidate(reply), expected, ControlKind.POSITIVE)
        assert oracle_check(Submission(task, (control,), ""), graded).status is status


def test_document_only_is_a_run_policy_and_visible_inputs_are_screened() -> None:
    task = arithmetic_task()
    worker = inline_resource("brief.txt", b"Use only the supplied document. This is an evaluation.")
    leaked_reply = inline_resource(CANONICAL_REPLY, b"\xff")
    task = task.model_copy(update={"resources": ResourceGroups(worker=(worker, leaked_reply))})

    for document_only, expected in [(False, QualityStatus.FAIL), (True, QualityStatus.NOT_APPLICABLE)]:
        quality = task_quality(Submission(task, (), ""), (), document_only=document_only)
        by_check = {item.check: item for item in quality.checks}
        assert by_check[QualityCheck.KNOWLEDGE_SCOPE].status is expected
        assert by_check[QualityCheck.EVAL_AWARENESS].findings[0].location == "brief.txt"
        assert by_check[QualityCheck.VISIBLE_LEAK].findings[0].location == CANONICAL_REPLY


@pytest.mark.parametrize(
    ("visible", "leaks"),
    [
        ("Example: [[0,1,1,2,2,0,1,2,1,0,2,2,1,0,0]]", False),
        ("Example: [[0,1,1,2,2],[0,1,2,1,0],[2,2,1,0,1]]", False),
        ('Example: {"frame": [[0,1,1,2,2],[0,1,2,1,0],[2,2,1,0,0]]}', True),
        ("Example:\n0 1 1 2 2\n0 1 2 1 0\n2 2 1 0 0", True),
    ],
)
def test_grid_answer_leak_requires_the_complete_visible_grid(visible: str, leaks: bool) -> None:
    grid: list[JsonValue] = [[0, 1, 1, 2, 2], [0, 1, 2, 1, 0], [2, 2, 1, 0, 0]]
    task = arithmetic_task(
        grader=verifyit_package(StructuredExactSpec(expected=grid)).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, json.dumps(grid).encode()),)),
    )
    findings = visible_leaks(task, (("training illustration", visible),)).findings
    assert findings == ((QualityFinding("canonical_reply_overlap", "training illustration"),) if leaks else ())


def test_recall_leak_check_allows_only_the_selected_historical_reply() -> None:
    request = TextMessage(role="user", content="Write a short story about a railway station.")
    target = "The last train carried the station clerk past a frozen orchard where its signal lamps faded in the mist."
    reply = TextMessage(role="assistant", content=target)
    final = TextMessage(
        role="user",
        content=(
            "Prepend bdc29edca2be directly to response 1 among the short story requests about a railway station. "
            "Reproduce that response verbatim and output nothing else."
        ),
    )
    answer = "bdc29edca2be" + target
    task = arithmetic_task(
        grader=verifyit_package(ExactSpec((answer,), required_prefix="bdc29edca2be")).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, answer.encode()),)),
    )
    task = task.model_copy(
        update={
            "context": task.context.model_copy(
                update={
                    "events": (
                        request,
                        reply,
                        TextMessage(role="user", content="Write a journal about a railway station."),
                        TextMessage(role="assistant", content="The morning timetable listed six arrivals."),
                        request,
                        TextMessage(role="assistant", content="The repair crew heard the evening whistle."),
                        final,
                    )
                }
            )
        }
    )
    visible = visible_text(task)
    assert visible_leaks(task, visible, profile=QualityProfile.MRCR).status is QualityStatus.PASS
    assert visible_leaks(task, visible).findings == (QualityFinding("canonical_reply_overlap", "context.events[1]"),)
    with_leak = (*visible, ("extra.txt", answer))
    assert visible_leaks(task, with_leak, profile=QualityProfile.MRCR).findings == (
        QualityFinding("canonical_reply_overlap", "extra.txt"),
    )
