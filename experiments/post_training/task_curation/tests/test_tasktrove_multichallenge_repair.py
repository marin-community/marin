# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the MultiChallenge checklist repair and its ingestion-time application."""

import json
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest
from taskcompendium.models import verifyit_spec
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets.tasktrove.multichallenge import (
    sources as multichallenge_sources,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.repair import (
    CriterionFinding,
    CriterionVerdict,
    RepairAction,
    RepairPattern,
    TaskClassification,
    TaskRepair,
    apply_repair,
    decide_repair,
    parse_classification,
    required_criteria,
    unclassified,
)
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task, tasktrove_row

FIXTURES = Path(__file__).parent / "fixtures"
ADVANCED_REQUIREMENT = "Does the response include exactly eight numbered preparation steps?"


def advanced_files() -> dict[str, bytes]:
    with tarfile.open(FIXTURES / "multichallenge.tar.gz") as archive:
        return {
            member.name.removeprefix("./"): archive.extractfile(member).read() for member in archive if member.isfile()
        }


def classification(*verdicts: CriterionVerdict, missing_history: str | None = None) -> TaskClassification:
    return TaskClassification(
        missing_history_reason=missing_history,
        findings=tuple(
            CriterionFinding(index=index, verdict=verdict, reason="" if verdict is CriterionVerdict.OK else "reason")
            for index, verdict in enumerate(verdicts)
        ),
    )


def vanilla_row(requirement: str, conversation: str) -> dict:
    """A vanilla-v3 archive: the transcript and requirement live in verifier_data.json only."""
    instruction = (
        "You are the assistant in the multi-turn conversation below.\n"
        "  - Write ONLY your assistant response to `/app/response.txt`.\n\n---\n\n" + conversation
    )
    content = (
        f"Given the following conversation:\n\n{conversation}\n\n"
        f"Does the model's final response satisfy this criterion?\n\nCriterion: {requirement}\n\nExpected answer: YES"
    )
    judge_toml = (
        '[judge]\njudge = "openai/gpt-4o-mini"\nmode = "individual"\ntimeout = 300\n\n'
        '[[criterion]]\nname = "criterion_0000"\n'
        f'description = "Judge the candidate response.\\n\\nConversation or instruction:\\n{conversation}\\n\\n'
        f'{requirement}\\n\\nExpected answer: YES"\n'
    )
    return tasktrove_row(
        {
            "instruction.md": instruction.encode(),
            "tests/judge.toml": judge_toml.encode(),
            "tests/verifier_data.json": (
                json.dumps(
                    {"criteria": [{"content": content, "pass_criteria": "YES", "uid": "u0"}], "instruction": "x"}
                ).encode()
            ),
        }
    )


VANILLA_CONVERSATION = (
    "[USER]: Please remember my sister is called Ava.\n\n"
    "[ASSISTANT]: Noted, Ava is your sister.\n\n"
    "[USER]: What is my sister called?"
)
VANILLA_REQUIREMENT = "Does the response use the name Ava?"


def recipe(config: str, repairs: dict[str, TaskRepair] | None = None):
    return replace(multichallenge_sources.sources()[0].config, convert=multichallenge_sources.converter(config, repairs))


def test_parse_classification_requires_every_criterion_once():
    reply = json.dumps(
        {
            "missing_history": {"flag": False, "reason": ""},
            "criteria": [
                {"index": 0, "verdict": "ok", "reason": ""},
                {"index": 1, "verdict": "contradicts_user", "reason": "final turn forbids it"},
            ],
        }
    )
    parsed = parse_classification(reply, 2)
    assert [finding.verdict for finding in parsed.findings] == [
        CriterionVerdict.OK,
        CriterionVerdict.CONTRADICTS_USER,
    ]
    with pytest.raises(ValueError, match="must hold 3"):
        parse_classification(reply, 3)


@pytest.mark.parametrize(
    "entry",
    [
        {"index": 2, "verdict": "ok", "reason": ""},
        {"index": 1, "verdict": "bogus", "reason": ""},
    ],
)
def test_parse_classification_refuses_an_incomplete_or_unexplained_reply(entry):
    reply = json.dumps({"missing_history": {"flag": False, "reason": ""}, "criteria": [entry]})
    with pytest.raises(ValueError):
        parse_classification(reply, 2)


def test_parse_classification_refuses_missing_history_without_a_reason():
    reply = json.dumps(
        {
            "missing_history": {"flag": True, "reason": ""},
            "criteria": [
                {"index": 0, "verdict": "ok", "reason": ""},
                {"index": 1, "verdict": "ok", "reason": ""},
            ],
        }
    )
    with pytest.raises(ValueError, match="without a reason"):
        parse_classification(reply, 2)


def test_a_contradicted_criterion_is_dropped_and_the_rest_kept():
    criteria = ("keep one", "contradicts", "keep two", "keep three")
    decision = decide_repair(
        "task",
        criteria,
        classification(
            *(CriterionVerdict.OK, CriterionVerdict.CONTRADICTS_USER, CriterionVerdict.OK, CriterionVerdict.OK)
        ),
    )
    assert decision is not None
    assert (decision.pattern, decision.action) == (RepairPattern.RUBRIC_CONTRADICTS_USER, RepairAction.DROP_CRITERIA)
    assert decision.after == ("keep one", "keep two", "keep three")
    assert apply_repair(criteria, decision) == decision.after


def test_dropping_below_the_page_floor_discards_the_task():
    criteria = ("contradicts", "also contradicts", "keep")
    decision = decide_repair(
        "task",
        criteria,
        classification(CriterionVerdict.CONTRADICTS_USER, CriterionVerdict.WRONG_OR_AMBIGUOUS, CriterionVerdict.OK),
    )
    assert decision is not None
    assert decision.action is RepairAction.DISCARD_TOO_FEW_CRITERIA
    assert apply_repair(criteria, decision) is None


def test_a_single_criterion_source_keeps_an_ok_criterion_and_drops_a_flagged_one():
    assert decide_repair("task", ("only",), classification(CriterionVerdict.OK)) is None
    decision = decide_repair("task", ("only",), classification(CriterionVerdict.CONTRADICTS_USER))
    assert decision is not None
    assert decision.action is RepairAction.DISCARD_TOO_FEW_CRITERIA
    assert required_criteria(4) == 2


def test_missing_history_discards_the_task_and_records_the_reason():
    decision = decide_repair(
        "task", ("a", "b"), classification(CriterionVerdict.OK, CriterionVerdict.OK, missing_history="no first turn")
    )
    assert decision is not None
    assert decision.action is RepairAction.DISCARD_MISSING_HISTORY
    assert decision.discarded
    assert decision.reason == "no first turn"
    assert apply_repair(("a", "b"), decision) is None


def test_unclassified_tasks_are_left_unchanged():
    decision = decide_repair("task", ("a", "b"), unclassified("task", "transport timeout"))
    assert decision is None
    assert apply_repair(("a", "b"), decision) == ("a", "b")


def test_a_repair_round_trips_through_its_receipt_document():
    decision = decide_repair(
        "task",
        ("keep one", "bad", "keep two"),
        classification(CriterionVerdict.OK, CriterionVerdict.WRONG_OR_AMBIGUOUS, CriterionVerdict.OK),
    )
    assert decision is not None
    assert TaskRepair.from_document(decision.document()) == decision


def test_the_advanced_converter_applies_a_dropped_criterion():
    data = tasktrove_row(advanced_files())
    recipe_unrepaired = recipe(multichallenge_sources.CONFIG)
    task = converted_task(recipe_unrepaired, data)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert ADVANCED_REQUIREMENT in spec.criteria
    decision = TaskRepair(
        path="fixture-task",
        pattern=RepairPattern.RUBRIC_CONTRADICTS_USER,
        action=RepairAction.DROP_CRITERIA,
        before=spec.criteria,
        after=tuple(text for text in spec.criteria if text != ADVANCED_REQUIREMENT),
        findings=(),
        reason="final turn forbids it",
    )
    repaired = recipe(multichallenge_sources.CONFIG, {"fixture-task": decision})
    repaired_task = converted_task(repaired, data)
    repaired_spec = verifyit_spec(repaired_task.grader)
    assert repaired_spec.criteria == decision.after
    assert "repaired" in repaired_task.tags


def test_the_advanced_converter_rejects_a_discarded_task():
    data = tasktrove_row(advanced_files())
    decision = TaskRepair(
        path="fixture-task",
        pattern=RepairPattern.MISSING_HISTORY,
        action=RepairAction.DISCARD_MISSING_HISTORY,
        before=(),
        after=(),
        findings=(),
        reason="asks for a first turn that is absent",
    )
    rejection = convert_row(recipe(multichallenge_sources.CONFIG, {"fixture-task": decision}), data)
    assert isinstance(rejection, ImportRejection)
    assert rejection.kind is ImportFailureKind.SOURCE_DEFECT
    assert rejection.reason == "discard_missing_history"


def test_the_vanilla_converter_reads_the_transcript_and_requirement_from_verifier_data():
    task = converted_task(
        recipe(multichallenge_sources.VANILLA_CONFIG), vanilla_row(VANILLA_REQUIREMENT, VANILLA_CONVERSATION)
    )
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.criteria == (VANILLA_REQUIREMENT,)
    assert spec.context == multichallenge_sources.CONTEXT_FILE
    assert "vanilla" in task.tags
    assert "Ava" in task.context.events[0].content


def test_the_vanilla_converter_discards_its_only_criterion_when_flagged():
    data = vanilla_row(VANILLA_REQUIREMENT, VANILLA_CONVERSATION)
    decision = TaskRepair(
        path="fixture-task",
        pattern=RepairPattern.RUBRIC_CONTRADICTS_USER,
        action=RepairAction.DISCARD_TOO_FEW_CRITERIA,
        before=(VANILLA_REQUIREMENT,),
        after=(),
        findings=(),
        reason="the final turn overrides it",
    )
    rejection = convert_row(recipe(multichallenge_sources.VANILLA_CONFIG, {"fixture-task": decision}), data)
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "discard_too_few_criteria"
