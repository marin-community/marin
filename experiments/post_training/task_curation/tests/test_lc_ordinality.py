# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The long-context ordinality declaration, its conversion and its exact-answer controls."""

import json

import pytest
from finestore.rl.curation import SourceUse
from finestore.rl.licenses import LicenseClass
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import (
    ConversationTrace,
    GradingAttempt,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.models import CheckStatus, Controls, ImportFailureKind, ImportRejection, IntendedUse
from taskcompendium.runtime.task_grading import grade_answer
from verifyit.spec import EmptyOutputPolicy, ExactSpec

from experiments.post_training.task_curation.datasets.lc_ordinality import sources as lc
from experiments.post_training.task_curation.datasets.lc_ordinality import tasks
from experiments.post_training.task_curation.datasets.lc_ordinality.overlap_filter import EXCLUSION_REASON
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

SYSTEM = "You read one long document and answer one question about it."
USER = "In the document, which item is 3rd in the list of approved wires?\nReply with the item only."
ROW = {
    "task_id": "lcord-train-00001-aaaa1111",
    "split": "train",
    "regime": "inserted",
    "format": "document",
    "task_type": "kth",
    "domain": "prose",
    "category": "approved_wire",
    "placement": "spread",
    "length_bucket": "8k",
    "prompt_tokens": 8100,
    "num_instances": 4,
    "num_distractors": 6,
    "target_ordinal": 3,
    "target_position_frac": 0.42,
    "messages_json": json.dumps(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
    ),
    "expected_json": json.dumps(["AWG-14"]),
    "ignore_case": True,
    "gold_answer": "AWG-14",
    "all_instance_answers_json": json.dumps(["AWG-10", "AWG-12", "AWG-14", "AWG-16"]),
    "distractor_answers_json": json.dumps(["NM-B", "THHN"]),
    "source_component": "cp_caselaw__32k",
    "source_doc_id": "doc-1",
}
EVAL_ROW = {**ROW, "task_id": "lcord-eval-00001-bbbb2222", "split": "eval"}
ORDERED_ROW = {
    **ROW,
    "task_id": "lcord-train-00002-cccc3333",
    "task_type": "ordered_list",
    "expected_json": json.dumps(["red", "green", "blue"]),
    "gold_answer": "red\ngreen\nblue",
    "ignore_case": False,
}


def _sources() -> dict[str, RlDataSource[CurationRecipe]]:
    return {source.info.id: source for source in lc.sources()}


def _task(data: dict) -> TaskSpec:
    source = _sources()[f"Marin:lc-ordinality/{data['split']}"]
    return converted_task(source.config, dict(data))


def _grade(task: TaskSpec, submission: str):
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=submission)))
    )
    return grade_answer(task, attempt)


@pytest.fixture(autouse=True)
def _no_pinned_overlap_exclusions(monkeypatch):
    """Conversion reads the pinned overlap report in region; these tests carry no dropped ids."""
    monkeypatch.setattr(tasks, "excluded_train_task_ids", lambda: frozenset())


def test_a_train_row_the_overlap_filter_drops_is_rejected_with_its_reason(monkeypatch):
    monkeypatch.setattr(tasks, "excluded_train_task_ids", lambda: frozenset({ROW["task_id"]}))
    source = _sources()["Marin:lc-ordinality/train"]

    rejection = convert_row(source.config, dict(ROW))

    assert isinstance(rejection, ImportRejection)
    assert rejection.kind is ImportFailureKind.SOURCE_DEFECT
    assert (rejection.reason, rejection.detail) == (EXCLUSION_REASON, ROW["task_id"])
    assert isinstance(_task(EVAL_ROW), TaskSpec)


def test_the_release_declares_a_training_and_a_held_out_population():
    sources = _sources()
    train = sources["Marin:lc-ordinality/train"]
    evaluation = sources["Marin:lc-ordinality/eval"]

    assert train.intended_use is SourceUse.TRAIN
    assert evaluation.intended_use is SourceUse.EVAL
    assert train.config.intended_use is IntendedUse.TRAIN
    assert evaluation.config.intended_use is IntendedUse.EVAL
    assert "eval" in evaluation.info.tags and "eval" not in train.info.tags
    assert train.config.source.sha256 != evaluation.config.source.sha256
    for source in (train, evaluation):
        assert source.declaration.status == "Available"
        assert source.info.data_restriction is DataRestriction.OPEN
        assert source.info.license_receipt.classification is LicenseClass.PERMISSIVE
        # The receipt marks model-generated outputs without naming a model, so admission waits
        # for the generating model's record even though the dataset evidence is permissive.
        with pytest.raises(ValueError, match="blocks ingest"):
            source.require_license()


def test_the_receipt_is_pinned_to_the_file_the_recipe_downloads():
    for source in lc.sources():
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (
            source.config.source.filename,
            source.config.source.sha256,
        )
        assert receipt.evidence[0].license_ids == ["openmdw-1.1"]


def test_conversion_keeps_the_rows_own_prompt_and_binds_its_spec():
    task = _task(ROW)
    assert task.id == ROW["task_id"]
    assert [event.role for event in task.context.events] == ["system", "user"]
    assert task.context.events[1].content == USER
    # The prompt asks for a boxed answer, so the reply is read as the final box.
    assert task.answer_format.kind == "boxed"
    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.placement is None

    spec = verifyit_spec(task.grader)
    assert isinstance(spec, ExactSpec)
    assert spec.expected == ("AWG-14",)
    assert spec.ignore_case is True
    assert spec.ignore_whitespace and spec.ordered and spec.strip_outer_whitespace
    assert not spec.substring
    assert spec.empty_output is EmptyOutputPolicy.ZERO

    assert task.tags == (
        "rlvr",
        "single-turn",
        "long-context",
        "ordinality",
        "regime:inserted",
        "task_type:kth",
        "domain:prose",
    )
    assert task.labels["split"] == "train"
    assert task.labels["length_bucket"] == "8k"
    assert "gold_answer" not in task.labels


def test_the_eval_population_is_tagged_for_evaluation():
    task = _task(EVAL_ROW)
    assert task.tags[0] == "eval"
    assert task.labels["split"] == "eval"


def test_each_split_rejects_the_other_splits_rows():
    train = _sources()["Marin:lc-ordinality/train"]
    evaluation = _sources()["Marin:lc-ordinality/eval"]

    def reject(source, data):
        result = convert_row(source.config, dict(data))
        assert isinstance(result, ImportRejection)
        return result.reason

    assert reject(train, EVAL_ROW) == "wrong_split"
    assert reject(evaluation, ROW) == "wrong_split"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"task_id": ""}, "missing_task_id"),
        ({"gold_answer": ""}, "missing_gold_answer"),
        ({"messages_json": "not json"}, "malformed_row"),
        ({"messages_json": json.dumps([])}, "malformed_row"),
        ({"messages_json": json.dumps([{"role": "tool", "content": "x"}])}, "malformed_row"),
        (
            {"messages_json": json.dumps([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])},
            "malformed_row",
        ),
        ({"expected_json": json.dumps([])}, "malformed_row"),
        ({"expected_json": json.dumps(["ok", ""])}, "malformed_row"),
    ],
)
def test_an_unusable_row_is_a_named_source_defect(overrides, reason):
    source = _sources()["Marin:lc-ordinality/train"]
    result = convert_row(source.config, {**ROW, **overrides})
    assert isinstance(result, ImportRejection)
    assert result.reason == reason


def test_the_golden_control_scores_one_and_the_empty_reply_scores_zero():
    task = _task(ROW)
    checks = {check.check: check for check in _controls(task, tasks.CONTROLS)}
    assert checks["golden"].status is CheckStatus.PASS

    empty = {check.check: check for check in _controls(task, Controls())}
    assert empty["empty"].status is CheckStatus.PASS


def _controls(task: TaskSpec, controls: Controls):
    return run_controls(task, controls=controls, machines=None).checks


def test_a_boxed_reply_scores_one_and_a_wrong_final_box_scores_zero():
    """Every prompt asks for ``\\boxed{...}``, so the grader reads the box rather than the message.

    A whole-message comparison scored every boxed reply zero, which made the source unlearnable; these
    are the cases the audit measured on the published rows.
    """
    task = _task(ROW)
    assert _grade(task, r"\boxed{AWG-14}").reward == 1.0
    assert _grade(task, r"The airport code is AWG-14.\n\n\boxed{AWG-14}").reward == 1.0
    assert _grade(task, r"The airport code is AWG-14.\n\n\boxed{AWG-12}").reward == 0.0
    assert _grade(task, r"\boxed{}").reward == 0.0
    assert _grade(task, r"\boxed{AWG-14").reward == 0.0


def test_the_spec_grades_the_rows_own_answers_and_rejects_other_ones():
    task = _task(ROW)
    assert _grade(task, "AWG-14").reward == 1.0
    assert _grade(task, "  awg-14  ").reward == 1.0
    assert _grade(task, "AWG-12").reward == 0.0
    assert _grade(task, "").reward == 0.0


def test_an_ordered_list_needs_every_entry_in_order_with_the_rows_case_policy():
    task = _task(ORDERED_ROW)
    assert _grade(task, "red\ngreen\nblue").reward == 1.0
    assert _grade(task, "red, green, blue").reward == 1.0
    assert _grade(task, "blue\ngreen\nred").reward == 0.0
    assert _grade(task, "Red\ngreen\nblue").reward == 0.0
