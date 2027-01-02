# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.models import Source, TaskSpec, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from verifyit.spec import RUBRIC_REFERENCE, JudgeSpec

from experiments.post_training.task_curation.datasets import physics_eval
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

PROBLEM = "A charge of 6.15 mC is placed at each corner of a square 0.100 m on a side."
ANSWERS = ["The force magnitude is 5.8e4 N.", "Each charge is pushed outward along the diagonal."]


def _row(problem: object = PROBLEM, answers: object = ANSWERS) -> RawRow:
    return RawRow(
        "IUTVanguard_physicseval:1",
        Source(dataset="fixture", revision="pin", row="train.json:0", importer_revision="1"),
        {
            "Problem_ID": "p-1",
            "problem": problem,
            "simplified_problem_statement": "Find the force on each charge.",
            "category": "Electromagnetism",
            "soft_labels": ["Coulomb force"],
            "elaborated_solution_steps": "Worked solution steps.",
            "alternative_solutions": [],
            "problem_difficulty": 5,
            "final_answers_in_brief": answers,
            "steps": 3,
            "source": "University Physics",
        },
    )


def test_conversion_judges_the_reply_against_the_brief_answers() -> None:
    task = physics_eval.convert(_row(), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == PROBLEM
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.rubric == RUBRIC_REFERENCE
    assert spec.question == PROBLEM
    assert spec.references == tuple(ANSWERS)
    assert spec.exact_gate is False
    assert spec.max_completion_tokens == physics_eval.REFERENCE_JUDGE_COMPLETION_TOKENS
    assert task.labels == {"source_id": physics_eval.SOURCE_ID, "Problem_ID": "p-1"}
    assert task.tags == ("train", "science", "physics", "judge")


def test_golden_control_submits_the_rows_first_brief_answer() -> None:
    task = physics_eval.convert(_row(), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    submission = physics_eval.CONTROLS.golden(task)
    assert submission is not None
    assert submission.event.content == ANSWERS[0]


def test_missing_problem_or_answers_is_a_source_defect() -> None:
    problem = physics_eval.convert(_row(problem="  "), ConversionContext({}, None))
    answers = physics_eval.convert(_row(answers=[]), ConversionContext({}, None))

    assert isinstance(problem, ImportRejection) and problem.reason == "missing_problem"
    assert isinstance(answers, ImportRejection) and answers.reason == "missing_reference"


def test_license_receipt_is_the_cards_cc_by_sa() -> None:
    receipt = physics_eval.license_receipt()

    assert receipt.classification is LicenseClass.PERMISSIVE
    check = check_license(receipt)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
    [evidence] = receipt.evidence
    assert evidence.license_ids == ["cc-by-sa-4.0"]
    assert evidence.quoted_lines == ["license: cc-by-sa-4.0"]


def test_source_is_declared_runnable_pinned_and_reads_only_the_train_split() -> None:
    declared = all_sources()
    [source] = physics_eval.sources()

    assert declared[source.info.id].config == source.config
    assert source.name in runnable_sources()
    dataset = source.dataset
    assert dataset is not None
    assert (dataset.name, dataset.revision) == (physics_eval.REPO, physics_eval.REVISION)
    assert source.config.source.files == (physics_eval.TRAIN_FILE,)
    assert physics_eval.TEST_FILE not in source.config.source.files
    source.require_license()
