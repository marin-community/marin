# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.models import Source, TaskSpec, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec

from experiments.post_training.task_curation.datasets import fineproofs_rl
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

PROBLEM = "Let $n$ be a positive integer. Prove that $n^2$ is a perfect square."
RUBRIC_TEXT = "Checkpoints (7 pts total)\n\n*   **Construction (3 pts)**\n    *   Write $n^2$.\n*   **Total (max 7)**"


def _row(problem: object = PROBLEM, rubrics: object = RUBRIC_TEXT, source: object = "aops") -> RawRow:
    return RawRow(
        "lm-provers_fineproofs:1",
        Source(dataset="fixture", revision="pin", row="data/train:0", importer_revision="1"),
        {
            "problem": problem,
            "source": source,
            "rubrics": rubrics,
            "scores": [0, 7],
            "rewards": [0.0, 1.0],
            "num_rewards": 2,
            "reward_mean": 0.5,
            "reward_std": 0.5,
        },
    )


def test_conversion_binds_the_problem_prompt_and_per_row_rubric_judge() -> None:
    task = fineproofs_rl.convert(_row(), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert PROBLEM in task.context.events[0].content
    assert RUBRIC_TEXT not in task.context.events[0].content
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.rubric == RUBRIC_CHECKLIST
    assert spec.criteria == (fineproofs_rl.FULL_CREDIT_CRITERION,)
    assert PROBLEM in spec.question and RUBRIC_TEXT in spec.question
    assert spec.max_completion_tokens == fineproofs_rl.JUDGE_MAX_COMPLETION_TOKENS
    assert spec.incomplete_retry_tokens == fineproofs_rl.JUDGE_INCOMPLETE_RETRY_TOKENS
    assert task.labels == {"source_id": fineproofs_rl.SOURCE_ID, "source": "aops"}
    assert task.tags == ("train", "math", "proof", "judge", "checklist")


def test_missing_problem_or_rubric_is_a_source_defect() -> None:
    problem = fineproofs_rl.convert(_row(problem="   "), ConversionContext({}, None))
    rubrics = fineproofs_rl.convert(_row(rubrics=""), ConversionContext({}, None))

    assert isinstance(problem, ImportRejection) and problem.reason == "missing_problem"
    assert isinstance(rubrics, ImportRejection) and rubrics.reason == "missing_rubric"


def test_license_receipt_quotes_the_readme_body_and_records_model_outputs() -> None:
    receipt = fineproofs_rl.license_receipt()

    assert receipt.classification is LicenseClass.PERMISSIVE
    check = check_license(receipt)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
    assert receipt.model_generated_outputs is True
    [evidence] = receipt.evidence
    assert evidence.url == fineproofs_rl.README_URL
    assert evidence.sha256 == fineproofs_rl.README_SHA256
    assert evidence.license_ids == ["apache-2.0"]
    assert "Apache 2.0" in evidence.quoted_lines[0]


def test_source_is_declared_runnable_judge_graded_without_controls() -> None:
    declared = all_sources()
    [source] = fineproofs_rl.sources()

    assert declared[source.info.id].config == source.config
    assert source.name in runnable_sources()
    assert source.config.controls is None
    dataset = source.dataset
    assert dataset is not None
    assert (dataset.name, dataset.revision) == (fineproofs_rl.REPO, fineproofs_rl.REVISION)
    assert source.config.source.files == (fineproofs_rl.PARQUET_FILE,)
    source.require_license()
