# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from finestore.rl.licenses import LicenseCheckRule, check_license
from taskcompendium.models import Source, TaskSpec, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.pipeline.sources import row_locator
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets import nemotron_math_proofs
from experiments.post_training.task_curation.datasets.nemotron_math_proofs import (
    CONCISE_PROOF_INSTRUCTION,
    DUPLICATE_KEPT_LOCATORS,
    JUDGE_INCOMPLETE_RETRY_TOKENS,
    JUDGE_MAX_COMPLETION_TOKENS,
    PROOF_CRITERION,
    ROWS,
    ProblemDefect,
    convert,
    extract_math_proof_problem,
    repair_math_proof_row,
    repair_math_proof_task,
)
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

PROOF_STATEMENT = "Prove that for positive $a,b,c$, $a/b+b/c+c/a\\ge 3$."
"""A statement the drop lists never name, so only the row locator decides a rejection."""


def test_repaired_prompt_and_grader_keep_the_whole_problem() -> None:
    prefix = "Your final solution should be exceptionally comprehensive.\n" * 80
    problem = "Let $ABC$ be a triangle with circumcenter $O$. Prove that $OM$ is tangent to $\\omega$."
    prompt, grader = repair_math_proof_task(f"{prefix}\n## Problem\n{problem}")

    assert prompt == f"{CONCISE_PROOF_INSTRUCTION}\n\n## Problem\n{problem}"
    spec = verifyit_spec(grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.question == prompt
    assert spec.criteria == (PROOF_CRITERION,)
    assert spec.max_completion_tokens == JUDGE_MAX_COMPLETION_TOKENS
    assert spec.incomplete_retry_tokens == JUDGE_INCOMPLETE_RETRY_TOKENS


def test_repaired_grader_question_is_not_truncated_at_3000_characters() -> None:
    problem = "x" * 3500
    prompt, grader = repair_math_proof_task(f"boilerplate\n## Problem\n{problem}")

    assert extract_math_proof_problem(f"boilerplate\n## Problem\n{problem}") == problem
    assert problem in prompt
    assert problem in verifyit_spec(grader).question


@pytest.mark.parametrize("task", ["", "no problem marker", "## Problem\n   "])
def test_extract_problem_rejects_missing_statement(task: str) -> None:
    with pytest.raises(ValueError, match="Math-proof task has no nonempty"):
        extract_math_proof_problem(task)


def test_repair_row_replaces_task_and_grader_only() -> None:
    problem = PROOF_STATEMENT
    row = {
        "POOL_TASK_KEY": "source:1",
        "TASK": f"upstream instructions\n## Problem\n{problem}",
        "GRADER": '{"kind":"verifyit","mode":"judge"}',
        "LICENSE": "cc-by-4.0",
    }
    repaired = repair_math_proof_row(row)

    assert repaired["POOL_TASK_KEY"] == row["POOL_TASK_KEY"]
    assert repaired["LICENSE"] == row["LICENSE"]
    prompt, grader = repair_math_proof_task(row["TASK"])
    assert repaired["TASK"] == prompt
    assert repaired["GRADER"] == grader.model_dump_json()


def _row(problem: object, locator: str = "data/train.jsonl:1") -> RawRow:
    return RawRow(
        "nvidia_math_proofs:1",
        Source(dataset="fixture", revision="pin", row=locator, importer_revision="1"),
        {"problem": problem, "uuid": "8e9fd641-19c8-5558-b926-0ff4466d2886", "license": "cc-by-4.0"},
    )


def test_conversion_builds_the_repaired_prompt_and_whole_problem_judge() -> None:
    problem = PROOF_STATEMENT

    task = nemotron_math_proofs.convert(_row(problem), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == f"{CONCISE_PROOF_INSTRUCTION}\n\n## Problem\n{problem}"
    assert task.answer_type.value == "text"
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.criteria == (PROOF_CRITERION,)
    assert spec.question == task.context.events[0].content
    assert problem in spec.question
    assert task.labels == {"source_id": nemotron_math_proofs.SOURCE_ID, "uuid": "8e9fd641-19c8-5558-b926-0ff4466d2886"}


@pytest.mark.parametrize("problem", [None, "", "   ", 7])
def test_conversion_rejects_a_row_without_a_problem(problem: object) -> None:
    rejected = nemotron_math_proofs.convert(_row(problem), ConversionContext({}, None))

    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "missing_problem"


@pytest.mark.parametrize(
    ("ordinal", "defect", "kept"),
    [
        (2973, ProblemDefect.FALSE_ILL_DEFINED_OR_OPEN, None),
        (8017, ProblemDefect.FALSE_ILL_DEFINED_OR_OPEN, None),
        (7152, ProblemDefect.DUPLICATE_STATEMENT, 1238),
        (9445, ProblemDefect.DUPLICATE_STATEMENT, 3109),
    ],
)
def test_conversion_rejects_a_dropped_row(ordinal: int, defect: ProblemDefect, kept: int | None) -> None:
    locator = row_locator(ROWS, ordinal)

    rejected = convert(_row(PROOF_STATEMENT, locator), ConversionContext({}, None))

    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == defect.value
    assert locator in rejected.detail
    if kept is not None:
        assert row_locator(ROWS, kept) in rejected.detail


def test_kept_duplicate_representatives_still_convert() -> None:
    for kept_locator in sorted(set(DUPLICATE_KEPT_LOCATORS.values())):
        task = convert(_row(PROOF_STATEMENT, kept_locator), ConversionContext({}, None))

        assert isinstance(task, TaskSpec), kept_locator
        assert PROOF_STATEMENT in task.context.events[0].content


def test_source_is_declared_runnable_and_pinned_with_a_permissive_receipt() -> None:
    declared = all_sources()
    [source] = nemotron_math_proofs.sources()

    declared_source = declared[source.info.id]
    assert declared_source.config == source.config
    assert declared_source.info.license_receipt == source.info.license_receipt
    assert source.name in runnable_sources()
    dataset = source.dataset
    assert dataset is not None
    assert (dataset.name, dataset.revision) == (nemotron_math_proofs.REPO, nemotron_math_proofs.REVISION)
    assert (
        dataset.url
        == f"https://huggingface.co/datasets/{nemotron_math_proofs.REPO}/tree/{nemotron_math_proofs.REVISION}"
    )
    receipt = source.info.license_receipt
    assert receipt is not None
    assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
    assert check_license(receipt).rule_id is LicenseCheckRule.PERMISSIVE
    source.require_license()
