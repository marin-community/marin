# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from finestore.rl.licenses import LicenseCheckRule, check_license
from taskcompendium.models import Source, TaskSpec, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from verifyit.modes.grade_judge import grade_judge_candidate
from verifyit.modes.grade_math import grade_math_candidate
from verifyit.spec import RUBRIC_REFERENCE, JudgeSpec, MathSpec

from experiments.post_training.task_curation.datasets import ultradata_rl_2609
from experiments.post_training.task_curation.datasets.ultradata_rl_2609 import (
    MATH,
    convert_knowledge,
    convert_long_context,
    convert_math,
    reference_judge,
)
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

MATH_QUERY = (
    "Oscar buys $13$ pencils and $3$ erasers for $1.00$. A pencil costs more than an eraser, and both items cost a "
    "whole number of cents. What is the total cost, in cents, of one pencil and one eraser?\n"
    "Please reason step by step, and put your final answer within \\boxed{}."
)
KNOWLEDGE_QUERY = "Which city hosts the European Southern Observatory's headquarters?"
LONG_CONTEXT_QUERY = (
    "Answer the question based on the following context:\n# Document\nGarching is home to the headquarters of the "
    "European Southern Observatory.\n\nThe question is: Where is the European Southern Observatory headquartered?"
)


def _row(query: object, ground_truth: object, domain: str = "Math") -> RawRow:
    return RawRow(
        "openbmb:1",
        Source(dataset="fixture", revision="pin", row="data/Math/Math_part-1-of-4.jsonl:1", importer_revision="1"),
        {
            "uuid": f"{domain}_00001",
            "query": query,
            "ground_truth": ground_truth,
            "source": "UltraData-RL-2609",
            "domain": domain,
        },
    )


def test_math_row_keeps_the_source_prompt_and_grades_the_boxed_reference() -> None:
    task = convert_math(_row(MATH_QUERY, "10"), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == MATH_QUERY
    assert task.tags == ("train", "math", "short-answer")
    assert task.labels == {"config": MATH}
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, MathSpec)
    assert spec.expected == "10"
    assert grade_math_candidate(spec, "One pencil and one eraser cost $7+3=10$. $\\boxed{10}$").reward == 1.0
    assert grade_math_candidate(spec, "$\\boxed{11}$").reward == 0.0


def test_knowledge_row_judges_the_reply_against_its_reference_over_the_whole_question() -> None:
    task = convert_knowledge(_row(KNOWLEDGE_QUERY, "Garching", "Knowledge"), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == KNOWLEDGE_QUERY
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.rubric == RUBRIC_REFERENCE
    assert spec.question == KNOWLEDGE_QUERY
    assert spec.references == ("Garching",)
    assert spec.exact_gate


def test_long_context_row_keeps_the_document_inside_the_prompt() -> None:
    task = convert_long_context(_row(LONG_CONTEXT_QUERY, "Garching", "Long_Context"), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == LONG_CONTEXT_QUERY
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.references == ("Garching",)


def test_only_the_reference_clears_the_exact_gate_without_a_judge_call() -> None:
    spec = reference_judge(KNOWLEDGE_QUERY, "Garching")

    assert grade_judge_candidate(spec, "Garching", runtime=None).reward == 1.0
    assert grade_judge_candidate(spec, "$\\boxed{Garching}$", runtime=None).reward == 1.0
    with pytest.raises(RuntimeError, match="explicit endpoint"):
        grade_judge_candidate(spec, "Munich", runtime=None)


@pytest.mark.parametrize(
    "convert,domain",
    [(convert_math, "Math"), (convert_knowledge, "Knowledge"), (convert_long_context, "Long_Context")],
)
@pytest.mark.parametrize("query,reference", [(None, "10"), ("   ", "10"), (MATH_QUERY, None), (MATH_QUERY, "  ")])
def test_rows_without_a_query_or_reference_are_source_defects(convert, domain, query, reference) -> None:
    rejected = convert(_row(query, reference, domain), ConversionContext({}, None))

    assert isinstance(rejected, ImportRejection)
    assert rejected.reason in {"missing_query", "missing_reference"}


def test_each_config_is_a_declared_pinned_permissive_source() -> None:
    declared = all_sources()
    sources = ultradata_rl_2609.sources()

    assert [source.info.id for source in sources] == [
        "OpenBMB:UltraData-RL-2609/Math",
        "OpenBMB:UltraData-RL-2609/Knowledge",
        "OpenBMB:UltraData-RL-2609/Long-Context",
    ]
    for source in sources:
        assert declared[source.info.id].config == source.config
        assert source.name in runnable_sources()
        dataset = source.dataset
        assert dataset is not None
        assert (dataset.name, dataset.revision) == (ultradata_rl_2609.REPO, ultradata_rl_2609.REVISION)
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        assert check_license(receipt).rule_id is LicenseCheckRule.PERMISSIVE
        source.require_license()
