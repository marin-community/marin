# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from finestore.rl.licenses import LicenseCheckRule, check_license
from taskcompendium.models import Source, TaskSpec, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets import nemotron_sysbench
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def _row(upstream_id: int = 54310) -> RawRow:
    return RawRow(
        id=f"fixture-{upstream_id}",
        source=Source(dataset="fixture", revision="pin", row=f"data/train.jsonl:{upstream_id}", importer_revision="1"),
        data={
            "id": upstream_id,
            "license": "CC BY 4.0",
            "instructions": [
                {"instruction_id": "detectable_format:heading_depth", "levels": [2, 3]},
                {"instruction_id": "detectable_format:number_bullet_lists", "relation": "equal to", "num_bullets": 3},
                {"instruction_id": "keywords:frequency", "keyword": "cat", "relation": "equal to", "frequency": 2},
                {
                    "instruction_id": "detectable_format:multiple_sections",
                    "section_splitter": "Section",
                    "relation": "at least",
                    "num_sections": 2,
                },
                {
                    "instruction_id": "keywords:letter_frequency",
                    "letter": "z",
                    "let_relation": "equal to",
                    "let_frequency": 1,
                },
            ],
            "llm_judge": [{"content": "The answer follows the user's request."}],
            "responses_create_params": {
                "input": [
                    {"role": "system", "content": "Answer using the required format."},
                    {"role": "user", "content": "Write a short report."},
                ]
            },
            "messages": [],
        },
    )


def test_conversion_keeps_messages_relaxes_relations_and_sets_judge_budgets() -> None:
    task = nemotron_sysbench.convert(_row(), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert [event.role for event in task.context.events] == ["system", "user"]
    assert task.context.events[0].content == "Answer using the required format."
    assert task.answer_type.value == "text"
    assert task.labels == {"source_id": nemotron_sysbench.SOURCE_ID, "upstream_id": "54310"}
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.rubric == "checklist"
    assert spec.max_completion_tokens == nemotron_sysbench.JUDGE_MAX_COMPLETION_TOKENS == 8192
    assert spec.incomplete_retry_tokens == nemotron_sysbench.JUDGE_INCOMPLETE_RETRY_TOKENS == 16384
    params = {constraint.name: constraint.params for constraint in spec.constraints}
    assert params["detectable_format:number_bullet_lists"] == {"relation": "equal", "num_bullets": 3}
    assert params["keywords:frequency"] == {"keyword": "cat", "relation": "equal", "frequency": 2}
    assert params["detectable_format:multiple_sections"] == {
        "section_splitter": "Section",
        "relation": "at least",
        "num_sections": 2,
    }
    assert params["keywords:letter_frequency"] == {"letter": "z", "let_relation": "equal", "let_frequency": 1}
    assert "The answer follows the user's request." in spec.criteria


def test_the_two_exact_duplicate_prompts_are_rejected_with_a_typed_defect() -> None:
    for duplicate_id, representative in nemotron_sysbench.SYSBENCH_DUPLICATE_DROPS.items():
        rejected = nemotron_sysbench.convert(_row(int(duplicate_id)), ConversionContext({}, None))

        assert isinstance(rejected, ImportRejection)
        assert rejected.reason == "exact_duplicate_task_spec"
        assert representative in rejected.detail


def test_conversion_rejects_a_row_without_usable_messages() -> None:
    row = _row()
    data = dict(row.data)
    data["responses_create_params"] = {"input": []}
    data["messages"] = []
    rejected = nemotron_sysbench.convert(
        RawRow(row.id, row.source, data),
        ConversionContext({}, None),
    )

    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "missing_messages"


def test_source_is_declared_runnable_and_pinned_with_a_permissive_receipt() -> None:
    declared = all_sources()
    [source] = nemotron_sysbench.sources()

    declared_source = declared[source.info.id]
    assert declared_source.config == source.config
    assert declared_source.info.license_receipt == source.info.license_receipt
    assert declared_source.config.controls == nemotron_sysbench.SYSTEM_CONTROLS
    assert source.name in runnable_sources()
    dataset = source.dataset
    assert dataset is not None
    assert (dataset.name, dataset.revision) == (nemotron_sysbench.REPO, nemotron_sysbench.REVISION)
    assert dataset.url == f"https://huggingface.co/datasets/{nemotron_sysbench.REPO}/tree/{nemotron_sysbench.REVISION}"
    receipt = source.info.license_receipt
    assert receipt is not None
    assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
    assert check_license(receipt).rule_id is LicenseCheckRule.PERMISSIVE
    source.require_license()
