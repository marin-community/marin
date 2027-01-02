# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""nvidia/Nemotron-Science-v1 MCQA and chemistry RQA declaration."""

import pytest
from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.models import Source, TaskSpec, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import IntendedUse, RawRow
from verifyit.spec import JudgeSpec, McqSpec

from experiments.post_training.task_curation.datasets import nemotron_science

OPTIONS = "\n".join(f"{letter}) option {letter}" for letter in "ABCDEFGHIJ")


def _row(source_file: str, user: str, assistant: str, uuid: str = "uuid-1") -> RawRow:
    return RawRow(
        id=f"science-{uuid}",
        source=Source(
            dataset=nemotron_science.REPO,
            revision=nemotron_science.REVISION,
            row=f"{source_file}:0",
            importer_revision=nemotron_science.VERSION,
        ),
        data={
            "license": "cc-by-4.0",
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant, "reasoning_content": "private reasoning"},
            ],
            "tools": [],
            "used_in": ["nano_v3"],
            "uuid": uuid,
        },
    )


def test_science_declares_both_subsets_at_the_pinned_release():
    (source,) = nemotron_science.sources()
    assert source.info.id == "Nvidia:Nemotron-Science-v1"
    assert source.declaration.type == "RLVR"
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.declaration.dataset_id == "nvidia/Nemotron-Science-v1"
    assert source.declaration.dataset_revision == "8c656d058a5646c5a9af8c1902e645d0fc087eef"
    assert source.config.source.files == ("data/MCQ.jsonl", "data/RQA.jsonl")
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


@pytest.mark.parametrize(
    "assistant, letter",
    [
        ("Reasoning...\n\nThe Best Answer is C.", "C"),
        ("Answer: E", "E"),
        ("\\boxed{D}", "D"),
        ("((E))", "E"),
        ("The final answer is\u202fF.", "F"),
        ("**G**", "G"),
    ],
)
def test_mcq_reference_letter_parses_the_source_answer_forms(assistant, letter):
    assert nemotron_science.mcq_reference_letter(assistant) == letter


def test_mcqa_rows_use_the_option_letter_comparator():
    row = _row(
        "data/MCQ.jsonl",
        f"Which process is shown?\n\n{OPTIONS}",
        "The Best Answer is C.",
    )
    task = nemotron_science.convert(row, ConversionContext({}, None))
    assert isinstance(task, TaskSpec), task
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, McqSpec)
    assert (spec.expected, spec.options) == ("C", 10)
    assert task.labels == {"source_id": "Nvidia:Nemotron-Science-v1", "split": "MCQ", "uuid": "uuid-1"}
    assert "private reasoning" not in task.context.events[0].content


def test_rows_with_an_integer_atlas_locator_are_detected_from_content():
    row = _row("0", f"Which process is shown?\n\n{OPTIONS}", "The final answer is\u202fF.")
    task = nemotron_science.convert(row, ConversionContext({}, None))
    assert isinstance(task, TaskSpec), task
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, McqSpec)
    assert spec.expected == "F"
    assert task.labels["split"] == "MCQ"


def test_rqa_rows_use_the_reference_judge_over_the_boxed_answer():
    row = _row(
        "data/RQA.jsonl",
        "Solve the following problem. Put the answer inside \\boxed{}.\n\nCompute rho.",
        "The slope is 1.6.\n\\[\n\\boxed{\\rho \\approx +1.6}\n\\]",
    )
    task = nemotron_science.convert(row, ConversionContext({}, None))
    assert isinstance(task, TaskSpec), task
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.model == "zai-org/GLM-5.3-Flash"
    assert spec.references == ("\\rho \\approx +1.6",)
    assert task.labels["split"] == "RQA"
    assert "private reasoning" not in task.context.events[0].content


def test_controls_return_reference_and_nonanswer_submissions():
    mcq = nemotron_science.convert(
        _row("data/MCQ.jsonl", f"Question?\n\n{OPTIONS}", "The Best Answer is C."), ConversionContext({}, None)
    )
    assert isinstance(mcq, TaskSpec)
    golden = nemotron_science.golden_control(mcq)
    assert golden is not None and golden.event.content == "C"
    rqa = nemotron_science.convert(
        _row("data/RQA.jsonl", "Solve and box.", "\\boxed{1.25}"), ConversionContext({}, None)
    )
    assert isinstance(rqa, TaskSpec)
    golden = nemotron_science.golden_control(rqa)
    assert golden is not None and "1.25" in golden.event.content
    negative = nemotron_science.negative_control(rqa)
    assert negative is not None and "intentionally" in negative.event.content
