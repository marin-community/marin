# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.models import Source, TaskSpec, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from verifyit.modes.grade_math import grade_math_candidate
from verifyit.spec import MathSpec

from experiments.post_training.task_curation.datasets import deepmath
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def _row(messages: object, answer: object) -> RawRow:
    return RawRow(
        "trl-lib_deepmath:1",
        Source(dataset="fixture", revision="pin", row="data/train:0", importer_revision="1"),
        {"prompt": messages, "solution": answer},
    )


def test_conversion_grades_the_solution_against_every_prompt_message() -> None:
    messages = [
        {"role": "system", "content": "Answer with a single number."},
        {"role": "user", "content": "What is $\\frac{1}{2}+\\frac{1}{2}$?"},
    ]
    task = deepmath.convert(_row(messages, "$1$"), ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert [(event.role, event.content) for event in task.context.events] == [
        ("system", "Answer with a single number."),
        ("user", "What is $\\frac{1}{2}+\\frac{1}{2}$?"),
    ]
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, MathSpec)
    assert spec.expected == "$1$"
    assert grade_math_candidate(spec, r"The answer is $\boxed{1}$").reward == 1.0
    assert grade_math_candidate(spec, r"\boxed{2}").reward == 0.0
    assert task.labels == {"source_id": deepmath.SOURCE_ID}
    assert task.tags == ("rlvr", "single-turn", "math")


@pytest.mark.parametrize(
    "messages,answer",
    [
        ([{"role": "assistant", "content": "hello"}], "1"),
        ([{"role": "user", "content": "what?"}], "  "),
    ],
)
def test_missing_user_prompt_or_reference_is_a_source_defect(messages: object, answer: object) -> None:
    rejected = deepmath.convert(_row(messages, answer), ConversionContext({}, None))

    assert isinstance(rejected, ImportRejection)
    assert rejected.reason in {"missing_prompt", "invalid_reference"}


def test_license_receipt_follows_the_upstream_mit_grant() -> None:
    receipt = deepmath.license_receipt()

    assert receipt.classification is LicenseClass.PERMISSIVE
    check = check_license(receipt)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
    assert receipt.resolved_source is not None
    assert receipt.resolved_source.dataset_id == deepmath.UPSTREAM_REPO
    assert receipt.resolved_source.declaration.license_ids == ["mit"]
    assert [pin.dataset_id for pin in receipt.wrapper_chain] == [deepmath.REPO]
    assert receipt.wrapper_chain[0].declaration.license_ids == ["missing"]
    assert receipt.license_ids == ("mit",)


def test_source_is_declared_runnable_pinned_and_licensable() -> None:
    declared = all_sources()
    [source] = deepmath.sources()

    assert declared[source.info.id] is source or declared[source.info.id].config == source.config
    assert source.name in runnable_sources()
    assert source.info.tags[:3] == ("rlvr", "single-turn", "math")
    dataset = source.dataset
    assert dataset is not None
    assert (dataset.name, dataset.revision) == (deepmath.REPO, deepmath.REVISION)
    assert source.config.source.files == deepmath.FILES
    source.require_license()
