# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired web-search MCQA source grades an option letter offline, from its own pinned rows.

The behavior tests convert real retained rows (one four-option and one ten-option question) through
the declaration the ingest runs, exercise the reference and wrong-letter controls, and cover the typed
rejections for package shapes the conversion refuses. The snapshot tests seal the offline corpus and
its coverage report over the same rows.
"""

import json
from pathlib import Path

import pytest
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.controls import Controls, answer_reply, reference_reply, run_controls
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, NormalizedTask, RawRow
from verifyit.spec import McqSpec

from experiments.post_training.task_curation.datasets import nemotron_websearch_mcqa as declaration
from experiments.post_training.task_curation.scripts import nemotron_websearch_corpus as corpus
from experiments.post_training.task_curation.source import TaskFormat
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

SOURCE_ID = "Nemotron:Nemotron-RL-knowledge-web_search-mcqa"
CONTEXT = ConversionContext({}, None)
FIXTURE = Path(__file__).with_name("fixtures") / "nemotron-websearch-mcqa-rows.json"
ROWS: list[dict] = json.loads(FIXTURE.read_text())


def raw_row(index: int, data: dict) -> RawRow:
    """A row shaped the way the pipeline supplies it: pinned provenance and its own identity."""
    source = Source(
        dataset=declaration.DATASET,
        revision=declaration.REVISION,
        row=f"{declaration.FILE}:{index}",
        importer_revision="1",
    )
    return RawRow(id=f"fixture-row-{index}", source=source, data=data)


def converted(index: int, data: dict) -> TaskSpec:
    result = declaration.convert(raw_row(index, data), CONTEXT)
    assert not isinstance(result, ImportRejection), f"row {index} rejected: {result.reason}: {result.detail}"
    return result.task if isinstance(result, NormalizedTask) else result


def test_the_declaration_publishes_the_served_identity() -> None:
    source = all_sources()[SOURCE_ID]
    assert source.declaration.id == SOURCE_ID
    assert source.declaration.status == "Available"
    assert "excluded" not in source.info.tags
    assert source.info.task_format is TaskFormat.TASKCOMPENDIUM
    assert source.declaration.dataset_id == declaration.DATASET
    assert source.declaration.dataset_revision == declaration.REVISION
    assert source.declaration.pipeline is not None and source.declaration.pipeline.files == [declaration.FILE]
    assert runnable_sources()[source.name].declaration.id == SOURCE_ID


@pytest.mark.parametrize("index", range(len(ROWS)))
def test_every_fixture_row_converts_to_a_tool_free_letter_task(index: int) -> None:
    data = ROWS[index]
    task = converted(index, data)
    grader = task.grader
    assert isinstance(grader, VerifyitGrader)
    spec = verifyit_spec(grader)
    assert isinstance(spec, McqSpec)
    assert spec.expected == data["expected_answer"].strip().upper()
    assert spec.options == len(declaration.labeled_choices(data["responses_create_params"]["input"]))
    assert task.environment_requirements == EnvironmentRequirements()
    assert set(task.tags) >= {"qa", "mcq", "nemotron", "offline"}
    prompt = task.context.events[0].content
    assert prompt.startswith(data["responses_create_params"]["input"].strip())
    assert f"one letter from A through {chr(64 + spec.options)}" in prompt


@pytest.mark.parametrize("index", range(len(ROWS)))
def test_the_reference_reply_scores_one_and_a_wrong_letter_scores_zero(index: int) -> None:
    task = converted(index, data=ROWS[index])
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, McqSpec)
    positive = run_controls(task, controls=Controls(golden=reference_reply), machines=None)
    assert [check.status.value for check in positive.checks] == ["pass"]
    assert "reward=1.0" in positive.checks[0].detail
    wrong = "A" if spec.expected != "A" else "B"
    negative = run_controls(task, controls=Controls(negative=lambda _: answer_reply(task, wrong)), machines=None)
    assert [check.status.value for check in negative.checks] == ["pass"]
    assert "reward=0.0" in negative.checks[0].detail
    assert "expected=0.0" in negative.checks[0].detail


def test_an_empty_reply_scores_zero() -> None:
    task = converted(0, ROWS[0])
    empty = run_controls(task, controls=Controls(), machines=None)
    assert [check.status.value for check in empty.checks] == ["pass"]
    assert "reward=0.0" in empty.checks[0].detail


def test_options_that_do_not_start_at_a_reject_typed() -> None:
    data = {
        "responses_create_params": {"input": "Which label?\nB: beta\nC: gamma"},
        "expected_answer": "B",
    }
    result = declaration.convert(raw_row(0, data), CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.SOURCE_DEFECT
    assert result.reason == "unsupported_choice_contract"


def test_a_key_outside_the_options_rejects_typed() -> None:
    data = {
        "responses_create_params": {"input": "Which label?\nA: alpha\nB: beta"},
        "expected_answer": "E",
    }
    result = declaration.convert(raw_row(0, data), CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == "invalid_reference"


def test_a_row_without_a_question_rejects_typed() -> None:
    result = declaration.convert(raw_row(0, {"responses_create_params": {"input": ""}, "expected_answer": "A"}), CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_question"


def fixture_bytes(*, extra: bytes = b"") -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ROWS).encode() + extra


def test_the_snapshot_seals_every_convertible_task() -> None:
    files, manifest = corpus.snapshot(fixture_bytes(), "test")
    tasks = manifest["tasks"]
    assert (tasks["covered"], tasks["total"], tasks["coverage"]) == (len(ROWS), len(ROWS), 1.0)
    assert tasks["option_counts"] == {"10": 1, "4": 1}
    assert tasks["rejected"] == {}
    inventory = manifest["files"]
    assert [item["path"] for item in inventory] == ["source/mcqa_search.jsonl", "evidence/tasks.jsonl"]
    for item in inventory:
        assert item["sha256"] == corpus.file_sha256(files[item["path"]])
        assert item["bytes"] == len(files[item["path"]])
    assert manifest["corpus_sha256"] == corpus.corpus_sha256(inventory)
    records = [json.loads(line) for line in files["evidence/tasks.jsonl"].splitlines()]
    assert [record["row"] for record in records] == [f"{declaration.FILE}:{index}" for index in range(len(ROWS))]
    assert records[0]["expected"] == ROWS[0]["expected_answer"]
    assert records[0]["prompt"] == converted(0, ROWS[0]).context.events[0].content


def test_an_unconvertible_row_is_reported_instead_of_counted_as_covered() -> None:
    broken = {"responses_create_params": {"input": "No options here."}, "expected_answer": "A"}
    files, manifest = corpus.snapshot(fixture_bytes(extra=json.dumps(broken).encode() + b"\n"), "test")
    tasks = manifest["tasks"]
    assert (tasks["covered"], tasks["total"]) == (len(ROWS), len(ROWS) + 1)
    assert tasks["rejected"] == {"unsupported_choice_contract": 1}
    assert len(files["evidence/tasks.jsonl"].splitlines()) == len(ROWS)
