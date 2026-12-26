# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source-data repairs run before conversion and record what they changed."""

import hashlib
import json

import pytest

from experiments.post_training.task_curation.datasets.nemotron_ultra.repair_release import repair_release
from experiments.post_training.task_curation.datasets.nemotron_ultra.repairs import repair_blend_row
from experiments.post_training.task_curation.tests.ultra_rows import (
    COUNT_SCHEMA,
    PYTHON_TOOL,
    ultra_row,
)


def test_the_reasoning_annotation_and_answer_slot_are_repaired():
    row = ultra_row(
        "ultra_sft_step3200_stem_mcqa",
        "mcqa_simple_agent",
        "Choose {answer_letter}.\n\n{reasoning effort: efficient}",
        options=[{"A": "3"}, {"B": "4"}],
        expected_answer="B",
    )
    repaired, changes = repair_blend_row(row)
    prompt = repaired["responses_create_params"]["input"][0]["content"]
    assert prompt == "Choose {X}."
    assert {change.field for change in changes} == {"input[0].content"}


def test_repeated_required_names_are_deduplicated():
    schema = '{"type": "object", "required": ["count", "count"], "properties": {"count": {"type": "integer"}}}'
    row = ultra_row("ultra_sft_step3200_structured_outputs_v2", "structured_outputs_simple_agent", schema_str=schema)
    repaired, changes = repair_blend_row(row)
    assert repaired["schema_str"] == (
        '{"properties": {"count": {"type": "integer"}}, "required": ["count"], "type": "object"}'
    )
    assert [change.field for change in changes] == ["schema_str"]


def test_a_valid_schema_is_not_rewritten():
    row = ultra_row(
        "ultra_sft_step3200_structured_outputs_v2", "structured_outputs_simple_agent", schema_str=COUNT_SCHEMA
    )
    repaired, changes = repair_blend_row(row)
    assert repaired["schema_str"] == COUNT_SCHEMA
    assert changes == ()


def test_an_empty_interior_user_turn_is_removed():
    messages = [
        {"role": "user", "content": "Evaluate this."},
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": "An answer."},
    ]
    row = ultra_row(
        "language_mixing_hs3_ultra_genrm_fmt",
        "genrm_simple_agent",
        principle="Score the answer.",
    )
    row["responses_create_params"] = {**row["responses_create_params"], "input": messages}
    repaired, changes = repair_blend_row(row)
    assert [message["role"] for message in repaired["responses_create_params"]["input"]] == ["user", "assistant"]
    assert [change.field for change in changes] == ["input[1]"]


def test_a_tool_call_row_without_other_defects_is_copied_unchanged():
    row = ultra_row(
        "ultra_sft_step3200_structured_outputs_v3",
        "structured_outputs_simple_agent",
        tools=[PYTHON_TOOL],
        schema_str=COUNT_SCHEMA,
        response_mode="tool_call",
    )
    repaired, changes = repair_blend_row(row)
    assert repaired == row
    assert changes == ()


def test_the_repaired_release_refuses_to_overwrite_its_files(tmp_path):
    row = ultra_row(
        "ultra_sft_step3200_stem_mcqa",
        "mcqa_simple_agent",
        "Choose {answer_letter}.",
        options=[{"A": "3"}, {"B": "4"}],
        expected_answer="B",
    )
    source = tmp_path / "blend.jsonl"
    source.write_text(json.dumps(row) + "\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "release.jsonl"
    repair_release(source, destination, expected_sha256=digest)
    assert destination.exists()
    assert destination.with_suffix(".manifest.json").exists()
    with pytest.raises(FileExistsError):
        repair_release(source, destination, expected_sha256=digest)
    stray = tmp_path / "partial.jsonl"
    stray.with_suffix(".manifest.json").write_text("{}")
    with pytest.raises(FileExistsError):
        repair_release(source, stray, expected_sha256=digest)
