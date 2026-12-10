# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.grader import grader_config
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.conversion import row_source
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow
from taskcompendium.pipeline.sources import conversion_shards, staged_file_rows
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.finedna import genomeqa, release, seqrecqa_position
from experiments.post_training.task_curation.datasets.finedna.position_grade import score as score_position
from experiments.post_training.task_curation.pipeline import source_recipe
from experiments.post_training.task_curation.tests.conversion import converted_task, fixture_context


def test_select_and_grade_genomeqa(tmp_path: Path):
    (source,) = genomeqa.sources()
    assert source.config is not None
    recipe = source.config
    context = fixture_context(recipe)
    reader = source_recipe(recipe, {}, context.grader_environment)
    prompt = [{"role": "system", "content": "Use the choices."}, {"role": "user", "content": "Choose A or B."}]
    path = tmp_path / release.SHARD
    path.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [{"task_group": group, "prompt": prompt, "answer_text": "B"} for group in ("bio_mcq", "genomeqa")]
        ),
        path,
    )
    (shard,) = conversion_shards(str(tmp_path), reader.source)
    (selected,) = staged_file_rows(str(tmp_path), shard, reader.source, context)
    assert selected["locator"] == f"{release.SHARD}:1"
    task = recipe.convert(RawRow("fixture", row_source(reader, selected["locator"]), selected["data"]), context)
    assert isinstance(task, TaskSpec)
    assert [event.model_dump(include={"role", "content"}) for event in task.context.events] == prompt
    for resource in task.resources.verifier:
        (tmp_path / resource.path).write_bytes(resource_bytes(resource))
    score = runpy.run_path(str(tmp_path / "grade.py"))["score"]
    expected = json.loads((tmp_path / "config.json").read_text())["answer_text"]
    assert recipe.controls and recipe.controls.golden
    assert score(recipe.controls.golden(task).event.content, expected) == 1
    for reply in ("B", " b\n", "ANSWER: B", "Answer: b.", "   \nANSWER: B", "answer:\tb \t.\r\n"):
        assert score(reply, expected) == 1
    assert score("First guess.\nANSWER: A\nCorrection.\nanswer: b.\n", expected) == 1
    incorrect = (
        "A",
        "",
        "I select B",
        "B or C",
        "Choice.\nB",
        "Choice.\nANSWER: **B**",
        "Choice.\nANSWER: B\nMore.",
        "Choice.\nANSWER: A",
        "ANSWER: B" + " " * 10000 + "or C",
    )
    for reply in incorrect:
        assert score(reply, expected) == 0


def test_genomeqa_holdout_follows_the_prompt_in_a_reordered_shard(monkeypatch):
    (source,) = genomeqa.sources()
    assert source.config is not None
    recipe = source.config
    context = fixture_context(recipe)
    reader = source_recipe(recipe, {}, context.grader_environment)
    held_out = {"prompt": [{"role": "user", "content": "Held-out example."}], "answer_text": "A"}
    retained = {"prompt": [{"role": "user", "content": "Distinct example."}], "answer_text": "A"}
    # A fixed audit key detects changes to prompt serialization.
    held_out_digest = "92cf2aea13c496b0cd263ba4e1ccd9f3fc8b136de8ae8b8fe984bd54e71188af"
    monkeypatch.setitem(genomeqa.BINARY_EVAL_ROWS_BY_PROMPT, held_out_digest, 487)
    row = RawRow("fixture", row_source(reader, f"{release.SHARD}:0"), held_out)
    result = recipe.convert(row, context)
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.UNSUPPORTED
    assert result.reason == "held_out_sequence"
    assert result.detail.endswith("/binary/train:487")
    other = RawRow("fixture", row_source(reader, f"{release.SHARD}:3865"), retained)
    assert isinstance(recipe.convert(other, context), TaskSpec)


def test_new_finedna_pin_requires_a_new_holdout_audit(monkeypatch):
    monkeypatch.setattr(release, "RELEASE", "new-source-revision")
    (source,) = genomeqa.sources()
    assert source.config is not None
    recipe = source.config
    context = fixture_context(recipe)
    reader = source_recipe(recipe, {}, context.grader_environment)
    data = {"prompt": [{"role": "user", "content": "Choose A or B."}], "answer_text": "A"}
    row = RawRow("fixture", row_source(reader, f"{release.SHARD}:0"), data)
    with pytest.raises(ValueError):
        recipe.convert(row, context)


def test_position_grader_uses_only_the_final_tagged_answer():
    recipe = seqrecqa_position.source().config
    assert recipe is not None
    row = {
        "task_group": "seqrecqa_position",
        "task_type": "diff",
        "prompt": [{"role": "user", "content": "Give the position and base in <answer> tags."}],
        "answer_text": "7 A",
    }
    task = converted_task(recipe, row)
    reference = grader_config(task)
    assert score_position(seqrecqa_position.golden(task).event.content, **reference) == 1
    assert score_position("<answer>3 T</answer> revised: <answer>007: <dna>a</dna></answer>", **reference) == 1
    assert score_position("<answer>A<answer>G</answer>", "G", "base") == 0
    assert score_position("</answer><answer>G</answer>", "G", "base") == 0
    for reply in ("7 A", "<answer>7 A</answer> or 3 T", "<answer>7 A, 3 T</answer>", "<answer>3 T</answer>"):
        assert score_position(reply, **reference) == 0
    assert score_position("<answer>0 7 A</answer>", **reference) == 0
    assert score_position("<answer>" + "9" * 5000 + " A</answer>", **reference) == 0
