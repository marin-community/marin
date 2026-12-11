# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.models import TaskSpec, task_subset
from taskcompendium.pipeline.conversion import row_source
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow
from taskcompendium.pipeline.sources import conversion_shards, staged_file_rows
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.finedna import genomeqa
from experiments.post_training.task_curation.pipeline import source_recipe
from experiments.post_training.task_curation.tests.conversion import fixture_context


def test_select_and_grade_genomeqa(tmp_path: Path):
    (source,) = genomeqa.sources()
    assert source.config is not None
    recipe = source.config
    context = fixture_context(recipe)
    reader = source_recipe(recipe, {}, context.grader_environment)
    prompt = [{"role": "system", "content": "Use the choices."}, {"role": "user", "content": "Is K562 chromatin open?"}]
    path = tmp_path / genomeqa.SHARD
    path.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [{"task_group": group, "prompt": prompt, "answer_text": "B"} for group in ("bio_mcq", "genomeqa")]
        ),
        path,
    )
    (shard,) = conversion_shards(str(tmp_path), reader.source)
    (selected,) = staged_file_rows(str(tmp_path), shard, reader.source, context)
    assert selected["locator"] == f"{genomeqa.SHARD}:1"
    task = recipe.convert(RawRow("fixture", row_source(reader, selected["locator"]), selected["data"]), context)
    assert isinstance(task, TaskSpec)
    assert task_subset(task) == "genomeqa/k562_chromatin"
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
    retained = {"prompt": [{"role": "user", "content": "Is this an enhancer or promoter?"}], "answer_text": "A"}
    # A fixed audit key detects changes to prompt serialization.
    held_out_digest = "92cf2aea13c496b0cd263ba4e1ccd9f3fc8b136de8ae8b8fe984bd54e71188af"
    monkeypatch.setitem(genomeqa.BINARY_EVAL_ROWS_BY_PROMPT, held_out_digest, 487)
    row = RawRow("fixture", row_source(reader, f"{genomeqa.SHARD}:0"), held_out)
    result = recipe.convert(row, context)
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.UNSUPPORTED
    assert result.reason == "held_out_sequence"
    assert result.detail.endswith("/binary/train:487")
    other = RawRow("fixture", row_source(reader, f"{genomeqa.SHARD}:3865"), retained)
    assert isinstance(recipe.convert(other, context), TaskSpec)


def test_motif_question_with_a_transcription_factor_and_distractors():
    prompt = "Answer the following question.\nWhich motif matches this transcription factor?\nA) K562\nB) Other"
    assert genomeqa.subtask_id(prompt) == "genomeqa/tf_motif"


def test_new_finedna_pin_requires_a_new_holdout_audit(monkeypatch):
    monkeypatch.setattr(genomeqa, "RELEASE", "new-source-revision")
    (source,) = genomeqa.sources()
    assert source.config is not None
    recipe = source.config
    context = fixture_context(recipe)
    reader = source_recipe(recipe, {}, context.grader_environment)
    data = {"prompt": [{"role": "user", "content": "Choose A or B."}], "answer_text": "A"}
    row = RawRow("fixture", row_source(reader, f"{genomeqa.SHARD}:0"), data)
    with pytest.raises(ValueError):
        recipe.convert(row, context)
