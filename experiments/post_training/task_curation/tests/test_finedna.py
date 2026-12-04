# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.models import CommandSemantics, EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.pipeline.sources import (
    conversion_context,
    conversion_shards,
    source_files_identity,
    staged_file_rows,
)
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.finedna.genomeqa import TaskGroupSelect
from experiments.post_training.task_curation.ingest_registration import original_recipe
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.ingest_stages.ingest_config import load_ingest_config
from experiments.post_training.task_curation.pipeline import source_recipe

CONFIGS = Path(__file__).parents[1] / "ingest_stages" / "configs"


def test_original_recipe_selects_genomeqa_from_the_mixed_shard(tmp_path: Path):
    config = load_ingest_config(CONFIGS / "finedna-genomeqa.json")
    binding = load_converter(config.converter_module)
    recipe = source_recipe(original_recipe(config, binding, "fixture"), {}, None)
    source = recipe.source
    shard_path = tmp_path / config.upstream.path
    shard_path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"task_group": ["bio_mcq", "genomeqa"]}), shard_path)
    (shard,) = conversion_shards(str(tmp_path), source)
    rows = staged_file_rows(str(tmp_path), shard, source, conversion_context(recipe))
    assert [row["locator"] for row in rows] == [f"{config.upstream.path}:1"]
    assert source_files_identity(source) == source_files_identity(replace(source, select=TaskGroupSelect("genomeqa")))
    assert source_files_identity(source) != source_files_identity(replace(source, select=TaskGroupSelect("other")))


def test_select_and_grade_genomeqa(tmp_path: Path):
    config = load_ingest_config(CONFIGS / "finedna-genomeqa.json")
    binding = load_converter(config.converter_module)
    context = ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )
    prompt = [{"role": "system", "content": "Use the choices."}, {"role": "user", "content": "Choose A or B."}]
    data = {
        "prompt": prompt,
        "answer_text": "B",
        "task_group": "genomeqa",
        "task_type": None,
        "verifier_metadata": None,
        "gold_answer_json": None,
    }
    assert binding.select and binding.select(data, context)
    assert not binding.select({**data, "task_group": "bio_mcq"}, context)
    source = Source(
        dataset=config.upstream.repository,
        revision=config.upstream.revision,
        row=f"{config.upstream.path}:17",
        importer_revision="fixture",
    )
    task = binding.convert(RawRow("fixture", source, data), context)
    assert isinstance(task, TaskSpec)
    assert task.source == source
    assert [event.model_dump(include={"role", "content"}) for event in task.context.events] == prompt
    for resource in task.resources.verifier:
        (tmp_path / resource.path).write_bytes(resource_bytes(resource))
    score = runpy.run_path(str(tmp_path / "grade.py"))["score"]
    expected = json.loads((tmp_path / "config.json").read_text())["answer_text"]
    assert binding.controls.golden
    assert score(binding.controls.golden(task).event.content, expected) == 1
    for reply in ("B", " b\n", "ANSWER: B", "Answer: b.", "   \nANSWER: B"):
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
    )
    for reply in incorrect:
        assert score(reply, expected) == 0


def test_genomeqa_rejects_held_out_sequence_before_reading_row_data():
    config = load_ingest_config(CONFIGS / "finedna-genomeqa.json")
    binding = load_converter(config.converter_module)
    source = Source(
        dataset=config.upstream.repository,
        revision=config.upstream.revision,
        row=f"{config.upstream.path}:3865",
        importer_revision="fixture",
    )
    result = binding.convert(RawRow("fixture", source, {}), ConversionContext({}, None))
    assert isinstance(result, ImportRejection)
    assert result.reason == "held_out_sequence"
    assert result.detail.endswith("/binary/train:487")
