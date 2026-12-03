# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from dataclasses import replace
from pathlib import Path

import pytest
from taskcompendium.models import CommandSemantics, EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.pipeline.sources import source_files_identity
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.finedna.genomeqa import TaskGroupSelect
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.ingest_stages.ingest_config import load_ingest_config

CONFIGS = Path(__file__).parents[1] / "ingest_stages" / "configs"


def test_source_identity_distinguishes_groups_in_the_same_shard():
    config = load_ingest_config(CONFIGS / "finedna-genomeqa.json")
    binding = load_converter(config.converter_module)
    pin = config.upstream
    source = SourceFiles(pin.repository, pin.revision, (pin.path,), binding.source_format, select=binding.select)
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
    assert score("First guess.\nANSWER: A\nCorrection.\nanswer: b.\n", expected) == 1
    incorrect = (
        "B",
        "ANSWER: B",
        "   \nANSWER: B",
        "Choice.\nANSWER: **B**",
        "Choice.\nANSWER: B\nMore.",
        "Choice.\nANSWER: A",
    )
    for reply in incorrect:
        assert score(reply, expected) == 0


@pytest.mark.parametrize(
    ("train_index", "eval_index"), [(3865, 487), (19384, 168), (36119, 438), (50465, 149), (54806, 135)]
)
def test_genomeqa_rejects_held_out_sequence(train_index: int, eval_index: int):
    config = load_ingest_config(CONFIGS / "finedna-genomeqa.json")
    binding = load_converter(config.converter_module)
    source = Source(
        dataset=config.upstream.repository,
        revision=config.upstream.revision,
        row=f"{config.upstream.path}:{train_index}",
        importer_revision="fixture",
    )
    result = binding.convert(RawRow("fixture", source, {}), ConversionContext({}, None))
    assert isinstance(result, ImportRejection)
    assert result.reason == "held_out_sequence"
    assert result.detail.endswith(f"/binary/train:{eval_index}")
