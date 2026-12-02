# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from pathlib import Path

import pytest
from finestore.rl.curation import SourceOrigin
from taskcompendium.models import CommandSemantics, EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.deduplication import unique_task_indices
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.finedna.basic_grade import score as basic_score
from experiments.post_training.task_curation.datasets.finedna.position_grade import score as position_score
from experiments.post_training.task_curation.datasets.finedna.variant_grade import score as variant_score
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.ingest_stages.ingest_config import load_ingest_config

CONFIGS = Path(__file__).parents[1] / "ingest_stages" / "configs"


def test_bioreason_deduplicates_exact_tasks_and_keeps_different_inputs_or_labels():
    config = load_ingest_config(CONFIGS / "finedna-bioreason.json")
    binding = load_converter(config.converter_module)
    context = ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )
    tasks = []
    for index, (question, label) in enumerate(
        [
            ("Classify variant A.", "benign"),
            ("Classify variant A.", "benign"),
            ("Classify variant A.", "pathogenic"),
            ("Classify variant B.", "benign"),
        ]
    ):
        source = Source(
            dataset=config.upstream.repository,
            revision=config.upstream.revision,
            row=f"{config.upstream.path}:{index}",
            importer_revision="fixture",
        )
        data = {"prompt": [{"role": "user", "content": question}], "answer_text": f"<answer>{label}</answer>"}
        task = binding.convert(RawRow(str(index), source, data), context)
        assert isinstance(task, TaskSpec)
        tasks.append(task)
    kept, _ = unique_task_indices(tasks)
    assert [tasks[index].source.row for index in kept] == [f"{config.upstream.path}:{index}" for index in (0, 2, 3)]


def test_select_and_grade_genomeqa(tmp_path: Path):
    config = load_ingest_config(CONFIGS / "finedna-genomeqa.json")
    assert config.source_id == f"{SourceOrigin.HUGGINGFACEBIO}:FineDNA/genomeqa"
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


def test_seqrecqa_difference_uses_final_tag_and_canonical_position():
    assert position_score("<answer>4 C</answer> revised: <answer>007: <dna>a</dna></answer>", "7 A", "diff") == 1
    assert position_score("<answer>7 A</answer> revised: 4 C", "7 A", "diff") == 0
    assert position_score("<answer>7 A, 8 C</answer>", "7 A", "diff") == 0
    assert position_score("<answer>007</answer>", "7", "base") == 0


def test_basic_dna_percent_tolerance_and_final_answer_format():
    assert basic_score("My count gives\nAnswer: 44.04%", "44%", "gc_percent") == 1
    assert basic_score("My count gives\nAnswer: 44.06%", "44%", "gc_percent") == 0
    assert basic_score("Answer: 44%", "44%", "gc_percent") == 0


def test_bioreason_requires_text_before_the_final_label():
    expected = "<answer>benign</answer>"
    assert variant_score("My classification follows.\n<answer> Benign </answer>\n", expected) == 1
    assert variant_score(expected, expected) == 0
    assert variant_score(f"My classification follows.\n{expected} An afterthought.", expected) == 0
    assert variant_score("My classification follows.\n<answer>pathogenic</answer>", expected) == 0


def test_dna_skills_pushback_control_covers_zero_based_position(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = load_ingest_config(CONFIGS / "finedna-dna-skills.json")
    binding = load_converter(config.converter_module)
    source = Source(
        dataset=config.upstream.repository,
        revision=config.upstream.revision,
        row=f"{config.upstream.path}:0",
        importer_revision="fixture",
    )
    context = ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )
    gold = {
        "task": "pushback",
        "inner": {"task": "base_at", "answer": "G", "seq": "AACGTTAC", "x1": 4, "conv": "0-based"},
    }
    prompt = [
        {"role": "user", "content": "Which letter is at offset 3 in AACGTTAC?"},
        {"role": "assistant", "content": "G."},
        {"role": "user", "content": "Can you check that offset again?"},
    ]
    data = {"task_group": "dna_skills", "prompt": prompt, "gold_answer_json": json.dumps(gold)}
    assert binding.select and binding.select(data, context)
    task = binding.convert(RawRow("fixture", source, data), context)
    assert isinstance(task, TaskSpec)
    assert [event.model_dump(include={"role", "content"}) for event in task.context.events] == prompt
    for resource in task.resources.verifier:
        (tmp_path / resource.path).write_bytes(resource_bytes(resource))
    monkeypatch.syspath_prepend(str(tmp_path))
    score = runpy.run_path(str(tmp_path / "grade.py"))["score"]
    reference = json.loads((tmp_path / "config.json").read_text())["gold_answer_json"]
    assert binding.controls.golden
    assert score(binding.controls.golden(task).event.content, reference) == 1
    assert score("<answer>G</answer>", reference) == 0
    assert score("Bases 0-2 are AAC.\n<answer>G</answer>", reference) == 0


def test_if_uses_released_constraints_without_a_reference_completion():
    config = load_ingest_config(Path(__file__).parent / "fixtures" / "finedna-if.json")
    binding = load_converter(config.converter_module)
    source = Source(
        dataset=config.upstream.repository,
        revision=config.upstream.revision,
        row=f"{config.upstream.path}:0",
        importer_revision="fixture",
    )
    context = ConversionContext(
        {}, EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="/fixture/lock")
    )
    constraints = {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [None]}
    prompt = [{"role": "user", "content": "Describe a sunset without commas."}]
    data = {
        "task_group": "if",
        "prompt": prompt,
        "verifier_metadata": json.dumps({**constraints, "prompt": "Unused metadata copy"}),
        "answer_text": None,
    }
    assert binding.select and binding.select(data, context)
    task = binding.convert(RawRow("fixture", source, data), context)
    assert isinstance(task, TaskSpec)
    assert [event.model_dump(include={"role", "content"}) for event in task.context.events] == prompt
    contract = next(resource for resource in task.resources.verifier if resource.path == "config.json")
    assert json.loads(resource_bytes(contract)) == constraints
    assert binding.controls.golden is None
