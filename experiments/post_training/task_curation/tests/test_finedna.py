# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.models import GraderMachine, PlainText, TaskSpec, VerifyitGrader, task_subset, verifyit_spec
from taskcompendium.pipeline.conversion import row_source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow, Reply, SourceRecipe
from taskcompendium.pipeline.sources import conversion_shards, staged_file_rows
from taskcompendium.submission import submission_instruction
from verifyit.grade import grade
from verifyit.spec import McqSpec

from experiments.post_training.task_curation.datasets.finedna import genomeqa, genomeqa_overlap
from experiments.post_training.task_curation.pipeline import source_recipe
from experiments.post_training.task_curation.tests.conversion import fixture_context


def genomeqa_recipe() -> tuple[SourceRecipe, ConversionContext]:
    (source,) = genomeqa.sources()
    assert source.config is not None
    context = fixture_context(source.config)
    return source_recipe(source.config, {}, context.grader_environment), context


def test_select_and_grade_genomeqa(tmp_path: Path):
    recipe, context = genomeqa_recipe()
    prompt = [
        {"role": "system", "content": "Use the choices."},
        {"role": "user", "content": "Is K562 chromatin open?\nA) Closed\nB) Open\nC) Unknown"},
    ]
    path = tmp_path / genomeqa.SHARD
    path.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [{"task_group": group, "prompt": prompt, "answer_text": "B"} for group in ("bio_mcq", "genomeqa")]
        ),
        path,
    )
    (shard,) = conversion_shards(str(tmp_path), recipe.source)
    (selected,) = staged_file_rows(str(tmp_path), shard, recipe.source, context)
    assert selected["locator"] == f"{genomeqa.SHARD}:1"
    task = recipe.convert(RawRow("fixture", row_source(recipe, selected["locator"]), selected["data"]), context)
    assert isinstance(task, TaskSpec)
    assert task_subset(task) == "genomeqa/k562_chromatin"
    assert [event.model_dump(include={"role", "content"}) for event in task.context.events] == prompt
    assert "ANSWER: <letter>" in submission_instruction(task.answer_format)
    assert isinstance(task.grader, VerifyitGrader) and isinstance(task.grader.placement, GraderMachine)
    spec = verifyit_spec(task.grader)
    assert spec == McqSpec(expected="B", options=3)
    assert recipe.controls and recipe.controls.golden
    golden = recipe.controls.golden(task)
    assert isinstance(golden, Reply) and golden.event.content == "B"
    for reply, reward in [
        (golden.event.content, 1),
        ("Explanation.\nANSWER: B", 1),
        ("Answer: **B**", 1),
        ("ANSWER: A", 0),
    ]:
        (tmp_path / "answer.txt").write_text(reply)
        assert grade(spec, tmp_path, tmp_path).reward == reward


@pytest.mark.parametrize(
    ("system", "question"),
    [
        ("End with Answer: <letter>.", "Is K562 chromatin open?"),
        ("Use the choices.", "Is K562 chromatin open?\nEnd with ANSWER: <letter>."),
    ],
)
def test_genomeqa_preserves_existing_answer_instructions(system, question):
    recipe, context = genomeqa_recipe()
    prompt = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{question}\nA) Closed\nB) Open"},
    ]
    data = {"prompt": prompt, "answer_text": "B"}
    task = recipe.convert(RawRow("fixture", row_source(recipe, f"{genomeqa.SHARD}:0"), data), context)
    assert isinstance(task, TaskSpec)
    assert [event.model_dump(include={"role", "content"}) for event in task.context.events] == prompt
    assert submission_instruction(task.answer_format) == submission_instruction(PlainText())


@pytest.mark.parametrize(("original_index", "eval_rows"), [(3901, (2170,)), (19384, (168, 2338))])
def test_genomeqa_holdout_follows_the_prompt_in_a_reordered_shard(original_index, eval_rows):
    recipe, context = genomeqa_recipe()
    # Pinned FineDNA RL mix rows. One embeds a shorter input, the other also matches a reverse complement.
    fixtures = json.loads((Path(__file__).parent / "fixtures/finedna_genomeqa.json").read_text())
    row = RawRow("fixture", row_source(recipe, f"{genomeqa.SHARD}:0"), fixtures[str(original_index)])
    result = recipe.convert(row, context)
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.UNSUPPORTED
    assert result.reason == "held_out_sequence"
    for index in eval_rows:
        assert f"/binary/train:{index}" in result.detail

    retained = {
        "prompt": [{"role": "user", "content": "Is this an enhancer or promoter?\nA) Enhancer\nB) Promoter"}],
        "answer_text": "A",
    }
    other = RawRow("fixture", row_source(recipe, f"{genomeqa.SHARD}:{original_index}"), retained)
    assert isinstance(recipe.convert(other, context), TaskSpec)


def test_motif_question_with_a_transcription_factor_and_distractors():
    prompt = "Answer the following question.\nWhich motif matches this transcription factor?\nA) K562\nB) Other"
    assert genomeqa.subtask_id(prompt) == "genomeqa/tf_motif"


def test_genomeqa_overlap_requires_the_whole_input_in_either_orientation():
    evaluation = {
        "binary": [
            {"question": "A" * 50 + "C", "options": []},
            {"question": "A" * 50 + "G", "options": []},
            {"question": "Choose", "options": ["T" * 50 + "C"]},
        ]
    }
    prompt = [
        {"role": "system", "content": "C" + "a" * 50 + "CT"},
        {"role": "user", "content": "G" + "A" * 50},
    ]
    training = [{"task_group": "genomeqa", "prompt": prompt}]
    assert list(genomeqa_overlap.holdouts(training, evaluation).values()) == [[0, 2]]


@pytest.mark.parametrize("pin", ["RELEASE", "EVAL_REVISION"])
def test_new_pin_requires_a_new_genomeqa_holdout_audit(monkeypatch, pin):
    data = {"prompt": [{"role": "user", "content": "K562 chromatin?\nA) Open\nB) Closed"}], "answer_text": "A"}
    recipe, context = genomeqa_recipe()
    locator = f"{genomeqa.SHARD}:0"
    assert isinstance(recipe.convert(RawRow("fixture", row_source(recipe, locator), data), context), TaskSpec)

    monkeypatch.setattr(genomeqa, pin, "new-revision")
    recipe, context = genomeqa_recipe()
    with pytest.raises(ValueError):
        recipe.convert(RawRow("fixture", row_source(recipe, locator), data), context)
