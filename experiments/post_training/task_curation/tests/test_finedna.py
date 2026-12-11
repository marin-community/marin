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

from experiments.post_training.task_curation.datasets.finedna import (
    basic_dna,
    dna_skills,
    genomeqa,
    release,
    seqrecqa_position,
)
from experiments.post_training.task_curation.datasets.finedna.basic_grade import score as score_basic
from experiments.post_training.task_curation.datasets.finedna.position_grade import score as score_position
from experiments.post_training.task_curation.datasets.finedna.scorers.carbon_verify import (
    chk_positions_set,
    claims_ok,
)
from experiments.post_training.task_curation.pipeline import source_recipe
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task, fixture_context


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


@pytest.mark.parametrize(
    ("instruction", "reply", "expected_reward"),
    [
        ("Report the GC percentage.", "44.04%", 1),
        ("Report the GC percentage.", "44.06%", 0),
        ("Report the GC percentage.", "44% or 49%", 0),
        ("Show your work. End with Answer: X.", "44%", 0),
        ("Show your work. End with Answer: X.", "Answer: 44%", 0),
        ("Show your work. End with Answer: X.", "11 of 25 bases.\nAnswer: 44%", 1),
        ("Could you show your working?", "44%", 0),
        ("Could you show your working?", "11 of 25 bases.\n44%", 1),
        ("Step by step would be great.", "44%", 0),
        ("Please walk me through it.", "44%", 0),
        ("Talk me through the steps.", "11 of 25 bases.\n44%", 1),
        ("Use the format Answer: X.", "44%", 0),
        ("Use the format Answer: X.", "Answer: 44%", 1),
    ],
)
def test_basic_dna_reward_respects_prompt_format(instruction, reply, expected_reward):
    recipe = basic_dna.source().config
    assert recipe is not None
    task = converted_task(
        recipe,
        {
            "task_group": "basic_dna",
            "task_type": "gc_content",
            "prompt": [{"role": "user", "content": instruction}],
            "answer_text": "44%",
        },
    )
    assert score_basic(reply, **grader_config(task)) == expected_reward


@pytest.mark.parametrize(
    ("kind", "reference", "correct", "incorrect"),
    [
        ("first_atg_frame", "Frame +2", ["+2"], ["+1", "Phase +2"]),
        ("splice_phase", "Phase 1", ["1"], ["2", "Frame 1"]),
        ("aligned_complement", "TAC", ["TAC", "3\N{PRIME}-TAC-5\N{PRIME}"], ["5'-TAC-3'", "3'-TAC-3'"]),
        ("reverse_complement", "GTA", ["GTA", "5'-GTA-3'"], ["3'-GTA-5'", "G5'TA"]),
        ("transcription_template", "GCU", ["5'-GCU-3'"], ["3'-GCU-5'"]),
        ("trna_anticodon_3to5", "GUA", ["3'-GUA-5'"], ["5'-GUA-3'"]),
        ("pyrimidine_count", "2", ["2"], ["2%", "2 amino acids", "2.04"]),
        ("gc_content", "44%", ["44.05%"], ["44 °C", "44.06%"]),
        ("wallace_tm", "22 °C", ["22", "22 C"], ["22%", "22.1 °C"]),
        ("orf_amino_acid_count", "2 amino acids", ["2"], ["2%", "2.04 amino acids"]),
        ("restriction_enzyme_identity", "NotI, PstI", ["NotI and PstI"], ["PstI, NotI"]),
        (
            "nr_spacing",
            "TR/RXR (thyroid hormone receptor; also LXR/RXR) (DR4)",
            ["TR/RXR (DR4)", "LXR/RXR"],
            ["TR/RXR (DR2)", "TR/RXR or VDR/RXR (DR4)"],
        ),
        (
            "mutation_effect",
            "Binding likely retained, since the motif still matches the consensus",
            ["Binding retained", "Binding likely retained"],
            ["Binding retained or completely lost"],
        ),
    ],
)
def test_basic_dna_accepts_complete_answers_in_each_format(kind, reference, correct, incorrect):
    for prefix in ("", "Answer: ", "My result follows.\nAnswer: "):
        for answer in correct:
            assert score_basic(prefix + answer, reference, kind, False, False) == 1
        for answer in incorrect:
            assert score_basic(prefix + answer, reference, kind, False, False) == 0


@pytest.mark.parametrize(
    ("instruction", "correct", "incorrect"),
    [
        ("Give the result in <answer> tags.", "<answer>G</answer>", "Answer: G"),
        ("Finish with Answer: X.", "Answer: G", "G"),
        ("Which base occupies position 3?", "G", "A or G"),
    ],
)
def test_dna_skills_lookup_with_optional_evidence(tmp_path, monkeypatch, instruction, correct, incorrect):
    recipe = dna_skills.source().config
    assert recipe is not None
    gold = {"task": "base_at", "answer": "G", "seq": "ACGT", "x1": 3}
    prompt = [
        {"role": "user", "content": "ACGT. " + instruction},
        {"role": "assistant", "content": "I get G."},
        {"role": "user", "content": "Please double-check."},
    ]
    task = converted_task(
        recipe,
        {
            "task_group": "dna_skills",
            "prompt": prompt,
            "gold_answer_json": json.dumps({"task": "pushback", "inner": gold}),
        },
    )
    assert [m.content for m in task.context.events] == [t["content"] for t in prompt]
    for resource in task.resources.verifier:
        dest = tmp_path / resource.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resource_bytes(resource))
    monkeypatch.syspath_prepend(str(tmp_path))
    score = runpy.run_path(str(tmp_path / "grade.py"))["score"]
    config = json.loads((tmp_path / "config.json").read_text())
    assert score(correct, **config) == 1
    assert score("Bases 1-4 are ACGT.\n" + correct, **config) == 1
    assert score("Bases 1-4 are AAAA.\n" + correct, **config) == 0
    assert score(incorrect, **config) == 0


def test_dna_skills_exclusions_follow_the_underlying_question():
    recipe = dna_skills.source().config
    assert recipe is not None
    result = convert_row(
        recipe, {"task_group": "dna_skills", "gold_answer_json": {"task": "pushback", "inner": {"task": "design"}}}
    )
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.UNSUPPORTED


@pytest.mark.parametrize(
    ("reply", "positions", "correct"),
    [
        ("252,2424", [252, 2424], True),
        ("252, 2,424", [252, 2424], True),
        ("2,424", [2424], True),
        ("252,2425", [252, 2424], False),
        ("252,,2424", [252, 2424], False),
        ("252,2424,252", [252, 2424], False),
    ],
)
def test_motif_coordinates_accept_compact_lists_and_grouped_numbers(reply, positions, correct):
    assert chk_positions_set(reply, {"answer_set": positions}) == correct


def test_coordinate_evidence_allows_the_true_difference():
    gold = {"task": "genomic_pos", "numbers": [848328, 848626, 299]}
    assert claims_ok("The difference is 298. Adding one gives 299.", ["ACGT"], gold=gold)
    assert not claims_ok("The difference is 299. Adding one gives 298.", ["ACGT"], gold=gold)
    assert claims_ok("848,626 \N{MINUS SIGN} 848,300 = 326. 326 - 28 + 1 = 299.", ["ACGT"], gold=gold)
    assert not claims_ok("848,626 - 848,328 = 299.", ["ACGT"], gold=gold)
    assert not claims_ok("The difference is 297. Adding one gives 299.", ["ACGT"], gold=gold)
