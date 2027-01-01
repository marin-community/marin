# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib

from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.grader import grader_config
from taskcompendium.models import ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import procedural_pile
from experiments.post_training.task_curation.sources import all_sources, runnable_sources
from experiments.post_training.task_curation.tests.conversion import fixture_context

ROW = {
    "task": "coreference",
    "prompt": "Which person is introduced first?",
    "answer": "John",
    "metadata": '{"sentences": "..."}',
    "level": 2,
    "mode": "instruct",
}


def _row(**overrides) -> RawRow:
    return RawRow(
        "reasoning-core_procedural-pile:1",
        Source(dataset="fixture", revision="pin", row="data/train-00000.parquet:0", importer_revision="1"),
        {**ROW, **overrides},
    )


def _context():
    return fixture_context(procedural_pile.sources()[0].config)


def _prompt_selecting(selected: bool) -> str:
    for index in range(10_000):
        prompt = f"prompt-{index}"
        digest = hashlib.sha256(f"coreference\0{prompt}".encode()).digest()
        if (int.from_bytes(digest[:4], "big") % procedural_pile.SAMPLE_MODULUS == 0) is selected:
            return prompt
    raise AssertionError("no prompt found")


def test_conversion_binds_the_release_prompt_and_entry_to_the_scorer_script() -> None:
    task = procedural_pile.convert(_row(), _context())

    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == ROW["prompt"]
    assert isinstance(task.grader, ScriptGrader)
    config = grader_config(task)
    assert config["entry"] == {
        "task": "coreference",
        "prompt": ROW["prompt"],
        "answer": "John",
        "metadata": ROW["metadata"],
        "level": 2,
        "mode": "instruct",
    }
    assert task.tags == ("rlvr", "single-turn", "reasoning", "procedural")
    assert task.labels == {"source_id": procedural_pile.SOURCE_ID, "task": "coreference", "level": "2"}


def test_golden_control_replies_with_the_canonical_answer() -> None:
    task = procedural_pile.convert(_row(), _context())

    assert isinstance(task, TaskSpec)
    submission = procedural_pile.CONTROLS.golden(task)
    assert submission is not None
    assert submission.event.content == "John"


def test_missing_prompt_or_non_integer_level_is_a_source_defect() -> None:
    prompt = procedural_pile.convert(_row(prompt="   "), _context())
    level = procedural_pile.convert(_row(level="2"), _context())

    assert isinstance(prompt, ImportRejection) and prompt.reason == "missing_prompt"
    assert isinstance(level, ImportRejection) and level.reason == "invalid_level"


def test_selection_is_a_stable_hash_subset() -> None:
    context = _context()
    kept = _row(prompt=_prompt_selecting(True))
    dropped = _row(prompt=_prompt_selecting(False))

    assert procedural_pile.selected(kept.data, context) is True
    assert procedural_pile.selected(dropped.data, context) is False
    assert procedural_pile.selected(kept.data, context) is True


def test_license_receipt_is_the_cards_cc_by() -> None:
    receipt = procedural_pile.license_receipt()

    assert receipt.classification is LicenseClass.PERMISSIVE
    check = check_license(receipt)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
    [evidence] = receipt.evidence
    assert evidence.license_ids == ["cc-by-4.0"]
    assert evidence.quoted_lines == ["license: cc-by-4.0"]


def test_source_is_declared_runnable_sampled_and_pins_the_scorer_environment() -> None:
    declared = all_sources()
    [source] = procedural_pile.sources()

    assert declared[source.info.id].config == source.config
    assert source.name in runnable_sources()
    dataset = source.dataset
    assert dataset is not None
    assert (dataset.name, dataset.revision) == (procedural_pile.REPO, procedural_pile.REVISION)
    assert source.config.source.select is procedural_pile.selected
    assert len(source.config.source.files) == procedural_pile.TRAIN_SHARDS == 99
    assert source.config.source.files[0] == "data/train-00000.parquet"
    assert source.config.source.files[-1] == "data/train-00098.parquet"
    assert source.config.grader is procedural_pile.PROCEDURAL_PILE_GRADER
    assert source.config.grader.requirements == ("reasoning-core==0.5.1",)
    assert source.config.controls is procedural_pile.CONTROLS
    source.require_license()
