# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Partial re-seals retain other plans and cannot fall back past a measured failure."""

import pytest

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import read_ref
from experiments.post_training.task_curation.release_stages.qualification_catalog import (
    publish_catalog,
    read_qualifications,
)
from experiments.post_training.task_curation.release_stages.reverification_index import (
    QualificationSelection,
    collect_index,
    publish_conclusive_selection,
    publish_index,
)
from experiments.post_training.task_curation.tests.reverification_fixtures import combined_pass_evidence, pass_evidence


def passed_index(path, source_id):
    return publish_index(collect_index(*pass_evidence(path, "passed", source_id=source_id)), str(path / "index"))


def test_partial_reseal_retains_other_source_and_new_failure_supersedes_old_pass(tmp_path):
    old = passed_index(tmp_path / "old", "Fixture:A")
    other = passed_index(tmp_path / "other", "Fixture:B")
    previous = publish_catalog(old, other, str(tmp_path / "catalog"))
    failed = publish_index(
        collect_index(*pass_evidence(tmp_path / "new", "failed", source_id="Fixture:A")), str(tmp_path / "new/index")
    )
    current = publish_catalog(previous, failed, str(tmp_path / "catalog"))
    collection = read_qualifications(current)
    owners = collection.owners
    assert owners["Fixture:B"].reference == other
    assert owners["Fixture:A"].reference == failed
    assert "Fixture:A" in owners["Fixture:A"].index.demotions
    assert "Fixture:A" not in owners["Fixture:A"].index.qualified
    assert "Fixture:B" in owners["Fixture:B"].index.qualified
    original = read_qualifications(old)
    assert "Fixture:A" in original.owners["Fixture:A"].index.qualified
    assert [entry.reference for entry in collection.passes] == [old, other, failed]
    assert owners["Fixture:B"].plan.sources[0].source_id == "Fixture:B"


def test_blocked_or_forged_addition_cannot_replace_original_qualification(tmp_path):
    old = passed_index(tmp_path / "old", "Fixture:A")
    artifacts = pass_evidence(tmp_path / "missing", "unavailable", source_id="Fixture:B")
    blocked = collect_index(*artifacts)
    blocked_ref = seal(str(tmp_path / "blocked.json"), blocked.model_dump(mode="json"))
    with pytest.raises(ValueError, match="blocked"):
        publish_catalog(old, blocked_ref, str(tmp_path / "catalog"))
    assert not (tmp_path / "catalog").exists()
    valid = read_qualifications(old).passes[0].index
    forged = valid.model_dump(mode="json")
    forged["qualified"]["Fixture:A"]["definition"]["definition_sha256"] = "f" * 64
    forged_ref = seal(str(tmp_path / "forged.json"), forged)
    with pytest.raises(ValueError, match="differ"):
        publish_catalog(old, forged_ref, str(tmp_path / "catalog"))
    assert read_qualifications(old).owners["Fixture:A"].reference == old


def test_conclusive_selection_preserves_failures_and_blocks_old_pass_fallback_until_reseal(tmp_path):
    old = passed_index(tmp_path / "old", "Fixture:B")
    artifacts = combined_pass_evidence(
        tmp_path / "mixed", {"Fixture:A": "passed", "Fixture:B": "unavailable", "Fixture:C": "failed"}
    )
    index = collect_index(*artifacts)
    selected = publish_conclusive_selection(index, str(tmp_path / "selection"))
    current = publish_catalog(old, selected, str(tmp_path / "catalog"))

    collection = read_qualifications(current)
    assert collection.owners["Fixture:A"].reference == selected
    assert collection.owners["Fixture:C"].index.demotions["Fixture:C"]
    assert collection.owners["Fixture:B"].reference == old
    assert collection.unavailable == {"Fixture:B": (selected, index.unavailable["Fixture:B"])}
    assert collection.owners["Fixture:A"].source_ids == {"Fixture:A", "Fixture:C"}

    forged = QualificationSelection.model_validate(read_ref(selected)).model_copy(update={"source_ids": ("Fixture:A",)})
    forged_ref = seal(str(tmp_path / "omitted-failure.json"), forged.model_dump(mode="json"))
    with pytest.raises(ValueError, match="every conclusive decision"):
        publish_catalog(old, forged_ref, str(tmp_path / "forged-catalog"))

    later = passed_index(tmp_path / "later", "Fixture:B")
    resolved = read_qualifications(publish_catalog(current, later, str(tmp_path / "catalog")))
    assert not resolved.unavailable
    assert resolved.owners["Fixture:B"].reference == later
    assert read_qualifications(current).unavailable


def test_admission_blocked_pass_cannot_publish_any_source_selection(tmp_path):
    plan, preparation, controls = pass_evidence(tmp_path / "pass", "passed")
    blocked = {**read_ref(controls), "admission_blocked": "A provider request has unresolved ownership"}
    controls = seal(str(tmp_path / "blocked-controls.json"), blocked)
    index = collect_index(plan, preparation, controls)
    with pytest.raises(ValueError, match="ownership blocks"):
        publish_conclusive_selection(index, str(tmp_path / "selected"))
    assert not (tmp_path / "selected/qualification-selections").exists()
