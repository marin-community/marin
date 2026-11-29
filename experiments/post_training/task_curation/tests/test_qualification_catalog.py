# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Partial re-seals retain other plans and cannot fall back past a measured failure."""

import pytest

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.qualification_catalog import (
    publish_catalog,
    read_qualifications,
)
from experiments.post_training.task_curation.release_stages.reverification_index import collect_index, publish_index
from experiments.post_training.task_curation.tests.reverification_fixtures import pass_evidence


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
