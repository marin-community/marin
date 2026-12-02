# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A ruled sealed-admission carry clears exactly its own unavailable check."""

import pytest

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.qualification_catalog import (
    admission_catalog,
    publish_admissions,
    publish_catalog,
    read_qualifications,
)
from experiments.post_training.task_curation.release_stages.reverification_admission import (
    read_admissions,
)
from experiments.post_training.task_curation.release_stages.reverification_index import (
    collect_index,
    publish_conclusive_selection,
    publish_index,
)
from experiments.post_training.task_curation.tests.reverification_fixtures import (
    combined_pass_evidence,
    pass_evidence,
)

RULING = {
    "decision": "carry-sealed-admission",
    "sources": ["Fixture:B"],
    "coordinator_message_id": "fixture-ruling",
}


def passed_index(path, source_id):
    return publish_index(collect_index(*pass_evidence(path, "passed", source_id=source_id)), str(path / "index"))


def selection_with_unavailable(tmp_path):
    """A conclusive selection whose Fixture:B row is UNAVAILABLE (the v2 receipt shape)."""
    artifacts = combined_pass_evidence(
        tmp_path / "mixed", {"Fixture:A": "passed", "Fixture:B": "unavailable", "Fixture:C": "failed"}
    )
    index = collect_index(*artifacts)
    selected = publish_conclusive_selection(index, str(tmp_path / "selection"))
    return selected, artifacts[0], artifacts


def admission_request(tmp_path, evidence, *, decision=RULING, comparison_override=None, source="Fixture:B"):
    """Build a carry request bound to one frozen pass's unavailable comparison."""
    plan_ref, _preparation, controls = evidence
    plan = read_ref(plan_ref)
    ruling = seal(str(tmp_path / "ruling.json"), decision)
    frozen = next(row for row in plan["sources"] if row["source_id"] == source)
    comparison = next(row["comparison"] for row in read_ref(controls)["results"] if row["source_id"] == source)
    request = {
        "kind": "atlas-reverification-admissions-v1",
        "sources": [
            {
                "source_id": source,
                "current_input": frozen["current_input"],
                "plan": plan_ref.model_dump(mode="json"),
                "comparison": comparison_override or comparison,
                "ruling": ruling.model_dump(mode="json"),
                "basis": "Old arm 32/32 conclusive; current arm infra-unavailable with zero changed tasks.",
            }
        ],
    }
    return seal(str(tmp_path / "admissions.json"), request)


def test_admission_clears_exactly_its_own_unavailable_check(tmp_path):
    selected, _plan_ref, artifacts = selection_with_unavailable(tmp_path)
    previous = passed_index(tmp_path / "old", "Fixture:B")
    head = publish_catalog(previous, selected, str(tmp_path / "catalog"))
    assert read_qualifications(head).unavailable

    request = admission_request(tmp_path / "req", artifacts)
    carried = read_admissions(request)
    assert "Fixture:B" in carried

    with_head = publish_admissions(head, request, str(tmp_path / "catalog"))
    collection = read_qualifications(with_head)
    assert not collection.unavailable
    assert "Fixture:B" in collection.admissions
    # Other sources' decisions are untouched: A and C still own their selection rows.
    assert collection.owners["Fixture:A"].reference == selected
    assert collection.owners["Fixture:C"].reference == selected


def test_admission_requires_its_unavailable_check_in_the_chain(tmp_path):
    _, _, artifacts = selection_with_unavailable(tmp_path)
    request = admission_request(tmp_path / "req", artifacts)
    read_admissions(request)
    unrelated = passed_index(tmp_path / "unrelated", "Fixture:A")
    with pytest.raises(ValueError, match="same pass"):
        admission_catalog(unrelated, request)


def test_admission_requires_unavailable_comparison_state(tmp_path):
    _, _, artifacts = selection_with_unavailable(tmp_path)
    request = admission_request(tmp_path / "req", artifacts, decision={"decision": "staged-reverification"})
    with pytest.raises(ValueError, match="carry ruling"):
        read_admissions(request)


def test_admission_requires_conclusive_old_arm(tmp_path):
    _, _, artifacts = selection_with_unavailable(tmp_path)
    comparison_ref = ArtifactRef.model_validate(
        next(row["comparison"] for row in read_ref(artifacts[2])["results"] if row["source_id"] == "Fixture:B")
    )
    document = read_ref(comparison_ref)
    old = read_ref(ArtifactRef.model_validate(document["old"]))
    tasks = list(old["tasks"])
    tasks[0] = {**tasks[0], "state": "unavailable", "outcome": None}
    broken_ref = seal(str(tmp_path / "broken-old.json"), old | {"tasks": tasks})
    document["old"] = broken_ref.model_dump(mode="json")
    replaced = seal(str(tmp_path / "replaced-comparison.json"), document)
    request = admission_request(tmp_path / "req", artifacts, comparison_override=replaced.model_dump(mode="json"))
    with pytest.raises(ValueError, match="fully conclusive old arm"):
        read_admissions(request)


def test_admission_requires_zero_changed_tasks(tmp_path):
    drift = combined_pass_evidence(tmp_path / "drift", {"Fixture:B": "failed"})
    request = admission_request(tmp_path / "req", drift)
    with pytest.raises(ValueError, match="zero changed tasks"):
        read_admissions(request)
