# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Staged work retains the deferred source's hold and append-only task ruling."""

import pytest
from finestore.rl.curation import ContentEvidenceReference, RuledTaskExclusion

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.qualification_catalog import (
    publish_catalog,
    publish_deferrals,
    read_qualifications,
)
from experiments.post_training.task_curation.release_stages.reverification_deferral import (
    ReverificationDeferral,
    ReverificationDeferrals,
    validated_deferrals,
)
from experiments.post_training.task_curation.release_stages.reverification_index import collect_index, publish_index
from experiments.post_training.task_curation.tests.reverification_fixtures import pass_evidence


def test_partial_pass_preserves_deferral_and_task_ruling_past_a_later_source_decision(tmp_path):
    old = publish_index(
        collect_index(*pass_evidence(tmp_path / "old", "passed", source_id="Fixture:A")), str(tmp_path / "old/index")
    )
    original = read_qualifications(old).owners["Fixture:A"].index.qualified["Fixture:A"]
    ruling = seal(
        str(tmp_path / "ruling.json"),
        {
            "decision": "staged-reverification",
            "sources": ["Fixture:A"],
            "publication_job": "registered-publication",
            "coordinator_message_id": "fixture-approval",
        },
    )
    row = RuledTaskExclusion(
        task_id="task",
        reason="environment-build-failed",
        ruling="Fixture row ruling",
        evidence=[ContentEvidenceReference.model_validate(ruling.model_dump())],
    )
    deferred = ReverificationDeferral(
        source_id="Fixture:A",
        current_input=original.current_input,
        required_exclusions=(row,),
        publication_job="registered-publication",
        ruling=ruling.model_dump(),
    )
    request = seal(str(tmp_path / "request.json"), ReverificationDeferrals(sources=(deferred,)).model_dump(mode="json"))
    report = {
        "checks": [
            {"source_id": "Fixture:A", "check": check, "state": state}
            for check, state in (("grader", "REVERIFICATION_REQUIRED"), ("task-exclusions", "UNAVAILABLE"))
        ]
    }
    evidence = {
        "census": {"Fixture:A": {"declaration": {"actor_census_input": original.current_input.model_dump(mode="json")}}},
        "row_exclusions": {"Fixture:A": [row.model_dump(mode="json")]},
    }
    assert validated_deferrals(request, report, evidence) == {"Fixture:A": deferred}
    moved = {
        **evidence,
        "census": {
            "Fixture:A": {
                "declaration": {
                    "actor_census_input": {
                        **original.current_input.model_dump(mode="json"),
                        "dataset_revision": "moved-pin",
                    }
                }
            }
        },
    }
    with pytest.raises(ValueError, match="exact measured input"):
        validated_deferrals(request, report, moved)
    partial = publish_index(
        collect_index(
            *pass_evidence(tmp_path / "partial", "passed", source_id="Fixture:B", deferred={"Fixture:A": deferred})
        ),
        str(tmp_path / "partial/index"),
    )
    catalog = publish_catalog(old, partial, str(tmp_path / "catalog"))
    held = publish_deferrals(catalog, request, str(tmp_path / "catalog"))
    collection = read_qualifications(held)
    assert collection.deferrals["Fixture:A"] == deferred
    assert len(collection.passes) == 2
    assert collection.owners["Fixture:A"].reference == partial
    assert "Fixture:A" not in collection.owners["Fixture:A"].index.qualified
    assert collection.owners["Fixture:A"].index.deferred["Fixture:A"] == deferred
    assert collection.row_exclusions["Fixture:A"] == (row,)
    later = publish_index(
        collect_index(*pass_evidence(tmp_path / "later", "failed", source_id="Fixture:A")), str(tmp_path / "later/index")
    )
    latest_ref = publish_catalog(held, later, str(tmp_path / "catalog"))
    latest = read_qualifications(latest_ref)
    assert latest.owners["Fixture:A"].reference == later
    assert "Fixture:A" not in latest.owners["Fixture:A"].index.deferred
    assert "Fixture:A" in latest.owners["Fixture:A"].index.demotions
    assert latest.row_exclusions["Fixture:A"] == (row,)
    assert latest.deferral_resolutions["Fixture:A"] == later
    assert latest.deferrals["Fixture:A"] == deferred
    with pytest.raises(ValueError, match="superseded this staged ruling"):
        publish_deferrals(latest_ref, request, str(tmp_path / "catalog"))
