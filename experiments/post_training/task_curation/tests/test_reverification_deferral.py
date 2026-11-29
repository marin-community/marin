# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Staged work retains the deferred source's hold and append-only task ruling."""

from pathlib import Path

import pytest
from finestore.rl.curation import ContentEvidenceReference, RuledTaskExclusion

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.qualification_catalog import (
    QualificationCatalogRelocation,
    QualificationDeferralCatalog,
    publish_catalog,
    publish_deferrals,
    read_qualifications,
    regionalize_deferral_requests,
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
    staged_request = ArtifactRef.model_validate(read_ref(held)["request"])
    assert staged_request.uri != request.uri and staged_request.sha256 == request.sha256
    request_path = Path(request.uri)
    original_bytes = request_path.read_bytes()
    legacy = seal(
        str(tmp_path / "legacy-local-dependency.json"),
        QualificationDeferralCatalog(previous=catalog, request=request).model_dump(mode="json"),
    )
    migrated = regionalize_deferral_requests(legacy, str(tmp_path / "worker-catalog"))
    request_path.unlink()
    staged = read_qualifications(migrated)
    assert staged.deferrals == collection.deferrals
    assert staged.row_exclusions == collection.row_exclusions
    assert staged.passes == collection.passes
    relocation = next((tmp_path / "worker-catalog/relocations").glob("*.json"))
    archived_request = ArtifactRef.model_validate(read_ref(migrated)["request"])
    assert Path(archived_request.uri).read_bytes() == original_bytes
    receipt = QualificationCatalogRelocation.model_validate_json(relocation.read_bytes())
    assert receipt.original == legacy and receipt.staged == migrated
    assert receipt.requests[0].original == request and receipt.requests[0].staged == archived_request
    request_path.write_bytes(original_bytes)
    retry_ruling = seal(
        str(tmp_path / "retry-ruling.json"),
        {
            "decision": "staged-reverification",
            "sources": ["Fixture:A"],
            "publication_job": "registered-publication-v2",
            "coordinator_message_id": "fixture-retry-approval",
            "retry_of": deferred.model_dump(mode="json"),
        },
    )
    retry = deferred.model_copy(
        update={
            "publication_job": "registered-publication-v2",
            "ruling": ContentEvidenceReference.model_validate(retry_ruling.model_dump()),
        }
    )
    retry_request = seal(
        str(tmp_path / "retry-request.json"), ReverificationDeferrals(sources=(retry,)).model_dump(mode="json")
    )
    retried = read_qualifications(publish_deferrals(migrated, retry_request, str(tmp_path / "retry-catalog")))
    assert retried.deferrals["Fixture:A"] == retry
    assert retried.row_exclusions == staged.row_exclusions and retried.passes == staged.passes
    foreign = retry.model_copy(
        update={"current_input": retry.current_input.model_copy(update={"dataset_revision": "b" * 40})}
    )
    foreign_request = seal(
        str(tmp_path / "foreign-input.json"), ReverificationDeferrals(sources=(foreign,)).model_dump(mode="json")
    )
    with pytest.raises(ValueError, match="existing qualified input"):
        publish_deferrals(migrated, foreign_request, str(tmp_path / "foreign-catalog"))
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
