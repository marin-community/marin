# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The fingerprint refresh rebinds one entry to the current declaration projection."""

import json
from pathlib import Path

import pytest
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.fingerprint_refresh import (
    RefreshPlan,
    on_disk_pointers,
    refresh_plan,
)
from experiments.post_training.task_curation.ingest_stages.registry_update import (
    FINGERPRINT_POINTER,
    LOCATOR_POINTER,
)

SOURCE = "TaskTrove:fixture-stale-fingerprint-v1"
SURVEY_SHA = "1" * 64


def pointers_document(revision: str) -> dict:
    return {
        "repo": "open-athena/fixture-registry",
        "revision": revision,
        "path": "registry-objects/fixture.json",
        "sha256": SURVEY_SHA,
    }


@pytest.fixture
def checkout(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    for name in (FINGERPRINT_POINTER, LOCATOR_POINTER):
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(pointers_document("a" * 40), indent=2) + "\n")
    return checkout


def stale_declaration() -> dict:
    return {
        "id": SOURCE,
        "dataset_id": "open-athena/fixture-source-v1",
        "dataset_revision": "b" * 40,
        "pipeline": None,
    }


def test_refresh_plan_binds_the_current_projection(tmp_path, checkout, monkeypatch):
    from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference

    survey = {"fingerprints": {SOURCE: {"version": 1, "seed": 0}}}
    monkeypatch.setattr("experiments.post_training.task_curation.fingerprint_refresh.read_ref", lambda ref: survey)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.fingerprint_refresh.source_declarations",
        lambda checkout: {SOURCE: stale_declaration()},
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.fingerprint_refresh.read_fingerprints",
        lambda fingerprints: {
            SOURCE: FingerprintReference(
                uri="s3://fixture/registry-objects/fixture.json", sha256=SURVEY_SHA, input_sha256="2" * 64
            )
        },
    )
    plan = refresh_plan(SOURCE, checkout)
    assert plan.source_id == SOURCE
    assert plan.refreshed_input_sha256 == canonical_sha256(
        __import__(
            "experiments.post_training.task_curation.source_duplicate_ci",
            fromlist=["fingerprint_input"],
        ).fingerprint_input(stale_declaration()).model_dump(mode="json")
    )
    assert plan.survey_uri.endswith("registry-objects/fixture.json")
    assert plan.survey_sha256 == SURVEY_SHA


def test_refresh_plan_refuses_an_current_entry(tmp_path, checkout, monkeypatch):
    """A current entry needs no refresh; the tool must not stage a no-op CAS."""
    monkeypatch.setattr(
        "experiments.post_training.task_curation.fingerprint_refresh.source_declarations",
        lambda checkout: {SOURCE: stale_declaration()},
    )
    # The index map already binds the projection the current declaration produces.
    from experiments.post_training.task_curation.source_duplicate_ci import (
        FingerprintReference,
        fingerprint_input,
    )

    current = canonical_sha256(fingerprint_input(stale_declaration()).model_dump(mode="json"))
    monkeypatch.setattr(
        "experiments.post_training.task_curation.fingerprint_refresh.read_fingerprints",
        lambda fingerprints: {
            SOURCE: FingerprintReference(
                uri="s3://fixture/registry-objects/fixture.json", sha256=SURVEY_SHA, input_sha256=current
            )
        },
    )
    with pytest.raises(ValueError, match="fingerprint input is current"):
        refresh_plan(SOURCE, checkout)


def test_on_disk_pointers_chain_on_a_staged_refresh(checkout):
    """A chained refresh builds on the working tree's staged selection."""
    staged = pointers_document("d" * 40)
    (checkout / FINGERPRINT_POINTER).write_text(json.dumps(staged, indent=2) + "\n")
    (checkout / LOCATOR_POINTER).write_text(json.dumps(staged, indent=2) + "\n")
    pointers = on_disk_pointers(checkout)
    assert pointers.fingerprints.revision == "d" * 40
    assert pointers.locators.revision == "d" * 40
