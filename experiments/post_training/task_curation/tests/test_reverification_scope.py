# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Landed exclusions narrow execution scope without changing the frozen plan."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from finestore.rl.status_taxonomy import ExclusionClaim
from pydantic import ValidationError

from experiments.post_training.task_curation.release_stages import reverification_controls as controls
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.reverification_scope import (
    control_source_selection,
    current_scope_exclusions,
    validate_scope_exclusions,
)


def scoped_plan(tmp_path):
    actor = {
        "dataset_id": "fixture/data",
        "dataset_revision": "a" * 40,
        "converter_version": "v1",
        "converter_revision": "b" * 40,
        "measured_tasks": 32,
        "task_specs_sha256": "c" * 64,
        "evidence_url": "memory://census",
    }
    sources = tuple(
        SimpleNamespace(source_id=name, mode="controls", current_input=actor)
        for name in ("Marin:excluded", "Marin:admitted")
    )
    plan = SimpleNamespace(
        sources=sources,
        cluster="cw-us-east-02a",
        artifact_root=str(tmp_path),
        current_revision="d" * 40,
        current_tree_sha="e" * 40,
        unavailable={},
    )
    claim = {
        "reason": "execution-requirement-missing",
        "evidence": {
            "kind": "receipt",
            "message": "Missing declared oracle delivery at the frozen definition",
            "uri": "memory://current-probe",
            "sha256": "f" * 64,
        },
    }
    claim = ExclusionClaim.model_validate(claim).model_dump(mode="json")
    rows = {
        "Marin:excluded": {"status": "Excluded", "actor_census_input": actor, "exclusion_claims": [claim]},
        "Marin:admitted": {"status": "Available", "actor_census_input": actor, "exclusion_claims": []},
    }
    return plan, rows


def test_only_a_matching_canonical_exclusion_leaves_control_scope(tmp_path):
    plan, rows = scoped_plan(tmp_path)
    result = current_scope_exclusions(plan, rows)
    assert list(result) == ["Marin:excluded"]
    assert result["Marin:excluded"]["claims"] == rows["Marin:excluded"]["exclusion_claims"]
    assert rows["Marin:admitted"]["status"] == "Available"


@pytest.mark.parametrize("mutation", ["pin", "source", "sibling", "claims", "status"])
def test_control_scope_cannot_borrow_an_exclusion(mutation, tmp_path):
    plan, rows = scoped_plan(tmp_path)
    excluded = deepcopy(current_scope_exclusions(plan, rows))
    if mutation == "pin":
        excluded["Marin:excluded"]["current_input"]["dataset_revision"] = "0" * 40
    elif mutation == "source":
        excluded["Marin:other"] = excluded.pop("Marin:excluded")
    elif mutation == "sibling":
        excluded["Marin:admitted"] = excluded.pop("Marin:excluded")
    elif mutation == "claims":
        excluded["Marin:excluded"]["claims"] = []
    else:
        excluded["Marin:excluded"]["status"] = "Available"
    with pytest.raises((ValueError, ValidationError)):
        validate_scope_exclusions(plan, excluded)


def test_excluded_panel_is_reported_without_admitting_its_tasks(tmp_path, monkeypatch):
    plan, rows = scoped_plan(tmp_path)
    exclusions = current_scope_exclusions(plan, rows)
    plan_ref = ArtifactRef(uri="memory://plan", sha256="a" * 64)
    preparation_ref = ArtifactRef(uri="memory://prepare", sha256="b" * 64)
    preparation = {
        "revision": plan.current_revision,
        "tree_sha": plan.current_tree_sha,
        "plan": plan_ref.model_dump(),
        "results": [
            {
                "source_id": source.source_id,
                "state": "CONTROLS_READY",
                "inputs": ArtifactRef(uri=source.source_id, sha256="c" * 64).model_dump(),
            }
            for source in plan.sources
        ],
    }
    called = []

    class Worker:
        def __init__(self, *args):
            self.admission = SimpleNamespace(stopped=None)

        def source(self, reference):
            called.append(reference.uri)
            return seal(str(tmp_path / "comparison.json"), {"source_id": reference.uri}), "MATCHED"

    monkeypatch.setattr(controls, "regional_worker", lambda *args: None)
    monkeypatch.setattr(controls, "read_ref", lambda ref: preparation if ref == preparation_ref else {})
    monkeypatch.setattr(controls, "ReverificationPlan", SimpleNamespace(model_validate=lambda value: plan))
    monkeypatch.setattr(controls, "PhysicalPass", Worker)
    result = controls.run_controls(plan, preparation_ref, tmp_path / "scratch", {"scope_exclusions": exclusions})
    assert called == ["Marin:admitted"]
    assert result["states"] == {"MATCHED": 1}
    assert list(result["out_of_scope"]) == ["Marin:excluded"]
    assert result["out_of_scope"]["Marin:excluded"]["claims"] == rows["Marin:excluded"]["exclusion_claims"]


def test_metadata_only_retry_preserves_the_exact_archived_exclusion_without_inventing_a_census(tmp_path):
    plan, rows = scoped_plan(tmp_path)
    archived = current_scope_exclusions(plan, rows)
    del rows["Marin:excluded"]["actor_census_input"]
    rows["Marin:excluded"]["dataset_revision"] = "current-unmeasured-metadata-pin"
    assert current_scope_exclusions(plan, rows, archived) == archived
    assert "actor_census_input" not in rows["Marin:excluded"]
    # The archived ruling cannot authorize a new source after its reason is withdrawn.
    rows["Marin:excluded"]["exclusion_claims"] = []
    with pytest.raises(ValueError, match="still-current archived ruling"):
        current_scope_exclusions(plan, rows, archived)
    with pytest.raises(ValueError, match="still-current archived ruling"):
        current_scope_exclusions(plan, rows)
    # A narrow retry carries the sibling's original result, without asserting a
    # current census or borrowing its metadata-only disposition as an exemption.
    assert current_scope_exclusions(plan, rows, source_ids=("Marin:admitted",)) == {}


def test_narrow_retry_preserves_unavailable_sibling_without_executing_its_panel(tmp_path):
    plan, _ = scoped_plan(tmp_path)
    preparation = seal(
        str(tmp_path / "preparation.json"),
        {"results": [{"source_id": source.source_id, "state": "CONTROLS_READY"} for source in plan.sources]},
    )
    sibling = {"source_id": "Marin:excluded", "state": "UNAVAILABLE", "detail": "Missing source image"}
    prior_document = {
        "kind": "atlas-definition-physical-controls-v1",
        "revision": plan.current_revision,
        "tree_sha": plan.current_tree_sha,
        "preparation": preparation.model_dump(mode="json"),
        "admission_blocked": None,
        "results": [sibling, {"source_id": "Marin:admitted", "state": "UNAVAILABLE", "detail": "One timeout"}],
    }
    prior = seal(str(tmp_path / "prior.json"), prior_document)
    driver = {"source_selection": ["Marin:admitted"], "retry_of": prior.model_dump(mode="json")}

    selection = control_source_selection(plan, preparation, driver)

    assert selection.source_ids == {"Marin:admitted"}
    assert selection.carried_results == (sibling,)
    for number, mutation in enumerate(
        (
            {"preparation": {"uri": "memory://foreign", "sha256": "f" * 64}},
            {"admission_blocked": "Unresolved owned provider request"},
            {"results": [prior_document["results"][1]]},
        )
    ):
        foreign = seal(str(tmp_path / f"foreign-{number}.json"), {**prior_document, **mutation})
        with pytest.raises(ValueError):
            control_source_selection(plan, preparation, {**driver, "retry_of": foreign.model_dump(mode="json")})
