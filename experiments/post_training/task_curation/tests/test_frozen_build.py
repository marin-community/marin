# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continuation scope follows the executed cut even after new admissions land."""

import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.release_stages import __main__ as entry
from experiments.post_training.task_curation.release_stages import build_gate as gate
from experiments.post_training.task_curation.release_stages.atlas_drift import DriftEvidence, RecipeBinding
from experiments.post_training.task_curation.release_stages.frozen_build import BuildExecutionScope, FrozenGateScope
from experiments.post_training.task_curation.release_stages.manifest import seal_json
from experiments.post_training.task_curation.release_stages.recipe_identity import RecipeIdentity
from experiments.post_training.task_curation.tests.admission_fixtures import with_declaration_admission_census
from infra.marina.apps.rl_data_catalog.tests.contamination_fixtures import contamination_declarations
from infra.marina.apps.rl_data_catalog.tests.filtration_fixtures import count_evidence


@pytest.fixture
def frozen_assessment(tmp_path):
    declaration = with_declaration_admission_census(contamination_declarations()[1][1])
    row = declaration.model_dump(mode="json")
    identity = RecipeIdentity(
        module="fixture",
        symbol="grade",
        sealed_revision="a" * 40,
        main_revision="b" * 40,
        sealed_sha256="c" * 64,
        main_sha256="c" * 64,
        sealed_definitions={},
        main_definitions={},
        unmerged_definitions={},
        common_base="a" * 40,
        drift_definitions={},
    )
    evidence = DriftEvidence(
        census={declaration.id: {"declaration": row, "inventory": {"retained_tasks": declaration.task_count}}},
        recipes={
            declaration.id: RecipeBinding(
                actor_converter_revision=declaration.actor_census_input.converter_revision, identity=identity
            )
        },
        counts={declaration.id: count_evidence(declaration, 0, 0)},
        current_revision="b" * 40,
        current_tree_sha="e" * 40,
        census_uri="https://example.org/census",
        census_sha256="c" * 64,
    )
    plan = seal_json(str(tmp_path / "plan.json"), {"release_id": "fixture", "source_revision": "b" * 40})
    scope = BuildExecutionScope(plan_uri=plan.uri, data_revision="b" * 40)
    declared = {declaration.id: row}
    document = {
        "kind": "atlas-build-admission-v1",
        "release_id": "fixture",
        "pending": [],
        "blocked": False,
        "drift": {"current_evidence": evidence.model_dump(mode="json")},
        "frozen_declarations": declared,
        "frozen_scope": (
            FrozenGateScope(
                execution=scope,
                plan=plan,
                data_tree_sha="e" * 40,
                producer_revision="d" * 40,
                declarations_sha256=canonical_sha256(declared),
            ).model_dump(mode="json")
        ),
    }
    return scope, document


def test_post_cut_admission_does_not_change_frozen_gate_scope(frozen_assessment, monkeypatch, tmp_path):
    scope, document = frozen_assessment
    monkeypatch.setattr(gate, "repo_head", lambda root: "d" * 40)
    monkeypatch.setattr(gate, "attested_revision", lambda: None)
    monkeypatch.setattr(gate, "measure_frozen", lambda *args: deepcopy(document))
    for post_cut in (False, True):

        def current_sources(post_cut=post_cut):
            raise AssertionError(f"Post-cut declaration reader entered frozen scope: {post_cut}")

        monkeypatch.setattr(gate, "all_sources", current_sources)
        report = gate.build_gate("fixture", None, tmp_path, receipt_root=None, scope=scope)
        assert not report.blocked
        assert report.admitted_source_ids == tuple(document["frozen_declarations"])


@pytest.mark.parametrize("corruption", ["producer", "tree", "declaration", "missing-recipe"])
def test_regional_frozen_scope_fails_closed_on_foreign_or_incomplete_evidence(
    frozen_assessment, corruption, monkeypatch, tmp_path
):
    scope, document = frozen_assessment
    if corruption == "producer":
        document["frozen_scope"]["producer_revision"] = "f" * 40
    elif corruption == "tree":
        document["drift"]["current_evidence"]["current_tree_sha"] = "f" * 40
    elif corruption == "declaration":
        document["frozen_declarations"].clear()
    else:
        document["drift"]["current_evidence"]["recipes"].clear()
    reference = seal_json(str(tmp_path / "attempt.json"), document)
    monkeypatch.setenv(gate.BUILD_EVIDENCE_URI_ENV, reference.uri)
    monkeypatch.setenv(gate.BUILD_EVIDENCE_SHA256_ENV, reference.sha256)
    monkeypatch.setattr(gate, "repo_head", lambda root: "d" * 40)
    monkeypatch.setattr(gate, "attested_revision", lambda: "d" * 40)
    if corruption == "missing-recipe":
        report = gate.build_gate("fixture", None, tmp_path, receipt_root=None, scope=scope)
        assert report.blocked
        with pytest.raises(ValueError, match="UNAVAILABLE blocks build"):
            report.demotions()
    else:
        with pytest.raises(ValueError, match="frozen data cut"):
            gate.build_gate("fixture", None, tmp_path, receipt_root=None, scope=scope)


def test_continuation_bundles_its_landed_producer_when_other_lanes_advance(monkeypatch, tmp_path):
    plan = SimpleNamespace(source_revision="a" * 40)
    monkeypatch.setattr(entry.guard, "repo_head", lambda root: "b" * 40)
    ancestry = []

    def ancestor(old, new, root):
        ancestry.append((old, new))
        return True

    monkeypatch.setattr(entry.guard, "sha_is_ancestor", ancestor)

    def git(command, **kwargs):
        return SimpleNamespace(stdout="c" * 40, returncode=0)

    monkeypatch.setattr(entry.subprocess, "run", git)
    assert entry._bundle_revision(plan, "s3://fixture/plan.json") == "b" * 40
    assert ancestry == [("b" * 40, "c" * 40), ("a" * 40, "b" * 40)]


def test_receipt_validation_does_not_import_the_current_release_execution_graph():
    # The frozen data tree can predate metadata-only embedding helper additions.
    # Proof validation must not import the forward producer's inference graph.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys;"
            "sys.modules['experiments.post_training.task_curation.release_stages.graph']=None;"
            "from experiments.post_training.task_curation.release_stages.reverification_ownership "
            "import validate_creation_discovery;"
            "assert callable(validate_creation_discovery)",
        ],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        check=True,
    )
