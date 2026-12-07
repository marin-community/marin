# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Every build entry checks admission before deriving, selecting or resuming work."""

from types import SimpleNamespace

import pytest
from finestore.rl.status_taxonomy import ExclusionEvidence, ExclusionEvidenceKind

from experiments.post_training.task_curation.release_stages import __main__ as entry
from experiments.post_training.task_curation.release_stages import build_gate as gate
from experiments.post_training.task_curation.release_stages.atlas_drift import (
    CheckState,
    DriftCheck,
    DriftEvidence,
    DriftReport,
    RecipeBinding,
)
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.recipe_identity import RecipeIdentity
from experiments.post_training.task_curation.tests.admission_fixtures import with_declaration_admission_census
from experiments.post_training.task_curation.tests.release_graph_fixtures import fixture_plan
from infra.marina.apps.rl_data_catalog.tests.contamination_fixtures import contamination_declarations
from infra.marina.apps.rl_data_catalog.tests.filtration_fixtures import count_evidence


@pytest.mark.parametrize("mode", [entry.mode_release, entry.mode_run, entry._submit_root])
def test_unavailable_check_blocks_before_graph_or_cached_stage_selection(mode, monkeypatch, tmp_path):
    plan = fixture_plan(release_root=str(tmp_path / "release"), slice_output_root=str(tmp_path / "slice"))
    config = SimpleNamespace(release_id=plan.release_id, cluster="fixture", drift_evidence=None)
    args = SimpleNamespace(
        config=tmp_path / "config.json",
        release=plan.release_id,
        cluster=None,
        source_revision=None,
        plan=tmp_path / "plan.json",
    )
    monkeypatch.setattr(entry, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(entry, "_plan_document", lambda args: plan)
    monkeypatch.setattr(entry, "_attest_revision", lambda *args: None)
    monkeypatch.setattr(entry, "assert_submission_allowed", lambda *args: None)
    monkeypatch.setattr(entry, "load_release_config", lambda path: config)
    report = DriftReport(
        admitted_source_ids=("Fixture:source",),
        checks=(
            DriftCheck(
                source_id="Fixture:source",
                check="grader",
                state=CheckState.UNAVAILABLE,
                evidence=ExclusionEvidence(
                    kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
                    message="Current proof missing",
                    expected="build-admission-receipt",
                ),
            ),
        ),
    )
    checked = []

    def check(*args, **kwargs):
        checked.append(args[0])
        return report

    def downstream(*args, **kwargs):
        raise AssertionError("An unavailable check reached graph derivation or cached-stage selection")

    monkeypatch.setattr(entry, "build_gate", check)
    monkeypatch.setattr(entry, "derive_release_plan", downstream)
    monkeypatch.setattr(entry, "release_graph", downstream)
    monkeypatch.setattr(entry, "build_route_deferral_decisions", lambda: {})
    with pytest.raises(ValueError, match="atlas-drift UNAVAILABLE blocks build"):
        mode(args)
    assert checked == [plan.release_id]


def test_each_build_measures_again_and_warns_for_unowned_pending_intake(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(gate, "all_sources", lambda: {})
    monkeypatch.setattr(gate, "pending_rows", lambda: [{"id": "Fixture:unowned", "status": "Pending"}])
    checked = []

    def measure(*args, **kwargs):
        checked.append(args)
        return DriftReport(checks=(), admitted_source_ids=())

    monkeypatch.setattr(gate, "check_build", measure)
    for _ in range(2):
        gate.build_gate("fixture", None, tmp_path, receipt_root=None)
    output = capsys.readouterr().out
    assert len(checked) == 2
    assert output.count("WARNING Pending Fixture:unowned owner=UNOWNED: does someone own this?") == 2


def test_submit_refuses_a_newer_bundle_than_the_current_assessed_checkout(monkeypatch, tmp_path):
    plan = fixture_plan(release_root=str(tmp_path / "release"), slice_output_root=str(tmp_path / "slice"))
    receipt = seal(str(tmp_path / "assessment.json"), {})
    report = DriftReport(checks=(), admitted_source_ids=(), build_receipt=receipt)
    monkeypatch.setattr(entry, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(entry, "_plan_document", lambda args: plan)
    monkeypatch.setattr(entry, "build_gate", lambda *args, **kwargs: report)
    monkeypatch.setattr(entry, "_bundle_revision", lambda *args: "b" * 40)
    monkeypatch.setattr(entry.guard, "repo_head", lambda *args: "a" * 40)
    monkeypatch.setattr(entry, "build_route_deferral_decisions", lambda: {})
    args = SimpleNamespace(source_revision=None, plan=tmp_path / "plan.json", stage=None)
    with pytest.raises(ValueError, match="match the selected bundle tip"):
        entry._submit_root(args)


@pytest.mark.parametrize("binding", ["current", "foreign-revision", "foreign-release", "missing"])
def test_gitless_regional_build_requires_its_exact_current_attempt_evidence(binding, monkeypatch, tmp_path):
    declaration = with_declaration_admission_census(contamination_declarations()[1][1])
    row = declaration.model_dump(mode="json")
    source = SimpleNamespace(info=SimpleNamespace(id=declaration.id), declaration=declaration)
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
        current_revision=("d" if binding == "foreign-revision" else "b") * 40,
        current_tree_sha="e" * 40,
        census_uri="https://example.org/census",
        census_sha256="c" * 64,
    )
    receipt = seal(
        str(tmp_path / "attempt.json"),
        {
            "kind": "atlas-build-admission-v1",
            "release_id": "foreign" if binding == "foreign-release" else "fixture",
            "blocked": False,
            "drift": {"current_evidence": evidence.model_dump(mode="json")},
        },
    )
    monkeypatch.setattr(gate, "attested_revision", lambda: "b" * 40)
    monkeypatch.delenv(gate.BUILD_EVIDENCE_URI_ENV, raising=False)
    monkeypatch.delenv(gate.BUILD_EVIDENCE_SHA256_ENV, raising=False)
    if binding != "missing":
        monkeypatch.setenv(gate.BUILD_EVIDENCE_URI_ENV, receipt.uri)
        monkeypatch.setenv(gate.BUILD_EVIDENCE_SHA256_ENV, receipt.sha256)

    def git_derivation(*args, **kwargs):
        raise AssertionError("A regional bundle cannot use a workstation git database")

    monkeypatch.setattr(gate, "derive_drift_bindings", git_derivation)
    report = gate.check_build({declaration.id: source}, None, tmp_path, release_id="fixture")
    assert report.blocked is (binding != "current")
    if binding == "current":
        assert report.demotions() == {}
    else:
        assert {check.state for check in report.checks} == {CheckState.UNAVAILABLE}
