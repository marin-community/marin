# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mandatory drift decisions demote sources and refuse unavailable checks."""

import pytest
from finestore.rl.curation import RuledTaskExclusion
from finestore.rl.status_taxonomy import ExclusionEvidence, ExclusionEvidenceKind, ExclusionReason

from experiments.post_training.task_curation.release_stages.atlas_drift import (
    CheckState,
    DriftCheck,
    DriftEvidence,
    DriftReport,
    RecipeBinding,
    measure_drift,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.qualification_types import QualificationFreshness
from experiments.post_training.task_curation.release_stages.recipe_identity import RecipeDifference, RecipeIdentity
from experiments.post_training.task_curation.release_stages.reverification_deferral import ReverificationDeferral
from experiments.post_training.task_curation.tests.admission_fixtures import with_declaration_admission_census
from infra.marina.apps.rl_data_catalog.tests.contamination_fixtures import contamination_declarations
from infra.marina.apps.rl_data_catalog.tests.filtration_fixtures import count_evidence


def test_drift_automatically_demotes_and_preserves_typed_evidence():
    report = DriftReport(
        admitted_source_ids=("Fixture:train", "Fixture:eval"),
        checks=(
            DriftCheck(
                source_id="Fixture:eval",
                check="grader",
                state=CheckState.DRIFT,
                reason=ExclusionReason.RECIPE_DRIFT,
                evidence=ExclusionEvidence(
                    kind=ExclusionEvidenceKind.CHECK_OUTPUT,
                    message="The current grader awards 1 to the same noop that the sealed grader scored 0",
                    uri="https://example.org/fix",
                ),
            ),
        ),
    )
    before = {
        source_id: {"status": "Available", "intended_use": use}
        for source_id, use in (("Fixture:train", "train"), ("Fixture:eval", "eval"))
    }
    after = report.declarations(before)
    assert after["Fixture:train"] == before["Fixture:train"]
    assert after["Fixture:eval"]["status"] == "Excluded"
    assert after["Fixture:eval"]["exclusion_claims"][0]["reason"] == "recipe-drift"
    assert after["Fixture:eval"]["exclusion_claims"][0]["evidence"]["uri"] == "https://example.org/fix"
    assert before["Fixture:eval"]["status"] == "Available"


def test_unavailable_grader_check_blocks_instead_of_demoting_or_admitting():
    report = DriftReport(
        admitted_source_ids=("Fixture:retained",),
        checks=(
            DriftCheck(
                source_id="Fixture:retained",
                check="grader",
                state=CheckState.UNAVAILABLE,
                evidence=ExclusionEvidence(
                    kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
                    message="Explicit recipe provenance is unavailable",
                    expected="definition-qualification-receipt",
                ),
            ),
        ),
    )
    assert report.blocked
    with pytest.raises(ValueError, match="atlas-drift UNAVAILABLE blocks build"):
        report.declarations({"Fixture:retained": {"status": "Available"}})


def test_recipe_definition_change_requests_controls_without_a_demotion():
    declaration = with_declaration_admission_census(contamination_declarations()[1][1])
    row = declaration.model_dump(mode="json")
    source_id = declaration.id
    identity = RecipeIdentity(
        module="fixture",
        symbol="grade",
        sealed_revision="a" * 40,
        main_revision="b" * 40,
        sealed_sha256="a" * 64,
        main_sha256="b" * 64,
        sealed_definitions={"fixture:grade": "old"},
        main_definitions={"fixture:grade": "new"},
        unmerged_definitions={},
        common_base="a" * 40,
        drift_definitions={"fixture:grade": RecipeDifference(sealed="old", base="old", main="new")},
    )
    evidence = DriftEvidence(
        census={source_id: {"declaration": row, "inventory": {"retained_tasks": declaration.task_count}}},
        recipes={
            source_id: RecipeBinding(
                actor_converter_revision=declaration.actor_census_input.converter_revision, identity=identity
            )
        },
        counts={source_id: count_evidence(declaration, 0, 0)},
        main_revision="b" * 40,
        census_uri="https://example.org/census",
        census_sha256="c" * 64,
    )
    report = measure_drift({source_id: row}, evidence)
    grader = next(check for check in report.checks if check.check == "grader")
    assert grader.state is CheckState.REVERIFICATION_REQUIRED and grader.reason is None
    with pytest.raises(ValueError, match="requires current-definition control re-verification"):
        report.demotions()


def test_deprecated_evidence_gaps_are_reported_without_blocking_available_builds():
    source_id = "Fixture:deprecated"
    evidence = DriftEvidence(
        census={},
        recipes={},
        main_revision="b" * 40,
        census_uri="https://example.org/census",
        census_sha256="c" * 64,
        unavailable={source_id: "The historical producer has no Git ancestry"},
    )
    report = measure_drift({source_id: {"status": "Deprecated"}}, evidence)
    assert not report.blocked and report.demotions() == {}
    assert report.deprecated_evidence_gaps == evidence.unavailable


def test_p0_pending_guard_does_not_require_an_unavailable_execution_recipe():
    declaration = with_declaration_admission_census(contamination_declarations()[1][1])
    row = declaration.model_dump(mode="json")
    # No exact current filtration/count receipt gives the Admitted row no Examples.
    row.pop("oracle_filtration", None)
    row.pop("no_oracle_static_retention", None)
    evidence = DriftEvidence(
        census={}, recipes={}, main_revision="b" * 40, census_uri="https://example.org/census", census_sha256="c" * 64
    )
    report = measure_drift({declaration.id: row}, evidence)
    after = report.declarations({declaration.id: row})
    assert not report.blocked
    assert after[declaration.id]["status"] == "Pending"
    assert {claim["reason"] for claim in after[declaration.id]["pending_claims"]} == {
        "examples-unmeasured",
        "filtration-incomplete",
    }
    assert not any(check.state is CheckState.UNAVAILABLE for check in report.checks)


def test_measured_census_drift_outranks_missing_examples_pending_guard():
    declaration = with_declaration_admission_census(contamination_declarations()[1][1])
    row = declaration.model_dump(mode="json")
    row.pop("oracle_filtration", None)
    row.pop("no_oracle_static_retention", None)
    evidence = DriftEvidence(
        census={declaration.id: {"declaration": row, "inventory": {"retained_tasks": declaration.task_count + 1}}},
        recipes={},
        main_revision="b" * 40,
        census_uri="https://example.org/census",
        census_sha256="c" * 64,
    )
    report = measure_drift({declaration.id: row}, evidence)
    after = report.declarations({declaration.id: row})[declaration.id]
    assert not report.blocked
    assert after["status"] == "Excluded"
    assert not after["pending_claims"]
    assert [claim["reason"] for claim in after["exclusion_claims"]] == ["actor-census-stale"]
    assert after["exclusion_claims"][0]["evidence"]["sha256"] == "c" * 64


@pytest.mark.parametrize(
    "change,expected",
    [
        ("none", CheckState.CLEAN),
        ("definition", CheckState.REVERIFICATION_REQUIRED),
        ("population", CheckState.UNAVAILABLE),
        ("revision", CheckState.UNAVAILABLE),
        ("catalog", CheckState.CLEAN),
        ("foreign-catalog", CheckState.UNAVAILABLE),
        ("deferred", CheckState.REVERIFICATION_REQUIRED),
        ("deferred-new-pin", CheckState.REVERIFICATION_REQUIRED),
        ("newer-unavailable", CheckState.UNAVAILABLE),
    ],
)
def test_qualification_seal_checks_current_executable_definition_and_exact_input(change, expected):
    declaration = with_declaration_admission_census(contamination_declarations()[1][1])
    row = declaration.model_dump(mode="json")
    reference = ArtifactRef(uri="https://example.org/index.json", sha256="c" * 64)
    catalog = ArtifactRef(uri="https://example.org/catalog.json", sha256="d" * 64)
    identity = RecipeIdentity(
        module="fixture",
        symbol="grade",
        sealed_revision="a" * 40,
        main_revision="b" * 40,
        sealed_sha256="a" * 64,
        main_sha256="b" * 64,
        sealed_definitions={},
        main_definitions={},
        unmerged_definitions={},
        common_base="a" * 40,
        drift_definitions={"fixture:grade": RecipeDifference(sealed="old", base="old", main="new")},
    )
    binding = declaration.actor_census_input
    if change == "population":
        binding = binding.model_copy(update={"dataset_revision": "foreign-pin"})
    qualification = QualificationFreshness(
        qualification_index=reference,
        qualification_catalog=(reference if change == "foreign-catalog" else catalog if change == "catalog" else None),
        comparison=reference,
        current_input=binding,
        qualified_revision="a" * 40,
        current_revision=("d" if change == "revision" else "b") * 40,
        qualified_executable_sha256="a" * 64,
        current_executable_sha256=("b" if change == "definition" else "a") * 64,
    )
    deferred = {}
    if change in {"deferred", "deferred-new-pin"}:
        deferred[declaration.id] = ReverificationDeferral(
            source_id=declaration.id,
            current_input=(
                binding.model_copy(update={"dataset_revision": "previous-pin"})
                if change == "deferred-new-pin"
                else binding
            ),
            required_exclusions=(
                {
                    "task_id": "held-row",
                    "reason": "environment-build-failed",
                    "ruling": "Fixture ruling",
                    "evidence": [{"uri": "https://example.test/build", "sha256": "f" * 64}],
                },
            ),
            publication_job="registered-publication",
            ruling={"uri": "https://example.test/staged", "sha256": "f" * 64},
        )
    evidence = DriftEvidence(
        reverification_unavailable=(
            {
                declaration.id: ExclusionEvidence(
                    kind=ExclusionEvidenceKind.RECEIPT,
                    message="A newer control pass could not grade the exact source",
                    uri=reference.uri,
                    sha256=reference.sha256,
                )
            }
            if change == "newer-unavailable"
            else {}
        ),
        deferred_reverifications=deferred,
        census={declaration.id: {"declaration": row, "inventory": {"retained_tasks": declaration.task_count}}},
        recipes={
            declaration.id: RecipeBinding(
                actor_converter_revision=declaration.actor_census_input.converter_revision, identity=identity
            )
        },
        counts={declaration.id: count_evidence(declaration, 0, 0)},
        current_revision="b" * 40,
        census_uri=reference.uri,
        census_sha256=reference.sha256,
        qualifications={declaration.id: qualification},
        qualification_index=catalog if change in {"catalog", "foreign-catalog"} else reference,
    )
    report = measure_drift({declaration.id: row}, evidence)
    assert next(check for check in report.checks if check.check == "grader").state is expected
    assert not any(check.state is CheckState.DRIFT for check in report.checks)
    assert report.blocked is (expected is not CheckState.CLEAN)


def test_sample_replacement_cannot_silently_ship_the_ruled_out_task():
    declaration = with_declaration_admission_census(contamination_declarations()[1][1])
    row = declaration.model_dump(mode="json")
    reference = ArtifactRef(uri="https://example.org/paired-index.json", sha256="d" * 64)
    exclusion = RuledTaskExclusion(
        task_id="failed-environment-row",
        reason="environment-build-failed",
        ruling="https://example.org/row-ruling",
        evidence=[reference.model_dump(mode="json")],
    )
    evidence = DriftEvidence(
        census={declaration.id: {"declaration": row, "inventory": {"retained_tasks": declaration.task_count}}},
        recipes={},
        counts={declaration.id: count_evidence(declaration, 0, 0)},
        current_revision="b" * 40,
        census_uri="https://example.org/census",
        census_sha256="c" * 64,
        qualification_index=reference,
        row_exclusions={declaration.id: (exclusion,)},
    )
    # The regional bundle receives a serialized build assessment, so the task
    # decision must survive that boundary independently of the sampled pass.
    received = DriftEvidence.model_validate_json(evidence.model_dump_json())
    report = measure_drift({declaration.id: row}, received)
    task_check = next(check for check in report.checks if check.check == "task-exclusions")
    assert task_check.state is CheckState.UNAVAILABLE
    assert task_check.evidence.uri == reference.uri
    with pytest.raises(ValueError, match="task-exclusions"):
        report.declarations({declaration.id: row})
    # A source withheld by the full-filtration guard ships no payload; the
    # outstanding row decision must not turn that honest Pending into Excluded.
    pending_row = {**row, "oracle_filtration": None, "no_oracle_static_retention": None}
    pending_evidence = received.model_copy(update={"counts": {}})
    pending_report = measure_drift({declaration.id: pending_row}, pending_evidence)
    assert not pending_report.blocked
    assert pending_report.declarations({declaration.id: pending_row})[declaration.id]["status"] == "Pending"
