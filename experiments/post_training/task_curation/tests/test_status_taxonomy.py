# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the source-status taxonomy, exclusion claims and the status extras artifact."""

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest
from finestore.rl.curation import (
    OversightEvidence,
    OversightLevel,
    QualifiedSourceDeclaration,
    SourceUse,
    TaskFormat,
    require_typed_status_fields,
)
from finestore.rl.difficulty import DIFFICULTY_GAPS
from finestore.rl.status_taxonomy import (
    BACKEND_BLOCKER_EXPLANATIONS,
    BACKEND_EXPLANATIONS,
    METHOD_EXPLANATIONS,
    REASON_EXPLANATIONS,
    STAGE_EXPLANATIONS,
    STATUS_EXPLANATIONS,
    USE_EXPLANATIONS,
    BackendBlockerReason,
    DataRestriction,
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
    PendingStage,
    ProductionBackend,
    SourceMethod,
    SourceStatus,
)

from experiments.post_training.task_curation import source as source_module
from experiments.post_training.task_curation import source_status
from experiments.post_training.task_curation.exclusion_registry import (
    NEEDS_RULING_SOURCES,
    manual_exclusion_claims,
)
from experiments.post_training.task_curation.ingest_registration import repair_admission_source_ids
from experiments.post_training.task_curation.ingest_stages.eligibility import eligible_source
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    IngestConfig,
    IngestMode,
    UpstreamPin,
)
from experiments.post_training.task_curation.metadata_exclusions import metadata_exclusions
from experiments.post_training.task_curation.source import (
    POPULATION_BLOCKER_REASONS,
    lexical_blocker_reason,
    population_blocker_reason,
)
from experiments.post_training.task_curation.source_owners import source_owner
from experiments.post_training.task_curation.source_policy import CROSSCODE_EVAL_SOURCE_IDS
from experiments.post_training.task_curation.sources import all_sources, configured_sources, pending_measurement_sources
from experiments.post_training.task_curation.tests.numbers_pipeline import number_source
from infra.marina.apps.rl_data_catalog.server.licensing import source_license_ban

APP_DIST = Path("infra/marina/apps/rl_data_catalog/dist")
EXTRAS_PATH = APP_DIST / "measurements" / "source-status-extras.json"
LICENSE_CHECKS = Path(__file__).parents[1] / "tests" / "fixtures" / "license_checks.json"

# Every admission blocker code path maps to one reason; the real-catalog test
# below asserts each emitted blocker's reason appears among the row's claims.
BLOCKER_REASON_RULES = (
    ("license ban: ", ExclusionReason.LICENSE_BAN),
    ("oracle filtration retained no tasks: ", ExclusionReason.ORACLE_FILTRATION_RETAINED_ZERO),
    ("actor census does not cover the current configured input", ExclusionReason.ACTOR_CENSUS_STALE),
    ("actor census does not cover the current retained release", ExclusionReason.ACTOR_CENSUS_STALE),
    ("admission requires a nonempty retained population", ExclusionReason.RETAINED_POPULATION_EMPTY),
    ("actor census does not cover the retained population", ExclusionReason.ACTOR_CENSUS_STALE),
    ("grading census does not cover the complete retained population", ExclusionReason.GRADING_CENSUS_INCOMPLETE),
    (
        "grading census counts do not cover the complete retained population",
        ExclusionReason.GRADING_CENSUS_COUNTS_INCOMPLETE,
    ),
    ("admitted source has tasks without runnable graders", ExclusionReason.GRADER_MISSING),
    (
        "Evaluation requires a measured lexical receipt for the current dataset pin",
        ExclusionReason.LEXICAL_RECEIPT_MISSING,
    ),
    ("Decontamination", ExclusionReason.LEXICAL_REMEDIATION_REQUIRED),
    ("Atlas ", ExclusionReason.LEXICAL_REMEDIATION_REQUIRED),
    ("actor census evidence is missing", ExclusionReason.ACTOR_CENSUS_MISSING),
    ("evidence-derived oversight with verification is missing", ExclusionReason.OVERSIGHT_MISSING),
    ("accepted agentic task format is missing", ExclusionReason.AGENTIC_TASK_FORMAT_MISSING),
    (
        "admission requires a verified TaskSpec conversion receipt for the admitted revision",
        ExclusionReason.NOT_TASKSPEC_CONVERTED,
    ),
    ("production snapshot identity measurement is missing", ExclusionReason.SNAPSHOT_IDENTITY_MISSING),
    ("execution requirement measurement is missing", ExclusionReason.EXECUTION_REQUIREMENT_MISSING),
)

LEXICAL_MESSAGES = {
    "Evaluation requires a measured lexical receipt for the current dataset pin": (
        ExclusionReason.LEXICAL_RECEIPT_MISSING
    ),
    "Decontamination measurement and private-release admission receipt are missing": (
        ExclusionReason.LEXICAL_REMEDIATION_REQUIRED
    ),
    "Decontamination admission blocked: clean or remediated decontamination receipt is missing": (
        ExclusionReason.LEXICAL_REMEDIATION_REQUIRED
    ),
    "Decontamination admission blocked: benchmark measurement does not certify a training release": (
        ExclusionReason.LEXICAL_REMEDIATION_REQUIRED
    ),
    "Decontamination admission blocked: decontamination receipt belongs to a different dataset pin": (
        ExclusionReason.LEXICAL_REMEDIATION_REQUIRED
    ),
    "Atlas admission requires a private open-athena TaskCompendium release": (
        ExclusionReason.LEXICAL_REMEDIATION_REQUIRED
    ),
    "Atlas remediation requires the original private open-athena snapshot": ExclusionReason.LEXICAL_REMEDIATION_REQUIRED,
}


@pytest.mark.data_integration
def test_selection_semantics_match_the_ruled_baseline():
    """Available equals the pre-taxonomy string logic minus the user-ruled exclusions.

    The taxonomy folded Not selectable into Excluded and moved lexical-only
    remediation rows to Pending without changing selection. The ruled
    exclusions (manual registry claims, e.g. the 2026-11-16 NO_SUPPORTED_BACKEND
    ruling for the Nemotron math_tir sources) are the only deliberate delta.
    """
    before = {}
    after = {}
    for source in all_sources().values():
        info = source.info
        dataset = source.dataset
        ban = source_license_ban(info.id, dataset.name if dataset else None, info.license_receipt)
        blockers = source.admission_blockers
        before[info.id] = (
            "Excluded"
            if ban is not None
            else next(
                (label for tag, label in (("deprecated", "Deprecated"), ("excluded", "Excluded")) if tag in info.tags),
                "Not selectable" if blockers else "Available",
            )
        )
        after[info.id] = source.status.value
    ruled = {info_id for info_id in before if manual_exclusion_claims(info_id)}
    assert {key for key, value in after.items() if value == "Available"} == {
        key for key, value in before.items() if value == "Available"
    } - ruled
    assert set(before.values()) <= {"Available", "Deprecated", "Excluded", "Not selectable"}
    assert set(after.values()) <= {status.value for status in SourceStatus}


@pytest.mark.data_integration
def test_every_excluded_catalog_row_carries_evidenced_claims():
    for source in all_sources().values():
        declaration = source.declaration
        if declaration.status != SourceStatus.EXCLUDED:
            continue
        assert declaration.exclusion_claims, f"Excluded source without a claim: {declaration.id}"
        for claim in declaration.exclusion_claims:
            assert claim.evidence.message.strip(), f"Evidence without a message: {declaration.id}"


@pytest.mark.data_integration
def test_enum_covers_every_blocker_code_path():
    for source in all_sources().values():
        declaration = source.declaration
        reasons = {claim.reason for claim in declaration.exclusion_claims}
        for blocker in source.admission_blockers:
            expected = next(
                (reason for prefix, reason in BLOCKER_REASON_RULES if blocker.startswith(prefix)),
                None,
            )
            assert expected is not None, f"Unmapped blocker code path: {blocker}"
            assert expected in reasons, f"Blocker {blocker!r} lacks its {expected} claim: {declaration.id}"


@pytest.mark.data_integration
def test_every_manual_exclusion_registry_row_is_excluded_with_its_claims():
    for source in all_sources().values():
        claims = manual_exclusion_claims(source.info.id)
        if not claims:
            continue
        declaration = source.declaration
        assert declaration.status == SourceStatus.EXCLUDED, declaration.id
        for claim in claims:
            assert claim in declaration.exclusion_claims, declaration.id


STATIC_RETENTION_ZERO_SOURCES = (
    "Nemotron:nemotron_ultra_mopd/ultra_sft_step3200_math_tir",
    "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_math_tir",
    "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_math_tir",
    "TaskTrove:laion__nemotron-gym-arc-agi-python-inductive-v2",
)


def test_static_retention_zero_claims_record_the_2026_11_28_ruling():
    """The 2026-11-28 user ruling excludes the fully static-blocked no-oracle populations.

    Each claim pins its source's sealed r40-cut-v25 census static audit and names
    the ruled blocker kinds; the typed reason matches the ruled explanation.
    """
    for source_id in STATIC_RETENTION_ZERO_SOURCES:
        claims = manual_exclusion_claims(source_id)
        assert len(claims) == 1, source_id
        claim = claims[0]
        assert claim.reason is ExclusionReason.STATIC_RETENTION_ZERO, source_id
        assert claim.evidence.kind is ExclusionEvidenceKind.RECEIPT, source_id
        assert claim.evidence.uri.startswith(
            "s3://marin-us-east-02a/marin/rl-data/atlas/preview-release/r40-cut-v25/census/static-counts/"
        ), source_id
        assert claim.evidence.sha256, source_id
    nemotron_messages = [
        manual_exclusion_claims(source_id)[0].evidence.message for source_id in STATIC_RETENTION_ZERO_SOURCES[:3]
    ]
    for message in nemotron_messages:
        assert "task_spec_tool_provider_required" in message
        assert "stateful_python_code_exec" in message
    arc_message = manual_exclusion_claims(STATIC_RETENTION_ZERO_SOURCES[3])[0].evidence.message
    assert "task_spec_shared_executor_required" in arc_message
    assert "grading_environment_mismatch" in arc_message
    assert "host_image_required" in arc_message
    explanation = REASON_EXPLANATIONS[ExclusionReason.STATIC_RETENTION_ZERO]
    assert explanation.label == "Static retention zero"
    assert explanation.meaning == (
        "Every task carries a verified typed static blocker, so the no-oracle retained count is zero."
    )
    assert "census at the current pin" in explanation.clears
    assert "blocker contracts are qualified" in explanation.clears


BACKEND_UNPROVEN_V11_SOURCES = (
    "TaskTrove:laion__exp_rpt_bugsinpy-v4",
    "TaskTrove:laion__exp_rpt_nemotron-junit-v6",
    "TaskTrove:laion__exp_rpt_stack-junit-v6",
    "TaskTrove:laion__magicoder-v4",
    "TaskTrove:laion__nemotron-gym-agentic-function-calling-pivot-v3",
    "TaskTrove:laion__nemotron-gym-litmus-bench-v2",
)
"""The 2026-12-01 coordinator v11 status-ruling: these 6 were Excluded at v10 and the
blanket unsafe-census gate revert restored their v10 Available derivation, so their
v10 Excluded status returns through a typed claim until a v12 declarative acceptance
run proves the backend."""


V11_KEPT_AVAILABLE_SOURCES = (
    "PrimeIntellect:PrimeIntellect/SWE-Lego-Real-Data-Verified",
    "PrimeIntellect:PrimeIntellect/Scale-SWE-Verified",
    "TaskTrove:laion__nemotron-gym-math-advanced-calculations-v4",
    "TaskTrove:laion__nemotron-gym-multichallenge-vanilla-v3",
)
"""The same ruling keeps the two acceptance-evidenced sources and the two 2026-11-30
measured-qualification sources (c8380d2356, 68df71bc17) Available."""


@pytest.mark.data_integration
def test_the_v11_backend_unproven_ruling_excludes_exactly_the_six():
    """The 2026-12-01 v11 status-ruling (coordinator): exactly these 6 are Excluded.

    The blanket unsafe-census admission gate revert restored the sources the gate
    demoted to their v10 derivation, which promoted 10 sources that were Excluded at
    v10: the 2 with acceptance evidence, the 2 with 2026-11-30 measured
    qualifications, and the 18 gate-demoted sources stay Available, and the other 6
    return to Excluded through a typed no-supported-backend claim stating only what
    is true ("v10 Excluded status restored for v11 by user ruling 2026-12-01; backend
    not proven by an acceptance run") with the source's own sealed actor census
    receipt pinned by URI and payload sha256, quoting that census's actual daytona
    safety, failure and reason values.
    """
    sources = all_sources()
    for source_id in BACKEND_UNPROVEN_V11_SOURCES:
        source = sources[source_id]
        assert source.status is SourceStatus.EXCLUDED, source_id
        claims = manual_exclusion_claims(source_id)
        assert len(claims) == 1, source_id
        assert claims[0].evidence.uri and claims[0].evidence.sha256, source_id
        assert claims[0] in source.declaration.exclusion_claims, source_id
        message = claims[0].evidence.message
        assert "v10 Excluded status restored for v11 by user ruling 2026-12-01" in message, source_id
        assert "backend not proven by an acceptance run" in message, source_id
        assert "census measured" in message, source_id
    for source_id in V11_KEPT_AVAILABLE_SOURCES:
        assert sources[source_id].status is SourceStatus.AVAILABLE, source_id
    for source_id in V11_KEPT_AVAILABLE_SOURCES:
        assert not manual_exclusion_claims(source_id), source_id


@pytest.mark.data_integration
def test_pending_rows_cover_the_intake_queue():
    rows = source_status.pending_rows()
    assert {row["id"] for row in rows} == {source.info.id for source in pending_measurement_sources()}
    for row in rows:
        assert row["status"] in (SourceStatus.PENDING.value, SourceStatus.EXCLUDED.value)
        # Row payloads carry the enum VALUES (the page renders strings), so the
        # comparisons are equality against .value, never identity against the member.
        if row["status"] == SourceStatus.PENDING.value:
            assert row["stage"] in {stage.value for stage in source_status.PendingStage}
        else:
            # The 2026-11-26 15:20 EST user rule: a queued row with recorded manual
            # exclusion claims renders Excluded with its claims and keeps its owner.
            assert row["reasons"], row["id"]
            assert row["owner"], row["id"]


@pytest.mark.data_integration
def test_remediation_rows_are_configured_pending_sources():
    remediation = {row["id"]: row for row in source_status.remediation_rows()}
    intake = {source.info.id for source in pending_measurement_sources()}
    configured = {source.info.id for source in all_sources().values()}
    assert set(remediation) <= configured - intake
    for row in remediation.values():
        assert row["status"] == SourceStatus.PENDING
        assert row["reasons"], f"Remediation row without its claim: {row['id']}"
        # The stage is the source's own computed one: the lexical queue shows the
        # remediation stage, and a source whose binding constraint is the snapshot
        # budget shows its repair stage here too.
        assert row["stage"] in {stage.value for stage in source_status.PendingStage}, row["id"]


REBUILT_LEXICAL_ONLY_SOURCES = (
    "TaskTrove:tasktrove-curriculum-easy-rebuilt-v1",
    "TaskTrove:tasktrove-curriculum-medium-rebuilt-v1",
    "TaskTrove:tasktrove-e2egit-v2-rebuilt",
    "TaskTrove:tasktrove-e2egit-large-rebuilt-v1",
    "TaskTrove:tasktrove-multifile-rebuilt-v1",
    "TaskTrove:tasktrove-stack-pytest-rebuilt-v1",
)


@pytest.mark.data_integration
def test_lexical_only_sources_queue_as_pending_with_the_remediation_stage():
    """User ruling 2026-11-17: lexical-remediation sources are Pending, not Excluded.

    A source whose only exclusion claim is the missing lexical remediation
    receipt queues for remediation when no user ruling excludes it and the
    population is nonempty — a stale legacy ``excluded`` tag must not keep it
    Excluded. The six rebuilt cohorts named in the excluded-triage brief were
    the regression rows; their remediation completed, so they must now be
    Available or Pending, never Excluded.
    """
    lexical_only = {}
    for source in all_sources().values():
        claims = source.exclusion_claims
        if {claim.reason for claim in claims} != {ExclusionReason.LEXICAL_REMEDIATION_REQUIRED}:
            continue
        if manual_exclusion_claims(source.info.id):
            continue
        if (source.info.within_source_dedup.unique_count or 0) <= 0:
            continue
        lexical_only[source.info.id] = source
        assert (
            source.status is SourceStatus.PENDING
        ), f"Lexical-remediation-only source must queue as Pending: {source.info.id}"
    remediation = {row["id"]: row for row in source_status.remediation_rows()}
    for expected in REBUILT_LEXICAL_ONLY_SOURCES:
        status = {source.info.id: source.status for source in all_sources().values()}[expected]
        assert status in {
            SourceStatus.AVAILABLE,
            SourceStatus.PENDING,
        }, f"Rebuilt lexical-only source regressed to Excluded: {expected}"
        if status is SourceStatus.PENDING:
            row = remediation.get(expected)
            assert row is not None and row["stage"] == source_status.PendingStage.LEXICAL_REMEDIATION_QUEUED.value
    for source in lexical_only.values():
        row = remediation.get(source.info.id)
        assert row is not None, f"Remediation queue lacks the queued source: {source.info.id}"
        assert row["stage"] == source_status.PendingStage.LEXICAL_REMEDIATION_QUEUED.value
        assert {claim["reason"] for claim in row["reasons"]} == {ExclusionReason.LEXICAL_REMEDIATION_REQUIRED.value}


def test_admission_blocker_strings_stay_mapped():
    """Every blocker string the population check can emit keeps its typed reason."""
    admission = ast.parse((Path("infra/marina/apps/rl_data_catalog/server/admission.py")).read_text())
    function = next(
        node
        for node in admission.body
        if isinstance(node, ast.FunctionDef) and node.name == "population_admission_blocker"
    )
    emitted = {
        node.value.value
        for node in ast.walk(function)
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    }
    assert emitted == set(POPULATION_BLOCKER_REASONS)
    for blocker in emitted:
        assert population_blocker_reason(blocker) is POPULATION_BLOCKER_REASONS[blocker]
    with pytest.raises(ValueError, match="Unmapped population admission blocker"):
        population_blocker_reason("an unmapped blocker")
    for message, reason in LEXICAL_MESSAGES.items():
        assert lexical_blocker_reason(message) is reason
    with pytest.raises(ValueError, match="Unmapped lexical qualification failure"):
        lexical_blocker_reason("an unmapped lexical failure")


@pytest.mark.parametrize(
    ("table", "members"),
    [
        (REASON_EXPLANATIONS, set(ExclusionReason)),
        (STATUS_EXPLANATIONS, set(SourceStatus)),
        (STAGE_EXPLANATIONS, set(PendingStage)),
    ],
)
def test_every_state_has_one_canonical_explanation(table, members):
    assert set(table) == members
    for explanation in table.values():
        assert explanation.label.strip()
        assert explanation.meaning.strip()
        assert explanation.clears.strip()


def test_column_explanations_cover_the_column_enums():
    """The Use and Method label tables cover exactly their enum values."""
    assert set(USE_EXPLANATIONS) == {use.value for use in SourceUse}
    assert set(METHOD_EXPLANATIONS) == set(SourceMethod)
    for item in USE_EXPLANATIONS.values():
        assert item.label.strip()
        assert item.meaning.strip()
    for item in METHOD_EXPLANATIONS.values():
        assert item.label.strip()
        assert item.meaning.strip()


def test_method_tag_aliases_validate_as_enum_members():
    """The stored legacy tags rl and sft validate as the canonical Method values."""
    assert SourceMethod("rl") is SourceMethod.RL
    assert SourceMethod("sft") is SourceMethod.SFT_VIABLE
    with pytest.raises(ValueError):
        SourceMethod("distillation")


def test_oversight_missing_explanation_carries_the_quick_receipt_path():
    # QUICK oversight admits a source: the explanation cannot read as if only
    # SAMPLE or FULL evidence could clear the reason.
    explanation = REASON_EXPLANATIONS[ExclusionReason.OVERSIGHT_MISSING]
    assert "QUICK" in explanation.clears
    assert "QUICK" in explanation.meaning


def test_difficulty_gap_mapping_targets_defined_reasons():
    mapped = {spec.exclusion for spec in DIFFICULTY_GAPS.values() if spec.exclusion is not None}
    assert mapped, "The typed gap table must keep at least one SOURCE-owned exclusion mapping"
    for reason in mapped:
        assert reason in ExclusionReason
        assert reason in REASON_EXPLANATIONS  # every mapped reason carries its canonical explanation


@pytest.mark.data_integration
def test_unspecified_legacy_is_gated_to_recorded_rulings():
    legacy = {
        source.info.id
        for source in all_sources().values()
        if any(claim.reason is ExclusionReason.UNSPECIFIED_LEGACY for claim in source.declaration.exclusion_claims)
    }
    legacy |= {
        row["id"]
        for row in [*source_status.pending_rows(), *source_status.metadata_rows()]
        if any(claim["reason"] == ExclusionReason.UNSPECIFIED_LEGACY.value for claim in row["reasons"])
    }
    assert legacy == set(NEEDS_RULING_SOURCES), "Record a user ruling and drop the row from NEEDS_RULING_SOURCES"


def test_reason_explanations_cover_every_typed_reason():
    explanations = source_status.reason_explanations()
    assert set(explanations) == {reason.value for reason in ExclusionReason}
    for explanation in explanations.values():
        assert set(explanation) == {"label", "meaning", "clears"}
        assert explanation["label"] and explanation["meaning"] and explanation["clears"]


def test_credential_dependent_source_renders_as_excluded_with_pinned_evidence():
    rows = source_status.metadata_rows()
    source_status.require_typed_rows(rows)
    row = next(item for item in rows if item["id"] == "Nemotron:Nemotron-RL-knowledge-web_search-mcqa")
    assert row["status"] == SourceStatus.EXCLUDED.value
    assert row["dataset_revision"] == "41028dbc9e06eb388ba99f9fb7a0078123b564c3"
    claim = ExclusionClaim.model_validate(row["reasons"][0])
    assert claim.reason is ExclusionReason.THIRD_PARTY_CREDENTIALS_REQUIRED
    assert claim.evidence.kind is ExclusionEvidenceKind.RECEIPT
    assert claim.evidence.uri.endswith("/resources_servers/google_search/configs/google_search.yaml")
    assert claim.evidence.sha256 == "bde849d0b28a4ba24bbb7fdb2c3c951f14c9bfc66727940acba322dbd7e8f848"
    explanation = source_status.reason_explanations()[claim.reason.value]
    assert explanation["label"] == "Third-party credentials required"
    assert "#12082" in explanation["clears"]


def test_metadata_exclusion_pins_match_the_license_check_fixtures():
    fixtures = json.loads(LICENSE_CHECKS.read_text())
    by_id = {row["source_id"]: row for row in fixtures}
    pins = {
        "GPUMODE:kernelbot-data": ("P0:GPUMODE/kernelbot-data", "E1"),
        "CyBench:andyzorigin-cybench": ("P0:andyzorigin/cybench", "F1"),
        "HAL:princeton-pli-hal-harness": ("P0:princeton-pli/hal-harness", "F2"),
        "MiroVerse:miromind-ai-MiroVerse-v0.1": ("P0:miromind-ai/MiroVerse-v0.1", "F1"),
    }
    for row_id, (fixture_id, rule) in pins.items():
        row = metadata_exclusions()[row_id]
        fixture = by_id[fixture_id]
        assert row.dataset_revision == fixture["revision"]
        assert rule in row.claims[0].evidence.message


@pytest.mark.data_integration
def test_metadata_exclusions_do_not_manufacture_payload_sources():
    catalog_ids = {source.info.id for source in all_sources().values()} | {
        source.info.id for source in configured_sources()
    }
    for row in metadata_exclusions().values():
        assert row.id not in catalog_ids, f"Metadata exclusion declared as a catalog source: {row.id}"
        assert row.claims, f"Metadata exclusion without a claim: {row.id}"
        for claim in row.claims:
            assert claim.evidence.message.strip()
            assert claim.evidence.uri, f"Metadata exclusion evidence without a link: {row.id}"


@pytest.mark.parametrize(
    "receipts,expected",
    [
        ({"actor census": set(), "grading": set()}, PendingStage.INTAKE_QUEUED),
        ({"actor census": {"fixture"}, "grading": set()}, PendingStage.MEASUREMENTS_PENDING),
        ({"actor census": {"fixture"}, "grading": {"fixture"}}, None),
    ],
)
def test_intake_without_data_or_grader_stays_pending_until_prepared(receipts, expected):
    assert source_status.pending_stage("fixture", receipts) is expected


def _admitted_source(tmp_path):
    from experiments.post_training.task_curation.tests.admission_fixtures import (  # noqa: PLC0415
        with_admission_census,
    )
    from experiments.post_training.task_curation.tests.numbers_pipeline import number_source  # noqa: PLC0415

    source = number_source(tmp_path / "input")
    source = replace(
        source,
        info=replace(
            source.info,
            oversight=OversightEvidence(
                level=OversightLevel.SAMPLE,
                campaign="fixture",
                verification="Fixture ingestion and grader controls executed.",
            ),
        ),
    )
    return with_admission_census(source)


def test_pending_declaration_without_stage_fails_the_build(tmp_path):
    """Regression: a Pending source without a PendingStage fails the build.

    The loader's typed Pending downgrade copies declarations with
    ``model_copy`` and re-checks them explicitly; the same check guards the
    model itself, so no Pending declaration without a stage can stage, load or
    land.
    """
    source = _admitted_source(tmp_path)
    assert source.status is SourceStatus.AVAILABLE
    copy = source.declaration.model_copy(update={"status": SourceStatus.PENDING, "stage": None})
    with pytest.raises(ValueError, match="carries no PendingStage"):
        require_typed_status_fields(copy)
    # The load-time downgrade assigns the stage from the backend evidence.
    staged = copy.model_copy(update={"stage": PendingStage.BACKEND_PREPARATION_PENDING})
    require_typed_status_fields(staged)
    with pytest.raises(ValueError, match="Only a Pending source carries a PendingStage"):
        require_typed_status_fields(staged.model_copy(update={"status": SourceStatus.AVAILABLE}))


def test_excluded_declaration_without_claim_fails_the_build(tmp_path):
    source = _admitted_source(tmp_path)
    copy = source.declaration.model_copy(update={"status": SourceStatus.EXCLUDED, "exclusion_claims": []})
    with pytest.raises(ValueError, match="carries no ExclusionReason"):
        require_typed_status_fields(copy)


def test_pending_extras_row_without_stage_fails_the_build():
    with pytest.raises(ValueError, match="carries no PendingStage"):
        source_status.require_typed_rows(
            [{"id": "Fixture:x", "display_name": "Fixture · x", "status": "Pending", "stage": None, "reasons": []}]
        )
    with pytest.raises(ValueError, match="carries no ExclusionReason"):
        source_status.require_typed_rows(
            [
                {
                    "id": "Fixture:y",
                    "display_name": "Fixture · y",
                    "status": "Excluded",
                    "stage": None,
                    "reasons": [],
                    "owner": "fixture-owner",
                }
            ]
        )
    source_status.require_typed_rows(
        [
            {
                "id": "Fixture:ok",
                "display_name": "Fixture · ok",
                "status": "Pending",
                "stage": "Intake queued",
                "reasons": [],
                "owner": "fixture-owner",
            },
            {
                "id": "Fixture:excluded",
                "display_name": "Fixture · excluded",
                "status": "Excluded",
                "stage": None,
                "reasons": [{"reason": "license-ban"}],
                "owner": "fixture-owner",
            },
        ]
    )


def test_extras_row_outside_an_enum_fails_the_build():
    rows = [
        {
            "id": "Fixture:status",
            "display_name": "Fixture · status",
            "status": "Not selectable",
            "stage": None,
            "reasons": [],
        },
        {
            "id": "Fixture:stage",
            "display_name": "Fixture · stage",
            "status": "Pending",
            "stage": "Sometime soon",
            "reasons": [],
        },
        {
            "id": "Fixture:reason",
            "display_name": "Fixture · reason",
            "status": "Excluded",
            "stage": None,
            "reasons": [{"reason": "needs-a-ruling"}],
        },
        {
            "id": "Fixture:use",
            "display_name": "Fixture · use",
            "status": "Available",
            "stage": None,
            "reasons": [],
            "use": "distillation",
        },
        {
            "id": "Fixture:method",
            "display_name": "Fixture · method",
            "status": "Available",
            "stage": None,
            "reasons": [],
            "method_tags": ["legacy"],
        },
        {"id": "Fixture:name", "display_name": "hand-set prose", "status": "Available", "stage": None, "reasons": []},
    ]
    for row in rows:
        with pytest.raises(ValueError, match=f"Fixture:{row['id'].split(':', 1)[1]}"):
            source_status.require_typed_rows([row])


def test_removed_exclusion_reasons_stay_removed():
    """Ruling 2026-11-23: the three retired reasons are gone from the taxonomy.

    Eval-only benchmarks are admitted as Use=eval sources; a snapshot budget is
    a runtime capacity constraint; a superseded source is
    Deprecated with a replacement link. The scripted checks reject all three
    values because the enum no longer carries them.
    """
    for removed in ("eval-only-benchmark", "snapshot-budget-exceeded", "superseded-by-replacement"):
        with pytest.raises(ValueError):
            ExclusionReason(removed)
        assert removed not in REASON_EXPLANATIONS


def test_production_backend_enum_matches_the_survey_deployment_classes():
    """The Atlas production-backend enum and the survey layer agree, member for member.

    The Backend Evidence page renders the enum from the taxonomy; a backend the
    survey layer promotes to production without a taxonomy member (or the
    reverse) fails here instead of silently vanishing from the page.
    """
    from shellbox.machine import BACKEND_DEPLOYMENT, DeploymentClass  # noqa: PLC0415

    survey_production = {
        backend.value for backend, cls in BACKEND_DEPLOYMENT.items() if cls is DeploymentClass.PRODUCTION
    }
    assert {backend.value for backend in ProductionBackend} == survey_production
    assert {backend.value for backend in BACKEND_EXPLANATIONS} == survey_production
    assert {reason.value for reason in BackendBlockerReason} <= set(BACKEND_BLOCKER_EXPLANATIONS)


def test_replacement_link_requires_a_deprecated_source(tmp_path):
    source = _admitted_source(tmp_path)
    base = source.declaration.model_dump()
    with pytest.raises(ValueError, match="Only a Deprecated source carries a replacement link"):
        require_typed_status_fields(
            QualifiedSourceDeclaration.model_validate({**base, "replacement_source_id": "Marin:replacement"})
        )
    deprecated = QualifiedSourceDeclaration.model_validate(
        {**base, "status": SourceStatus.DEPRECATED, "replacement_source_id": "Marin:replacement"}
    )
    assert deprecated.replacement_source_id == "Marin:replacement"
    with pytest.raises(ValueError, match="cannot supersede itself"):
        QualifiedSourceDeclaration.model_validate(
            {**base, "status": SourceStatus.DEPRECATED, "replacement_source_id": base["id"]}
        )
    with pytest.raises(ValueError, match="does not carry '<origin>:<dataset>'"):
        QualifiedSourceDeclaration.model_validate(
            {**base, "status": SourceStatus.DEPRECATED, "replacement_source_id": "no-origin"}
        )
    with pytest.raises(ValueError, match="Deprecated source carries no ExclusionReason"):
        claim = ExclusionClaim(
            reason=ExclusionReason.LICENSE_BAN,
            evidence=ExclusionEvidence(
                kind=ExclusionEvidenceKind.ISSUE_LINK,
                message="ruled",
                uri="https://github.com/marin-community/marin/issues/11497",
            ),
        )
        QualifiedSourceDeclaration.model_validate(
            {**base, "status": SourceStatus.DEPRECATED, "exclusion_claims": [claim.model_dump(mode="json")]}
        )


@pytest.mark.data_integration
def test_eval_only_benchmarks_carry_only_their_defect_claims():
    """The eval-only reason is retired: its benchmark rows keep their real claims.

    CrossCodeEval-derived sources are valid eval-benchmark sources (Use=eval);
    the grader defect, not the eval-only rule, keeps them out of selection.
    """
    for source_id in CROSSCODE_EVAL_SOURCE_IDS:
        source = all_sources()[source_id]
        reasons = {claim.reason for claim in source.declaration.exclusion_claims}
        assert source.declaration.intended_use is SourceUse.EVAL, source_id
        assert reasons <= {ExclusionReason.GRADER_DEFECT, ExclusionReason.CONTAMINATION_RISK}, source_id


def test_claim_only_projection_carries_the_typed_claims(tmp_path, monkeypatch):
    """The claim-only declaration carries its typed Reasons on the declaration itself.

    An unmeasured claim-carrying row projects the BASE declaration; the base
    model must carry exclusion_claims so the served Reasons exist and
    atlas-repair eligibility (ingest_stages.eligibility) — which re-validates
    the served declaration through ExcludedSource (exclusion_claims
    min_length=1) — sees them. Dropping the claims strands the row Excluded
    without Reasons and blocks its repair (the 2026-12-01 claims-DTO fix).
    """
    source = number_source(tmp_path / "claim-only-input", name="claim-only-fixture")
    claim = ExclusionClaim(
        reason=ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE,
        evidence=ExclusionEvidence(
            kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
            message="The measurement receipt chain does not exist at its declared release pin.",
            expected="measurement-receipt-set",
        ),
    )
    monkeypatch.setattr(
        source_module, "manual_exclusion_claims", lambda source_id: (claim,) if source_id == source.info.id else ()
    )
    source = replace(
        source, info=replace(source.info, within_source_dedup=None, data_restriction=DataRestriction.PRIVATE_ALWAYS)
    )
    declaration = source.declaration
    assert declaration.status is SourceStatus.EXCLUDED
    assert declaration.task_count is None
    assert [c.reason for c in declaration.exclusion_claims] == [ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE]

    served = declaration.model_dump(mode="json")
    assert declaration.intended_use is SourceUse.TRAIN
    assert declaration.data_restriction is DataRestriction.PRIVATE_ALWAYS
    assert tuple(declaration.consumer_findings) == source.consumer_findings
    assert "actor_census_input" not in served
    policy = IngestConfig(
        source_id=source.info.id,
        upstream=UpstreamPin(
            repository=served["dataset_id"],
            revision=served["dataset_revision"],
            path="numbers.txt",
        ),
        intended_use=(source.config.intended_use,),
        converter_module="experiments.post_training.task_curation.datasets.numbers_pipeline",
        cluster="marin",
        mode=IngestMode.REPAIR,
    )
    starting = eligible_source(policy, {source.info.id: served})
    assert [c.reason for c in starting.exclusion_claims] == [ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE]


@pytest.mark.data_integration
def test_excluded_declarations_carry_their_typed_reasons():
    """Every served Excluded declaration carries its Reasons — the live sweep.

    The claim-only projections (unmeasured rows whose claims-registry exclusion
    is their status) serve the base declaration; the base model's
    exclusion_claims field must carry the registry claims, and nothing else may
    serve Excluded without Reasons (the 2026-12-01 claims-DTO fix).
    """
    excluded = [source for source in all_sources().values() if source.declaration.status is SourceStatus.EXCLUDED]
    assert excluded
    for source in excluded:
        claims = source.declaration.exclusion_claims
        assert claims, f"{source.info.id} serves Excluded without Reasons"
        for claim in claims:
            assert claim.reason is not None, source.info.id
            assert claim.evidence is not None, source.info.id
    claim_only = [source for source in excluded if source.declaration.task_count is None]
    assert claim_only, "the claims-path projection must have unmeasured rows to test"
    for source in claim_only:
        registry = {claim.model_dump(mode="json") for claim in manual_exclusion_claims(source.info.id)}
        served = {claim.model_dump(mode="json") for claim in source.declaration.exclusion_claims}
        assert served == registry, source.info.id


@pytest.mark.data_integration
def test_superseded_sources_are_deprecated_with_resolvable_replacements():
    """Ruling 2026-11-23: superseded sources are Deprecated, never Excluded.

    Ruling 2026-11-24 adds calibforge-shared-v2: its data is already served as
    the rebuilt TaskSpec variant, so the Harbor population is superseded.
    """
    replacements = {
        "TaskTrove:laion__swesmith-oracle-filtered-v2",
        "TaskTrove:smartie-swesmith-admitted",
        "TaskTrove:smartie-calibforge-shared-v2",
    }
    declared = all_sources()
    for source_id in replacements:
        source = declared[source_id]
        assert source.status is SourceStatus.DEPRECATED, source_id
        assert source.declaration.exclusion_claims == [], source_id
    assert declared["TaskTrove:smartie-swesmith-admitted"].declaration.replacement_source_id == (
        "TaskTrove:swesmith-verifier-repaired-v5"
    )
    assert declared["TaskTrove:smartie-calibforge-shared-v2"].declaration.replacement_source_id == (
        "TaskTrove:smartie-calibforge-rebuilt-v1"
    )
    for source_id in replacements:
        replacement = declared[source_id].declaration.replacement_source_id
        assert replacement in declared, source_id


@pytest.mark.data_integration
def test_swe_rebench_repaired_base_is_deprecated_with_the_sealed_replacement():
    """The repaired SWE-rebench base carries its sealed cohort as the replacement.

    The sealed variant (@sealed-20261124) serves Available through its
    receipt-binding admission (coordinator ruling 2026-11-29; the six sealed
    receipts), so the repaired base (@repaired-20261119) — whose own admission
    claims (grading census, lexical remediation, TaskSpec conversion) stay
    unresolved — is superseded, not re-measured: it ships Deprecated with the
    typed replacement link and no exclusion claims (ruling 2026-11-23 shape).
    """
    declared = all_sources()
    base = declared["SWE-rebench:ibragim-bad/SWE-rebench-V2.1@repaired-20261119"]
    sealed = declared["SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124"]
    assert base.status is SourceStatus.DEPRECATED
    assert base.declaration.replacement_source_id == "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124"
    assert base.declaration.exclusion_claims == []
    assert sealed.status is SourceStatus.AVAILABLE
    assert sealed.declaration.exclusion_claims == []
    assert sealed.declaration.task_count == 7207


@pytest.mark.data_integration
def test_identity_following_base_stays_excluded_until_its_repaired_variant_is_declared():
    """Ruling 2026-11-28 (repair-taskspec-b): the base is closed as superseded, in two steps.

    The repaired deterministic variant (@repaired-20261123) stages for the next
    release's adoption; the declaration audit requires replacement links to resolve
    against declared sources, so the base's superseded pointer lands with the
    variant's declaration. Until then the base stays Excluded with its recorded
    claims and the repair lanes do not convert it.
    """
    source = all_sources()["TaskTrove:laion__nemotron-gym-identity-following-v4"]
    assert source.status is SourceStatus.EXCLUDED
    assert source.declaration.replacement_source_id is None
    staged = {staged_source.info.id for staged_source in pending_measurement_sources()}
    assert "TaskTrove:laion__nemotron-gym-identity-following-v4@repaired-20261123" in staged


@pytest.mark.data_integration
def test_hardmath_rhs_grader_defect_closure_is_excluded_with_issue_linked_evidence():
    """Ruling 384ad89c (2026-12-02, superseding 8dbdc941): stop the v2 publication.

    The .715 retained-records audit found 679 of 683 scored tasks at reward 0
    and the shipped verifyit re-grade matched 50/50, so the population's reward
    is untrustworthy (a grader defect, not a licence problem): @rhs ships
    Excluded, unmeasured, carrying the issue-linked grader-defect claim whose
    evidence points at the repair issue with the findings and the postmortem.
    Re-admission goes through the repair in that issue.
    """
    source = all_sources()["pafitis:hardmath@rhs"]
    assert source.status is SourceStatus.EXCLUDED
    claims = [claim for claim in source.exclusion_claims if claim.reason is ExclusionReason.GRADER_DEFECT]
    assert claims, "@rhs must carry its grader-defect closure claim"
    for claim in claims:
        assert claim.binding is None
        assert claim.evidence.kind is ExclusionEvidenceKind.ISSUE_LINK
        assert claim.evidence.uri == "https://github.com/marin-community/marin/issues/12692"
        message = claim.evidence.message
        assert "384ad89c" in message
        assert "https://github.com/marin-community/marin/issues/12692#issuecomment-7349227504" in message
        assert "https://github.com/marin-community/marin-logbooks/issues/91#issuecomment-7349196888" in message
        assert "679" in message and "683" in message
    declaration = source.declaration
    assert declaration.status is SourceStatus.EXCLUDED
    assert declaration.task_count is None, "a claim-only projection serves no measured population"
    served = {json.dumps(claim.model_dump(mode="json"), sort_keys=True) for claim in declaration.exclusion_claims}
    registry = {
        json.dumps(claim.model_dump(mode="json"), sort_keys=True) for claim in manual_exclusion_claims(source.info.id)
    }
    assert served == registry
    reasons = {claim.reason for claim in source.exclusion_claims}
    assert ExclusionReason.LICENSE_BAN not in reasons, "the licence was never the exclusion"


@pytest.mark.data_integration
def test_all_puzzles_v2_grader_defect_closure_is_excluded_with_issue_linked_evidence():
    """The 2026-12-02 burndown ruling (marin#12722): stop serving the v1 population.

    The v2-mix-019 audit found every Alphabetical_sorting descending puzzle graded
    against an ascending gold: 145 of 733 retained rows are unpassable by
    construction, so the population's reward is untrustworthy. The v1 variant
    ships Excluded pending repair (the v3 with regenerated descending golds);
    re-admission goes through the repair in issue 12722.
    """
    source = all_sources()["TaskTrove:laion__all-puzzles-v2"]
    assert source.status is SourceStatus.EXCLUDED
    claims = [claim for claim in source.exclusion_claims if claim.reason is ExclusionReason.GRADER_DEFECT]
    assert claims, "all-puzzles-v2 must carry its grader-defect closure claim"
    for claim in claims:
        assert claim.binding is None
        assert claim.evidence.kind is ExclusionEvidenceKind.ISSUE_LINK
        assert claim.evidence.uri == "https://github.com/marin-community/marin/issues/12722"
        message = claim.evidence.message
        assert "pending repair, see #12722" in message
        assert "145" in message and "733" in message
    declaration = source.declaration
    assert declaration.status is SourceStatus.EXCLUDED
    assert declaration.task_count is None, "a claim-only projection serves no measured population"
    served = {json.dumps(claim.model_dump(mode="json"), sort_keys=True) for claim in declaration.exclusion_claims}
    registry = {
        json.dumps(claim.model_dump(mode="json"), sort_keys=True) for claim in manual_exclusion_claims(source.info.id)
    }
    assert served == registry
    assert ExclusionReason.LICENSE_BAN not in {claim.reason for claim in source.exclusion_claims}


@pytest.mark.data_integration
def test_competitive_coding_v2_grader_defect_closure_is_excluded_with_issue_linked_evidence():
    """The 2026-12-02 burndown ruling (marin#12727): stop serving the v1 population.

    The instruction contract and the grading contract are two different tasks:
    every prompt demands a ```python chat answer while the grader only runs
    python3 /app/solution.py, so 70 percent of verified rows are structurally
    ungradeable. The v1 variant ships Excluded pending repair (the re-converted
    v2); re-admission goes through the repair in issue 12727.
    """
    source = all_sources()["TaskTrove:laion__nemotron-gym-competitive-coding-v2"]
    assert source.status is SourceStatus.EXCLUDED
    claims = [claim for claim in source.exclusion_claims if claim.reason is ExclusionReason.GRADER_DEFECT]
    assert claims, "competitive-coding-v2 must carry its grader-defect closure claim"
    for claim in claims:
        assert claim.binding is None
        assert claim.evidence.kind is ExclusionEvidenceKind.ISSUE_LINK
        assert claim.evidence.uri == "https://github.com/marin-community/marin/issues/12727"
        message = claim.evidence.message
        assert "pending repair, see #12727" in message
        assert "394" in message and "564" in message
    declaration = source.declaration
    assert declaration.status is SourceStatus.EXCLUDED
    assert declaration.task_count is None, "a claim-only projection serves no measured population"
    served = {json.dumps(claim.model_dump(mode="json"), sort_keys=True) for claim in declaration.exclusion_claims}
    registry = {
        json.dumps(claim.model_dump(mode="json"), sort_keys=True) for claim in manual_exclusion_claims(source.info.id)
    }
    assert served == registry


@pytest.mark.data_integration
def test_swesmith_verifier_repaired_v5_is_readmitted_under_the_repackager_ruling():
    """The 2026-12-02 user ruling reaffirms the 11/15 repackager rule (marin#11497).

    The repackaged SWE-smith containers carry their upstream MIT grant, so the
    2026-11-30 closure — which let the F2 aggregate-card table override the
    user's clearance — is reversed: the manual license-ban claim retires, the
    receipt re-pins to the current taskspec release resolving MIT through
    SWE-bench/SWE-smith, and the source serves Available again.
    """
    source = all_sources()["TaskTrove:swesmith-verifier-repaired-v5"]
    assert source.status is SourceStatus.AVAILABLE
    assert source.declaration.task_count == 7016
    assert tuple(source.exclusion_claims) == ()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.dataset_id == "open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g"
    assert receipt.resolved_source is not None
    assert receipt.resolved_source.dataset_id == "SWE-bench/SWE-smith"
    assert receipt.resolved_source.revision == "ea6d7173829c7ec8fa16c22055699ff2e9188091"
    assert manual_exclusion_claims("TaskTrove:swesmith-verifier-repaired-v5") == ()


@pytest.mark.data_integration
def test_the_burndown_evidence_link_is_recorded_on_the_structured_outputs_row():
    """The 2026-12-02 second correction: structured-outputs-v4 stays as-is with its
    evidence link recorded (no exclusion, no status change). Calibforge's own row
    moved to the coordinator's option-(b) retirement, which its ruling test pins.
    """
    structured = source_owner("TaskTrove:laion__nemotron-gym-structured-outputs-v4")
    assert structured is not None
    assert "https://github.com/marin-community/marin/issues/12718" in structured.note
    # The row keeps its serving state: the burndown records evidence only.
    sources = all_sources()
    assert sources["TaskTrove:laion__nemotron-gym-structured-outputs-v4"].status is SourceStatus.AVAILABLE


@pytest.mark.data_integration
def test_calibforge_repair_admission_is_retired_under_the_coordinator_ruling():
    """The 2026-12-02 coordinator ruling (option (b) on the #12694 burndown): a
    population that grades 0 of 5,577 cohort rows cannot serve Available — the
    repair admission is retired and the configured row carries the grader-defect
    claim, so it serves Excluded pending the v3 re-delivery (dq-repair-contract).
    The claim-carrying row stays served with its Reasons; atlas-repair and the v3
    lane start from the visible Excluded row.
    """
    source = all_sources()["TaskTrove:smartie-calibforge-rebuilt-v1"]
    assert source.status is SourceStatus.EXCLUDED
    claims = source.exclusion_claims
    # The coordinator's ruling claim rides on the original admission chain's
    # measurement-gap claims (retained-population-empty, lexical-remediation-
    # required, actor-census-missing): the unqualified row's factual state, all
    # cleared when the v3 re-delivery re-registers the repair admission.
    manual = next(claim for claim in claims if claim.reason is ExclusionReason.GRADER_DEFECT)
    assert manual.evidence.uri == "https://github.com/marin-community/marin/issues/12730"
    assert "Grader path defect, pending repair, see #12730" in manual.evidence.message
    assert {claim.reason for claim in claims} == {
        ExclusionReason.RETAINED_POPULATION_EMPTY,
        ExclusionReason.LEXICAL_REMEDIATION_REQUIRED,
        ExclusionReason.ACTOR_CENSUS_MISSING,
        ExclusionReason.GRADER_DEFECT,
    }
    # The claim-only shape: the population fields stay unmeasured.
    assert source.declaration.task_count is None
    # The admission no longer qualifies the source: no repair registration remains.
    assert "TaskTrove:smartie-calibforge-rebuilt-v1" not in repair_admission_source_ids()


@pytest.mark.data_integration
def test_hardmath_base_stays_excluded_waiting_for_the_rhs_repair():
    """Ruling 384ad89c: the base's re-admission goes through the same repair.

    The base pafitis:hardmath population keeps its own recorded claims and
    must not flip status while its variant is closed; only the repair in the
    claim's issue re-admits either row.
    """
    source = all_sources()["pafitis:hardmath"]
    assert source.status is SourceStatus.EXCLUDED
    assert source.exclusion_claims


@pytest.mark.data_integration
def test_hardmath_grader_defect_claim_scopes_to_the_rhs_variant():
    """The closure claim must not leak beyond its ruled variant.

    A source outside the ruling's scope — an unmeasured row sharing nothing
    but the family prefix — carries no manual claims and fails closed through
    the registry lookup rather than inheriting @rhs's exclusion.
    """
    unrelated = "pafitis:hardmath@unrelated-variant"
    assert manual_exclusion_claims(unrelated) == ()
    for source in all_sources().values():
        if source.info.id.startswith("pafitis:hardmath") and source.info.id != "pafitis:hardmath@rhs":
            assert not any(
                claim.reason is ExclusionReason.GRADER_DEFECT for claim in source.exclusion_claims
            ), source.info.id


@pytest.mark.data_integration
def test_harbor_calibforge_population_is_superseded_by_its_rebuilt_taskspec_variant():
    """Ruling 2026-11-24: the shared-v2 Harbor cohort is superseded, not re-converted.

    Its data was served as the rebuilt TaskSpec variant
    (TaskTrove:smartie-calibforge-rebuilt-v1), so the Harbor population is
    Deprecated with the typed replacement link and carries no exclusion claims.
    The replacement now serves Excluded under the coordinator's option-(b)
    retirement (the #12730 grader path defect, pending the v3 re-delivery); the
    link still resolves in any status per the 2026-11-23 ruling.
    """
    source = all_sources()["TaskTrove:smartie-calibforge-shared-v2"]
    assert source.status is SourceStatus.DEPRECATED
    assert source.declaration.exclusion_claims == []
    assert source.declaration.replacement_source_id == "TaskTrove:smartie-calibforge-rebuilt-v1"
    replacement = all_sources()["TaskTrove:smartie-calibforge-rebuilt-v1"]
    assert replacement.status is SourceStatus.EXCLUDED
    assert replacement.info.task_format is TaskFormat.TASKSPEC


@pytest.mark.data_integration
def test_invalid_display_name_declarations_are_fixed():
    """The four prose/free-text display-name declarations now derive from their IDs.

    The r38 served rows carried hand-set titles ('OpenResearcher TRAIN' prose,
    pipeline-suffix names); the identity rule regenerates every display name as
    '<origin> · <dataset path>' and the declaration model carries no free-text
    name field at all.
    """
    from finestore.rl.curation import source_display_name  # noqa: PLC0415

    for source_id in (
        "TaskTrove:tasktrove-e2egit-large-rebuilt-v1",
        "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_math_tir",
        "OpenResearcher:OpenResearcher-Dataset",
        "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_structured_outputs_v3",
    ):
        declaration = all_sources()[source_id].declaration
        assert declaration.display_name == source_display_name(declaration.id), source_id
    assert "name" not in QualifiedSourceDeclaration.model_fields


@pytest.mark.data_integration
def test_pending_rows_carry_typed_columns():
    uses = {use.value for use in SourceUse}
    methods = {method.value for method in SourceMethod}
    stages = {stage.value for stage in PendingStage}
    for row in source_status.pending_rows():
        assert row["use"] in uses, f"Pending row Use outside SourceUse: {row['id']}"
        assert "task_format" not in row, f"Pending row still carries the dropped Format column: {row['id']}"
        assert row["method_tags"] and set(row["method_tags"]) <= methods, row["id"]
        # The 2026-11-26 15:20 EST user rule: a queued row with recorded manual
        # exclusion claims renders Excluded and carries no PendingStage.
        if row["status"] == SourceStatus.PENDING.value:
            assert row["stage"] in stages, f"Pending row stage outside PendingStage: {row['id']}"
        else:
            assert row["stage"] is None and row["reasons"], row["id"]


def test_status_enum_semantics(tmp_path, monkeypatch):
    from experiments.post_training.task_curation.tests.admission_fixtures import (  # noqa: PLC0415
        with_admission_census,
    )
    from experiments.post_training.task_curation.tests.numbers_pipeline import number_source  # noqa: PLC0415

    source = number_source(tmp_path / "input")
    assert source.status is SourceStatus.EXCLUDED
    source = replace(
        source,
        info=replace(
            source.info,
            oversight=OversightEvidence(
                level=OversightLevel.SAMPLE,
                campaign="fixture",
                verification="Fixture ingestion and grader controls executed.",
            ),
        ),
    )
    source = with_admission_census(source)
    assert source.status is SourceStatus.AVAILABLE
    deprecated = replace(source, info=replace(source.info, tags=(*source.info.tags, "deprecated")))
    assert deprecated.status is SourceStatus.DEPRECATED
    tagged = replace(source, info=replace(source.info, tags=(*source.info.tags, "excluded")))
    with pytest.raises(ValueError, match="without a typed exclusion claim"):
        _ = tagged.status
    lexical = replace(source, info=replace(source.info, lexical_contamination=None))
    assert lexical.status is SourceStatus.PENDING  # remediation work queues the row, not excludes it
    quick = replace(
        source,
        info=replace(
            source.info,
            oversight=OversightEvidence(
                level=OversightLevel.QUICK, campaign="fixture", verification="Fixture conversion executed."
            ),
        ),
    )
    assert quick.status is SourceStatus.AVAILABLE  # user ruling: QUICK QC admits to the Atlas
    import experiments.post_training.task_curation.sources as source_catalog  # noqa: PLC0415
    from experiments.post_training.task_curation.sources import runnable_sources  # noqa: PLC0415

    monkeypatch.setattr(source_catalog, "all_sources", lambda: {quick.info.id: quick})
    assert quick.name not in runnable_sources()  # QUICK stays out of the default training selection
