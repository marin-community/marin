# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Agentic sources are admitted only in an accepted task format."""

from dataclasses import replace
from pathlib import Path

import pytest
from finestore.rl.curation import (
    DatasetRelease,
    DaytonaMeasurement,
    DaytonaUnsafeReason,
    OversightEvidence,
    OversightLevel,
)
from finestore.rl.status_taxonomy import (
    REASON_EXPLANATIONS,
    DataRestriction,
    ExclusionBinding,
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
    SourceStatus,
)
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation import exclusion_registry
from experiments.post_training.task_curation import sources as source_catalog
from experiments.post_training.task_curation.census_binding import ActorCensusReceipt
from experiments.post_training.task_curation.datasets import native_releases
from experiments.post_training.task_curation.datasets.litecoder import tasks as litecoder
from experiments.post_training.task_curation.datasets.mcp_atlas_easy import tasks as mcp_atlas_easy
from experiments.post_training.task_curation.datasets.mimo import tasks as mimo
from experiments.post_training.task_curation.datasets.tasktrove import judged
from experiments.post_training.task_curation.datasets.terminal_lego import tasks as terminal_lego
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.retained_release import RetainedCohort
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)
from experiments.post_training.task_curation.sources import all_sources, require_accepted_task_format, runnable_sources
from experiments.post_training.task_curation.tests.numbers_pipeline import number_source
from infra.marina.apps.rl_data_catalog.server import license_registry, licensing
from infra.marina.apps.rl_data_catalog.server.licensing import require_unbanned, source_license_ban

FIXTURE_COHORT_REPO = "open-athena/fixture-tasks"
FIXTURE_COHORT_REVISION = "a" * 40


def _inject_offline_prebuilt_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve consistent fixture qualification documents for the prebuilt catalog reads.

    ``configured_sources`` validates each prebuilt dataset's pinned qualification
    document against its declared release. Offline unit tests cannot read the
    private registry archive, so each dataset module's registry read returns a
    consistent fixture document; the download boundary refuses any network read.
    """
    release = DatasetRelease(
        repo=FIXTURE_COHORT_REPO,
        revision=FIXTURE_COHORT_REVISION,
        url=f"https://huggingface.co/datasets/{FIXTURE_COHORT_REPO}/tree/{FIXTURE_COHORT_REVISION}",
    )

    def fixture_info(prefix: str) -> SourceInfo:
        return SourceInfo(
            origin=SourceOrigin.MARIN,
            upstream_dataset=f"fixture/{prefix}",
            upstream_name=f"{prefix} fixture",
            build_path="fixture prebuilt qualification",
            current_release=release,
        )

    def admitted_document(prefix: str) -> dict:
        info = fixture_info(prefix)
        config = PrebuiltCohort(
            name="fixture",
            version="fixture-1",
            repo=release.repo,
            revision=release.revision,
            expected_rows=1,
            intended_use=IntendedUse.TRAIN,
        )
        return {
            "source_id": info.id,
            "original_info": info,
            "config": config,
            "admission": {"filtration": {"original_count": config.expected_rows}},
        }

    def eval_document(prefix: str) -> dict:
        info = fixture_info(prefix)
        config = PrebuiltCohort(
            name="fixture",
            version="fixture-1",
            repo=release.repo,
            revision=release.revision,
            expected_rows=1,
            intended_use=IntendedUse.EVAL,
        )
        return {"source_id": info.id, "info": info, "cohort": config}

    mimo_info = fixture_info("mimo")
    mimo_cohort = RetainedCohort(
        name="fixture",
        version="fixture-1",
        release=release,
        original_dataset=SourceReference(release.repo, release.revision, release.url),
        expected_rows=1,
        tasks_parquet_sha256="a" * 64,
        intended_use=IntendedUse.TRAIN,
        evidence_url=f"{release.url}/evidence",
    )
    monkeypatch.setattr(litecoder, "read_registry_json", lambda path: admitted_document("litecoder"))
    monkeypatch.setattr(terminal_lego, "read_registry_json", lambda path: admitted_document("terminal-lego"))
    monkeypatch.setattr(mcp_atlas_easy, "read_registry_json", lambda path: eval_document("mcp-atlas-easy"))
    monkeypatch.setattr(
        mimo,
        "read_registry_json",
        lambda path: {"source_id": mimo_info.id, "info": mimo_info, "cohort": mimo_cohort},
    )


@pytest.mark.data_integration
@pytest.mark.parametrize(
    "source_id,dataset",
    [
        ("marcusm117:ProofNet-Verified", "marcusm117/ProofNet-Verified"),
        ("project-numina:NuminaMath-LEAN", "project-numina/NuminaMath-LEAN"),
    ],
)
def test_new_lean_sources_wait_for_measurement_before_entering_the_atlas_catalog(monkeypatch, source_id, dataset):
    """The staged lean sources wait for measurement outside the assembled catalog.

    The offline staging assertions live on the main-sync test beside this one;
    this one assembles the real catalog, which reads the private registry
    archive, so it runs in the data-integration lane.
    """
    monkeypatch.setattr(native_releases, "read_registry_json", lambda path: {"entries": []})
    _inject_offline_prebuilt_registries(monkeypatch)
    pending = {source.info.id: source for source in source_catalog.pending_measurement_sources()}
    source = pending[source_id]
    assert source.dataset.name == dataset
    assert source.info.actor_census_input is None
    assert source.info.within_source_dedup is None
    assert source.info.lexical_contamination is None
    assert source.info.id not in {source.info.id for source in source_catalog.configured_sources()}


@pytest.mark.data_integration
def test_main_sync_sources_stay_out_of_the_served_catalog():
    """The staged main-sync ids are absent from the assembled served catalog.

    The offline staging test above pins the mechanism (the hold set and the
    intake listing); this one assembles the real catalog, which reads the
    private registry archive, and pins the served-set outcome.
    """
    served = set(all_sources())
    configured = {source.info.id for source in source_catalog.configured_sources()}
    for source_id in source_catalog.MAIN_SYNC_PENDING_IDS:
        assert source_id not in served, source_id
        assert source_id not in configured, source_id


@pytest.mark.data_integration
@pytest.mark.parametrize("source_id", sorted(source_catalog.MAIN_SYNC_STAGED_IDS))
def test_main_sync_sources_stage_for_r41_intake_outside_the_served_catalog(source_id):
    """Main-sync sources stage for R41 intake; they never enter the served catalog.

    The 2026-11-25 main-sync landing: origin/main declares 20 training sources the
    Atlas r39 cut does not carry under any ID. They enter through the standing
    pending mechanism only — staged for intake at their main pins until ingest
    qualifies them — and none is wired into the served declarations (the release
    lane freezes any wired source mid-cut). The 2026-11-30 exclusion-declaration
    ruling dispositioned the grader-missing rows instead: they serve Excluded with
    their Reasons (EXCLUDED_VISIBLE_IDS) and their own test pins that contract.
    """
    if source_id in source_catalog.EXCLUDED_VISIBLE_IDS:
        pytest.skip("dispositioned by the 2026-11-30 exclusion-declaration ruling")
    if source_id in judged.SUBSTITUTED_JUDGE_SOURCES:
        pytest.skip("qualifying toward Available via the judge-substitution ruling")
    pending = {source.info.id: source for source in source_catalog.pending_measurement_sources()}
    source = pending[source_id]
    assert source.info.id in source_catalog.R41_PENDING_SOURCE_IDS
    # Staged declarations bind no admission evidence yet: intake measures them.
    assert source.info.actor_census_input is None
    assert source.info.within_source_dedup is None
    assert source.info.lexical_contamination is None


@pytest.mark.data_integration
@pytest.mark.parametrize("source_id", sorted(source_catalog.EXCLUDED_VISIBLE_IDS))
def test_excluded_visible_sources_serve_with_their_reasons(source_id):
    """The dispositioned grader-missing rows serve Excluded with their typed Reasons.

    The user's workflow contract (2026-11-30 ruling): an Excluded source stays in
    the Atlas pinned and visible with its Reasons, because atlas-repair starts
    from one. Each row carries its claims-registry exclusion (grader-missing),
    binds its measured population, and leaves the pending-intake listing.

    Assembles the real catalog (the private registry archive), so it runs in the
    data-integration lane like its sibling served-set tests.
    """
    served = source_catalog.all_sources()
    source = served[source_id]
    declaration = source.declaration
    assert declaration.status.value == "Excluded"
    claims = declaration.exclusion_claims
    assert claims, "an Excluded-visible row carries its claims-registry exclusion"
    assert claims[0].reason.value == "grader-missing"
    assert source.info.id not in {s.info.id for s in source_catalog.pending_measurement_sources()}
    # The measured population binds: the claim is the status, not a missing census.
    assert declaration.task_count is not None and declaration.task_count > 0


@pytest.mark.data_integration
@pytest.mark.parametrize("source_id", sorted(source_catalog.MAIN_SYNC_BANNED_IDS))
def test_kto_components_are_license_banned_and_stage_nowhere(source_id, monkeypatch):
    """The KTO components are banned at their pin (doubt-means-ban ruling, #11497).

    trl-lib/kto-mix-14k @4470f033 declares no license anywhere on its card, so the
    standing doubt rule bans the three components: admission refuses them and they
    stage nowhere — not the served declarations and not the intake queue. The ban
    lifts only with a recorded permissive grant at the pin.
    """
    # The autouse evaluation fixture blanks the ban registry; this test pins the
    # real registry's decision, so restore it (and its cache) around the check.
    monkeypatch.setattr(licensing, "LICENSE_BANS", license_registry.LICENSE_BANS)
    licensing.license_bans.cache_clear()
    assert source_id not in {source.info.id for source in source_catalog.pending_measurement_sources()}
    ban = source_license_ban(source_id, None)
    assert ban is not None and ban.classification == "missing"
    with pytest.raises(ValueError, match="License banned"):
        require_unbanned(source_id, None)


def _agentic(task_format: TaskFormat | None, source_id: str = "Marin:agentic") -> RlDataSource:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            id=source_id,
            upstream_dataset=(source_id).partition(":")[2],
            upstream_name=(source_id).partition(":")[2],
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("agentic",),
            task_format=task_format,
        )
    )


@pytest.mark.parametrize(
    "task_format, source_id, error",
    [(None, "Marin:agentic", "declares no task format")],
)
def test_unaccepted_agentic_formats_are_rejected(task_format, source_id, error):
    with pytest.raises(ValueError, match=error):
        require_accepted_task_format(_agentic(task_format, source_id))


def _admitted_fixture(tmp_path: Path) -> RlDataSource:
    from experiments.post_training.task_curation.tests.admission_fixtures import with_admission_census  # noqa: PLC0415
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


def test_harbor_source_is_refused_without_a_taskspec_conversion_receipt(tmp_path):
    """TaskSpec-only admission: a Harbor population fails closed, never admits.

    marin #12167 removes the Harbor runtime from SkyRL; RL serves only
    executable TaskSpecs through RolloutEngine. A source whose declared shape
    is not TaskSpec has no verified TaskSpec conversion receipt for its
    admitted revision, so admission refuses it with NOT_TASKSPEC_CONVERTED
    even when every other admission receipt is complete. Declaring the
    TaskSpec shape (the conversion census then binds the admitted pin) is what
    clears it.
    """
    source = _admitted_fixture(tmp_path)
    assert source.status is SourceStatus.AVAILABLE
    harbor = replace(source, info=replace(source.info, task_format=TaskFormat.HARBOR))
    blocker = "admission requires a verified TaskSpec conversion receipt for the admitted revision"
    assert blocker in harbor.admission_blockers
    claims = {claim.reason for claim in harbor.admission_claims}
    assert ExclusionReason.NOT_TASKSPEC_CONVERTED in claims
    claim = next(c for c in harbor.admission_claims if c.reason is ExclusionReason.NOT_TASKSPEC_CONVERTED)
    assert claim.evidence.kind is ExclusionEvidenceKind.MISSING_ARTIFACT
    assert "harbor" in claim.evidence.expected
    assert harbor.status is SourceStatus.EXCLUDED


def test_an_admitted_source_with_an_unsafe_census_stays_available(tmp_path: Path) -> None:
    """The 18-source revert (coordinator, 2026-12-01).

    95e4ffe65e treated an unsafe Daytona census as an admission blocker "for any tag
    set", re-deriving 18 previously-admitted sources to Excluded and over-applying
    ruling 1a073261 (the census's unbuilt_image is a static-model measure that
    declarative builds disprove). The census is a runtime/health note, not an
    admission claim; claim_retirement's landing-time gate owns the real fail-open.
    """
    source = _admitted_fixture(tmp_path)
    assert source.status is SourceStatus.AVAILABLE
    unsafe = replace(
        source.info,
        daytona_machine_slots=462,
        daytona_execution_failures=462,
        daytona_unsafe_reasons=[DaytonaUnsafeReason.UNBUILT_IMAGE],
        daytona_unsafe_details={"unbuilt_image": "agent: unresolved build context"},
        daytona_unsafe_counts={"unbuilt_image": 462},
    )
    gated = replace(source, info=unsafe)
    assert gated.status is SourceStatus.AVAILABLE
    assert ExclusionReason.NO_SUPPORTED_BACKEND not in {claim.reason for claim in gated.admission_claims}
    assert gated.admission_blockers == source.admission_blockers


def test_not_taskspec_converted_explanation_requires_a_verified_conversion_receipt():
    explanation = REASON_EXPLANATIONS[ExclusionReason.NOT_TASKSPEC_CONVERTED]
    assert "verified TaskSpec conversion receipt" in explanation.meaning
    assert "admitted revision" in explanation.clears


@pytest.mark.data_integration
def test_every_catalog_declaration_resolves_to_exactly_one_task_format():
    """The served catalog only carries declarations whose task layout resolves to one enum value."""
    for source in all_sources().values():
        declaration = source.catalog_declaration
        if declaration is None:
            continue
        assert isinstance(declaration.task_format, TaskFormat)


def test_pipeline_less_pointers_are_rejected():
    with pytest.raises(ValueError, match="no registered conversion pipeline"):
        _ = _agentic(TaskFormat.TASKSPEC).declaration


@pytest.mark.parametrize("missing", ["count", "basis", "oversight", "verification"])
def test_unqualified_agentic_pipeline_stays_visible_but_cannot_be_selected(monkeypatch, missing):
    info = replace(
        _agentic(TaskFormat.TASKSPEC).info,
        within_source_dedup=number_source(Path("unused")).info.within_source_dedup,
        daytona_snapshot_count=1,
        daytona_machine_slots=1,
        daytona_execution_failures=0,
        daytona_count_basis="production snapshot identities over pinned tasks",
        oversight=OversightEvidence(
            level=OversightLevel.SAMPLE, campaign="fixture", verification="20/20 negative controls"
        ),
    )
    if missing == "count":
        info = replace(info, daytona_snapshot_count=None)
    elif missing == "basis":
        info = replace(info, daytona_count_basis=None)
    elif missing == "oversight":
        info = replace(info, oversight=None)
    else:
        info = replace(
            info, oversight=OversightEvidence(level=OversightLevel.SAMPLE, campaign="fixture", verification="")
        )
    source = replace(number_source(Path("unused")), info=info)
    monkeypatch.setattr("experiments.post_training.task_curation.sources.all_sources", lambda: {info.id: source})
    if missing in {"count", "basis"}:
        with pytest.raises(ValueError, match="actor safety measurement"):
            _ = source.declaration
        return
    assert source.name not in runnable_sources()
    assert source.declaration.status == "Excluded"


@pytest.mark.data_integration
def test_every_registered_source_declares_catalog_metadata():
    """Missing census evidence remains pending when catalog metadata is declared."""
    for source in all_sources().values():
        declaration = source.declaration
        assert declaration.id == source.info.id


@pytest.mark.data_integration
def test_nemotron_gym_math_v5_is_deprecated_in_favor_of_the_qa_repair():
    """The user ruled math-v5 Deprecated in favor of the repaired math_gym-qa pin.

    Deprecated stays trainable on explicit request: the tag carries no exclusion
    claim, so the row resolves to SourceStatus.DEPRECATED and the default
    training selections skip it.
    """
    source = all_sources()["TaskTrove:laion__nemotron-gym-math-v5"]
    assert source.status is SourceStatus.DEPRECATED
    assert "deprecated" in source.info.tags
    assert source.exclusion_claims == ()
    assert "TaskTrove:tasktrove-math_gym-qa" in source.info.notes


@pytest.mark.parametrize(
    "reason,preserve",
    [
        (ExclusionReason.EXECUTION_REQUIREMENT_MISSING, True),
        (ExclusionReason.DELIVERY_CONTRACT_MISSING, True),
        (ExclusionReason.DELIVERY_CONTRACT_MISSING, False),
        (ExclusionReason.LICENSE_BAN, True),
        (ExclusionReason.LICENSE_BAN, False),
        (ExclusionReason.EXECUTION_REQUIREMENT_MISSING, False),
        (ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE, False),
        (ExclusionReason.STATIC_RETENTION_ZERO, False),
    ],
)
def test_marked_demotion_preserves_sealed_measurements_without_changing_other_dispositions(
    tmp_path, monkeypatch, reason, preserve
):
    measured = _admitted_fixture(tmp_path)
    receipt = measured.info.within_source_dedup
    source = replace(measured, info=replace(measured.info, within_source_dedup=None))
    claim = ExclusionClaim(
        reason=reason,
        binding=ExclusionBinding.PRESERVE_MEASURED_POPULATION if preserve else None,
        evidence=ExclusionEvidence(
            kind=ExclusionEvidenceKind.RECEIPT,
            message="Actual CURRENT control could not provision its declared environment",
            uri="s3://fixture/current-controls.json",
            sha256="a" * 64,
        ),
    )
    monkeypatch.setattr(
        exclusion_registry,
        "_claims_document",
        lambda: {source.info.id: (claim,)},
    )
    binding = measured.info.actor_census_input
    actor = ActorCensusReceipt(
        source_id=source.info.id,
        input=binding,
        integrity_contracts=None,
        measurement=DaytonaMeasurement(
            dataset_id=binding.dataset_id,
            dataset_revision=binding.dataset_revision,
            daytona_snapshot_count=0,
            daytona_machine_slots=0,
            daytona_execution_failures=0,
            daytona_count_basis="sealed fixture census",
            daytona_unsafe_reasons=[],
            daytona_unsafe_details={},
        ),
    )
    # Receipt readers are the registry I/O boundary. Execute the real binders.
    monkeypatch.setattr(source_catalog, "actor_census_receipts", lambda: {source.info.id: actor})
    for name in ("lexical_measurements", "retained_release_receipts", "grading_census_receipts"):
        monkeypatch.setattr(source_catalog, name, lambda: {})
    monkeypatch.setattr(source_catalog, "read_dedup_receipts", lambda *args, **kwargs: {source.info.id: receipt})
    bound = source_catalog.bind_measured_receipts([source])[0]
    assert bound.status is SourceStatus.EXCLUDED
    if preserve:
        assert bound.info.within_source_dedup == receipt
        assert bound.info.actor_census_input == measured.info.actor_census_input
        assert bound.dataset == measured.dataset
        assert bound.declaration.dataset_revision == measured.declaration.dataset_revision
    else:
        assert bound.info.within_source_dedup is None
