# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Daytona safety and catalog status."""

from dataclasses import replace

import pytest
from finestore.rl.curation import (
    DAYTONA_SAFE_SNAPSHOT_LIMIT,
    AdmissionCounts,
    CurationMode,
    CurationSummary,
    DaytonaSafety,
)
from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
    LicenseCheckVerdict,
    LicenseEvidence,
    LicenseReceipt,
    LicenseVerdict,
    check_license,
    license_verdict,
)
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.datasets.skyrl import math, preference
from experiments.post_training.task_curation.datasets.upstream_licenses import UPSTREAM_LICENSES
from experiments.post_training.task_curation.source import EXCLUDED_TAG, RlDataSource, SourceInfo, SourceOrigin
from experiments.post_training.task_curation.sources import all_sources

MEASURED = {"daytona_snapshot_count": 5, "daytona_count_basis": "shellbox-identity over pinned payloads"}


def test_non_agentic_sources_are_daytona_safe_without_an_authored_value():
    source = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="math",
            upstream_name="math",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("rlvr", "single-turn"),
        )
    )
    assert source.declaration.daytona_safety is DaytonaSafety.SAFE


def test_an_agentic_verdict_comes_from_the_measured_count():
    """The verdict is derived from the count, so no field on the source can set it."""
    agent = SourceInfo(
        data_restriction=DataRestriction.OPEN,
        upstream_dataset="agent",
        upstream_name="agent",
        build_path="test",
        origin=SourceOrigin.MARIN,
        tags=("agentic",),
    )
    inferred = RlDataSource(info=replace(agent, **MEASURED))
    assert inferred.declaration.daytona_safety is DaytonaSafety.SAFE
    assert inferred.declaration.daytona_snapshot_count == 5
    assert inferred.declaration.daytona_snapshot_threshold == DAYTONA_SAFE_SNAPSHOT_LIMIT

    over = RlDataSource(info=replace(agent, **{**MEASURED, "daytona_snapshot_count": DAYTONA_SAFE_SNAPSHOT_LIMIT + 1}))
    assert over.declaration.daytona_safety is DaytonaSafety.UNSAFE

    refused = RlDataSource(info=replace(agent, **MEASURED, daytona_execution_failures=1))
    assert refused.declaration.daytona_safety is DaytonaSafety.UNSAFE


def test_an_unmeasured_agentic_source_is_unassessed_whatever_it_declares():
    agent = SourceInfo(
        data_restriction=DataRestriction.OPEN,
        upstream_dataset="agent",
        upstream_name="agent",
        build_path="test",
        origin=SourceOrigin.MARIN,
        tags=("agentic",),
    )
    assert RlDataSource(info=agent).declaration.daytona_safety is DaytonaSafety.UNASSESSED
    assert (
        RlDataSource(info=replace(agent, daytona_count_basis="x")).declaration.daytona_safety is DaytonaSafety.UNASSESSED
    )


def test_a_verified_upstream_pin_admits_every_row_that_ships_it():
    """A row whose own payload names no license follows the verified original upstream."""
    covered = set()
    for source in all_sources().values():
        dataset = source.dataset
        key = (dataset.name, dataset.revision) if dataset is not None else None
        if key not in UPSTREAM_LICENSES:
            continue
        covered.add(key)
        lineage = UPSTREAM_LICENSES[key]
        assert source.info.license_lineage == lineage
        assert license_verdict(tuple(lineage.declaration.license_ids)) is LicenseVerdict.ALLOWED
        repackage = LicenseReceipt(
            source_id=source.info.id,
            dataset_id=dataset.name,
            revision=dataset.revision,
            resolved_at="2026-12-22T12:00:00+00:00",
            resolver_version=LICENSE_RESOLVER_VERSION,
            evidence=[
                LicenseEvidence(
                    url=f"https://huggingface.co/datasets/{dataset.name}/resolve/{dataset.revision}/README.md",
                    kind="readme_notice",
                    sha256="a" * 64,
                    license_ids=[],
                    quoted_lines=["(no license statement in this document)"],
                )
            ],
            bundled_third_party=False,
            model_generated_outputs=False,
        )
        check = check_license(repackage.with_lineage(lineage))
        assert (check.verdict, check.rule_id.name) == (LicenseCheckVerdict.PASS, "LINEAGE")
    assert covered == set(UPSTREAM_LICENSES)


def test_status_prefers_deprecated_then_excluded_then_inventory():
    deprecated = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="old",
            upstream_name="old",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("deprecated",),
        )
    )
    excluded = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="gone",
            upstream_name="gone",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("deprecated", EXCLUDED_TAG),
        )
    )
    pointer = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="new",
            upstream_name="new",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("rlvr",),
        )
    )
    assert deprecated.declaration.status == "Deprecated"
    assert excluded.declaration.status == "Deprecated"
    assert pointer.declaration.status == "Inventory"  # no pipeline: visible, never admitted
    runnable = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="run",
            upstream_name="run",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("rlvr",),
        ),
        pipeline=lambda source, options: None,
    )
    assert runnable.declaration.status == "Available"


def test_a_repackager_is_admitted_through_its_declared_upstream_lineage():
    """HARDMath's card names no license; admission rests on the MIT upstream at its pin."""
    source = math.math_source(next(item for item in math.SOURCES if item.name == "hardmath"))
    assert source.dataset is not None
    repackaged = RlDataSource(
        pipeline=source.pipeline,
        config=source.config,
        info=replace(
            source.info,
            license_receipt=LicenseReceipt(
                source_id=source.info.id,
                dataset_id=source.dataset.name,
                revision=source.dataset.revision,
                resolved_at="2026-12-22T12:00:00+00:00",
                resolver_version=LICENSE_RESOLVER_VERSION,
                evidence=[
                    LicenseEvidence(
                        url=(
                            f"https://huggingface.co/datasets/{source.dataset.name}"
                            f"/resolve/{source.dataset.revision}/README.md"
                        ),
                        kind="readme_notice",
                        sha256="a" * 64,
                        license_ids=[],
                        quoted_lines=["(no license statement in this document)"],
                    )
                ],
                bundled_third_party=False,
                model_generated_outputs=False,
            ),
        ),
    )
    repackaged.require_license()
    without_lineage = RlDataSource(
        pipeline=source.pipeline, config=source.config, info=replace(repackaged.info, license_lineage=None)
    )
    with pytest.raises(ValueError, match="blocks ingest and admission"):
        without_lineage.require_license()


def test_a_repackager_with_its_own_custom_terms_is_not_admitted_by_its_permissive_upstream():
    """A repackager's own custom license escalates; a permissive upstream does not override it."""
    source = math.math_source(next(item for item in math.SOURCES if item.name == "hardmath"))
    assert source.dataset is not None
    repackaged = RlDataSource(
        pipeline=source.pipeline,
        config=source.config,
        info=replace(
            source.info,
            license_receipt=LicenseReceipt(
                source_id=source.info.id,
                dataset_id=source.dataset.name,
                revision=source.dataset.revision,
                resolved_at="2026-12-22T12:00:00+00:00",
                resolver_version=LICENSE_RESOLVER_VERSION,
                evidence=[
                    LicenseEvidence(
                        url=(
                            f"https://huggingface.co/datasets/{source.dataset.name}"
                            f"/resolve/{source.dataset.revision}/README.md"
                        ),
                        kind="readme_license",
                        sha256="a" * 64,
                        license_ids=["custom"],
                        quoted_lines=["L145: License: with modifications"],
                    )
                ],
                bundled_third_party=False,
                model_generated_outputs=False,
            ),
        ),
    )
    with pytest.raises(ValueError, match="blocks ingest and admission"):
        repackaged.require_license()


def test_the_kto_components_follow_the_mit_parent_mixture():
    """trl-lib's KTO mix names no license; each component is an exact copy of the MIT parent row."""
    components = [source for source in preference.sources() if source.info.origin is SourceOrigin.TRL]
    assert {source.info.id for source in components} == {
        "TRL:kto_mix/argilla/distilabel-capybara-dpo-7k-binarized",
        "TRL:kto_mix/argilla/distilabel-intel-orca-dpo-pairs",
        "TRL:kto_mix/argilla/ultrafeedback-binarized-preferences-cleaned",
    }
    for source in components:
        assert source.info.license_lineage is not None
        assert source.dataset is not None
        repackaged = RlDataSource(
            pipeline=source.pipeline,
            config=source.config,
            info=replace(
                source.info,
                license_receipt=LicenseReceipt(
                    source_id=source.info.id,
                    dataset_id=source.dataset.name,
                    revision=source.dataset.revision,
                    resolved_at="2026-12-22T12:00:00+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url=(
                                f"https://huggingface.co/datasets/{source.dataset.name}"
                                f"/resolve/{source.dataset.revision}/README.md"
                            ),
                            kind="dataset_card",
                            sha256="a" * 64,
                            license_ids=[],
                            quoted_lines=["(no license statement in this document)"],
                        )
                    ],
                    bundled_third_party=False,
                    model_generated_outputs=False,
                ),
            ),
        )
        repackaged.require_license()


def test_quick_curation_cannot_admit_tasks():
    """A QUICK summary admits nothing regardless of counts; a FULL summary carries them."""
    summary = {
        "status": "complete",
        "source_revision": None,
        "recipe_revision": None,
        "raw_population_count": None,
        "raw_sample_count": None,
        "processed_rows": None,
        "unprocessed_rows": None,
        "verification": None,
    }
    with pytest.raises(ValueError, match="cannot carry admitted tasks"):
        CurationSummary(mode=CurationMode.QUICK, admission_counts=AdmissionCounts(admitted=1), **summary)
    # The same admitted counts are valid on a FULL pass: the mode is the constraint.
    admitted = CurationSummary(mode=CurationMode.FULL, admission_counts=AdmissionCounts(admitted=1), **summary)
    assert admitted.admission_counts.admitted == 1
    # Rejections alone do not trigger the guard; only admissions do.
    rejected = CurationSummary(mode=CurationMode.QUICK, admission_counts=AdmissionCounts(rejected=3), **summary)
    assert rejected.admission_counts.rejected == 3
