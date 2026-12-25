# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for pinned seed-rollout canonical TaskSpec releases."""

from dataclasses import replace

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, TaskFormat

REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
RELEASE_VERSION = "2026.12.24.1"
RESOLVED_AT = "2026-12-24T21:50:00+00:00"


def license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line, *, resolved_at):
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=repo,
        revision=revision,
        resolved_at=resolved_at,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/README.md",
                kind="readme_license",
                sha256=readme_sha256,
                license_ids=list(license_ids),
                quoted_lines=[license_line],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def release(
    source_id,
    origin,
    upstream_dataset,
    subset,
    variant,
    upstream_name,
    family,
    tags,
    notes,
    repo,
    revision,
    rows,
    readme_sha256,
    license_ids,
    license_line,
    *,
    release_version,
    resolved_at,
    build_path,
):
    cohort = PrebuiltCohort(
        name=source_id.replace(":", "-").replace("/", "-").replace("@", "-").lower(),
        version=release_version,
        repo=repo,
        revision=revision,
        expected_rows=rows,
    )
    release_note = "" if repo in notes else f" Private canonical release {repo}."
    info = SourceInfo(
        origin=origin,
        upstream_dataset=upstream_dataset,
        upstream_name=upstream_name,
        subset=subset,
        variant=variant,
        build_path=build_path,
        data_restriction=DataRestriction.OPEN,
        family=family,
        tags=tags,
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(repo, revision),
        license_receipt=license_receipt(
            source_id, repo, revision, readme_sha256, license_ids, license_line, resolved_at=resolved_at
        ),
        notes=f"{notes}{release_note} Repair commit {REPAIR_COMMIT}.",
    )
    return RlDataSource(info=replace(info, dataset=cohort.dataset), config=cohort, pipeline=import_canonical_prebuilt)
