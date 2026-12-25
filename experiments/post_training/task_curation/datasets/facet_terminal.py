# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FACET-Terminal-Tasks-6k at its consolidated shared-base prepared-image pin."""

# Build provenance: no builder for this consolidated cohort is checked into this repository. The
# 2026-12-24 release takes the contract-repaired 2026-11-24 prepared pin and replaces its 6,010
# private per-task ghcr.io/marin-community/atlas-facet digests with one public digest-identical
# ubuntu:22.04 base in cr.hf.co/open-athena/facet-terminal-base, staging each task's original build
# context as a per-task /setup_files overlay. No task text, verifier resource, grader or package
# file changed; the legacy 0.30-only execution_requirements/integrity_contract fields were dropped
# for the current schema (their machine and timeout values remain in each task.toml).

from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

UPSTREAM = "FACET-Terminal/FACET-Terminal-Tasks-6k"
UPSTREAM_REVISION = "b2d02645932e3989c8332a41e57d0f0855de7002"
PREPARED_REPO = "open-athena/facet-terminal-tasks-6k-prepared-images-20261224-shared-base-v1"
PREPARED_REVISION = "9819ae58eaf128a048c761818e1d6a1c03e387ab"
CONVERTER_VERSION = "2026.12.24.1"
COUNT = 6010
REPAIR_PROTOCOL = "facet-terminal-contract-v1"
SOURCE_ID = "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"
UPSTREAM_LICENSE_SHA256 = "92b4cfc6e736d9f1567eb2d7a2fa67095fba0fbd5f532bc9c01b03abfc3ebdde"
UPSTREAM_LICENSE_QUOTE = 'Licensed under the Apache License, Version 2.0 (the "License");'


def license_receipt() -> LicenseReceipt:
    """The upstream Apache-2.0 licence document carried at the FACET-Terminal pin."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=PREPARED_REPO,
        revision=PREPARED_REVISION,
        resolved_at="2026-12-24T14:37:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{UPSTREAM}/blob/{UPSTREAM_REVISION}/LICENSE",
                kind="licence_file",
                sha256=UPSTREAM_LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=[UPSTREAM_LICENSE_QUOTE],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        RlDataSource(
            pipeline=import_canonical_prebuilt,
            config=PrebuiltCohort(
                name="facet-terminal-tasks-6k",
                version=CONVERTER_VERSION,
                repo=PREPARED_REPO,
                revision=PREPARED_REVISION,
                expected_rows=COUNT,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FACET_TERMINAL,
                upstream_dataset=UPSTREAM,
                upstream_name="FACET-Terminal-Tasks-6k",
                upstream_url=f"https://huggingface.co/datasets/{UPSTREAM}/tree/{UPSTREAM_REVISION}",
                build_path=(
                    "Consolidated shared-base release of the versioned SHARED-contract repair "
                    f"({REPAIR_PROTOCOL}): 6,010 canonical TaskSpecs on one public "
                    "cr.hf.co/open-athena digest-pinned base with per-task setup overlays"
                ),
                family="terminal",
                tags=("license:apache-2.0", "facet-terminal", "terminal", "pristine-image", "root-delivery"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "Consolidated shared-base pin of FACET-Terminal-Tasks-6k (6,010 canonical TaskSpecs "
                    "on public cr.hf.co/open-athena/facet-terminal-base@sha256:"
                    "f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f; each task "
                    "replays its pinned Dockerfile as a /setup_files overlay; no private ghcr.io runtime "
                    "images remain)."
                ),
            ),
        )
    ]
