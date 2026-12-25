# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FACET-Terminal-Tasks-6k at its consolidated shared-base prepared-image pin.

The pinned cohort is read as canonical TaskSpec rows. The converter ingests each
published task unchanged under its staged row identity, so pinning a repaired
FACET-Terminal release requires only the source pin below.
"""

from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

UPSTREAM = "FACET-Terminal/FACET-Terminal-Tasks-6k"
UPSTREAM_REVISION = "b2d02645932e3989c8332a41e57d0f0855de7002"
PREPARED_REPO = "open-athena/facet-terminal-tasks-6k-prepared-images-20261224-shared-base-v1"
PREPARED_REVISION = "9819ae58eaf128a048c761818e1d6a1c03e387ab"
CONVERTER_VERSION = "2026.12.25.1"
COUNT = 6010
REPAIR_PROTOCOL = "facet-terminal-model-repair-v1"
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


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec:
    """Read one published task spec unchanged under its staged row identity."""
    document = row.data.get("task_spec")
    if not isinstance(document, str):
        raise ValueError("FACET prepared row has no task_spec document")
    published = TaskSpec.model_validate_json(document)
    return published.model_copy(update={"id": row.id, "source": row.source})


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            config=CurationRecipe(
                name="facet-terminal-tasks-6k",
                version=CONVERTER_VERSION,
                intended_use=IntendedUse.TRAIN,
                source=HfSource(PREPARED_REPO, PREPARED_REVISION, ("tasks.parquet",), SourceFormat.PARQUET),
                convert=convert,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FACET_TERMINAL,
                upstream_dataset=UPSTREAM,
                upstream_name="FACET-Terminal-Tasks-6k",
                upstream_url=f"https://huggingface.co/datasets/{UPSTREAM}/tree/{UPSTREAM_REVISION}",
                build_path=(
                    "Repaired FACET-Terminal canonical TaskSpec release "
                    f"({REPAIR_PROTOCOL}) on one public digest-pinned shared base with per-task setup overlays"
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
                    "images remain). The converter ingests each published TaskSpec unchanged under its "
                    "staged row identity."
                ),
            ),
        )
    ]
