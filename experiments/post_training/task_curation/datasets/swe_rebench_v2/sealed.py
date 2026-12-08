# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SWE-rebench-V2.1 repaired cohort declaration."""

# Build provenance: the unmerged atlas-env-audit branch at 71f91c2cd0 builds and seals this cohort
# through datasets/repair_releases.py and
# ingest_stages/configs/swe-rebench-sealed-receipt-binding.json.

import hashlib

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import (
    ArchivedPackage,
    lower_repaired_package,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261126-v1"
RELEASE_REVISION = "adaba5629b54ca31f8e6055ae2ae680d5555fd49"
SOURCE_RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
SOURCE_RELEASE_REVISION = "937f71c7e245d8f80223c23f40b16a47423a656c"


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec:
    if hashlib.sha256(row.data["task_spec"].encode()).hexdigest() != row.data["task_sha256"]:
        raise ValueError(f"Published SWE-rebench task checksum mismatch at {row.source.row}")
    return lower_repaired_package(row, ArchivedPackage.model_validate_json(row.data["task_spec"])).task


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            config=CurationRecipe(
                name="swe-rebench-v2-1-repaired-release-20261126-v1",
                version="2026.12.08.1",
                source=HfSource(RELEASE_REPO, RELEASE_REVISION, ("tasks.parquet",), SourceFormat.PARQUET),
                convert=convert,
                intended_use=IntendedUse.TRAIN,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.SWE_REBENCH,
                upstream_dataset="ibragim-bad/SWE-rebench-V2.1",
                upstream_name="ibragim-bad/SWE-rebench-V2.1",
                variant="sealed-20261124",
                build_path="Repair Lane",
                upstream_url=f"https://huggingface.co/datasets/{SOURCE_RELEASE_REPO}/tree/{SOURCE_RELEASE_REVISION}",
                family="swe-repo",
                tags=("license:cc-by-4.0", "repair-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "Issue-linked SWE-rebench V2.1 repair tasks with a base-only checkout, "
                    "pending native unchanged-checkout and reference-fix controls on the declared image (#13065)."
                ),
            ),
        )
    ]
