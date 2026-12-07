# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SWE-rebench-V2.1 repaired cohort declaration."""

# Build provenance: the unmerged atlas-env-audit branch at 71f91c2cd0 builds and seals this cohort
# through datasets/repair_releases.py and
# ingest_stages/configs/swe-rebench-sealed-receipt-binding.json.

from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

RELEASE_REPO = "marin-us-east-02a/marin/users/benfeuer/atlas-repair/swe-rebench-bash-20261207-v1"
RELEASE_REVISION = "sha256:6d64145aef03147160f40811c1e1d065cb8c6b4979e2300fab251c5ddcc672f3"
RELEASE_URL = "s3://marin-us-east-02a/marin/users/benfeuer/atlas-repair/swe-rebench-bash-20261207-v1/tasks.parquet"
SOURCE_RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
SOURCE_RELEASE_REVISION = "937f71c7e245d8f80223c23f40b16a47423a656c"
RECIPE_VERSION = "2026.12.07.1"
COUNT = 7207


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    cohort = PrebuiltCohort(
        name="swe-rebench-v2-1-repaired-release-20261207-v1",
        version=RECIPE_VERSION,
        repo=RELEASE_REPO,
        revision=RELEASE_REVISION,
        expected_rows=COUNT,
        url=RELEASE_URL,
    )
    return [
        RlDataSource(
            pipeline=import_canonical_prebuilt,
            config=cohort,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.SWE_REBENCH,
                upstream_dataset="ibragim-bad/SWE-rebench-V2.1",
                upstream_name="ibragim-bad/SWE-rebench-V2.1",
                variant="sealed-20261124",
                build_path="Repair Lane",
                upstream_url=f"https://huggingface.co/datasets/{SOURCE_RELEASE_REPO}/tree/{SOURCE_RELEASE_REVISION}",
                dataset=cohort.dataset,
                family="swe-repo",
                tags=("license:cc-by-4.0", "repair-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "Sealed repaired SWE-rebench-V2.1 cohort (7,207 canonical TaskSpec rows) repinned "
                    "to the 2026-12-07 explicit bash -c setup release qualified on Daytona UID 10001."
                ),
            ),
        )
    ]
