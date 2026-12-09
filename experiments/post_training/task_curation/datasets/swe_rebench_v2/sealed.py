# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SWE-rebench-V2.1 repaired cohort declaration."""

# The original sealed cohort was built at 71f91c2cd0 with datasets/repair_releases.py.
# The December 7 release wraps setup in Bash and is the input to repair_release.py.

from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261207-v1"
RELEASE_REVISION = "fef5764d3fc03bc96d46aca4d08f819748f0c5dd"
SOURCE_RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
SOURCE_RELEASE_REVISION = "937f71c7e245d8f80223c23f40b16a47423a656c"
RECIPE_VERSION = "2026.12.07.1"
COUNT = 7207


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    cohort = PrebuiltCohort(
        name=RELEASE_REPO.split("/", 1)[1],
        version=RECIPE_VERSION,
        repo=RELEASE_REPO,
        revision=RELEASE_REVISION,
        expected_rows=COUNT,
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
                tags=("license:cc-by-4.0", "repair-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    f"Sealed repaired SWE-rebench-V2.1 cohort ({COUNT:,} canonical TaskSpec rows) repinned "
                    "to the 2026-12-07 Bash release. Excluded pending checkout repair and native replay (#13065)."
                ),
            ),
        )
    ]
