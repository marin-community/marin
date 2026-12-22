# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nibbling swe-issue-fix: repository issues graded by hidden tests, lowered as the packages ship.

The environment has three collections. Each task's agent edits a repository offline; root collects the
change, and a separate machine applies it to a clean copy and runs the tests.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import lower_directory
from experiments.post_training.task_curation.datasets.nibbling.packages import (
    BUILD_PATH,
    REPO,
    REVISION,
    UPSTREAM_DATASET,
    package_rows,
    unpack,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

VERSION = "1"
REGISTRY_HOSTS = ("public.ecr.aws",)
"""The registry of the only base images the packages do not pin by digest."""
RESOURCE_BUDGET_BYTES = 4_000_000
"""Room for the largest package, whose hidden tests and build files hold 2.8 MB."""


def convert_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    with TemporaryDirectory(prefix="nibbling-swe-") as root:
        return lower_directory(unpack(row.data, Path(root)), row)


def _collection(name: str, license_tag: str, snapshots: int, notes: str) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.BASE_LABS,
            upstream_dataset=UPSTREAM_DATASET,
            upstream_name="Nibbling swe-issue-fix",
            subset=f"swe-issue-fix/{name}",
            build_path=BUILD_PATH,
            family="swe-repo",
            task_format=TaskFormat.HARBOR,
            tags=("agentic", "harbor", "swe", license_tag),
            daytona_snapshot_count=snapshots,
            daytona_count_basis=(
                "Distinct image and machine-size pairs over the agent and grader machines of every converted task in "
                "the pinned revision. Each machine also asks for more than 10 GB of disk."
            ),
            notes=(
                f"{notes} The dataset card reports 77 held-out tasks across the three collections but does not name "
                "them, so every task is here and a run must draw its own holdout."
            ),
        ),
        config=CurationRecipe(
            name=f"nibbling-swe-{name}",
            version=VERSION,
            source=HfSource(
                REPO, REVISION, (f"swe-issue-fix/{name}/*/*.tar.gz",), SourceFormat.GENERATED, read=package_rows
            ),
            convert=convert_package,
            intended_use=IntendedUse.TRAIN,
            resource_budget_bytes=RESOURCE_BUDGET_BYTES,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _collection(
            "swe-rebench-recent",
            "license:cc-by-4.0",
            1326,
            "Recent SWE-rebench tasks. Most of them are also in SWE-rebench-V2.1, which other catalog sources use.",
        ),
        _collection("abundant-swe-gen", "license:apache-2.0", 166, "Abundant AI's SWE-gen tasks in five languages."),
        _collection(
            "mimo-v2-6-rl",
            "license:apache-2.0",
            1478,
            "Code tasks from XiaomiMiMo/MiMo-V2.6-RL-oss. They ship no reference solution.",
        ),
    ]
