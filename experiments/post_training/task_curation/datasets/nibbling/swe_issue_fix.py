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

VERSION = "2"
REGISTRY_HOSTS = ("public.ecr.aws",)
"""The registry of the only base images the packages do not pin by digest."""
RESOURCE_BUDGET_BYTES = 4_000_000
"""Room for the largest package, whose hidden tests and build files hold 2.8 MB."""


GRADER_PYTHON_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20241016/"
    "cpython-3.12.7+20241016-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
)
GRADER_PYTHON_ARCHIVE = "/tmp/harbor-grader.tgz"
GRADER_PYTHON_ADD = f"ADD {GRADER_PYTHON_URL} {GRADER_PYTHON_ARCHIVE}\n"
DOWNLOAD_IMAGE = (
    "public.ecr.aws/docker/library/python:3.12-slim"
    "@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
)
DOWNLOAD_STAGE = f"""\
FROM {DOWNLOAD_IMAGE} AS grader-python
RUN python3 -c "import urllib.request; urllib.request.urlretrieve('{GRADER_PYTHON_URL}', '{GRADER_PYTHON_ARCHIVE}')"

"""


def download_in_a_stage(dockerfile: str) -> str:
    """Fetch the grader's Python in a build stage, because Daytona refuses Dockerfiles that use ``ADD``.

    Every swe-rebench-recent Dockerfile adds this one archive and then checks its hash.
    """
    if GRADER_PYTHON_ADD not in dockerfile:
        return dockerfile
    copy = f"COPY --from=grader-python {GRADER_PYTHON_ARCHIVE} {GRADER_PYTHON_ARCHIVE}\n"
    return DOWNLOAD_STAGE + dockerfile.replace(GRADER_PYTHON_ADD, copy)


def convert_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    with TemporaryDirectory(prefix="nibbling-swe-") as root:
        package = unpack(row.data, Path(root))
        dockerfile = package / "environment" / "Dockerfile"
        dockerfile.write_text(download_in_a_stage(dockerfile.read_text()))
        return lower_directory(package, row)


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
