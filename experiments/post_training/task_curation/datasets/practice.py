# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RenaissanceLabsEU/practice: MIT Harbor environments for non-coding human work.

The pinned repository holds 2,376 Harbor task packages across 22 environments (19 English, 3 Swedish
editorial), all running offline (``allow_internet = false``) on ``python:3.12-slim`` with stdlib
Python verifiers and shipped oracle solutions:

- ``train`` split (1,848 tasks): declared here as an RL training source.
- ``eval`` split (528 tasks): declared in ``experiments.evaluation.benchmarks.agentic.PRACTICE``.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.importers.harbor.config import UnsupportedHarborFeature
from taskcompendium.importers.harbor.package import PackageTests, lower_package
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.evaluation.benchmarks.harbor import EPISODE_LABEL, image_lock
from experiments.post_training.task_curation.harbor_packages import extract_package, package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

PRACTICE_REPO = "RenaissanceLabsEU/practice"
PRACTICE_REVISION = "cbbfd5148c6a87084b39a845e63004b528509057"
PRACTICE_VERSION = "2026.11.30"


def convert_practice_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one ``RenaissanceLabsEU/practice`` Harbor package into a training ``TaskSpec``."""
    digests = image_lock("practice")
    with TemporaryDirectory(prefix="practice-harbor-") as root:
        directory = Path(root) / row.data["name"]
        extract_package(row.data["archive"], directory)
        try:
            lowered = lower_package(
                directory,
                task_id=row.id,
                source=row.source,
                rule=PackageTests(),
                image_digests=digests,
            )
        except UnsupportedHarborFeature as error:
            return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason="harbor_feature", detail=error.reason)
    task = lowered.task
    labels = {**task.labels, EPISODE_LABEL: lowered.episode.model_dump_json()}
    return task.model_copy(update={"labels": labels, "tags": ("agentic", "multi-turn", "non-coding")})


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=PRACTICE_REPO,
                upstream_name="RenaissanceLabsEU/practice",
                subset="train",
                build_path="Harbor",
                origin=SourceOrigin.HARBOR,
                family="non-coding-agent",
                tags=("agentic", "multi-turn", "source:harbor", "license:mit"),
                count=1848,
                notes=(
                    "22 MIT Harbor environments for non-coding human work (19 English, 3 Swedish editorial; "
                    "1,848 train / 528 eval split with 0 seed or payload overlap). All 2,376 tasks run "
                    "offline on python:3.12-slim with stdlib Python verifiers and shipped oracle solutions. "
                    "Eval split is registered separately in experiments.evaluation.benchmarks.agentic.PRACTICE."
                ),
                task_format=TaskFormat.HARBOR,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "All 2,376 task Dockerfiles use FROM python:3.12-slim with no apt or pip installs."
                ),
            ),
            config=CurationRecipe(
                name="practice-train",
                source=HarborRepoSource(
                    PRACTICE_REPO,
                    PRACTICE_REVISION,
                    read=package_rows,
                    root="tasks",
                    recursive=True,
                    split="train",
                ),
                convert=convert_practice_package,
                version=PRACTICE_VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
            pipeline=process_rows,
        )
    ]
