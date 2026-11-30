# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RenaissanceLabsEU/practice: MIT Harbor environments for non-coding human work.

The pinned repository holds 2,376 Harbor task packages across 22 environments (19 English, 3 Swedish
editorial), all running offline (``allow_internet = false``) on ``python:3.12-slim`` with stdlib
Python verifiers and shipped oracle solutions:

- ``train`` split (1,848 tasks): declared here as an RL training source.
- ``eval`` split (528 tasks): declared in ``experiments.evaluation.benchmarks.agentic.PRACTICE``.
"""

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.evaluation.benchmarks.harbor import HarborConversion, image_lock, package_tests
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

PRACTICE_REPO = "RenaissanceLabsEU/practice"
PRACTICE_REVISION = "cbbfd5148c6a87084b39a845e63004b528509057"
PRACTICE_VERSION = "2026.11.30"


def convert_practice_package(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one ``RenaissanceLabsEU/practice`` Harbor package into a training ``TaskSpec``."""
    converted = HarborConversion(package_tests, image_lock("practice"))(row, context)
    if isinstance(converted, ImportRejection):
        return converted
    return converted.model_copy(update={"tags": ("agentic", "multi-turn", "non-coding")})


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
