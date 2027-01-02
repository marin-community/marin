# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RenaissanceLabsEU/practice: the 1,848-task training split of 22 MIT Harbor environments.

The pinned repository holds 2,376 Harbor task packages nested under ``tasks/<environment>/<task>``
(19 English and 3 Swedish editorial environments). Every package runs offline on
``python:3.12-slim`` with stdlib Python verifiers and shipped oracle solutions. Each task's
``task.toml`` declares its split under ``[metadata].split``; this declaration stages only the
1,848 ``train`` packages and leaves the 528-task ``eval`` split held out.
"""

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import FileReward, RewardFile, RewardFileFormat, ScriptGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    convert_package_with_shared_bases,
)
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "practice"
REPO = "RenaissanceLabsEU/practice"
REVISION = "cbbfd5148c6a87084b39a845e63004b528509057"
SUBSET = "train"
SOURCE_ID = source_identifier(SourceOrigin.RENAISSANCE_LABS, DATASET, SUBSET, None)
VERSION = "2027.01.02.1"
README_SHA256 = "4a5ec980e489e3ca001d40fb86ca105f64d8c6bd1bcd210778dc026394944963"
README_URL = huggingface_dataset_url(REPO, REVISION)
RESOLVED_AT = "2027-01-02T13:30:00+00:00"

NOTES = (
    "TRAIN split of RenaissanceLabsEU/practice at cbbfd5148c6a87084b39a845e63004b528509057: 1,848 Harbor "
    "task packages across 22 non-coding workplace environments (84 train tasks per environment; 19 English, "
    "3 Swedish editorial). The 528-task eval split stays held out and is not staged here. Every package "
    "runs offline on python:3.12-slim with stdlib Python verifiers and shipped oracle solutions; "
    "the card declares MIT."
)

REWARD = FileReward(
    files=(
        RewardFile(path="/logs/verifier/reward.json", format=RewardFileFormat.JSON),
        RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),
    )
)
"""Practice's verifier also writes a boolean ``solved`` key in ``reward.json``; read the numeric
``reward`` member as plain JSON and fall back to ``reward.txt``, as Harbor packages do."""

RUBRIC = """
Preserve the public instruction, workdir files and deterministic file-based verifier. The task's
instruction states the exact answer file and schema its verifier checks.

Check that the instruction, environment data and verifier agree and that the answer is grounded in
the visible workdir files. Difficulty alone is not a quality defect.
"""


def license_receipt() -> LicenseReceipt:
    """MIT on the pinned card."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def convert_practice_package(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one offline python:3.12-slim Harbor package into a training TaskSpec."""
    converted = convert_package_with_shared_bases(row, context)
    if isinstance(converted, ImportRejection):
        return converted
    grader = converted.grader
    assert isinstance(grader, ScriptGrader)
    return converted.model_copy(
        update={
            "tags": ("rlvr", "agentic", "multi-turn", "non-coding", "harbor", "license:mit"),
            "labels": {**converted.labels, "source_id": SOURCE_ID, "split": SUBSET},
            "grader": grader.model_copy(update={"reward": REWARD}),
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.RENAISSANCE_LABS,
                upstream_dataset=DATASET,
                upstream_name="RenaissanceLabsEU/practice",
                subset=SUBSET,
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path="Harbor packages staged from the pinned repository's tasks tree",
                family="non-coding-agent",
                task_format=TaskFormat.HARBOR,
                tags=("rlvr", "agentic", "multi-turn", "non-coding", "harbor", "license:mit"),
                license_receipt=license_receipt(),
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "All 1,848 train task packages build FROM python:3.12-slim with no apt or pip installs; "
                    "the lowered tasks share one digest-pinned base image."
                ),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="harbor-practice-train",
                source=HarborRepoSource(
                    REPO,
                    REVISION,
                    read=package_rows,
                    root="tasks",
                    recursive=True,
                    split=SUBSET,
                ),
                convert=convert_practice_package,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                web_hosts=REGISTRY_HOSTS,
            ),
        )
    ]
