# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nvidia Nemotron-RL-agent-workplace_assistant at its prepared-image pin."""

# Build provenance: no builder for this prepared-image cohort is checked into this repository. The
# Atlas prepared-image campaign assembled it outside it; the pinned published release below is the
# only artifact this catalog can name.

from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.datasets.license_receipts import PINNED_LICENSE_RECEIPTS
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

PREPARED_REPO = "open-athena/nemotron-workplace-prepared-images-20261125-b-v1"
PREPARED_REVISION = "9c2dd9bac71f0c37dc4a5dd0525c4280636b44cd"
CONVERTER_VERSION = "2026.11.13.1"
COUNT = 1064


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        RlDataSource(
            pipeline=import_prebuilt,
            config=PrebuiltCohort(
                name="nemotron-workplace-assistant",
                version=CONVERTER_VERSION,
                repo=PREPARED_REPO,
                revision=PREPARED_REVISION,
                expected_rows=COUNT,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NVIDIA,
                upstream_dataset="Nemotron-RL-agent-workplace_assistant",
                upstream_name="Nemotron-RL-agent-workplace_assistant",
                upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-agent-workplace_assistant",
                build_path="Prepared-image native TaskCompendium cohort",
                family="tool-use",
                tags=("agentic", "workplace-assistant", "prepared-image"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=PINNED_LICENSE_RECEIPTS["Nvidia:Nemotron-RL-agent-workplace_assistant"],
                notes=(
                    "Prepared-image cohort of nvidia/Nemotron-RL-agent-workplace_assistant (1,064 tasks) "
                    "with native workspace script graders."
                ),
            ),
        )
    ]
