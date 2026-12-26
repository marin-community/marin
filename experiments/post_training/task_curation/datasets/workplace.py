# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nvidia Nemotron-RL-agent-workplace_assistant at its rehosted prepared-image pin."""

# Build provenance: no builder for this prepared-image cohort is checked into this repository. The
# Atlas prepared-image campaign assembled it outside it; the pinned published release below is the
# only artifact this catalog can name. The 2026-12-22 release holds those rows with each task's
# runtime and grading image rehosted from an unreachable private GHCR package to cr.hf.co: the image
# is a rebuild of the cohort's own frozen build context b2fef8de (Dockerfile b5e90a65) on the pinned
# iris-task base, and no task text, resource, grader, machine shape or budget changed.

from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

PREPARED_REPO = "open-athena/nemotron-workplace-prepared-images-20261222-crhf-v1"
PREPARED_REVISION = "5e9c3bf645fe5f4c87ae4dddf1daa8ed00c6859d"
CONVERTER_VERSION = "2026.12.22.1"
COUNT = 1064


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        RlDataSource(
            pipeline=import_canonical_prebuilt,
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
                notes=(
                    "Prepared-image cohort of nvidia/Nemotron-RL-agent-workplace_assistant (1,064 tasks) "
                    "with native workspace script graders and each machine's image rehosted to a private "
                    "cr.hf.co/open-athena repository."
                ),
            ),
        )
    ]
