# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SWE-rebench-V2.1 repaired cohort declaration.

The release publishes its task specs in the TaskSpec schema of the unmerged atlas-env-audit
branch. That schema adds ``execution_requirements`` and ``integrity_contract`` to every task. Each task's packaged
``task.toml`` repeats both: the integrity contract, the machine size and the agent and verifier
timeouts. The native Harbor trial that grades these tasks reads that file. The import therefore
drops the two fields and keeps the machine size in the task's environment requirements.
"""

# Build provenance: the unmerged atlas-env-audit branch at 71f91c2cd0 builds and seals this cohort
# through datasets/repair_releases.py and
# ingest_stages/configs/swe-rebench-sealed-receipt-binding.json.

import json
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import ArtifactStep
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.campaign import CampaignArtifact
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.prebuilt import (
    TASK_SPEC_COLUMN,
    PrebuiltCohort,
    import_canonical_prebuilt,
)
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261126-v1"
RELEASE_REVISION = "adaba5629b54ca31f8e6055ae2ae680d5555fd49"
SOURCE_RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
SOURCE_RELEASE_REVISION = "937f71c7e245d8f80223c23f40b16a47423a656c"
RECIPE_VERSION = "2026.11.20.2"
COUNT = 7207
"""The published rows: the release holds 7,207 of the 7,484 sealed rows."""
MACHINE_SIZES = ("cpus", "memory_mb", "storage_mb")


def sealed_task(row: dict[str, Any]) -> tuple[TaskSpec, None]:
    """A sealed row's task, with its machine size moved into the environment requirements.

    The rows record no package path.
    """
    payload = json.loads(row[TASK_SPEC_COLUMN])
    requirements = payload.pop("execution_requirements")
    payload.pop("integrity_contract")
    environment = payload["environment_requirements"]
    assert not environment.keys() & set(MACHINE_SIZES), "a sealed task sizes its machine in execution_requirements"
    payload["environment_requirements"] = environment | {size: requirements[size] for size in MACHINE_SIZES}
    return TaskSpec.model_validate(payload), None


def import_sealed_release(
    source: RlDataSource[PrebuiltCohort], options: PipelineOptions
) -> ArtifactStep[CampaignArtifact]:
    """Read the sealed release back and admit its tasks."""
    return import_canonical_prebuilt(source, options, read_task=sealed_task)


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        RlDataSource(
            pipeline=import_sealed_release,
            config=PrebuiltCohort(
                name="swe-rebench-v2-1-repaired-release-20261126-v1",
                version=RECIPE_VERSION,
                repo=RELEASE_REPO,
                revision=RELEASE_REVISION,
                expected_rows=COUNT,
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
                tags=("license:cc-by-4.0", "repair-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "Sealed repaired SWE-rebench-V2.1 cohort from the wave campaign, pinned to the "
                    "2026-11-26 private release, which holds 7,207 of the 7,484 sealed rows."
                ),
            ),
        )
    ]
