# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SWE-rebench-V2.1 repaired cohort declaration.

The release publishes its task specs in the TaskSpec schema of the unmerged atlas-env-audit
branch. That schema adds ``execution_requirements`` and ``integrity_contract`` to every task. Each
row wraps a Harbor package that only a native Harbor trial grades: the package rides as verifier
resources, its ``task.toml`` repeats both fields, and the task has no grader. The import drops the
two fields and lowers the package, as Harbor runs it, into a task Marin runs and grades: the
package's setup files go to the agent's machine and ``tests/test.sh`` grades on that machine.
"""

# Build provenance: the unmerged atlas-env-audit branch at 71f91c2cd0 builds and seals this cohort
# through datasets/repair_releases.py and
# ingest_stages/configs/swe-rebench-sealed-receipt-binding.json.

import json
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import ArtifactStep
from taskcompendium.importers.harbor.config import parse_task_config
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, harbor_shell, lower_package
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.runtime.resources import resource_bytes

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
RECIPE_VERSION = "2026.12.09.1"
COUNT = 7207
"""The published rows: the release holds 7,207 of the 7,484 sealed rows."""
MACHINE_SIZES = ("cpus", "memory_mb", "storage_mb")


def sealed_task(row: dict[str, Any]) -> tuple[TaskSpec, None]:
    """A sealed row's Harbor package, lowered to a task with the package's own grader and machine size.

    The rows record no package path.
    """
    payload = json.loads(row[TASK_SPEC_COLUMN])
    requirements = payload.pop("execution_requirements")
    payload.pop("integrity_contract")
    wrapper = TaskSpec.model_validate(payload)
    if not isinstance(wrapper.grader, NoGrader):
        raise ValueError(f"A sealed row already has a grader: {wrapper.id}")
    resources = wrapper.resources
    if resources.worker or resources.all or any(not file.path.startswith("solution/") for file in resources.oracle):
        raise ValueError(f"A sealed row has files outside its Harbor package: {wrapper.id}")
    with TemporaryDirectory(prefix="swe-rebench-package-") as directory:
        package = Path(directory)
        for resource in (*resources.verifier, *resources.oracle):
            path = package / resource.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resource_bytes(resource))
            if resource.mode is not None:
                path.chmod(int(resource.mode, 8))
        setup = parse_task_config(package).environment.setup
        if setup is None:
            raise ValueError(f"A sealed package has no setup to unpack its files: {wrapper.id}")
        task = lower_package(
            package,
            task_id=wrapper.id,
            source=wrapper.source,
            rule=PackageTests(),
            image_digests={},
            job=JobSettings(setup_timeout=setup.timeout_sec),
        ).task
    environment = task.environment_requirements
    if any(getattr(environment, size) != requirements[size] for size in MACHINE_SIZES):
        raise ValueError(f"The package's machine size differs from the sealed row's: {wrapper.id}")
    # Harbor runs the setup command through Bash, and every sealed setup starts with `set -euo pipefail`; the
    # runtime runs each setup script with `sh -c`.
    *created, command = environment.setup_commands
    environment = environment.model_copy(update={"setup_commands": (*created, shlex.join(harbor_shell(command)))})
    update = {"environment_requirements": environment, "tags": wrapper.tags, "labels": wrapper.labels}
    return task.model_copy(update=update), None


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
