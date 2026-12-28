# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SWE-rebench-V2.1 repaired cohort declaration.

Each published row wraps a Harbor package that only a Harbor trial grades: the package rides as
verifier resources and the task has no grader. The import rewrites legacy full-clone solver
checkouts to base-only checkouts before lowering the package into a task Marin runs and grades:
the package's setup files go to the agent's machine and ``tests/test.sh`` grades on that machine.
"""

# Build provenance: the 2026-12-26 release is the 2026-12-11 release rebuilt in region by
# datasets/swe_rebench_v2/repair_release.py at origin/main 5d9a82c1158, so every row's solver setup
# and archived Harbor setup are the same base-only Git checkout and lowering adds the grader warm-up.
# Its tasks.parquet SHA-256 is
# 0225c0a24dda592bb9b7197a4323e65c3f8b0305d13aa4488ed79c1ccf8e7105. The 2026-12-11 release is the
# 2026-12-07 release with each task's base image on cr.hf.co at the same digest; the 2026-12-07
# release rewrites each package's setup to an explicit `bash -c` command on the unmerged
# atlas-env-audit branch at 71f91c2cd0, so it has no in-repo producer revision.

from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from finestore.rl.curation import source_identifier
from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import ArtifactStep
from taskcompendium.importers.harbor.config import parse_task_config
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.runtime.resources import write_resources

from experiments.post_training.task_curation.campaign import CampaignArtifact
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import ensure_base_only_setup
from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_warmup import (
    SOURCE_INPUT,
    native_grader_test,
    warmed_bash_setup,
)
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261226-v1"
RELEASE_REVISION = "03df5ad508bb3b4a6c0a9e937b315466b46dc4cc"
SOURCE_RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
SOURCE_RELEASE_REVISION = "937f71c7e245d8f80223c23f40b16a47423a656c"
RECIPE_VERSION = "2026.12.26.1"
COUNT = 7207
"""The published rows: the release holds 7,207 of the 7,484 sealed rows."""

SOURCE_UPSTREAM = "ibragim-bad/SWE-rebench-V2.1"
SOURCE_VARIANT = "sealed-20261124"
SOURCE_ID = source_identifier(SourceOrigin.SWE_REBENCH, SOURCE_UPSTREAM, None, SOURCE_VARIANT)
"""The sealed cohort's own catalog identity, which the declarations it supersedes name."""

SUPERSESSION_NOTE = (
    "Deprecated: the canonical executable cohort "
    f"{SOURCE_ID} carries this SWE-rebench-V2 population "
    "as task directories with base-only checkouts, Bash setup and per-task verifiers. "
    "See https://github.com/marin-community/marin/issues/13933."
)
"""The note every SWE-rebench-V2 declaration this cohort supersedes carries."""


def sealed_task(document: str) -> TaskSpec:
    """A sealed row's Harbor package, lowered to a task with the package's own grader and machine size."""
    wrapper = TaskSpec.model_validate_json(document)
    if not isinstance(wrapper.grader, NoGrader):
        raise ValueError(f"A sealed row already has a grader: {wrapper.id}")
    resources = wrapper.resources
    if resources.worker or resources.all or any(not file.path.startswith("solution/") for file in resources.oracle):
        raise ValueError(f"A sealed row has files outside its Harbor package: {wrapper.id}")
    with TemporaryDirectory(prefix="swe-rebench-package-") as directory:
        package = Path(directory)
        write_resources((*resources.verifier, *resources.oracle), package)
        setup = parse_task_config(package).environment.setup
        if setup is None:
            raise ValueError(f"A sealed package has no setup to unpack its files: {wrapper.id}")
        repaired_command = ensure_base_only_setup(setup.command)
        # Only packages graded by the shared-source bootstrap carry the input the warm-up reads.
        source_input = package / SOURCE_INPUT
        if source_input.exists():
            repaired_command = warmed_bash_setup(repaired_command, native_grader_test(source_input.read_bytes()))
        if repaired_command != setup.command:
            manifest_path = package / "task.toml"
            manifest = tomlkit.parse(manifest_path.read_text(encoding="utf-8"))
            manifest["environment"]["setup"]["command"] = repaired_command
            manifest_path.write_text(manifest.as_string(), encoding="utf-8")
        # Every sealed package pins its images by digest, and lowering raises on an unpinned image.
        task = lower_package(
            package,
            task_id=wrapper.id,
            source=wrapper.source,
            rule=PackageTests(),
            image_digests={},
            job=JobSettings(setup_timeout=setup.timeout_sec),
        ).task
    # The wrapper's labels replace the lowered ones, which name the temporary package directory.
    return task.model_copy(update={"tags": wrapper.tags, "labels": wrapper.labels})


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
                name=RELEASE_REPO.partition("/")[2],
                version=RECIPE_VERSION,
                repo=RELEASE_REPO,
                revision=RELEASE_REVISION,
                expected_rows=COUNT,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.SWE_REBENCH,
                upstream_dataset=SOURCE_UPSTREAM,
                upstream_name=SOURCE_UPSTREAM,
                variant=SOURCE_VARIANT,
                build_path="Repair Lane",
                upstream_url=f"https://huggingface.co/datasets/{SOURCE_RELEASE_REPO}/tree/{SOURCE_RELEASE_REVISION}",
                family="swe-repo",
                tags=("license:cc-by-4.0", "repair-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "Sealed repaired SWE-rebench-V2.1 cohort from the wave campaign, pinned to the "
                    "2026-12-26 private release, which holds 7,207 of the 7,484 sealed rows with base-only "
                    "solver checkouts, Bash setup and task images on cr.hf.co."
                ),
            ),
        )
    ]
