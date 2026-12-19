# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SWE-rebench-V2.1 repaired cohort declaration.

Each published row wraps a Harbor package. Verify its base-only checkout before lowering the
package to a TaskSpec that grades with ``tests/test.sh`` on the agent's machine.
"""

# Build provenance: the atlas-env-audit branch at 71f91c2cd0 builds and seals this cohort through
# datasets/repair_releases.py and ingest_stages/configs/swe-rebench-sealed-receipt-binding.json. The
# 2026-12-07 release rewrites each package's setup to an explicit `bash -c` command on that branch,
# which is unmerged, so no in-repo producer revision can be pinned here. The 2026-12-11 release is
# the 2026-12-07 release with each task's base image on cr.hf.co at the same digest. The
# 2026-12-14 release rebuilds the December 11 wrappers with repair_release.py.

from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import ArtifactStep
from taskcompendium.convert.answers import unsupported
from taskcompendium.importers.harbor.config import parse_task_config
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.models import ImportRejection
from taskcompendium.runtime.resources import write_resources

from experiments.post_training.task_curation.campaign import CampaignArtifact
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import (
    base_only_repository,
    ensure_base_only_setup,
)
from experiments.post_training.task_curation.datasets.swe_rebench_v2.eval_overlap import benchmarks_by_repository
from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_warmup import (
    SOURCE_INPUT,
    native_grader_test,
    warmed_bash_setup,
)
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261214-v1"
RELEASE_REVISION = "df763db003929e47baa9a67befa79690b77634e4"
RELEASE_SHA256 = "0225c0a24dda592bb9b7197a4323e65c3f8b0305d13aa4488ed79c1ccf8e7105"
SOURCE_RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
SOURCE_RELEASE_REVISION = "937f71c7e245d8f80223c23f40b16a47423a656c"
RECIPE_VERSION = "2026.12.19.1"
COUNT = 7207
"""The published rows: the release holds 7,207 of the 7,484 sealed rows."""


def sealed_task(document: str) -> TaskSpec:
    """Lower a sealed row's Harbor package, repairing legacy checkout commands when needed."""
    return _lower_sealed_task(TaskSpec.model_validate_json(document))


def base_only_sealed_task(document: str) -> TaskSpec:
    """Lower a released wrapper only if both copies of its setup use the same base-only checkout."""
    wrapper = TaskSpec.model_validate_json(document)
    environment = wrapper.environment_requirements
    if environment is None or len(environment.setup_commands) != 1:
        raise ValueError(f"Expected one released SWE-rebench setup command: {wrapper.id}")
    (command,) = environment.setup_commands
    try:
        base_only_repository(command)
    except ValueError as error:
        raise ValueError(f"{wrapper.id}: {error}") from error
    return _lower_sealed_task(wrapper, verified_setup=command)


def _lower_sealed_task(wrapper: TaskSpec, *, verified_setup: str | None = None) -> TaskSpec:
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
        if verified_setup is not None and setup.command != verified_setup:
            raise ValueError(f"Archived setup differs from the solver command: {wrapper.id}")
        repaired_command = verified_setup if verified_setup is not None else ensure_base_only_setup(setup.command)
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


def reject_eval_overlap(task: TaskSpec) -> ImportRejection | None:
    """Hold out tasks from repositories used by the pinned SWE evaluation suites."""
    assert task.environment_requirements is not None
    repo = base_only_repository(task.environment_requirements.setup_commands[-1])
    benchmarks = benchmarks_by_repository().get(repo)
    if benchmarks is None:
        return None
    return unsupported("eval_repo_overlap", f"{repo} appears in {', '.join(benchmarks)}")


def import_sealed_release(
    source: RlDataSource[PrebuiltCohort], options: PipelineOptions
) -> ArtifactStep[CampaignArtifact]:
    """Read the sealed release back and admit its tasks."""
    return import_canonical_prebuilt(source, options, read_task=base_only_sealed_task, reject_task=reject_eval_overlap)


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
                sha256=RELEASE_SHA256,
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
                    "2026-12-14 private release. Its 7,207 wrappers contain base-only solver checkouts. "
                    "The importer excludes repositories used by the pinned SWE-bench evaluations."
                ),
            ),
        )
    ]
