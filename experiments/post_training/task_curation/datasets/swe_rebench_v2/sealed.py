# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SWE-rebench-V2.1 repaired cohort declaration.

Each published row wraps a Harbor package that only a Harbor trial grades: the package rides as
verifier resources and the task has no grader. The import rewrites legacy full-clone solver
checkouts to base-only checkouts and embeds the maintained shared-source controller before
lowering the package into a task Marin runs and grades: the package's setup files go to the
agent's machine and ``tests/test.sh`` grades on that machine. The published controller overwrites
the source's own test log (issue #13933), so the import replaces it and re-binds the contract's
hashes; see ``grader_repair``.
"""

# Build provenance: the 2026-12-28 release is the 2026-12-26 release rebuilt in region by
# datasets/swe_rebench_v2/rebuild_release.py, which embeds the maintained shared-source controller in
# every row and drops the rows whose official fix did not score 1.0 offline. The 2026-12-26 release
# is the 2026-12-11 release rebuilt by datasets/swe_rebench_v2/repair_release.py at origin/main
# 5d9a82c1158, so every row's solver setup and archived Harbor setup are the same base-only Git
# checkout and lowering adds the grader warm-up. Its tasks.parquet SHA-256 is
# 0225c0a24dda592bb9b7197a4323e65c3f8b0305d13aa4488ed79c1ccf8e7105. The 2026-12-11 release is the
# 2026-12-07 release with each task's base image on cr.hf.co at the same digest; the 2026-12-07
# release rewrites each package's setup to an explicit `bash -c` command on the unmerged
# atlas-env-audit branch at 71f91c2cd0, so it has no in-repo producer revision.

from collections.abc import MutableMapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from finestore.rl.curation import source_identifier
from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import ArtifactStep
from shellbox.machine import NetworkPolicy
from taskcompendium.importers.harbor.config import parse_task_config
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.pipeline.models import NormalizationChange, NormalizedTask, field_change
from taskcompendium.runtime.resources import write_resources

from experiments.post_training.task_curation.campaign import CampaignArtifact
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import ensure_base_only_setup
from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_repair import repair_embedded_grader
from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_warmup import (
    SOURCE_INPUT,
    native_grader_test,
    warmed_bash_setup,
)
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261228-v1"
RELEASE_REVISION = "8d4925d5a05ef2b5259197137c63edc297dc8623"
SOURCE_RELEASE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1"
SOURCE_RELEASE_REVISION = "937f71c7e245d8f80223c23f40b16a47423a656c"
SETUP_FIELD = "task.toml.environment.setup.command"
RECIPE_VERSION = "2026.12.31.1"
COUNT = 6611
"""The published rows: 6,611 of the 7,484 sealed rows passed their official fix offline."""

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


def sealed_task(document: str) -> NormalizedTask:
    """A sealed row's Harbor package, lowered with the maintained grader and the training boundary.

    The lowering binds the machine's network to setup only: the sealed base image carries the
    task's dependencies, and training grades a submission with the network cut off.
    """
    item = _lower_package(document, repair_grader=True)
    task = item.task
    environment = task.environment_requirements
    if environment.network is not NetworkPolicy.ALLOW:
        raise ValueError(f"A sealed package declares no setup network to warm its grader: {task.id}")
    offline = environment.model_copy(update={"offline_after_setup": True})
    return replace(item, task=task.model_copy(update={"environment_requirements": offline}))


def published_sealed_task(document: str) -> NormalizedTask:
    """A sealed row lowered with the controller the release embeds, without the training boundary.

    This is the attribution path for verification: a task that fails here and passes under
    ``sealed_task`` failed because the published controller overwrote its test log.
    """
    return _lower_package(document, repair_grader=False)


def _repair_setup(package: Path, command: str) -> tuple[NormalizationChange, ...]:
    """Apply checkout and warm-up repairs and return them in order."""
    repaired_command = ensure_base_only_setup(command)
    changes = field_change(
        SETUP_FIELD,
        original=command,
        replacement=repaired_command,
        reason="Restrict the solver checkout to the base commit",
    )
    source_input = package / SOURCE_INPUT
    if source_input.exists():
        warmed = warmed_bash_setup(repaired_command, native_grader_test(source_input.read_bytes()))
        changes += field_change(
            SETUP_FIELD,
            original=repaired_command,
            replacement=warmed,
            reason="Warm the native grader caches before the solver starts",
        )
        repaired_command = warmed
    if repaired_command != command:
        manifest_path = package / "task.toml"
        manifest = tomlkit.parse(manifest_path.read_text(encoding="utf-8"))
        environment = manifest["environment"]
        assert isinstance(environment, MutableMapping)
        setup_table = environment["setup"]
        assert isinstance(setup_table, MutableMapping)
        setup_table["command"] = repaired_command
        manifest_path.write_text(manifest.as_string(), encoding="utf-8")
    return changes


def _lower_package(document: str, *, repair_grader: bool) -> NormalizedTask:
    wrapper = TaskSpec.model_validate_json(document)
    if not isinstance(wrapper.grader, NoGrader):
        raise ValueError(f"A sealed row already has a grader: {wrapper.id}")
    resources = wrapper.resources
    if resources.worker or resources.all or any(not file.path.startswith("solution/") for file in resources.oracle):
        raise ValueError(f"A sealed row has files outside its Harbor package: {wrapper.id}")
    with TemporaryDirectory(prefix="swe-rebench-package-") as directory:
        package = Path(directory)
        write_resources((*resources.verifier, *resources.oracle), package)
        changes = repair_embedded_grader(package) if repair_grader else ()
        setup = parse_task_config(package).environment.setup
        if setup is None:
            raise ValueError(f"A sealed package has no setup to unpack its files: {wrapper.id}")
        changes += _repair_setup(package, setup.command)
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
    task = task.model_copy(update={"tags": wrapper.tags, "labels": wrapper.labels})
    return NormalizedTask(task, changes)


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
                    "2026-12-28 private release: 6,611 of the 7,484 sealed rows whose official fix scored 1.0 "
                    "graded offline with the maintained shared-source controller. The published controller of "
                    "the 2026-12-26 release opened the verifier's test log with a plain write and could "
                    "overwrite a passing suite (issue #13933); every retained row now embeds the maintained "
                    "controller and re-binds its integrity contract."
                ),
            ),
        )
    ]
