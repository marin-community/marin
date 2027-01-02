# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import sealed SWE-rebench-V2.1 tasks from Harbor packages in verifier resources."""

# 2026-12-07 added Bash setup on atlas-env-audit at 71f91c2cd0.
# 2026-12-11 moved base images to cr.hf.co at the same digests.
# 2026-12-26 used repair_release.py at 5d9a82c1158 for base-only checkouts.
# 2026-12-26 tasks.parquet SHA-256 0225c0a24dda592bb9b7197a4323e65c3f8b0305d13aa4488ed79c1ccf8e7105
# 2026-12-28 used rebuild_release.py to update graders and keep tasks whose official fix passed offline.

from collections.abc import MutableMapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt, LicenseSourcePin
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

SOURCE_UPSTREAM = "ibragim-bad/SWE-rebench-V2.1"
SOURCE_VARIANT = "sealed-20261124"
SOURCE_ID = source_identifier(SourceOrigin.SWE_REBENCH, SOURCE_UPSTREAM, None, SOURCE_VARIANT)

SUPERSESSION_NOTE = (
    "Deprecated: the canonical executable cohort "
    f"{SOURCE_ID} carries this SWE-rebench-V2 population "
    "as task directories with base-only checkouts, Bash setup and per-task verifiers. "
    "See https://github.com/marin-community/marin/issues/13933."
)


def sealed_task(document: str) -> NormalizedTask:
    """Use the maintained grader and disable network access after setup."""
    item = _lower_package(document, repair_grader=True)
    task = item.task
    environment = task.environment_requirements
    if environment.network is not NetworkPolicy.ALLOW:
        raise ValueError(f"A sealed package declares no setup network to warm its grader: {task.id}")
    offline = environment.model_copy(update={"offline_after_setup": True})
    return replace(item, task=task.model_copy(update={"environment_requirements": offline}))


def published_sealed_task(document: str) -> NormalizedTask:
    """Keep the published grader and network settings for comparison."""
    return _lower_package(document, repair_grader=False)


def _repair_setup(package: Path, command: str) -> tuple[NormalizationChange, ...]:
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
        task = lower_package(
            package,
            task_id=wrapper.id,
            source=wrapper.source,
            rule=PackageTests(),
            image_digests={},  # Sealed packages must pin their own images.
            job=JobSettings(setup_timeout=setup.timeout_sec),
        ).task
    # Harbor derives labels from the temporary directory name.
    task = task.model_copy(update={"tags": wrapper.tags, "labels": wrapper.labels})
    return NormalizedTask(task, changes)


def import_sealed_release(
    source: RlDataSource[PrebuiltCohort], options: PipelineOptions
) -> ArtifactStep[CampaignArtifact]:
    """Import the sealed release for offline grading."""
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
                license_receipt=LicenseReceipt(
                    source_id="SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124",
                    dataset_id=RELEASE_REPO,
                    revision=RELEASE_REVISION,
                    resolved_at="2026-12-29T14:34:57+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url="https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1/resolve/26c0145ded93168b0d5d095420155901ad2d5a2f/README.md",
                            kind="dataset_card",
                            sha256="10e21fa86fa4aa9631d431db5fa2da96d9ca3f6c7f20c71ffb07713ecb72c77e",
                            license_ids=["cc-by-4.0"],
                            quoted_lines=["L2: license: cc-by-4.0"],
                        ),
                    ],
                    bundled_third_party=False,
                    model_generated_outputs=False,
                    resolved_source=LicenseSourcePin(
                        dataset_id="ibragim-bad/SWE-rebench-V2.1",
                        revision="26c0145ded93168b0d5d095420155901ad2d5a2f",
                        url="https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1/tree/26c0145ded93168b0d5d095420155901ad2d5a2f",
                        declaration=LicenseEvidence(
                            url=f"https://huggingface.co/datasets/{RELEASE_REPO}/resolve/{RELEASE_REVISION}/README.md",
                            kind="wrapper_source",
                            sha256="b5967839300e347a628ce29510263171389dd646468d1ce4b03d54f3cf9e9ae9",
                            license_ids=[],
                            quoted_lines=[
                                "L10: - Source release: `open-athena/swe-rebench-v2-1-repaired-release-20261226-v1`",
                                "L11:   (`03df5ad508bb3b4a6c0a9e937b315466b46dc4cc`).",
                            ],
                        ),
                    ),
                ),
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
