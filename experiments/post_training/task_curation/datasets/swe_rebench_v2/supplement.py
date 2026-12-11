# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import the frozen 100-task SWE-rebench PR supplement panel."""

import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from finestore.rl.status_taxonomy import DataRestriction
from pydantic import BaseModel
from shellbox.image import write_resource
from taskcompendium.importers.harbor.package import HarborTask, JobSettings, PackageTests, lower_package
from taskcompendium.models import ResourceGroups, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import base_only_setup
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

DATASET = "nebius/SWE-rebench-V2-PRs"
REVISION = "fbf0ecf50f268d5344149e2f0097db6bede83737"
# Frozen panel builder and selection records:
# https://github.com/marin-community/marin-logbooks/tree/a111fb28ff7d6deca986cd2226995592dadb154f/logbooks/12757-swe-rebench-v2-prs/run-files/atlas-sample/inventory-final
PANEL = UrlSource(
    url=(
        "s3://marin-rno2a/marin/rl-data/atlas/swe-rebench-v2-prs/issue-12757/"
        "inventory-v1/inventory/e3922fd10f92f6600cba/panel.parquet"
    ),
    sha256="b00d161b4a1da7f1a36ec6c4c0df8f157d8a84cd69e94ebc2575cd0f55ebf06b",
    filename="panel.parquet",
    format=SourceFormat.PARQUET,
)


class ArchivedEnvironment(BaseModel):
    setup_commands: tuple[str, ...]


class ArchivedPackage(BaseModel):
    """Fields of the historical wrapper used to recover its native Harbor package."""

    id: str
    source: Source
    resources: ResourceGroups
    environment_requirements: ArchivedEnvironment


def _write_package(resources: ResourceGroups, package: Path) -> None:
    if resources.all or resources.worker:
        raise ValueError("Expected the native archive in verifier and oracle resources only")
    for resource in (*resources.verifier, *resources.oracle):
        target = package / resource.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ValueError(f"Duplicate archived package path: {resource.path}")
        write_resource(resource, target)


def lower_repaired_package(row: RawRow, wrapper: ArchivedPackage) -> HarborTask:
    """Recover the native package and its episode limits with the repaired setup."""
    with TemporaryDirectory(prefix="swe-rebench-package-") as folder:
        package = Path(folder) / "task"
        _write_package(wrapper.resources, package)
        manifest = package / "task.toml"
        config = tomlkit.parse(manifest.read_text()).unwrap()
        setup = config["environment"]["setup"]
        command = setup["command"]
        if wrapper.environment_requirements.setup_commands != (command,):
            raise ValueError(f"Archived Harbor and solver setup differ for {wrapper.id}")
        # ShellBox launches setup with sh, while these packages declare a Bash script.
        setup["command"] = "exec bash -c " + shlex.quote(base_only_setup(command))
        manifest.write_text(tomlkit.dumps(config))
        lowered = lower_package(
            package,
            task_id=row.id,
            source=row.source,
            rule=PackageTests(),
            image_digests={},
            job=JobSettings(setup_timeout=setup["timeout_sec"]),
        )
    labels = {
        **lowered.task.labels,
        "source_task_id": wrapper.id,
        "upstream_id": config["metadata"]["instance_id"],
        "harbor_agent_timeout_sec": str(lowered.episode.agent_timeout),
    }
    return HarborTask(lowered.task.model_copy(update={"labels": labels}), lowered.episode)


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec:
    wrapper = ArchivedPackage.model_validate_json(row.data["task_spec"])
    source = wrapper.source
    if wrapper.id != row.data["task_id"] or (source.dataset, source.revision) != (DATASET, REVISION):
        raise ValueError(f"Unexpected SWE-rebench supplement task or revision at {row.source.row}")
    return lower_repaired_package(row, wrapper).task


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            config=CurationRecipe(
                name="swe-rebench-v2-prs-pilot-100",
                version="2026.12.10.1",
                source=PANEL,
                convert=convert,
                intended_use=IntendedUse.TRAIN,
            ),
            info=SourceInfo(
                origin=SourceOrigin.SWE_REBENCH,
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=DATASET,
                upstream_name=DATASET,
                variant="pilot-100",
                upstream_url=f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
                family="swe-repo",
                build_path="PR supplement pilot",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "Frozen 100-PR panel from #12757. Selection used the original environments. "
                    "Admission requires fresh unchanged-checkout and reference-fix controls "
                    "on the base-only checkouts (#13065)."
                ),
            ),
        )
    ]
