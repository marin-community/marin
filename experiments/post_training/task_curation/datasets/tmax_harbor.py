# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TMax-15K Harbor packages from the pinned public TMaxxx archive.

The assigned ``laion/TMax-15K-Harbor`` Hugging Face repository currently answers 401/404 for the
read token; the public repository carrying the same 14,601-task Harbor release is
``TMaxxx/TMax-15K-Harbor`` at ``48a77eb0b017606c643ed905f96db41672914798``. Its ``tasks.zip``
holds one Harbor package directory per task (``task.toml`` schema 1.1, ``instruction.md``,
``environment/Dockerfile`` with base ``ubuntu:22.04`` and ``tests/test.sh`` + test script). The
archive ships no solution directories, matching TMax's no-oracle release. All 1,000 task ids in
the pinned ``laion/tmax-legacy-1k-rootless-apptainer`` manifest occur in the 14,601-task set.

The TMaxxx repository has no dataset card; the license follows the upstream dataset release
``allenai/TMax-15K@e3ded940596cc611c9815684ba51a7e8ee0cffc9`` whose pinned README declares
``license: odc-by`` and states the dataset is licensed under ODC-BY. The laion legacy release
provenance records the same upstream revision and ``odc-by`` license. The old TMax v1.1
per-folder ban (``TMaxxx/tmax-13k-v1.1@8d47de78``) was specific to that pin and folder; this
release pins and records its own ODC-BY lineage. Model-generated output is flagged (the upstream
card notes Gemini 3.1 Pro generations).

Each row's ``archive`` is built as a reproducible gzip tar from its zip directory members and is
lowered with the shared-base Harbor importer.
"""

from __future__ import annotations

import stat
import tarfile
import zipfile
from collections.abc import Iterator
from typing import Any

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
    LicenseEvidence,
    LicenseReceipt,
    LicenseSourcePin,
)
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.calibforge_fixtures import write_tar_gz
from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    convert_package_with_shared_bases,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

DATASET = "TMax-15K-Harbor"
REPO = "TMaxxx/TMax-15K-Harbor"
REVISION = "48a77eb0b017606c643ed905f96db41672914798"
UPSTREAM_REPO = "allenai/TMax-15K"
UPSTREAM_REVISION = "e3ded940596cc611c9815684ba51a7e8ee0cffc9"
SOURCE_ID = source_identifier(SourceOrigin.TMAXXX, DATASET, None, None)
VERSION = "2027.01.02.1"
RESOLVED_AT = "2027-01-02T13:20:00+00:00"
UPSTREAM_README_SHA256 = "0e66e8816b8f2b4a17d37ec7abc5b8ca5708bae9d71d2c5323d8666d7e7ffa1d"
UPSTREAM_README_URL = f"https://huggingface.co/datasets/{UPSTREAM_REPO}/blob/{UPSTREAM_REVISION}/README.md"
LEGACY_PROVENANCE_SHA256 = "39e170b5f94c4facc2d95797216fd2b1e1391be1b73dedf9b341ecd7c5f67004"
LEGACY_PROVENANCE_URL = (
    "https://huggingface.co/datasets/laion/tmax-legacy-1k-rootless-apptainer/blob/"
    "34c766dd6b8dc118e06864d81aa351b6f4d51a93/provenance/release.json"
)

NOTES = (
    "TRAIN 14,601 Harbor packages exported from the TMax-15K corpus at TMaxxx/TMax-15K-Harbor "
    f"@{REVISION} (the assigned laion/TMax-15K-Harbor URL answers 401/404; the pinned laion "
    "legacy release names that parent archive and the same upstream allenai/TMax-15K revision). "
    "Each package carries instruction.md, schema-1.1 task.toml, an ubuntu:22.04 Dockerfile "
    "environment and programmatic tests; no solution directories are shipped. License follows "
    "the upstream allenai/TMax-15K@e3ded940 card (license: odc-by)."
)


def license_receipt() -> LicenseReceipt:
    """ODC-BY upstream card carried through the license-free TMaxxx Harbor archive."""
    upstream_evidence = LicenseEvidence(
        url=UPSTREAM_README_URL,
        kind="readme_license",
        sha256=UPSTREAM_README_SHA256,
        license_ids=["odc-by"],
        quoted_lines=["license: odc-by", "This dataset is licensed under ODC-BY."],
    )
    upstream = LicenseSourcePin(
        dataset_id=UPSTREAM_REPO,
        revision=UPSTREAM_REVISION,
        url=huggingface_dataset_url(UPSTREAM_REPO, UPSTREAM_REVISION),
        declaration=upstream_evidence,
    )
    legacy_evidence = LicenseEvidence(
        url=LEGACY_PROVENANCE_URL,
        kind="lineage_license",
        sha256=LEGACY_PROVENANCE_SHA256,
        license_ids=["odc-by"],
        quoted_lines=[
            '"derived_from": "allenai/TMax-15K@e3ded940596cc611c9815684ba51a7e8ee0cffc9",',
            '"license": "odc-by",',
        ],
    )
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[upstream_evidence, legacy_evidence],
        bundled_third_party=True,
        model_generated_outputs=True,
        resolved_source=upstream,
    )


def read_tmax_zip(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield one reproducible package archive per Harbor task directory in ``tasks.zip``."""
    with path.open("rb") as handle, zipfile.ZipFile(handle) as archive:
        tasks: dict[str, list[zipfile.ZipInfo]] = {}
        for member in archive.infolist():
            if member.is_dir():
                continue
            task, separator, _ = member.filename.partition("/")
            if separator and task.startswith("task_"):
                tasks.setdefault(task, []).append(member)
        for task in sorted(tasks):
            members = sorted(tasks[task], key=lambda item: item.filename)
            relative = [item.filename.partition("/")[2] for item in members]
            if "task.toml" not in relative:
                continue

            def fill(tarball: tarfile.TarFile, *, items: list[zipfile.ZipInfo] = members, task_name: str = task) -> None:
                for member in items:
                    relpath = member.filename.partition("/")[2]
                    mode = (member.external_attr >> 16) & 0o170000
                    if mode == stat.S_IFLNK:
                        raise ValueError(f"TMax package {task_name} contains a symlink: {relpath}")
                    info = tarfile.TarInfo(relpath)
                    info.size = member.file_size
                    permissions = member.external_attr >> 16 & 0o777
                    info.mode = permissions or (0o755 if relpath.endswith((".sh", ".py")) else 0o644)
                    with archive.open(member) as content:
                        tarball.addfile(info, content)

            yield {"name": task, "archive": write_tar_gz(fill)}


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one TMax Harbor package, preserving its task directory name as the task id."""
    try:
        task = convert_package_with_shared_bases(row, context)
    except RuntimeError as error:
        if str(error).startswith("Cannot resolve image"):
            return ImportRejection(
                kind=ImportFailureKind.SOURCE_DEFECT,
                reason="unresolvable_image",
                detail=str(error)[:300],
            )
        raise
    if isinstance(task, ImportRejection):
        return task
    return task.model_copy(update={"id": str(row.data["name"])})


def source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TMAXXX,
            upstream_dataset=DATASET,
            upstream_name="TMax-15K-Harbor",
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            family="terminal",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages read from the pinned repository's tasks.zip",
            tags=("rlvr", "agentic", "multi-turn", "harbor", "terminal", "tmax", "license:odc-by"),
            license_receipt=license_receipt(),
            notes=NOTES,
        ),
        config=CurationRecipe(
            name="harbor-tmax-15k",
            version=VERSION,
            source=HfSource(REPO, REVISION, ("tasks.zip",), SourceFormat.GENERATED, read=read_tmax_zip),
            convert=convert,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
