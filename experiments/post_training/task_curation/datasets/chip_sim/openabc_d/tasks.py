# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""NYU-MLDA/OpenABC's released initial netlists as ABC synthesis tasks.

Each initial BENCH netlist inside the task size limit yields a LUT-6 size task and a logic-depth
task: submit an ABC command script that beats the initial netlist by at least a tenth, checked
with ABC's equivalence engine. The 1.4 TB of intermediate AIGs and the 18.5 GB ML-ready archive of
QoR tables are not staged; the label a task compares against is the initial netlist's own measured
structure, recorded per row.
"""

import tarfile
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import StatedFormat, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.chip_sim.openabc_d import records
from experiments.post_training.task_curation.datasets.environments import CHIP_SYNTHESIS_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "OpenABC"
REPO = records.REPO
REVISION = records.COMMIT
SUBSET = "initial-netlists"
SOURCE_ID = source_identifier(SourceOrigin.NYU_MLDA, DATASET, SUBSET, None)
VERSION = "2027.01.01.1"
ARCHIVE_SHA256 = "b7a8f6ac87088bb44815859651b5c8c8ac4cb17b1f1f919d462a37da6ae8345e"
LICENSE_SHA256 = "936efebe3964b573ea207f1aec07aeecd3a7720333fd267d5b883b8e12c7b1af"
ZENODO_SHA256 = "71621d727c8e6a475dea10b18c6146531b166b79c941364f5caaac03f878de15"
FILENAME = f"openabc-{REVISION}.tar.gz"
GRADE_SCRIPT = Path(__file__).with_name("openabc_d_grade.py")
GRADER_TIMEOUT = 420.0


def license_receipt() -> LicenseReceipt:
    """The repository's BSD-3-Clause license and the release's CC-BY-4.0 data terms."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=FILENAME,
        revision=ARCHIVE_SHA256,
        resolved_at="2026-12-28T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://github.com/{REPO}/blob/{REVISION}/LICENSE",
                kind="license_file",
                sha256=LICENSE_SHA256,
                license_ids=["bsd-3-clause"],
                quoted_lines=["Redistribution and use in source and binary forms, with or without"],
            ),
            LicenseEvidence(
                url="https://zenodo.org/api/records/6399454",
                kind="dataset_license",
                sha256=ZENODO_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=['"license": {"id": "cc-by-4.0"}'],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def read_archive(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Extract the pinned repository archive and read every initial netlist inside the size limit."""
    with TemporaryDirectory(prefix="openabc-archive-") as root:
        with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
            archive.extractall(root, filter="data")
        trees = [entry for entry in Path(root).iterdir() if entry.is_dir()]
        if len(trees) != 1:
            raise ValueError(f"OpenABC archive has {len(trees)} top-level directories")
        yield from records.read_records(trees[0])


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    prompt = str(row.data.get("prompt") or "")
    name = str(row.data.get("name") or "")
    metric = str(row.data.get("metric") or "")
    netlist = row.data.get("netlist")
    if not prompt or not name or metric not in records.METRICS or not isinstance(netlist, bytes):
        return source_defect("missing_netlist", f"{row.id}: the record carries no complete netlist")
    package = script_package(
        grade_script(GRADE_SCRIPT, inline_resource("initial.bench", netlist)),
        records.config(name, metric),
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=None,
    )
    return conversation_task(
        row,
        events=(TextMessage(role="user", content=prompt),),
        package=package,
        # The prompt asks for one fenced block, so no instruction is appended.
        answer_format=StatedFormat(),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NYU_MLDA,
                upstream_dataset=DATASET,
                upstream_name="OpenABC-D initial netlists",
                subset=SUBSET,
                build_path="OpenABC-D initial-netlist intake",
                family="chip-synthesis",
                tags=(
                    "rlvr",
                    "single-turn",
                    "logic-synthesis",
                    "bench",
                    "license:bsd-3-clause",
                    "license:cc-by-4.0",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "The initial BENCH netlists shipped under bench_openabcd in NYU-MLDA/OpenABC at the "
                    "pinned commit, kept when the netlist is at most 800 kB so a task's verifier resources "
                    "stay inside the resource budget; each retained design is one LUT-6 size task and one "
                    "logic-depth task. The 1.4 TB archive of intermediate AIGs and the released QoR tables "
                    "are not staged; each row's recorded label is the initial netlist's measured structure. "
                    "A submission is an ABC command script; the grader requires a tenth improvement in the "
                    "target metric after if -K 6 mapping and ABC cec equivalence."
                ),
            ),
            config=CurationRecipe(
                name="openabc-d-initial-netlists",
                source=UrlSource(
                    records.ARCHIVE_URL,
                    ARCHIVE_SHA256,
                    FILENAME,
                    SourceFormat.GENERATED,
                    read=read_archive,
                ),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                grader=CHIP_SYNTHESIS_ENVIRONMENT,
            ),
        )
    ]
