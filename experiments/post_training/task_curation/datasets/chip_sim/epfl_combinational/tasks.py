# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""lsils/benchmarks' EPFL combinational circuits as ABC synthesis tasks.

Each circuit of the pinned suite yields a size task and a depth task: submit an ABC command script
that reduces the initial netlist's 6-input LUT count or logic depth by at least a tenth, checked
with ABC's equivalence engine against the initial netlist. The initial AIGER netlist ships only in
the verifier resources; the prompt states its structural label.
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

from experiments.post_training.task_curation.datasets.chip_sim.epfl_combinational import records
from experiments.post_training.task_curation.datasets.environments import CHIP_SYNTHESIS_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "benchmarks"
REPO = records.REPO
REVISION = records.COMMIT
SUBSET = "epfl-combinational"
SOURCE_ID = source_identifier(SourceOrigin.LSILS, DATASET, SUBSET, None)
VERSION = "2027.01.01.1"
ARCHIVE_SHA256 = "fb46e056f43d9b18c65f8612b347236120985f406d9a3f7cffbe596c252932c5"
LICENSE_SHA256 = "83e4dd21429a91fb7cea67a476032a9641425e5355df2e0f589a738b6ec9fd2c"
FILENAME = f"epfl-benchmarks-{REVISION}.tar.gz"
GRADE_SCRIPT = Path(__file__).with_name("epfl_combinational_grade.py")
GRADER_TIMEOUT = 420.0


def license_receipt() -> LicenseReceipt:
    """The suite's MIT license at the pinned commit."""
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
                license_ids=["mit"],
                quoted_lines=["Permission is hereby granted, free of charge, to any person obtaining a copy"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def read_archive(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Extract the pinned suite archive and read one size and one depth row per circuit."""
    with TemporaryDirectory(prefix="epfl-benchmarks-archive-") as root:
        with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
            archive.extractall(root, filter="data")
        trees = [entry for entry in Path(root).iterdir() if entry.is_dir()]
        if len(trees) != 1:
            raise ValueError(f"benchmark archive has {len(trees)} top-level directories")
        yield from records.read_records(trees[0])


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    prompt = str(row.data.get("prompt") or "")
    name = str(row.data.get("name") or "")
    metric = str(row.data.get("metric") or "")
    netlist = row.data.get("netlist")
    if not prompt or not name or metric not in records.METRICS or not isinstance(netlist, bytes):
        return source_defect("missing_circuit", f"{row.id}: the record carries no complete circuit")
    package = script_package(
        grade_script(GRADE_SCRIPT, inline_resource("initial.aig", netlist)),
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
                origin=SourceOrigin.LSILS,
                upstream_dataset=DATASET,
                upstream_name="EPFL combinational benchmark suite",
                subset=SUBSET,
                build_path="EPFL combinational circuit intake",
                family="chip-synthesis",
                tags=(
                    "rlvr",
                    "single-turn",
                    "logic-synthesis",
                    "aiger",
                    "license:mit",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "The 20 arithmetic and random/control circuits of lsils/benchmarks at the pinned "
                    "commit, each as one LUT-6 size task and one logic-depth task (40 rows). A submission "
                    "is an ABC command script; the grader runs it on the initial binary AIGER netlist, "
                    "requires a tenth improvement in the target metric after if -K 6 mapping, and checks "
                    "the result equivalent to the initial netlist with ABC cec."
                ),
            ),
            config=CurationRecipe(
                name="epfl-combinational",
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
