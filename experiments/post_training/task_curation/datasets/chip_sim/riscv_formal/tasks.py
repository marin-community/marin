# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""YosysHQ/riscv-formal's RV32I instruction models as formal-equivalence tasks.

riscv-formal ships one executable specification per RV32I instruction (``insns/insn_<name>.v``) and
the ``rvfi_insn_check`` property that proves a core against it. Each row asks for one such model
from a stated contract; the grader proves the submission equal to the pinned model with SymbiYosys
over Yosys and z3, for every input word with the instruction's encoding. The reference model and the
encoding assumption ship only in the verifier resources.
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

from experiments.post_training.task_curation.datasets.chip_sim.riscv_formal import records
from experiments.post_training.task_curation.datasets.environments import CHIP_SYNTHESIS_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "riscv-formal"
REPO = records.REPO
REVISION = records.COMMIT
SUBSET = "rv32i"
SOURCE_ID = source_identifier(SourceOrigin.YOSYSHQ, DATASET, SUBSET, None)
VERSION = "2027.01.01.1"
ARCHIVE_SHA256 = "0e357116da2aaa0b57e6dab6fd9ff7612e04d4fdc37372754f72ec963b01e000"
LICENSE_SHA256 = "160a23f24db86cdf54ec3792e6efb8db6ea14fed745185f3e753bf62941bb444"
FILENAME = f"riscv-formal-{REVISION}.tar.gz"
GRADE_SCRIPT = Path(__file__).with_name("riscv_formal_grade.py")
GRADER_TIMEOUT = 420.0


def license_receipt() -> LicenseReceipt:
    """The repository's ISC license at the pinned commit."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=FILENAME,
        revision=ARCHIVE_SHA256,
        resolved_at="2026-12-28T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://github.com/{REPO}/blob/{REVISION}/COPYING",
                kind="license_file",
                sha256=LICENSE_SHA256,
                license_ids=["isc"],
                quoted_lines=["Permission to use, copy, modify, and/or distribute this software for any"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def read_archive(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Extract the pinned repository archive and read one row per RV32I instruction model."""
    with TemporaryDirectory(prefix="riscv-formal-archive-") as root:
        with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
            archive.extractall(root, filter="data")
        trees = [entry for entry in Path(root).iterdir() if entry.is_dir()]
        if len(trees) != 1:
            raise ValueError(f"riscv-formal archive has {len(trees)} top-level directories")
        yield from records.read_records(trees[0])


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    prompt = str(row.data.get("prompt") or "")
    module = str(row.data.get("module") or "")
    reference = str(row.data.get("reference") or "")
    if not prompt or not module or not reference:
        return source_defect("missing_model", f"{row.id}: the record carries no complete instruction model")
    package = script_package(
        grade_script(GRADE_SCRIPT),
        records.config(row.data),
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
                origin=SourceOrigin.YOSYSHQ,
                upstream_dataset=DATASET,
                upstream_name="riscv-formal instruction models",
                subset=SUBSET,
                build_path="riscv-formal RV32I model intake",
                family="chip-synthesis",
                tags=(
                    "rlvr",
                    "single-turn",
                    "verilog",
                    "formal-verification",
                    "license:isc",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "One task per RV32I instruction model in YosysHQ/riscv-formal at the pinned commit "
                    "(37 rows from insns/isa_rv32i.txt). Each prompt states the module interface, encoding "
                    "and semantics; SymbiYosys over Yosys and z3 proves the submitted module equivalent to "
                    "the pinned reference for every input word with that instruction's encoding."
                ),
            ),
            config=CurationRecipe(
                name="riscv-formal-rv32i",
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
