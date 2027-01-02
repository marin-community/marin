# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""lowRISC/ibex's vendored SECDED assertion bundles as SVA verification tasks.

The Ibex repository vendors lowRISC's ``prim`` library with generated SECDED encoder/decoder pairs,
a formal testbench that injects up to two bit errors, and a bound SystemVerilog assertion bundle per
parameterization. Each row asks for one bundle from a stated property list; SymbiYosys proves the
submission on the shipped RTL and requires a counterexample on two RTL mutants, so a vacuous or
weaker assertion set does not pass.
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

from experiments.post_training.task_curation.datasets.chip_sim.ibex_sva import records
from experiments.post_training.task_curation.datasets.environments import CHIP_SYNTHESIS_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "ibex"
REPO = records.REPO
REVISION = records.COMMIT
SUBSET = "secded-sva"
SOURCE_ID = source_identifier(SourceOrigin.LOWRISC, DATASET, SUBSET, None)
VERSION = "2027.01.01.1"
ARCHIVE_SHA256 = "d0ad819af3fb63241f0cfa101eb189edb69caf895c620ca2c0e3ce2851466483"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
FILENAME = f"ibex-{REVISION}.tar.gz"
GRADE_SCRIPT = Path(__file__).with_name("ibex_sva_grade.py")
GRADER_TIMEOUT = 420.0


def license_receipt() -> LicenseReceipt:
    """The repository's Apache-2.0 license at the pinned commit."""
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
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def read_archive(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Extract the pinned Ibex archive and read one row per SECDED assertion bundle."""
    with TemporaryDirectory(prefix="ibex-archive-") as root:
        with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
            archive.extractall(root, filter="data")
        trees = [entry for entry in Path(root).iterdir() if entry.is_dir()]
        if len(trees) != 1:
            raise ValueError(f"ibex archive has {len(trees)} top-level directories")
        yield from records.read_records(trees[0])


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    prompt = str(row.data.get("prompt") or "")
    module = str(row.data.get("module") or "")
    mutants = row.data.get("mutants")
    if not prompt or not module or not mutants:
        return source_defect("missing_bundle", f"{row.id}: the record carries no complete assertion bundle")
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
                origin=SourceOrigin.LOWRISC,
                upstream_dataset=DATASET,
                upstream_name="Ibex SECDED assertion bundles",
                subset=SUBSET,
                build_path="Ibex SVA bundle intake",
                family="chip-synthesis",
                tags=(
                    "rlvr",
                    "single-turn",
                    "systemverilog",
                    "formal-verification",
                    "sva",
                    "license:apache-2.0",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "The generated SECDED assertion bundles (fpv/vip/prim_secded_*_assert_fpv.sv) and "
                    "their encoder, decoder and formal testbench that ship inside lowRISC/ibex at the "
                    "pinned commit. Only the 16-bit data parameterizations ship (4 rows): the wider "
                    "decoders take minutes to decide, which is too slow for a rollout. Each prompt states "
                    "the property list; SymbiYosys checks the submitted assertions on the shipped decoder "
                    "and requires a counterexample on two decoder mutants, so vacuous or weaker "
                    "assertions score zero. The testbench is combinational, so the depth-2 bounded "
                    "check covers every input valuation."
                ),
            ),
            config=CurationRecipe(
                name="ibex-secded-sva",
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
