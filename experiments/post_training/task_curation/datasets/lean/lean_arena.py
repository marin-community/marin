# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RenaissanceLabsEU/math (Lean Arena): nine Lean 4 proving and definition environments.

The pinned release's nine train files hold 756 tasks (672 proof tasks and 84 definition tasks);
the 216-row evaluation split stays held out. Data and content are CC BY 4.0 while the release's
code is MIT, both recorded on the pinned README and LICENSE. Each proof task freezes its Lean
statement for the shared kernel-replay grader. A train row declaring several theorems is expanded
into one single-theorem row per target with the same shared preamble, because the kernel contract
freezes one theorem; definition tasks need the release's hidden native_decide test harness and are
rejected as an unsupported contract.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_PROOF_CONTROLS,
    proof_task,
)
from experiments.post_training.task_curation.datasets.lean.statement_source import (
    freeze_statement,
    split_theorems,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

REPO = "RenaissanceLabsEU/math"
REVISION = "7931c0ca2cafcbf4b4faf03e551327d47bdef767"
DATASET = "math"
SOURCE_ID = source_identifier(SourceOrigin.RENAISSANCE_LABS, DATASET, None, None)
VERSION = "2027.01.02.1"
RESOLVED_AT = "2027-01-02T13:30:00+00:00"
README_SHA256 = "2c471f441c3625732cc7aa4bd6710fc9f35ae4e9eda0cc928fc8618214344bf3"
LICENSE_SHA256 = "b07f8a0cafaf654f0a92c1b0908e3a750ed6dfeaecde8e827991b2bd13b2e9df"
ENVIRONMENTS = (
    "combinatorial-identities",
    "definitions",
    "finite-sums",
    "group-theory",
    "inequalities",
    "linear-algebra",
    "logic-and-sets",
    "modular-arithmetic",
    "real-analysis",
)
TRAIN_FILES = tuple(f"data/{env}/train.jsonl" for env in ENVIRONMENTS)


def license_receipt() -> LicenseReceipt:
    """CC-BY-4.0 data and content plus the MIT code LICENSE on the pinned release."""
    base = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}"
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"{base}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-4.0", "mit"],
                quoted_lines=[
                    "license: cc-by-4.0",
                    "Code MIT, data and content CC BY 4.0 (see `LICENSE`).",
                ],
            ),
            LicenseEvidence(
                url=f"{base}/LICENSE",
                kind="licence_file",
                sha256=LICENSE_SHA256,
                license_ids=["mit"],
                quoted_lines=["MIT License"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def read_lean_arena_rows(path: Path | StoragePath, _context: ConversionContext) -> Iterator[dict]:
    """Yield each train row, splitting a multi-theorem statement into one target per row."""
    with path.open("rb") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            start_file = row.get("start_file")
            if row.get("kind") != "prove" or not isinstance(start_file, str):
                yield row
                continue
            prefix, blocks = split_theorems(start_file)
            if len(blocks) <= 1:
                yield row
                continue
            for name, block in blocks:
                yield {
                    **row,
                    "start_file": f"{prefix}\n\n{block}\n",
                    "target_name": name,
                }


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    if data.get("kind") != "prove":
        return unsupported(
            "unsupported_definition",
            "Definition tasks need the release's hidden native_decide tests; only proof tasks use kernel replay",
        )
    start_file = data.get("start_file")
    instruction = data.get("instruction")
    if not isinstance(start_file, str) or not start_file.strip():
        return source_defect("missing_statement", "The row has no Lean start_file statement")
    if not isinstance(instruction, str) or not instruction.strip():
        return source_defect("missing_instruction", "The row has no instruction text")
    target = data.get("target_name")
    contract = freeze_statement(start_file, target=target if isinstance(target, str) and target else None)
    if isinstance(contract, ImportRejection):
        return contract
    evidence = {key: data[key] for key in ("id", "env", "family", "difficulty", "msc", "path", "seed") if key in data}
    task = proof_task(row, context, contract, instruction, evidence)
    labels = {"source_id": SOURCE_ID}
    if isinstance(target, str) and target:
        labels["target"] = target
    return task.model_copy(update={"tags": ("train", "lean", "theorem-proving", "kernel-replay"), "labels": labels})


def source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.RENAISSANCE_LABS,
            upstream_dataset=DATASET,
            upstream_name=REPO,
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            family="math-proof",
            build_path="Lean kernel replay",
            tags=("rlvr", "sft", "single-turn", "lean", "theorem-proving", "license:cc-by-4.0"),
            license_receipt=license_receipt(),
            notes=(
                "Lean Arena's nine train environments at the pinned revision: 756 train tasks (672 proof "
                "tasks across eight environments plus 84 definition tasks in definitions); the 216-row "
                "evaluation split stays held out per the candidate request. The card declares CC-BY-4.0 "
                "for data and content and the LICENSE is MIT for code. Proof rows are frozen for the "
                "kernel-replay grader; a multi-theorem row is split into one single-target task per "
                "theorem with its shared preamble, and definition tasks are rejected as an unsupported "
                "contract because they need the release's hidden native_decide tests."
            ),
        ),
        config=CurationRecipe(
            name="lean-arena-math-train",
            version=VERSION,
            source=HfSource(REPO, REVISION, TRAIN_FILES, SourceFormat.GENERATED, read=read_lean_arena_rows),
            convert=convert,
            intended_use=IntendedUse.TRAIN,
            controls=LEAN_PROOF_CONTROLS,
            grader=LEAN_KERNEL_GRADER_PACKAGES,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
