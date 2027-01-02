# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""openbmb/FormalVerse: verified Lean 4 autoformalization pairs from MathForm.

Each row carries an informal mathematics problem, its compiler-checked Lean 4 statement with
``sorry`` and the autoformalization conversation. The release is Apache-2.0 and model-generated
(model trajectories from the MathForm pipeline). This source freezes each row's formal statement
for Marin's Lean kernel-replay grader; the conversation is SFT provenance and is not shown to the
solver, which receives the informal problem and the Lean statement to prove.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_IMAGE
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_PROOF_CONTROLS,
    proof_task,
)
from experiments.post_training.task_curation.datasets.lean.statement_source import freeze_statement
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

REPO = "openbmb/FormalVerse"
REVISION = "8200c0e4ffb29c58849eb1829abde4af3ccd3b90"
DATASET = "FormalVerse"
SOURCE_ID = source_identifier(SourceOrigin.OPENBMB, DATASET, None, None)
VERSION = "2027.01.02.1"
RESOLVED_AT = "2027-01-02T13:30:00+00:00"
README_SHA256 = "cb903ae63f0a7ff6802799ff06530d0a0bb2e6c80a5c8357d0c2cc6b74053af3"
LICENSE_SHA256 = "a77474e4296c41843bc4fd685dd016028fb1e1da3e8739174b79f3fffcd0a5c3"
DATA_FILE = "data/FormalVerse.jsonl"
KEPT_FIELDS = ("id", "informal_statement", "formal_statement", "source", "topic_label", "model")
LEGACY_SUM_PROD_IN = re.compile(r"([∑∏]\s+[^,\n]*?)\s+in\s+")
"""FormalVerse's 2026 Mathlib used ``∑ i in s``; v4.34.1 takes the membership binder ``∑ i ∈ s``."""


def modernize_formal_statement(source: str) -> str:
    """Rewrite a FormalVerse statement for the v4.34.1 Lean/Mathlib grader.

    Every row imports granular Mathlib modules that predate the v4.34 reorganization; collapse them
    to the root ``import Mathlib``, which exports the same declarations, and rewrite the removed
    sum/product ``in`` binder to the membership binder.
    """
    lines: list[str] = []
    seen_mathlib = False
    for line in source.splitlines(keepends=True):
        stripped = line.strip()
        if stripped == "import Mathlib" or stripped.startswith("import Mathlib."):
            if not seen_mathlib:
                lines.append("import Mathlib\n")
                seen_mathlib = True
            continue
        if stripped == "open BigOperators":
            line = line.replace("open BigOperators", "open scoped BigOperators")
        line = LEGACY_SUM_PROD_IN.sub(r"\1 ∈ ", line)
        lines.append(line)
    return "".join(lines)


def license_receipt() -> LicenseReceipt:
    """Apache-2.0 on the pinned card and LICENSE file, with model-generated outputs."""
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
                license_ids=["apache-2.0"],
                quoted_lines=[
                    "license: apache-2.0",
                    "This project is licensed under the Apache License 2.0.",
                ],
            ),
            LicenseEvidence(
                url=f"{base}/LICENSE",
                kind="licence_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=True,
    )


def read_formalverse_rows(path: Path | StoragePath, _context: ConversionContext) -> Iterator[dict]:
    """Stream the pinned JSONL, keeping the statement and provenance fields and dropping the long conversation."""
    with path.open("rb") as stream:
        for raw_line in stream:
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            yield {key: row.get(key) for key in KEPT_FIELDS}


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    formal = data.get("formal_statement")
    informal = data.get("informal_statement")
    if not isinstance(formal, str) or not formal.strip():
        return source_defect("missing_formal_statement", "The row has no formal Lean statement")
    if not isinstance(informal, str) or not informal.strip():
        return source_defect("missing_informal_statement", "The row has no informal problem statement")
    contract = freeze_statement(modernize_formal_statement(formal))
    if isinstance(contract, ImportRejection):
        return contract
    evidence = {key: data[key] for key in ("id", "source", "topic_label", "model") if isinstance(data.get(key), str)}
    task = proof_task(row, context, contract, informal, evidence)
    task_id = evidence.get("id", "")
    return task.model_copy(
        update={
            "tags": ("train", "lean", "theorem-proving", "kernel-replay", "autoformalization"),
            "labels": {"source_id": SOURCE_ID, "example_id": task_id},
        }
    )


def source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.OPENBMB,
            upstream_dataset=DATASET,
            upstream_name=REPO,
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            family="math-proof",
            build_path="Lean kernel replay",
            tags=("rlvr", "sft", "single-turn", "lean", "theorem-proving", "autoformalization", "license:apache-2.0"),
            license_receipt=license_receipt(),
            notes=(
                "FormalVerse's verified Lean 4 autoformalization pairs at the pinned revision (one JSONL "
                "of 366K+ rows, model-generated by the MathForm pipeline; Apache-2.0 card and LICENSE). "
                "Each row's formal_statement is modernized for Lean 4.34.1/Mathlib v4.34.1 (granular "
                "Mathlib imports collapsed to root Mathlib and the removed big-operator `in` binder "
                "written as the membership binder), then frozen for the kernel-replay grader; the "
                "informal statement is shown as context and the autoformalization messages remain SFT "
                "provenance outside the RL prompt."
            ),
        ),
        config=CurationRecipe(
            name="lean-formalverse-statement",
            version=VERSION,
            source=HfSource(REPO, REVISION, (DATA_FILE,), SourceFormat.GENERATED, read=read_formalverse_rows),
            convert=convert,
            intended_use=IntendedUse.TRAIN,
            controls=LEAN_PROOF_CONTROLS,
            grader=LEAN_KERNEL_GRADER_IMAGE,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
