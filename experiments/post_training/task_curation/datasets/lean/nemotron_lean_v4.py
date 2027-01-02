# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""robertboy18/Nemotron-Math-Proofs-Lean-v4.34.1: author-repaired Lean 4 proofs and statements.

The pinned release republishes the Lean part of nvidia/Nemotron-Math-Proofs-v1 upgraded to Lean
and Mathlib v4.34.1 under CC BY-SA 4.0. Its ``statements`` subset holds 368,218 statements that
compile on v4.34.1 (for RL); its ``proofs`` subset holds 421,675 verified proofs over 121,586
statements. Statements become proof tasks with the negative sorry control only. Proofs become
proof tasks with the row's verified proof file as golden control; one verified proof is retained
per theorem name (row-level deduplication of the proof population) because multiple proofs of the
same statement would otherwise produce duplicate RL tasks. The original reasoning traces are not
part of this repository; proofs repaired by a model are marked in each row's ``verified_by``.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_IMAGE
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_GRADER_MEMORY_MB,
    LEAN_GRADER_STORAGE_MB,
    LEAN_PROOF_CONTROLS,
    LEAN_PROOF_TASK_TAGS,
    proof_task,
    sorry_proof,
)
from experiments.post_training.task_curation.datasets.lean.statement_source import (
    freeze_proved_statement,
    freeze_statement,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

REPO = "robertboy18/Nemotron-Math-Proofs-Lean-v4.34.1"
DATASET = "Nemotron-Math-Proofs-Lean-v4.34.1"
REVISION = "d0de90c015c8ba74bfcb10f14001983cbd179f94"
VERSION = "2027.01.02.1"
RESOLVED_AT = "2027-01-02T13:30:00+00:00"
README_SHA256 = "53732456c361de6a5e64cf7d4f2f0397ca4dddaa9bd694d0a1e47fd0fa1c3bce"
PROOF_PATH = "reference/golden-proof.lean"
STATEMENTS_FILE = "statements.jsonl.gz"
PROOFS_FILE = "proofs.jsonl.gz"


class NemotronSubset(StrEnum):
    STATEMENTS = "statements"
    PROOFS = "proofs"


def source_id(subset: NemotronSubset) -> str:
    return source_identifier(SourceOrigin.ROBERTBOY18, DATASET, subset.value, None)


def license_receipt(subset: NemotronSubset) -> LicenseReceipt:
    """CC-BY-SA-4.0 from the pinned card, for the statements or proofs subset."""
    return LicenseReceipt(
        source_id=source_id(subset),
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-sa-4.0"],
                quoted_lines=[
                    "license: cc-by-sa-4.0",
                    "CC BY-SA 4.0, as the source dataset. Changes from the source: "
                    "Lean and Mathlib upgrade of statements and proofs as",
                ],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=True,
    )


def _gzip_jsonl(path: Path | StoragePath) -> Iterator[dict]:
    with path.open("rb") as stream, gzip.GzipFile(fileobj=stream) as compressed:
        for raw_line in compressed:
            if raw_line.strip():
                yield json.loads(raw_line)


def read_statement_rows(path: Path | StoragePath, _context: ConversionContext) -> Iterator[dict]:
    for row in _gzip_jsonl(path):
        yield {key: row.get(key) for key in ("uuid", "name", "source", "lean")}


def read_proof_rows(path: Path | StoragePath, _context: ConversionContext) -> Iterator[dict]:
    """One verified proof per theorem name; the first proof row of a statement is retained."""
    seen: set[str] = set()
    for row in _gzip_jsonl(path):
        name = row.get("name")
        if isinstance(name, str) and name in seen:
            continue
        if isinstance(name, str):
            seen.add(name)
        yield {
            key: row.get(key)
            for key in ("uuid", "name", "source", "nemotron_turn", "verified_by", "statement_ported", "axioms", "lean")
        }


def convert_statement(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    lean = data.get("lean")
    name = data.get("name")
    if not isinstance(lean, str) or not lean.strip() or not isinstance(name, str) or not name:
        return source_defect("missing_statement", "A statement row needs name and lean text")
    contract = freeze_statement(lean, target=name)
    if isinstance(contract, ImportRejection):
        return contract
    evidence = {key: data[key] for key in ("uuid", "name", "source") if isinstance(data.get(key), str)}
    task = proof_task(row, context, contract, f"Prove the Lean 4 theorem `{name}`.", evidence)
    return task.model_copy(
        update={
            "tags": (*LEAN_PROOF_TASK_TAGS, "statement"),
            "labels": {"source_id": source_id(NemotronSubset.STATEMENTS)},
        }
    )


def golden_proof(task: TaskSpec) -> Reply | None:
    """Submit the row's verified Lean proof file as the golden control."""
    for resource in task.resources.oracle:
        if resource.path == PROOF_PATH:
            proof = resource_bytes(resource).decode("utf-8")
            return answer_reply(task, f"```lean4\n{proof}\n```")
    return None


PROOF_CONTROLS = Controls(
    golden=golden_proof,
    negative=sorry_proof,
    memory_mb=LEAN_GRADER_MEMORY_MB,
    storage_mb=LEAN_GRADER_STORAGE_MB,
)


def convert_proof(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    lean = data.get("lean")
    name = data.get("name")
    if not isinstance(lean, str) or not lean.strip() or not isinstance(name, str) or not name:
        return source_defect("missing_proof", "A proof row needs name and lean text")
    contract = freeze_proved_statement(lean, target=name)
    if isinstance(contract, ImportRejection):
        return contract
    evidence = {
        key: data[key]
        for key in ("uuid", "name", "source", "nemotron_turn", "verified_by", "statement_ported")
        if isinstance(data.get(key), str)
    }
    if isinstance(data.get("axioms"), list):
        evidence["axioms"] = ",".join(str(item) for item in data["axioms"])
    task = proof_task(row, context, contract, f"Prove the Lean 4 theorem `{name}`.", evidence)
    proof_resource = inline_resource(PROOF_PATH, lean.encode("utf-8"))
    resources = task.resources.model_copy(update={"oracle": (*task.resources.oracle, proof_resource)})
    return task.model_copy(
        update={
            "resources": resources,
            "tags": (*LEAN_PROOF_TASK_TAGS, "proof"),
            "labels": {"source_id": source_id(NemotronSubset.PROOFS), "verified_by": str(data.get("verified_by") or "")},
        }
    )


def _build_source(
    subset: NemotronSubset,
    *,
    recipe: CurationRecipe,
    tags: tuple[str, ...],
    notes: str,
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.ROBERTBOY18,
            upstream_dataset=DATASET,
            upstream_name=REPO,
            subset=subset.value,
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            family="math-proof",
            build_path="Lean kernel replay",
            tags=tags,
            license_receipt=license_receipt(subset),
            notes=notes,
        ),
        config=recipe,
    )


def _statements_source() -> RlDataSource[CurationRecipe]:
    recipe = CurationRecipe(
        name="lean-nemotron-math-proofs-v4-statements",
        version=VERSION,
        source=HfSource(REPO, REVISION, (STATEMENTS_FILE,), SourceFormat.GENERATED, read=read_statement_rows),
        convert=convert_statement,
        intended_use=IntendedUse.TRAIN,
        controls=LEAN_PROOF_CONTROLS,
        grader=LEAN_KERNEL_GRADER_IMAGE,
    )
    notes = (
        "The statements subset of robertboy18/Nemotron-Math-Proofs-Lean-v4.34.1: 368,218 "
        "statements that compile on Lean 4.34.1, authored by gpt-oss-120b from AoPS and Math "
        "StackExchange problems and upgraded by the author. Each row's Lean statement is frozen "
        "for the kernel-replay grader with the negative sorry control; no golden proof belongs to "
        "the statements subset. The original reasoning traces are not in this repository; the "
        "proofs subset carries verified proofs."
    )
    tags = ("rlvr", "single-turn", "lean", "theorem-proving", "license:cc-by-sa-4.0")
    return _build_source(NemotronSubset.STATEMENTS, recipe=recipe, tags=tags, notes=notes)


def _proofs_source() -> RlDataSource[CurationRecipe]:
    recipe = CurationRecipe(
        name="lean-nemotron-math-proofs-v4-proofs",
        version=VERSION,
        source=HfSource(REPO, REVISION, (PROOFS_FILE,), SourceFormat.GENERATED, read=read_proof_rows),
        convert=convert_proof,
        intended_use=IntendedUse.TRAIN,
        controls=PROOF_CONTROLS,
        grader=LEAN_KERNEL_GRADER_IMAGE,
    )
    notes = (
        "The proofs subset of robertboy18/Nemotron-Math-Proofs-Lean-v4.34.1: 421,675 verified "
        "Lean v4.34.1 proofs over 121,586 statements, each checked by compilation, type check "
        "against its statement and standard axioms. One verified proof is retained per theorem "
        "name (the pinned rows are ordered and the first proof of a repeated statement is kept) "
        "so the RL task population is one task per theorem statement; the proof file is the "
        "golden control. Model-repaired rows are marked in verified_by and the original "
        "reasoning traces are not present in this dataset."
    )
    tags = ("rlvr", "sft", "single-turn", "lean", "theorem-proving", "license:cc-by-sa-4.0")
    return _build_source(NemotronSubset.PROOFS, recipe=recipe, tags=tags, notes=notes)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [_statements_source(), _proofs_source()]
