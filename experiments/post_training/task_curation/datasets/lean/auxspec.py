# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lean proofs of checker equivalence and implementation correctness for LeetCode problems.

AuXSpec-Proofs splits by problem family. Its training file includes some problems from the original
AuXSpec-Test benchmark, so keep the original source and family available for downstream filtering.
"""

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import nonempty_text, source_defect, source_evidence, unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_BUILD_PATH,
    LEAN_GRADER_MEMORY_MB,
    LEAN_GRADER_STORAGE_MB,
    LEAN_PROOF_FAMILY,
    proof_task,
    statement_contract,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

AUXSPEC_DATASET = "AuXSpec-Proofs"
AUXSPEC_REVISION = "6a8d894d2a36fa9a18c78fc6bf2e67e22d9aaee5"


def convert_auxspec(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Freeze the supplied theorem and retain the reference reply in verifier evidence."""
    data = row.data
    if data.get("split") != "train":
        return unsupported("unexpected_split", "Only AuXSpec-Proofs training rows are eligible")
    for key in ("task_id", "problem_statement", "lean_prefix", "lean_statement", "lean_target", "reference_proof"):
        if not nonempty_text(data.get(key)):
            return source_defect("missing_input", f"AuXSpec-Proofs requires {key}")
    contract = statement_contract(data["lean_prefix"], data["lean_statement"] + " by sorry", data["lean_target"])
    if isinstance(contract, ImportRejection):
        return contract
    evidence = {
        key: data[key] for key in ("task_id", "problem_id", "family_id", "difficulty", "known_issues", "reference_proof")
    }
    task = proof_task(row, context, contract, data["problem_statement"], evidence)
    labels = {
        "auxspec.kind": data["kind"],
        "auxspec.source": data["task_id"].split("/", 1)[0],
        "auxspec.family_id": data["family_id"],
    }
    if data["checker_simp_proves"] is not None:
        labels["auxspec.checker_simp"] = "proved" if data["checker_simp_proves"] else "not_proved"
    return task.model_copy(update={"labels": labels})


def reference_proof(task: TaskSpec) -> Reply:
    """The reference already includes a Lean code fence and may restate the entire file."""
    return answer_reply(task, source_evidence(task)["reference_proof"])


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.ETH_ALGOPT,
                upstream_dataset=AUXSPEC_DATASET,
                upstream_name=AUXSPEC_DATASET,
                build_path=LEAN_BUILD_PATH,
                family=LEAN_PROOF_FAMILY,
                tags=("lean", "code-verification", "theorem-proving", "single-turn", "license:apache-2.0"),
                notes="Lean proofs about LeetCode programs. The training split includes some AuXSpec-Test problems.",
            ),
            config=CurationRecipe(
                name="lean-auxspec-proofs",
                source=HfSource(
                    f"{SourceOrigin.ETH_ALGOPT}/{AUXSPEC_DATASET}",
                    AUXSPEC_REVISION,
                    ("data/train.parquet",),
                    SourceFormat.PARQUET,
                ),
                convert=convert_auxspec,
                version="1",
                intended_use=IntendedUse.TRAIN,
                controls=Controls(
                    golden=reference_proof, memory_mb=LEAN_GRADER_MEMORY_MB, storage_mb=LEAN_GRADER_STORAGE_MB
                ),
                grader=LEAN_KERNEL_GRADER_PACKAGES,
            ),
        )
    ]
