# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Goedel-Lean RL V2 proof revision and completion tasks.

Source transcripts contain model-generated proofs and compiler feedback.
The grader scores proofs by replaying them in the Lean kernel.
"""

import re
from dataclasses import dataclass

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_BUILD_PATH,
    LEAN_PROOF_FAMILY,
    proof_task,
    statement_contract,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, SourceFormat, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

GOEDEL_REVISION = "5c99dce377f387bd271d726f205e69380b792a9d"
GOEDEL_REPO = "Goedel-LM/RL_dataset_V2"
GOEDEL_FILES = (
    "data/train-00000-of-00003.parquet",
    "data/train-00001-of-00003.parquet",
    "data/train-00002-of-00003.parquet",
)


def convert_goedel(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    subset = data.get("subset", "")
    messages = data.get("messages", [])
    if subset not in ("lean4_revision", "lean4_completion"):
        return unsupported("unsupported_subset", f"Unknown subset: {subset}")

    first_user = next((m.get("content", "") for m in messages if m.get("role") == "user"), None)
    if not first_user:
        return unsupported("missing_user_message", "No user message in the transcript")

    marker = "```lean4\n"
    code_start = first_user.find(marker)
    if code_start < 0:
        return unsupported("missing_lean_block", "No ```lean4 fenced block in the user message")
    code_end = first_user.find("```", code_start + len(marker))
    if code_end < 0:
        return unsupported("unterminated_lean_block", "The ```lean4 block is not closed")
    lean_code = first_user[code_start + len(marker) : code_end].strip()

    lines = lean_code.split("\n")
    statement_start = next(
        (i for i, line in enumerate(lines) if line.strip().startswith("theorem") or line.strip().startswith("/--")),
        None,
    )
    if statement_start is None:
        return unsupported("no_theorem", "No theorem declaration found in the Lean code")
    prefix = "\n".join(lines[:statement_start]).strip()
    formal_statement = "\n".join(lines[statement_start:]).strip()

    name_match = re.search(r"(?:theorem|lemma)\s+(\S+)", formal_statement)
    if not name_match:
        return unsupported("no_theorem_name", "Cannot extract the theorem name from the formal statement")
    target = name_match.group(1).rstrip(":")

    contract = statement_contract(prefix, formal_statement, target)
    if isinstance(contract, ImportRejection):
        return contract

    informal = (first_user[:code_start] + first_user[code_end + len("```") :]).strip()
    if not informal:
        informal = "Prove the theorem in Lean 4."

    evidence = {"subset": subset, "source": "goedel-lean-rl-v2"}
    return proof_task(row, context, contract, informal, evidence)


@dataclass(frozen=True)
class GoedelSubset:
    name: str
    subset: str


def subset_selector(expected: str):
    return lambda data, context: data.get("subset") == expected


SUBSETS = (
    GoedelSubset("goedel_lean_revision", "lean4_revision"),
    GoedelSubset("goedel_lean_completion", "lean4_completion"),
)


def sources() -> list[RlDataSource]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.GOEDEL_LM,
                upstream_dataset="RL_dataset_V2",
                upstream_name=f"Goedel-LM/RL_dataset_V2 · {subset.subset}",
                build_path=LEAN_BUILD_PATH,
                task_format=TaskFormat.TASKCOMPENDIUM,
                subset=subset.subset,
                family=LEAN_PROOF_FAMILY,
                tags=("lean", "theorem-proving", "rl-training", "license:check-subset"),
                notes=(
                    "Lean 4 RL revision/completion data; the proofs are model-generated "
                    "attempts with compiler-error feedback. No verified golden oracle."
                ),
            ),
            config=CurationRecipe(
                name=subset.name,
                source=HfSource(
                    GOEDEL_REPO,
                    GOEDEL_REVISION,
                    GOEDEL_FILES,
                    SourceFormat.PARQUET,
                    select=subset_selector(subset.subset),
                ),
                convert=convert_goedel,
                version="4",
                intended_use=IntendedUse.TRAIN,
                grader=LEAN_KERNEL_GRADER_PACKAGES,
            ),
        )
        for subset in SUBSETS
    ]
