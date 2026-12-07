# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The RenaissanceLabsEU/math intake binding for the maintained ingest flow.

The recipe's population select keeps the eight proving environments' ``train``
``prove`` rows; the converter replays the family's own contract and conversion,
reading the in-region measurement's two census documents through the derived
registry — the passing human proofs and the fixed replies' outcomes — and each
row's ``Solution.lean`` from a pinned restricted snapshot of the repository, so
every task carries a working golden control and no task a fixed reply proves.
Every exclusion is a typed population defect with its verbatim reason — an
unproved helper, a trivially proved statement or a non-compiling human proof is
a measured population exclusion, not a converter failure.
"""

import json
import re
import tempfile
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

from finestore.rl.curation import TaskFormat
from huggingface_hub import snapshot_download
from taskcompendium.convert.answers import EVIDENCE_PATH, source_defect
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportFailureKind, ImportRejection, NormalizedTask, RawRow, Reply
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.lean import renaissance
from experiments.post_training.task_curation.datasets.lean.lean_grade import without_comments
from experiments.post_training.task_curation.datasets.lean.proofs import LEAN_GRADER_MEMORY_MB, proof_task
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding
from experiments.post_training.task_curation.reference_data import load_referenced_document

DERIVED_INDEX = Path(__file__).resolve().parents[1] / "derived" / "index.json"
"""The derived-data registry's committed index: the census documents' pins."""

TRAIN_ROW_ID = re.compile(r"-t\d{4}$")
"""A train row's id tail at the pinned revision: eval rows end ``-e####`` instead."""

RENAISSANCE_PROOFS = "lean/renaissance_proofs.json"
RENAISSANCE_REPLIES = "lean/renaissance_replies.json"


@cache
def proofs_document() -> dict:
    """The derived ``renaissance_proofs.json``: its provenance and the passing proof keys.

    ``check_statements.py renaissance --write-proofs`` published it to the referenced
    derived-data registry at the in-region measurement's revision.
    """
    return load_referenced_document(DERIVED_INDEX, RENAISSANCE_PROOFS)


@cache
def replies_document() -> dict:
    """The derived ``renaissance_replies.json``: the same check's fixed-reply outcomes."""
    return load_referenced_document(DERIVED_INDEX, RENAISSANCE_REPLIES)


@cache
def row_outcomes() -> dict[str, frozenset[str]]:
    """The census outcomes keyed by row id, refusing documents from different checks."""
    proofs_checked = proofs_document()["checked"]
    replies_checked = replies_document()["checked"]
    if {key: replies_checked[key] for key in proofs_checked} != proofs_checked:
        raise ValueError("renaissance_proofs.json and renaissance_replies.json come from different checks")
    return {
        "passing": frozenset(proofs_document().get("passing", ())),
        "fixed_reply_proved": frozenset(replies_document()["fixed_reply"].get("proved", ())),
    }


@cache
def solutions_directory() -> Path:
    """The prove rows' ``Solution.lean`` files, staged once at the pinned repository revision.

    The repository is HF-only and holds ~9,800 files, but the golden control needs only the
    population's solution files, so the snapshot is restricted exactly as the in-region
    measurement restricted it: the eight ``train`` splits first, then each prove row's
    ``solution/Solution.lean`` named by those splits. The restricted snapshot is the
    whole-repo snapshot's equal: only these files reach the conversion.
    """
    root = Path(tempfile.mkdtemp(prefix="renaissance-ingest-solutions-"))
    for patterns in (
        ["data/*/train.jsonl"],
        None,  # resolved to the solution paths after the splits are read
    ):
        if patterns is not None:
            snapshot_download(
                repo_id=renaissance.RENAISSANCE_REPOSITORY,
                repo_type="dataset",
                revision=renaissance.RENAISSANCE_REVISION,
                local_dir=root,
                allow_patterns=patterns,
            )
            continue
        solution_paths = []
        for environment in renaissance.RENAISSANCE_ENVIRONMENTS:
            for line in (root / "data" / environment / "train.jsonl").read_text().splitlines():
                if line.strip() and (row := json.loads(line)).get("kind") == "prove":
                    solution_paths.append(f"{row['path']}/solution/Solution.lean")
        snapshot_download(
            repo_id=renaissance.RENAISSANCE_REPOSITORY,
            repo_type="dataset",
            revision=renaissance.RENAISSANCE_REVISION,
            local_dir=root,
            allow_patterns=solution_paths,
        )
    return root


def solution_for(row: Mapping[str, Any]) -> str:
    """One row's ``Solution.lean`` text, read from the staged restricted snapshot."""
    return (solutions_directory() / row["path"] / "solution" / "Solution.lean").read_text()


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """One staged row through the family's own contract and conversion."""
    contract = renaissance.row_contract(row.data)
    if isinstance(contract, ImportRejection):
        return ImportRejection(kind=ImportFailureKind.SOURCE_DEFECT, reason=contract.reason, detail=contract.detail)
    task_id = row.data["id"]
    outcomes = row_outcomes()
    if task_id not in outcomes["passing"]:
        return source_defect("proof_does_not_compile", "The human proof does not compile with the grader's toolchain")
    if task_id in outcomes["fixed_reply_proved"]:
        return source_defect(
            "trivial_tactic", "A fixed tactic combination proves the statement, so the task measures nothing"
        )
    evidence = {
        key: row.data[key] for key in ("id", "env", "family", "msc", "difficulty", "seed", "path") if key in row.data
    }
    task = proof_task(row, context, contract, row.data["instruction"], {**evidence, "solution": solution_for(row.data)})
    return NormalizedTask(task, ())


def human_proof(task: TaskSpec) -> Reply:
    """The row's own ``Solution.lean``, which the measurement verified compiles without ``sorry``."""
    resource = next(resource for resource in task.resources.verifier if resource.path == EVIDENCE_PATH)
    solution = without_comments(json.loads(resource_bytes(resource))["solution"]).strip()
    return answer_reply(task, f"```lean4\n{solution}\n```")


def _select(row: Mapping[str, Any], _context: ConversionContext) -> bool:
    """Keep the train split's proving rows: the eight environments' ``prove`` tasks.

    The staged payload carries no split field — upstream encodes the split in the row
    id, which ends ``-t####`` on every train row and ``-e####`` on every eval row at
    the pinned revision (verified exhaustively: 756 train ids all ``-t####``, 216 eval
    ids all ``-e####``, no overlap). The eight environments' ``train.jsonl`` files are
    the population the census measured, and every train ``prove`` row is one of theirs.
    """
    return row.get("kind") == "prove" and TRAIN_ROW_ID.search(str(row.get("id", ""))) is not None


RENAISSANCE_CONTROLS = Controls(golden=human_proof, memory_mb=LEAN_GRADER_MEMORY_MB)

INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.JSONL,
    task_format=TaskFormat.TASKSPEC,
    grader=renaissance.LEAN_V4291_GRADER_IMAGE,
    controls=RENAISSANCE_CONTROLS,
    select=_select,
)
