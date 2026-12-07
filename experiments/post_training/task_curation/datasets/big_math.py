# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert Big-Math's verified closed-form problems with verifyit's in-process math comparator."""

import re

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import math_answer_task, source_defect, unsupported
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    IntendedUse,
    NormalizationChange,
    NormalizedTask,
    RawRow,
)

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

REPO = "SynthLabsAI/Big-Math-RL-Verified"
REVISION = "c75d2f117cddfecb6bd08756e61e508e59732b21"
SOURCE_ID = "SynthLabs:Big-Math-RL-Verified"
NATIVE_FIELDS = frozenset({"problem", "answer", "source", "domain", "llama8b_solve_rate"})
CARD_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/README.md"
PROOF_DEMAND = re.compile(r"\b(?:prove|show)\s+that\b", re.IGNORECASE)
QED_MARKER = re.compile(r"\\(?:square|blacksquare)|\bqed\b", re.IGNORECASE)

CONTROLS = Controls(golden=reference_reply)


def convert_problem(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Grade the verified closed-form answer in process, dropping rows no comparator can carry."""
    native = dict(row.data)
    if (
        set(native) != NATIVE_FIELDS
        or not isinstance(native["problem"], str)
        or not native["problem"].strip()
        or not isinstance(native["answer"], str)
        or not native["answer"].strip()
        or not isinstance(native["source"], str)
        or not isinstance(native["domain"], list)
        or not all(isinstance(item, str) for item in native["domain"])
        or not isinstance(native["llama8b_solve_rate"], float)
    ):
        return source_defect(
            "incomplete_big_math_contract", "Expected the five original fields with a nonempty problem and answer"
        )
    problem, answer = native["problem"].strip(), native["answer"].strip()
    if PROOF_DEMAND.search(problem) or QED_MARKER.search(answer):
        return unsupported(
            "unsupported_proof_contract", "A proof response cannot be compared with one closed-form reference answer"
        )
    task = math_answer_task(
        row,
        prompt=problem,
        answer=answer,
        evidence={
            "source_id": SOURCE_ID,
            "native_source": native["source"],
            "domain": native["domain"],
            "llama8b_solve_rate": native["llama8b_solve_rate"],
        },
    )
    if isinstance(task, ImportRejection):
        return task
    task = task.model_copy(
        update={
            "tags": ("train", "math", "big-math"),
            "labels": {
                "source_id": SOURCE_ID,
                "native_source": native["source"],
                "domain": ",".join(native["domain"]),
            },
        }
    )
    change = NormalizationChange(
        field="context.events",
        reason=(
            f"Carry only the problem into the context; the dataset's llama8b_solve_rate difficulty column is "
            f"retained as verifier evidence and never shown to the policy. Source card: {CARD_URL}"
        ),
        original="The native row carries the problem alongside its verified answer and difficulty metadata.",
        replacement=(
            "The task context carries the verbatim problem as the sole user message; the answer stays bound "
            "as the comparator's expected answer and the difficulty metadata stays in verifier evidence."
        ),
    )
    return NormalizedTask(task, (change,))


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                origin=SourceOrigin.SYNTHLABS,
                upstream_dataset="Big-Math-RL-Verified",
                upstream_name="SynthLabsAI/Big-Math-RL-Verified",
                build_path="Big-Math intake",
                family="math-answer",
                data_restriction=DataRestriction.OPEN,
                tags=("rlvr", "single-turn"),
                notes=(
                    "Verified closed-form problems, graded in process by verifyit's math comparator against the "
                    "dataset's own answer. Proof requests and references the comparator cannot parse are dropped "
                    "at conversion rather than graded permissively. The llama8b_solve_rate difficulty column stays "
                    "in verifier evidence and never enters the policy context."
                ),
            ),
            config=CurationRecipe(
                name="big-math-mathspec",
                source=HfSource(REPO, REVISION, ("data/train-00000-of-00001.parquet",), SourceFormat.PARQUET),
                convert=convert_problem,
                version="1",
                intended_use=IntendedUse.TRAIN,
                controls=CONTROLS,
            ),
            pipeline=process_rows,
        )
    ]
