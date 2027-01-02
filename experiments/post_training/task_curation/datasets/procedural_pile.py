# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""reasoning-core/procedural-pile procedurally verified reasoning problems.

Procedural Pile holds 55 procedurally generated task families whose answers are computed by a
solver or checked by a verifier (24,558,225 train / 248,013 test rows across 99 train shards and
one test shard at the pinned revision). The card declares ``license: cc-by-4.0`` and the release's
``reasoning-core`` library is MIT-licensed.

This declaration ingests a sized deterministic subset per family rather than all 24.8M rows:
each row is kept when a SHA-256 of ``task`` and ``prompt`` is divisible by 250, which keeps about
1/250 of every family (roughly 98k tasks across all 55 families) and is stable across reruns.
Only the training shards are read.

Each task carries the release's own prompt as the solver message; the release's own
``reasoning_core.score_answer`` decides the reward in the grader sandbox (the library is pinned in
a dedicated grader environment). The row's canonical ``answer`` is the golden control.
"""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import grader_config
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ControlSubmission, ImportRejection, IntendedUse, RawRow
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HERE = Path(__file__).parent
DATASET = "procedural-pile"
REPO = "reasoning-core/procedural-pile"
REVISION = "0e3216537b0cb7df8709c6cae34bfceae6450068"
SOURCE_ID = source_identifier(SourceOrigin.REASONING_CORE, DATASET, None, None)
VERSION = "2027.01.01.1"
README_SHA256 = "ade1b738242a9e2296e5b9dcfd795c31a66cbb7eb3325eb2d7661c96f95a53d6"
README_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
RESOLVED_AT = "2027-01-01T15:30:00+00:00"
GRADE_SCRIPT = HERE / "procedural_pile_grade.py"
GRADER_TIMEOUT = 120.0
SAMPLE_MODULUS = 250
"""Deterministic 1-in-250 sample across every task family: roughly 98k of the 24.8M rows."""
TRAIN_SHARDS = 99
TRAIN_FILES = tuple(f"data/train-{index:05d}.parquet" for index in range(TRAIN_SHARDS))
REQUIRED_FIELDS = ("task", "prompt", "answer", "metadata", "mode")

PROCEDURAL_PILE_GRADER = Environment(requirements=("reasoning-core==0.5.1",), exclude_newer="2026-12-31")
"""The release's own scorer; the base grader packages are not needed by this one script."""

NOTES = (
    "TRAIN deterministic 1-in-250 hash subset of reasoning-core/procedural-pile @ 0e3216537b0c "
    "(99 train shards, all 55 task families; the 248,013-row test shard is not read), about 98k "
    "tasks in place of all 24.8M rows. Card declares cc-by-4.0. The "
    "row's own prompt is the solver message and the release's MIT-licensed reasoning_core.score_answer "
    "scores the reply against its canonical answer in the grader sandbox; the answer is the golden "
    "control."
)

RUBRIC = """
Preserve the release's own prompt and canonical answer; the prompt states the exact answer contract
for its task family. The metadata carries the structured problem and generator configuration.

Check that the prompt, answer and task family agree. Difficulty alone is not a quality defect.
"""


def license_receipt() -> LicenseReceipt:
    """The pinned card's CC BY 4.0 data license."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=README_URL,
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=["license: cc-by-4.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def selected(row: dict[str, Any], _context: ConversionContext) -> bool:
    """Keep a stable 1-in-250 hash subset of every task family."""
    task = str(row.get("task") or "")
    prompt = str(row.get("prompt") or "")
    digest = hashlib.sha256(f"{task}\0{prompt}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % SAMPLE_MODULUS == 0


def golden_source(task: TaskSpec) -> ControlSubmission | None:
    """The row's own canonical answer, which its own scorer reports as full credit."""
    answer = grader_config(task)["entry"].get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None
    return answer_reply(task, answer)


CONTROLS = Controls(golden=golden_source)


def read_procedural_pile(path: Any, context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Stream one archived train shard, yielding only rows in the deterministic sample."""
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                if selected(row, context):
                    yield row


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Bind the release prompt and entry to its shipped scorer."""
    data = dict(row.data)
    for field in REQUIRED_FIELDS:
        if not isinstance(data.get(field), str) or not str(data[field]).strip():
            return source_defect(f"missing_{field}", f"{field} must be a nonempty string")
    level = data.get("level")
    if not isinstance(level, int) or isinstance(level, bool):
        return source_defect("invalid_level", "level must be an integer")
    entry = {
        "task": str(data["task"]),
        "prompt": str(data["prompt"]),
        "answer": str(data["answer"]),
        "metadata": str(data["metadata"]),
        "level": level,
        "mode": str(data["mode"]),
    }
    package = script_package(
        grade_script(GRADE_SCRIPT),
        {"entry": entry},
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=entry["prompt"]),),
        package=package,
        evidence={"task": entry["task"], "level": level, "mode": entry["mode"]},
    )
    return task.model_copy(
        update={
            "tags": ("rlvr", "single-turn", "reasoning", "procedural"),
            "labels": {"source_id": SOURCE_ID, "task": entry["task"], "level": str(level)},
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.REASONING_CORE,
                upstream_dataset=DATASET,
                upstream_name=REPO,
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path=VERSION,
                family="procedural-reasoning",
                tags=("rlvr", "single-turn", "reasoning", "procedural", "license:cc-by-4.0"),
                license_receipt=license_receipt(),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="procedural-pile-answer-scorer",
                source=HfSource(REPO, REVISION, TRAIN_FILES, SourceFormat.GENERATED, select=selected, read=read_procedural_pile),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=CONTROLS,
                grader=PROCEDURAL_PILE_GRADER,
            ),
        )
    ]
