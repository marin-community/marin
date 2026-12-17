# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the Goedel-Prover-V3 cohort frozen from whole-file ``Main.lean`` reads, and verify its pin.

The converter (``goedel_prover_v3.py``) freezes each task's contract from the first pre-edit
read of ``Main.lean`` that shows the whole file, so this cohort holds the tasks the pinned
upstream rows support: one task per distinct frozen contract in each split, in upstream order.
The published cohort is
``open-athena/goedel-prover-v3-train-iter12-wholefile-20261217-v1``; rebuilding it from the pinned
rows must reproduce the published bytes, so a converter or input drift fails here instead of
silently publishing a different release.

The grader is the pinned rollout image (Lean 4.34.1 + Mathlib v4.34.1) that the Lean kernel-replay
grader runs in; every reference in the cohort compiled in that image before publication.
"""

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source, TaskResource, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    REPO,
    REVISION,
    convert_goedel_prover_v3,
)

COHORT_REPO = "open-athena/goedel-prover-v3-train-iter12-wholefile-20261217-v1"
COHORT_REVISION = "34f5a366b19f84ccd2f0b25374b5a35bdb5e5197"
COHORT_ROWS = 1229
COHORT_SHA256 = "ffa14536ddf33a9bb0e21936e81bc9051975ed210b20efe669c94cba596342eb"

SOURCE_SHA256 = {
    "iter1/train.parquet": "2b9a3280c5fdc95a6c6fe5a8a0bf475f149f479c82fd157f7ce14bafe7e4a16d",
    "iter2/train.parquet": "94428e3cfd49a97f81c8dd8d6c565d038ae3cb1aa5d6742bf7ed7ef2adab4e2c",
}
"""The pinned upstream files, as ``goedel_prover_v3_overlap.json`` records them."""
ITERATIONS = ("iter1", "iter2")
IMPORTER_REVISION = "3"
"""The converter version that reads only whole-file ``Main.lean`` views."""
LEAN_GRADER_IMAGE = "ghcr.io/marin-community/rollout-images@sha256:f6a9282ebf0b853e36a2509cc338126a6a8f843e8101eab28c4169033ff9badb"
"""The rollout image the cohort's grader runs in: Lean 4.34.1 + Mathlib v4.34.1."""
COHORT_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("path", pa.string()),
        ("task_spec", pa.string()),
        ("task_sha256", pa.string()),
        ("runtime", pa.string()),
    ]
)
ROW_BATCH = 8
"""Rows converted at once: an upstream row holds a whole agent trajectory."""


def conversion_context() -> ConversionContext:
    """The context whose grader environment the frozen tasks carry."""
    return ConversionContext(
        {},
        EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=LEAN_GRADER_IMAGE),
    )


def contract_of(task: TaskSpec) -> dict:
    """The frozen ``prefix``/``statement``/``target`` the task's grader replays."""
    for resource in task.resources.verifier:
        parsed = TaskResource.model_validate(resource)
        if parsed.path == "config.json":
            return json.loads(resource_bytes(parsed).decode())
    raise ValueError(f"{task.id} ships no frozen contract")


def task_id(iteration: str, index: int) -> str:
    """The task ID of an upstream row: its split and its position in the split's file."""
    return f"goedel-{iteration}-{index}"


def raw_row(iteration: str, index: int, data: dict) -> RawRow:
    locator = f"{iteration}/train.parquet:{index}"
    source = Source(dataset=REPO, revision=REVISION, row=locator, importer_revision=IMPORTER_REVISION)
    return RawRow(task_id(iteration, index), source, data)


def cohort_rows(
    iteration: str,
    records: Iterable[tuple[int, dict]],
    context: ConversionContext,
    convert: Callable[[RawRow, ConversionContext], TaskSpec | ImportRejection] = convert_goedel_prover_v3,
) -> list[dict]:
    """One release row per distinct frozen contract of ``iteration``, in upstream order.

    A row whose initial segment another row already froze under the same contract adds nothing:
    both would ask for the same proof under the same grader. Rows the converter rejects stay out.
    """
    seen: set[str] = set()
    rows: list[dict] = []
    for index, data in records:
        if data.get("segment") != 0:
            continue
        converted = convert(raw_row(iteration, index, data), context)
        if isinstance(converted, ImportRejection):
            continue
        contract = contract_of(converted)
        key = json.dumps([contract["prefix"], contract["statement"], contract["target"]])
        if key in seen:
            continue
        seen.add(key)
        spec = converted.model_dump_json()
        rows.append(
            {
                "id": converted.id,
                "path": converted.id,
                "task_spec": spec,
                "task_sha256": hashlib.sha256(spec.encode()).hexdigest(),
                "runtime": "{}",
            }
        )
    return rows


def records(path: Path) -> Iterable[tuple[int, dict]]:
    """Every row of an upstream parquet file, with its position in the file."""
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=ROW_BATCH):
        for data in batch.to_pylist():
            yield index, data
            index += 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(
    sources: Mapping[str, Path],
    destination: Path,
    convert: Callable[[RawRow, ConversionContext], TaskSpec | ImportRejection] = convert_goedel_prover_v3,
) -> int:
    """Write the cohort for the pinned ``sources`` to ``destination`` and return its row count.

    ``sources`` maps each split's relative path to a local copy of it. A file that is not the
    pinned byte sequence fails here: the cohort is only reproducible from those exact rows.
    """
    for name, path in sources.items():
        if file_sha256(path) != SOURCE_SHA256[name]:
            raise ValueError(f"{name} differs from the pinned upstream file")
    context = conversion_context()
    rows = [
        row
        for iteration in ITERATIONS
        for row in cohort_rows(iteration, records(sources[f"{iteration}/train.parquet"]), context, convert)
    ]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The cohort repeats a task ID")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=COHORT_SCHEMA), destination)
    return len(rows)


def verify_pin(destination: Path) -> None:
    """Fail unless ``destination`` is the published cohort."""
    if file_sha256(destination) != COHORT_SHA256:
        raise ValueError(f"The rebuilt cohort does not reproduce the published release: {COHORT_SHA256}")
    rows = pq.read_table(destination).num_rows
    if rows != COHORT_ROWS:
        raise ValueError(f"The rebuilt cohort has {rows} rows, expected {COHORT_ROWS}")
