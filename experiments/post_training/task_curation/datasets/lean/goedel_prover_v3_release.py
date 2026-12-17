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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.grader import grader_config
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    ITERATIONS,
    RECIPE_VERSION,
    REPO,
    REVISION,
    convert_goedel_prover_v3,
    input_sha256,
    source_file,
)
from experiments.post_training.task_curation.datasets.lean.lean_grade import Contract

COHORT_REPO = "open-athena/goedel-prover-v3-train-iter12-wholefile-20261217-v1"
COHORT_REVISION = "34f5a366b19f84ccd2f0b25374b5a35bdb5e5197"
COHORT_ROWS = 1229
COHORT_SHA256 = "ffa14536ddf33a9bb0e21936e81bc9051975ed210b20efe669c94cba596342eb"

SOURCE_SHA256 = tuple(input_sha256().items())
"""The pinned upstream files' sha256, as ``goedel_prover_v3_overlap.json`` records them."""
IMPORTER_REVISION = RECIPE_VERSION
"""The converter recipe version this cohort records as its importer revision."""
LEAN_GRADER_IMAGE = (
    "ghcr.io/marin-community/rollout-images@sha256:f6a9282ebf0b853e36a2509cc338126a6a8f843e8101eab28c4169033ff9badb"
)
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
"""Rows of the upstream parquet read at once: a row holds a whole agent trajectory."""


def conversion_context() -> ConversionContext:
    """The context whose grader environment the frozen tasks carry."""
    return ConversionContext(
        {},
        EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=LEAN_GRADER_IMAGE),
    )


def contract_of(task: TaskSpec) -> Contract:
    """The frozen contract the task's grader replays."""
    return Contract.from_config(grader_config(task))


def raw_row(iteration: str, index: int, data: dict) -> RawRow:
    source = Source(
        dataset=REPO,
        revision=REVISION,
        row=f"{source_file(iteration)}:{index}",
        importer_revision=IMPORTER_REVISION,
    )
    return RawRow(f"goedel-{iteration}-{index}", source, data)


@dataclass(frozen=True)
class CohortRow:
    """One row of the published cohort."""

    id: str
    path: str
    task_spec: str
    task_sha256: str
    runtime: str = "{}"


def cohort_rows(
    iteration: str,
    records: Iterable[tuple[int, dict]],
    context: ConversionContext,
    convert: Callable[[RawRow, ConversionContext], TaskSpec | ImportRejection] = convert_goedel_prover_v3,
) -> list[CohortRow]:
    """One release row per distinct frozen contract of ``iteration``, in upstream order.

    A row whose initial segment another row already froze under the same contract adds nothing:
    both would ask for the same proof under the same grader. Rows the converter rejects stay out.
    """
    seen: set[tuple[str, str, str]] = set()
    rows: list[CohortRow] = []
    for index, data in records:
        if data.get("segment") != 0:
            continue
        converted = convert(raw_row(iteration, index, data), context)
        if isinstance(converted, ImportRejection):
            continue
        contract = contract_of(converted)
        key = (contract.prefix, contract.statement, contract.target)
        if key in seen:
            continue
        seen.add(key)
        spec = converted.model_dump_json()
        rows.append(CohortRow(converted.id, converted.id, spec, hashlib.sha256(spec.encode()).hexdigest()))
    return rows


def records(path: Path) -> Iterable[tuple[int, dict]]:
    """Every row of an upstream parquet file, with its position in the file."""
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=ROW_BATCH):
        for data in batch.to_pylist():
            yield index, data
            index += 1


def cohort_rows_for(
    sources: Mapping[str, Path],
    convert: Callable[[RawRow, ConversionContext], TaskSpec | ImportRejection] = convert_goedel_prover_v3,
) -> list[CohortRow]:
    """The cohort's rows for ``sources``, which map each split's relative path to a local copy of it.

    A file whose bytes are not the pinned ones fails here: the cohort is only reproducible from
    those exact rows.
    """
    pins = dict(SOURCE_SHA256)
    if set(sources) != set(pins):
        raise ValueError(f"Expected the pinned upstream files, got {sorted(sources)}")
    for name, path in sources.items():
        if file_sha256(StoragePath(str(path))) != pins[name]:
            raise ValueError(f"{name} differs from the pinned upstream file")
    context = conversion_context()
    rows = [
        row
        for iteration in ITERATIONS
        for row in cohort_rows(iteration, records(sources[source_file(iteration)]), context, convert)
    ]
    if len({row.id for row in rows}) != len(rows):
        raise ValueError("The cohort repeats a task ID")
    return rows


def build(
    sources: Mapping[str, Path],
    destination: Path,
    convert: Callable[[RawRow, ConversionContext], TaskSpec | ImportRejection] = convert_goedel_prover_v3,
) -> int:
    """Write the cohort for the pinned ``sources`` to ``destination`` and return its row count.

    The written file must be the published release: its sha256 and row count are checked here, so
    drifting inputs, converter or column layout fail in this call.
    """
    rows = cohort_rows_for(sources, convert)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([asdict(row) for row in rows], schema=COHORT_SCHEMA), destination)
    verify_pin(destination)
    return len(rows)


def verify_pin(destination: Path) -> None:
    """Fail unless ``destination`` is the published cohort."""
    if file_sha256(StoragePath(str(destination))) != COHORT_SHA256:
        raise ValueError(f"The rebuilt cohort does not reproduce the published release: {COHORT_SHA256}")
    rows = pq.read_table(destination).num_rows
    if rows != COHORT_ROWS:
        raise ValueError(f"The rebuilt cohort has {rows} rows, expected {COHORT_ROWS}")
