# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Remove ruled rows while preserving every retained TaskSpec and runtime value."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import ActorCensusInput, RuledTaskExclusion
from taskcompendium.identity import task_spec_sha256
from taskcompendium.models import TaskSpec, format_conversation

from experiments.post_training.task_curation.ruled_subset_evidence import RetainedTaskIdentity


@dataclass(frozen=True)
class SubsetPopulation:
    original: tuple[RetainedTaskIdentity, ...]
    retained: tuple[RetainedTaskIdentity, ...]
    task_specs_sha256: str
    tasks_parquet_sha256: str


def row_identity(row: dict) -> RetainedTaskIdentity:
    encoded = row["task_spec"]
    serialized = hashlib.sha256(encoded.encode()).hexdigest()
    if serialized != row["task_sha256"]:
        raise ValueError("Stored TaskSpec differs from its serialized content hash")
    task = TaskSpec.model_validate_json(encoded)
    runtime = row.get("runtime")
    if runtime is not None and not isinstance(runtime, str):
        raise ValueError("Stored runtime must preserve its serialized JSON value")
    return RetainedTaskIdentity(
        task_id=task.id,
        serialized_task_sha256=serialized,
        task_sha256=task_spec_sha256(task),
        runtime_sha256=hashlib.sha256(json.dumps(runtime, ensure_ascii=False).encode()).hexdigest(),
        public_text_sha256=hashlib.sha256(format_conversation(task.context.events).encode()).hexdigest(),
    )


def write_ruled_subset(
    original: Path, output: Path, parent_input: ActorCensusInput, exclusions: tuple[RuledTaskExclusion, ...]
) -> SubsetPopulation:
    """Verify the parent census and write exactly its original rows minus the ruled IDs."""
    excluded = {row.task_id for row in exclusions}
    if not excluded or len(excluded) != len(exclusions):
        raise ValueError("A ruled subset needs distinct explicit exclusions")
    if output.exists():
        raise FileExistsError(f"Subset output already exists: {output}")
    old_digest, new_digest = hashlib.sha256(), hashlib.sha256()
    identities, retained, seen = [], [], set()
    with pq.ParquetFile(original) as source, pq.ParquetWriter(output, source.schema_arrow, compression="zstd") as writer:
        for batch in source.iter_batches(batch_size=16):
            rows = batch.to_pylist()
            kept = []
            for row in rows:
                identity = row_identity(row)
                if identity.task_id in seen:
                    raise ValueError("The parent cohort repeats a task ID")
                seen.add(identity.task_id)
                identities.append(identity)
                old_digest.update(row["task_spec"].encode())
                if identity.task_id not in excluded:
                    retained.append(identity)
                    kept.append(row)
                    new_digest.update(row["task_spec"].encode())
            if kept:
                writer.write_table(pa.Table.from_pylist(kept, schema=source.schema_arrow))
    if (len(identities), old_digest.hexdigest()) != (parent_input.measured_tasks, parent_input.task_specs_sha256):
        raise ValueError("The ruled subset input differs from its exact sealed parent census")
    if not excluded.issubset(seen) or not retained:
        raise ValueError("The ruled subset removes unknown tasks or the entire cohort")
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return SubsetPopulation(tuple(identities), tuple(retained), new_digest.hexdigest(), digest.hexdigest())
