# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish a versioned seed pool and production queues for grader-proven sources."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from marin.rollouts.shards import HARNESS_CONVERSATIONAL
from marin.rollouts.task_modes import ModeBasis
from pydantic import TypeAdapter
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import Grader, NoGrader

from experiments.seed_rollouts.agentic.placement import placements
from experiments.seed_rollouts.agentic.teachers import teachers
from experiments.seed_rollouts.env_blueprints.pilot import grader_rows
from experiments.seed_rollouts.modes import SOURCE_MODES, environment_document

CONVERSATIONAL_SOURCE = "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1"
GRADERS = TypeAdapter(Grader)
FIRST_SHARD_SIZE = 1
SHARD_SIZE = 256
COPY_BLOCK = 16 << 20


def production_rows(
    pool_in: str,
    pool_out: str,
    sources: dict[str, str | None],
    held: frozenset[str],
    excluded: frozenset[str] = frozenset(),
    *,
    image_starters: frozenset[str] = frozenset(),
) -> tuple[str, dict[str, list[tuple[str, str]]]]:
    """Write the revised pool and collect only the selected sources' gradable task keys."""
    overlays = {source: grader_rows(path, source) for source, path in sources.items() if path}
    if image_starters - overlays.keys():
        raise ValueError("Image starters require an explicit binding overlay")
    environments = {source: environment_document(SOURCE_MODES[source]) for source in overlays}
    tasks: dict[str, list[tuple[str, str]]] = defaultdict(list)
    excluded_keys = pa.array(sorted(excluded), type=pa.string())
    with tempfile.TemporaryDirectory(prefix="seed-release-") as tmp:
        file = Path(tmp) / "pool.parquet"
        with StoragePath(pool_in).open("rb") as handle:
            parquet = pq.ParquetFile(handle)
            schema = parquet.schema_arrow
            with pq.ParquetWriter(file, schema, compression="zstd") as writer:
                for batch in parquet.iter_batches(batch_size=2048):
                    if excluded:
                        batch = batch.filter(pc.invert(pc.is_in(batch.column("POOL_TASK_KEY"), value_set=excluded_keys)))
                        if not batch.num_rows:
                            continue
                    if not set(batch.column("SOURCE").to_pylist()).intersection(sources.keys() | held):
                        writer.write_batch(batch)
                        continue
                    rows = batch.to_pylist()
                    for row in rows:
                        source, key = row["SOURCE"], row["POOL_TASK_KEY"]
                        if source in held:
                            row["MODE_BASIS"] = ModeBasis.BLUEPRINT_PROPOSED.value
                            continue
                        if source not in sources:
                            continue
                        if row["MODE_BASIS"] == ModeBasis.IMAGE_INPUT_CORDON.value:
                            if source not in image_starters:
                                raise ValueError(f"{source} is image-cordoned")
                            if key not in overlays[source]:
                                continue
                        if source in overlays:
                            entry = overlays[source].get(key)
                            if not entry or not entry["GRADER"]:
                                row["MODE_BASIS"] = ModeBasis.BLUEPRINT_PROPOSED.value
                                continue
                            environment = entry["ENVIRONMENT"] or json.dumps(environments[source])
                            if environment == "null":
                                raise ValueError(f"No environment for {key}")
                            row.update(
                                TASK=entry["TASK"] or row["TASK"],
                                GRADER=entry["GRADER"],
                                ENVIRONMENT=environment,
                                VERIFIER_RESOURCES=entry["VERIFIER_RESOURCES"],
                                OUTPUT_PATHS=entry["OUTPUT_PATHS"],
                                ANSWER_TYPE=entry["ANSWER_TYPE"],
                                task_spec=entry.get("task_spec"),
                            )
                            if "ENVIRONMENT_FILES" in entry:
                                row["ENVIRONMENT_FILES"] = entry["ENVIRONMENT_FILES"]
                        elif not row["task_spec"]:
                            raise ValueError(f"No canonical TaskSpec for {key}")
                        if isinstance(GRADERS.validate_json(row["GRADER"]), NoGrader):
                            raise ValueError(f"No runnable grader for {key}")
                        row.update(MODE="agentic", MODE_BASIS=ModeBasis.BLUEPRINT_READY.value)
                        tasks[source].append((row["TASK_ID"], key))
                    writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        if missing := set(sources) - tasks.keys():
            raise ValueError(f"No graded rows for {sorted(missing)}")
        with file.open("rb") as handle:
            revision = hashlib.file_digest(handle, "sha256").hexdigest()
        with file.open("rb") as handle, StoragePath(pool_out).open("wb") as output:
            shutil.copyfileobj(handle, output, length=COPY_BLOCK)
    return revision, tasks


def release_shards(
    tasks: dict[str, list[tuple[str, str]]], *, version: str, pool: str, revision: str
) -> list[dict[str, Any]]:
    """Queue a small first shard of each source on every active teacher."""
    identities = teachers()
    slots = placements()
    if not slots or slots.keys() - identities.keys():
        raise ValueError("Every active placement must have a teacher identity")
    shards = []
    for position, (source, pairs) in enumerate(sorted(tasks.items())):
        pairs.sort()
        slug = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")
        for teacher_index, (teacher, placement) in enumerate(slots.items()):
            offset = teacher_index % len(pairs)
            first = pairs[offset : offset + FIRST_SHARD_SIZE]
            remaining = pairs[:offset] + pairs[offset + len(first) :]
            chunks = [first]
            chunks.extend(remaining[index : index + SHARD_SIZE] for index in range(0, len(remaining), SHARD_SIZE))
            identity = identities[teacher]
            slot = placement.slots[0]
            for index, chunk in enumerate(chunks):
                ids, keys = zip(*chunk, strict=True)
                shards.append(
                    {
                        "shard_id": f"{version}-{slug}__{teacher}__{index:03d}",
                        "source": source,
                        "teacher": teacher,
                        "teacher_repo": identity.repo,
                        "teacher_revision": identity.revision,
                        "teacher_license": identity.license,
                        "region": slot.region,
                        "agentic": True,
                        "harness": HARNESS_CONVERSATIONAL if source == CONVERSATIONAL_SOURCE else "pi",
                        "atlas_source_id": None,
                        "license_lineage": None,
                        "pool": pool,
                        "pool_revision": revision,
                        "task_ids": ids,
                        "task_keys": keys,
                        "pass": 1,
                        "queue_position": position + index * len(tasks),
                        "sandbox_org": slot.org,
                        "runner_stream": slot.stream,
                    }
                )
    return shards


def drop_requeued_keys(shard: dict[str, Any], requeued: frozenset[str]) -> bool:
    """Remove superseded task keys and report whether the prior shard still has work."""
    if requeued.isdisjoint(shard["task_keys"]):
        return True
    retained = [
        (task_id, key) for task_id, key in zip(shard["task_ids"], shard["task_keys"], strict=True) if key not in requeued
    ]
    if not retained:
        return False
    task_ids, task_keys = zip(*retained, strict=True)
    shard["task_ids"] = list(task_ids)
    shard["task_keys"] = list(task_keys)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-in", required=True)
    parser.add_argument("--pool-out", required=True)
    parser.add_argument("--manifest-in", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--release-manifest", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--proven", action="append", required=True, metavar="SOURCE[=GRADER_PARQUET]")
    parser.add_argument("--hold", action="append", default=[], metavar="SOURCE")
    parser.add_argument("--extend", action="append", default=[], metavar="SOURCE", help="Queue newly bound keys only.")
    parser.add_argument(
        "--requeue-key", action="append", default=[], help="Replace an existing key in an extended source."
    )
    parser.add_argument("--exclude-keys", help="Parquet with unqueued POOL_TASK_KEY values to remove from the pool.")
    args = parser.parse_args()
    configure_coreweave_s3()
    destinations = (args.pool_out, args.manifest_out, args.release_manifest)
    if len(set(destinations)) != len(destinations) or set(destinations).intersection((args.pool_in, args.manifest_in)):
        raise ValueError("The release needs distinct versioned output paths")
    sources = {source: path or None for source, _, path in (arg.partition("=") for arg in args.proven)}
    held = frozenset(args.hold)
    if held.intersection(sources):
        raise ValueError("A source cannot be held and released together")
    extensions = frozenset(args.extend)
    if not extensions <= sources.keys():
        raise ValueError("Each extended source needs a proven binding")
    with StoragePath(args.manifest_in).open("rb") as handle:
        existing = pq.read_table(handle)
    prior_shards = existing.to_pylist()
    excluded: frozenset[str] = frozenset()
    if args.exclude_keys:
        with StoragePath(args.exclude_keys).open("rb") as handle:
            excluded = frozenset(pq.read_table(handle, columns=["POOL_TASK_KEY"])["POOL_TASK_KEY"].to_pylist())
        if queued := excluded.intersection(key for row in prior_shards for key in row["task_keys"]):
            raise ValueError(f"Cannot exclude queued task keys: {sorted(queued)}")
    revision, tasks = production_rows(args.pool_in, args.pool_out, sources, held, excluded)
    requeued = frozenset(args.requeue_key)
    matched_requeues: set[str] = set()
    for source in extensions:
        existing_keys: dict[str, set[str]] = defaultdict(set)
        for row in prior_shards:
            if row["source"] == source:
                existing_keys[row["teacher"]].update(row["task_keys"])
        agreed = set.intersection(*existing_keys.values()) if existing_keys else set()
        if set(existing_keys) != placements().keys() or any(keys != agreed for keys in existing_keys.values()):
            raise ValueError(f"Existing teacher queues disagree on the task keys for {source}")
        matched_requeues.update(key for _, key in tasks[source] if key in agreed and key in requeued)
        tasks[source] = [(task_id, key) for task_id, key in tasks[source] if key not in agreed or key in requeued]
        if not tasks[source]:
            raise ValueError(f"No newly bound tasks for {source}")
    if missing := requeued - matched_requeues:
        raise ValueError(f"Requeued keys must have an existing queue and a proven binding: {sorted(missing)}")
    new_shards = release_shards(tasks, version=args.version, pool=args.pool_out, revision=revision)
    replaced = (sources.keys() - extensions) | held
    kept = [row for row in prior_shards if row["source"] not in replaced and drop_requeued_keys(row, requeued)]
    for row in kept:
        row["queue_position"] += 1 + len(tasks)
    for path, rows in ((args.manifest_out, new_shards + kept), (args.release_manifest, new_shards)):
        with StoragePath(path).open("wb") as output:
            pq.write_table(pa.Table.from_pylist(rows, schema=existing.schema), output)
    print(json.dumps({"revision": revision, "tasks": {src: len(rows) for src, rows in tasks.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
