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
from marin.rollouts.shard_sizing import chunk_task_pairs
from marin.rollouts.shards import HARNESS_CONVERSATIONAL
from marin.rollouts.task_modes import ModeBasis
from pydantic import TypeAdapter
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import Grader, NoGrader

from experiments.seed_rollouts.agentic.placement import Slot, placements, verified_vision_slots
from experiments.seed_rollouts.agentic.teachers import teachers
from experiments.seed_rollouts.modes import SOURCE_MODES, VISION_SOURCES, environment_document

CONVERSATIONAL_SOURCE = "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1"
GRADERS = TypeAdapter(Grader)
COPY_BLOCK = 16 << 20


def grader_rows(path: str, source: str) -> dict[str, dict[str, Any]]:
    """Read the source's grader overlays by pool task key."""
    with StoragePath(path).open("rb") as stream:
        rows = pq.read_table(stream, filters=[("SOURCE", "=", source)]).to_pylist()
    return {row["POOL_TASK_KEY"]: row for row in rows}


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
                        if source in image_starters and key not in overlays[source]:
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
    tasks: dict[str, list[tuple[str, str]]],
    *,
    version: str,
    pool: str,
    revision: str,
    image_slots: dict[str, Slot] | None = None,
) -> list[dict[str, Any]]:
    """Queue a small first shard of each source on its applicable teachers."""
    identities = teachers()
    slots = {teacher: placement.slots[0] for teacher, placement in placements().items()}
    image_slots = image_slots or {}
    if not slots or (slots.keys() | image_slots.keys()) - identities.keys():
        raise ValueError("Every active placement must have a teacher identity")
    if VISION_SOURCES.intersection(tasks) and not image_slots:
        raise ValueError("Image sources require a verified vision route")
    shards = []
    for position, (source, pairs) in enumerate(sorted(tasks.items())):
        pairs.sort()
        slug = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")
        source_slots = image_slots if source in VISION_SOURCES else slots
        for teacher_index, (teacher, slot) in enumerate(source_slots.items()):
            offset = teacher_index % len(pairs)
            rotated = pairs[offset:] + pairs[:offset]
            chunks = chunk_task_pairs([task_id for task_id, _ in rotated], [task_key for _, task_key in rotated])
            identity = identities[teacher]
            for index, chunk in enumerate(chunks):
                ids, keys = chunk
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


def image_release_slots(receipt: dict) -> dict[str, Slot]:
    """Select one confirmed region per vision teacher, preferring its primary route."""
    primary = {teacher: placement.slots[0] for teacher, placement in placements().items()}
    selected: dict[str, Slot] = {}
    for teacher, slot in verified_vision_slots(receipt).values():
        if teacher not in selected or slot == primary[teacher]:
            selected[teacher] = slot
    return selected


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
    parser.add_argument("--vision-receipt", help="Verified production text and image probes for image source releases.")
    args = parser.parse_args()
    configure_coreweave_s3()
    destinations = (args.pool_out, args.manifest_out, args.release_manifest)
    if len(set(destinations)) != len(destinations) or set(destinations).intersection((args.pool_in, args.manifest_in)):
        raise ValueError("The release needs distinct versioned output paths")
    sources = {source: path or None for source, _, path in (arg.partition("=") for arg in args.proven)}
    image_slots = (
        image_release_slots(json.loads(StoragePath(args.vision_receipt).read_text())) if args.vision_receipt else {}
    )
    if VISION_SOURCES.intersection(sources) and not image_slots:
        raise ValueError("Image sources require a verified vision route")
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
        expected_teachers = image_slots.keys() if source in VISION_SOURCES else placements().keys()
        if set(existing_keys) != expected_teachers or any(keys != agreed for keys in existing_keys.values()):
            raise ValueError(f"Existing teacher queues disagree on the task keys for {source}")
        matched_requeues.update(key for _, key in tasks[source] if key in agreed and key in requeued)
        tasks[source] = [(task_id, key) for task_id, key in tasks[source] if key not in agreed or key in requeued]
        if not tasks[source]:
            raise ValueError(f"No newly bound tasks for {source}")
    if missing := requeued - matched_requeues:
        raise ValueError(f"Requeued keys must have an existing queue and a proven binding: {sorted(missing)}")
    new_shards = release_shards(
        tasks, version=args.version, pool=args.pool_out, revision=revision, image_slots=image_slots
    )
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
