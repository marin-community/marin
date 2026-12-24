# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish a small pilot of one source's rows under a blueprint, so its environment is proven before dispatch.

A held source has no shards yet: its rows carry no environment, and the shard manifest holds its
(task, teacher) pairs until one exists. This takes the first few of its rows, writes them into a pilot
pool revision that carries the blueprint's ``ENVIRONMENT`` and the source's serialized ``GRADER`` (and
the task text it should have when the pool's text embeds its own reference), and publishes a one-shard
manifest a runner works through exactly as it works through a dispatched shard. The corpus, archive,
ledger and rollout parquet it writes are the ordinary ones, so a passing pilot is the standard-path
proof a full dispatch would produce.

    uv run --no-sync python experiments/seed_rollouts/env_blueprints/pilot.py \
      --source sagawa/ZINC-canonicalized --tasks 6 --teacher deepseek-v4.1-flash-1214 \
      --out s3://.../env_blueprints/pilots/zinc/manifest.parquet
"""

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from marin.rollouts.task_modes import ModeBasis
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.agentic.teachers import teachers
from experiments.seed_rollouts.modes import BLUEPRINTS, SOURCE_MODES, environment_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("blueprint-pilot")

POOL = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v3.parquet"
GRADERS = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_blueprints/graders.parquet"
ADDED = (
    ("MODE", pa.string()),
    ("MODE_BASIS", pa.string()),
    ("BENCHMARK", pa.string()),
    ("VERIFIER_RESOURCES", pa.string()),
    ("OUTPUT_PATHS", pa.string()),
    ("ANSWER_TYPE", pa.string()),
)


def grader_rows(path: str, source: str) -> dict[str, dict[str, Any]]:
    """The source's serialized graders, keyed by pool task key."""
    with StoragePath(path).open("rb") as stream:
        rows = pq.read_table(stream, filters=[("SOURCE", "=", source)]).to_pylist()
    return {row["POOL_TASK_KEY"]: row for row in rows}


def pool_rows(pool: str, source: str, keys: frozenset[str]) -> list[dict[str, Any]]:
    """The pool rows of the pilot's tasks, in pool order."""
    with StoragePath(pool).open("rb") as stream:
        table = pq.read_table(stream, filters=[("SOURCE", "=", source), ("POOL_TASK_KEY", "in", list(keys))])
    return table.to_pylist()


def write_pool(path: str, rows: list[dict[str, Any]], schema: pa.Schema) -> str:
    """Write the pilot pool revision and return its content hash, which is its revision name."""
    extended = pa.schema([*schema, *[pa.field(name, kind) for name, kind in ADDED if name not in schema.names]])
    table = pa.Table.from_pylist(rows, schema=extended)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    payload = sink.getvalue().to_pybytes()
    destination = StoragePath(path)
    destination.parent.mkdirs()
    destination.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def bound_rows(pool: str, source: str, count: int) -> list[dict[str, Any]]:
    """Select tasks that already carry a canonical graded TaskSpec in the pool."""
    columns = ["POOL_TASK_KEY", "GRADER", "task_spec"]
    with StoragePath(pool).open("rb") as stream:
        table = pq.read_table(stream, filters=[("SOURCE", "=", source)], columns=columns)
    keys = sorted(row["POOL_TASK_KEY"] for row in table.to_pylist() if row["GRADER"] and row["task_spec"])[:count]
    return pool_rows(pool, source, frozenset(keys))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="The held source to pilot.")
    parser.add_argument("--tasks", type=int, default=6, help="Tasks in the pilot shard.")
    parser.add_argument("--teacher", required=True, help="Teacher label, as the runner names it.")
    parser.add_argument("--region", required=True, help="Cluster the pilot runs in.")
    parser.add_argument("--endpoint", required=True, help="Endpoint name serving the teacher there.")
    parser.add_argument("--stream", type=int, default=0, help="The runner stream the shard is dealt to.")
    parser.add_argument("--org", default="rl", help="Daytona account the sandboxes are created in.")
    parser.add_argument("--harness", default="pi", help="Agent harness the pilot shard runs.")
    parser.add_argument("--out", required=True, help="Where to publish the pilot manifest.")
    parser.add_argument("--graders", default=GRADERS)
    parser.add_argument("--exclude-graders", help="Skip keys graded in an earlier source binding.")
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--bound", action="store_true", help="Use the pool's existing canonical TaskSpecs.")
    arguments = parser.parse_args()
    configure_coreweave_s3()

    with StoragePath(arguments.pool).open("rb") as stream:
        schema = pq.read_schema(stream)
    if arguments.bound:
        blueprint_key = "bound"
        patched = bound_rows(arguments.pool, arguments.source, arguments.tasks)
    else:
        previous = grader_rows(arguments.exclude_graders, arguments.source) if arguments.exclude_graders else {}
        excluded = frozenset(key for key, row in previous.items() if row["GRADER"])
        blueprint_key, patched = blueprint_rows(
            arguments.pool, arguments.source, arguments.graders, arguments.tasks, excluded
        )
    if len(patched) != arguments.tasks:
        raise ValueError(f"expected {arguments.tasks} proof tasks for {arguments.source}, got {len(patched)}")
    patched.sort(key=lambda row: row["POOL_TASK_KEY"])
    destination = StoragePath(arguments.out)
    pool_path = f"{destination.parent}/pool.parquet"
    revision = write_pool(pool_path, patched, schema)

    identity = teachers()[arguments.teacher]
    shard = {
        "shard_id": f"pilot-{arguments.source.lower().replace('/', '_').replace(':', '_')}-{blueprint_key}",
        "source": arguments.source,
        "teacher": arguments.teacher,
        "teacher_repo": identity.repo,
        "teacher_revision": identity.revision,
        "teacher_license": identity.license,
        "region": arguments.region,
        "agentic": True,
        "harness": arguments.harness,
        "runner": "shard",
        "task_ids": [row["TASK_ID"] for row in patched],
        "task_keys": [row["POOL_TASK_KEY"] for row in patched],
        "atlas_source_id": None,
        "license_lineage": None,
        "sandbox_org": arguments.org,
        "runner_stream": arguments.stream,
        "pass": 1,
        "queue_position": 1,
        "pool": pool_path,
        "pool_revision": revision,
        "endpoint": arguments.endpoint,
    }
    table = pa.Table.from_pylist([shard])
    with destination.open("wb") as handle:
        pq.write_table(table, handle)
    print(
        json.dumps(
            {
                "source": arguments.source,
                "blueprint": blueprint_key,
                "pool": pool_path,
                "pool_revision": revision,
                "manifest": arguments.out,
                "tasks": len(patched),
                "piloted_at": datetime.now(UTC).isoformat(),
            },
            indent=1,
            sort_keys=True,
        )
    )


def blueprint_rows(
    pool: str, source: str, graders: str, count: int, excluded: frozenset[str]
) -> tuple[str, list[dict[str, Any]]]:
    decision = SOURCE_MODES[source]
    document = environment_document(decision)
    if document is None:
        raise ValueError(f"{source} binds no blueprint")
    blueprint = BLUEPRINTS[decision.blueprint]
    graded = {key: row for key, row in grader_rows(graders, source).items() if row["GRADER"]}
    keys = frozenset(sorted(graded.keys() - excluded)[:count])
    patched = []
    for row in pool_rows(pool, source, keys):
        entry = graded[row["POOL_TASK_KEY"]]
        patched.append(
            {
                **row,
                "ENVIRONMENT": entry["ENVIRONMENT"] or json.dumps(document, sort_keys=True),
                "GRADER": entry["GRADER"],
                "TASK": entry["TASK"] or row["TASK"],
                "MODE": decision.mode.value,
                "MODE_BASIS": ModeBasis.BLUEPRINT_READY.value,
                "BENCHMARK": None,
                "VERIFIER_RESOURCES": entry.get("VERIFIER_RESOURCES"),
                "OUTPUT_PATHS": entry.get("OUTPUT_PATHS"),
                "ANSWER_TYPE": entry.get("ANSWER_TYPE"),
                "task_spec": None,
            }
        )
    return blueprint.key, patched


if __name__ == "__main__":
    main()
