# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report what each held agentic source's pool rows actually carry: task text, grader and environment.

The environment blueprints bind a source's rows to a sandbox, and a row's grader has to be built from
the source's own reference data. This job reads the pool in region once and writes one JSON with, per
source, the row count, the distinct ``GRADER`` values it currently stores, how many rows already carry an
``ENVIRONMENT``, and a few task texts with their identifiers, so the grader design starts from the rows
instead of from a guess.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --no-wait \
      --cpu 8 --memory 32GB --disk 20GB -- \
      uv run --no-sync python experiments/seed_rollouts/env_blueprints/inventory.py
"""

import argparse
import json
import logging
from datetime import UTC, datetime
from typing import Any

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("blueprint-inventory")

POOL = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v3.parquet"
OUT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_blueprints/inventory.json"
SAMPLES = 3
TEXT_CHARS = 1500


def wanted_sources() -> list[str]:
    """The sources a blueprint is proposed for, which are the ones this job reports on."""
    from experiments.seed_rollouts.modes import SOURCE_MODES

    return sorted(source for source, decision in SOURCE_MODES.items() if decision.blueprint is not None)


def report(pool: str, sources: list[str]) -> dict[str, Any]:
    """One entry per source, with its rows' grader prose, environment and a few task texts."""
    wanted = set(sources)
    entries: dict[str, dict[str, Any]] = {
        source: {"rows": 0, "graders": {}, "with_environment": 0, "with_response": 0, "samples": []}
        for source in sources
    }
    columns = ["SOURCE", "TASK_ID", "TASK", "GRADER", "ENVIRONMENT", "RESPONSE", "POOL_TASK_KEY"]
    with StoragePath(pool).open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(batch_size=16384, columns=columns):
            for row in batch.to_pylist():
                source = row["SOURCE"]
                if source not in wanted:
                    continue
                entry = entries[source]
                entry["rows"] += 1
                grader = (row["GRADER"] or "").strip()
                entry["graders"][grader] = entry["graders"].get(grader, 0) + 1
                entry["with_environment"] += int(bool((row["ENVIRONMENT"] or "").strip()))
                entry["with_response"] += int(bool((row["RESPONSE"] or "").strip()))
                if len(entry["samples"]) < SAMPLES:
                    entry["samples"].append(
                        {
                            "pool_task_key": row["POOL_TASK_KEY"],
                            "task_id": row["TASK_ID"],
                            "task": (row["TASK"] or "")[:TEXT_CHARS],
                        }
                    )
    for entry in entries.values():
        entry["graders"] = dict(sorted(entry["graders"].items(), key=lambda item: -item[1]))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--out", default=OUT)
    arguments = parser.parse_args()
    configure_coreweave_s3()
    sources = wanted_sources()
    logger.info("reporting on %d proposed sources", len(sources))
    entries = report(arguments.pool, sources)
    missing = [source for source, entry in entries.items() if not entry["rows"]]
    summary = {
        "pool": arguments.pool,
        "read_at": datetime.now(UTC).isoformat(),
        "sources": entries,
        "sources_without_rows": missing,
    }
    destination = StoragePath(arguments.out)
    destination.parent.mkdirs()
    destination.write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps({source: entry["rows"] for source, entry in entries.items()}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
