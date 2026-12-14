# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project pinned original Software Heritage carrier identities for all Hero clusters."""

import argparse
import json
import logging
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.partitioned_projection import write_partitioned_tables
from experiments.datakit.scripts.hero_row_locations.software_heritage.replay import (
    CARRIER_FIELDS,
    IDENTITY_COLUMNS,
    MAX_PLAN,
    PLAN_SCHEMA,
    RAW_PREFIX,
    SOURCES,
    carrier_history,
    read_projected,
    scan_identities,
)

SCHEMA = "hero-complete-software-heritage-carrier-projection-v1"
PARTITIONS = 256
MAX_PART_BYTES = 256 * MIB
logger = logging.getLogger(__name__)


def validate_reference(plan: dict, tasks: int) -> None:
    """Validate the source-independent inputs from a previous verified replay."""
    files = plan["provider_files"]
    source = plan["source"]
    source_prefix = RAW_PREFIX + source.replace("_", "-").replace("/", "-") + "/"
    require(
        plan["schema"] == PLAN_SCHEMA
        and source in SOURCES
        and 0 < tasks <= len(files)
        and len({entry["path"] for entry in files}) == len(files)
        and [entry["rows"] for entry in files] == plan["carrier_row_counts"]
        and all(entry["path"].startswith(source_prefix) and entry["rows"] > 0 for entry in files),
        "Invalid archived original carrier scope",
    )


def project_task(plan: dict, reference_sha: str, root: str, rank: int, tasks: int, work: Path) -> dict:
    """Project the full physical identity columns of every assigned carrier file."""
    validate_reference(plan, tasks)
    require(0 <= rank < tasks, "Carrier projection rank is outside its assignment")
    files = plan["provider_files"]
    indices = list(range(rank, len(files), tasks))
    config = {
        "schema": SCHEMA,
        "source": plan["source"],
        "reference_plan_sha256": reference_sha,
        "historical_source_sha256": plan["source_sha256"],
        "task_index": rank,
        "task_count": tasks,
        "partitions": PARTITIONS,
    }
    prefix = prefix_join(root, f"task={rank:05d}")
    marker = prefix_join(prefix, "_complete.json")
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        receipt = json.loads(read_bytes(marker, MIB))
        require(all(receipt[k] == v for k, v in config.items()), "Carrier projection checkpoint scope differs")
        require([row["index"] for row in receipt["files"]] == indices, "Carrier projection checkpoint omits files")
        for ref in receipt["parts"].values():
            payload = read_bytes(ref["path"], MAX_PART_BYTES)
            require(len(payload) == ref["size"] and sha256(payload) == ref["sha256"], "Carrier part bytes changed")
        return receipt

    file_reports = []

    def tables() -> Iterator[pa.Table]:
        for index in indices:
            spec = files[index]
            snapshot, exclusions = carrier_history(plan, index)
            projected = read_projected(
                spec["path"],
                IDENTITY_COLUMNS,
                snapshot,
                partial(scan_identities, index=index, expected_rows=spec["rows"], selected=None, exclusions=exclusions),
            )
            file_reports.append(
                {
                    "index": index,
                    "provider": spec,
                    "snapshot": snapshot,
                    "projected_rows": len(projected),
                    "excluded_present_empty": len(exclusions),
                }
            )
            logger.info("Projected carrier %d with %d physical witnesses", index, len(projected))
            yield projected

    parts = write_partitioned_tables(
        tables(),
        work,
        prefix,
        schema=CARRIER_FIELDS,
        key_column="sha1_git",
        partitions=PARTITIONS,
        max_part_bytes=MAX_PART_BYTES,
    )
    require(
        sum(file["projected_rows"] for file in file_reports) == sum(ref["rows"] for ref in parts.values()),
        "Projected physical carrier rows changed during partitioning",
    )
    receipt = {**config, "files": file_reports, "parts": parts}
    publish_marker(marker, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-plan", required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--task-count", required=True, type=int)
    parser.add_argument("--task-index", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    require(args.output_prefix.startswith("s3://marin-us-east-02a/marin/user/"), "Use a private regional output")
    plan = pinned_json(args.reference_plan, args.reference_sha256, MAX_PLAN)
    index = args.task_index
    if index is None:
        job = get_job_info()
        if job is None or job.num_tasks != args.task_count:
            parser.error("Task count must equal the enclosing Iris job or supply a task index")
        index = job.task_index
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with TemporaryDirectory(prefix="hero-swh-all-clusters-") as tmp:
        receipt = project_task(plan, args.reference_sha256, args.output_prefix, index, args.task_count, Path(tmp))
    print(json.dumps({"source": plan["source"], "task": index, "sha256": sha256(stable_json(receipt))}))


if __name__ == "__main__":
    main()
