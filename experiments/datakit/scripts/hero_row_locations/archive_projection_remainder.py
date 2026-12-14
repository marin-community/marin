# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Complete an original archive projection without rereading its verified canary rank."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
from iris.cluster.client.job_info import get_job_info

from experiments.datakit.scripts.hero_row_locations import (
    original_rows,
    partitioned_projection,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    pinned_json,
    require,
    sha256,
    stable_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--scan-tasks", type=int, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--completed-rank-marker", nargs=2, required=True, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    carrier = source_provider_projection.load_carrier(args.plan, args.plan_sha256, None)
    require(
        carrier["kind"] == "native-uuid"
        and "hub_provider" not in carrier
        and args.output_root.startswith(original_rows.PRIVATE),
        "Expected a standalone same-region native archive",
    )
    marker_path, marker_digest = args.completed_rank_marker
    receipt = pinned_json(marker_path, marker_digest)
    binding = {
        "source": carrier["source"],
        "scan_tasks": args.scan_tasks,
        "partitions": source_provider_projection.PARTITIONS,
        "provider_inventory_sha256": source_provider_projection.provider_identity(carrier),
        "worker_sha256": sha256(Path(source_provider_projection.__file__).read_bytes()),
        "provider_worker_sha256": sha256(Path(original_rows.__file__).read_bytes()),
        "partition_writer_sha256": sha256(Path(partitioned_projection.__file__).read_bytes()),
    }
    root = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(binding))}"
    completed = receipt["rank"]
    require(
        0 <= completed < args.scan_tasks and marker_path == f"{root}/task={completed:05d}/_complete.json",
        "Completed canary does not belong to this projection",
    )
    source_provider_projection._validate_task(receipt, carrier, binding, completed, root, verify_payload=False)
    job = get_job_info()
    require(job is not None and job.num_tasks == args.scan_tasks - 1, "Expected only the unverified archive ranks")
    assert job is not None
    rank = job.task_index + (job.task_index >= completed)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with TemporaryDirectory(prefix="hero-archive-projection-remainder-") as directory:
        source_provider_projection.project_task(carrier, binding, rank, root, Path(directory))


if __name__ == "__main__":
    main()
