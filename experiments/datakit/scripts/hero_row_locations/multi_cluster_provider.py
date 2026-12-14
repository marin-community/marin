# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Share original provider scans across independently pinned cluster plans."""

import argparse
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.provider_locators import RANGE_OVERHEAD_BYTES
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    GIB,
    pinned_json,
    publish_marker,
    require,
    sha256,
    stable_json,
)

SCHEMA = "hero-shared-provider-scan-plan-v1"
MAX_FILTER_MEMORY = 4 * GIB
# Different filters can use distinct candidate envelopes, but physical input
# identity, order, and reconstruction must agree across all cluster plans.
PROJECTION_FIELDS = (
    "source",
    "kind",
    "provider_files",
    "provider_field",
    "hub_provider",
    "recipe",
    "expected_provider_rows",
    "historical_manifest_sha256",
    "normalized_main_output_dir",
    "normalized_duplicate_output_dir",
    "normalized_field",
)
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClusterPlan:
    """A verified original-row plan and the namespace it owns."""

    plan: dict
    digest: str

    @property
    def root(self) -> str:
        return original_rows.source_root(self.plan, self.digest)


def validate_batch(plans: tuple[ClusterPlan, ...], replicas: int) -> None:
    """Reject cross-source, cross-revision, or duplicate-cluster scan plans."""
    require(len(plans) >= 2, "A shared scan requires at least two cluster plans")
    reference = plans[0].plan
    require(
        0 < replicas <= len(reference["provider_files"])
        and len({entry.plan["target_cluster"] for entry in plans}) == len(plans)
        and len({entry.root for entry in plans}) == len(plans)
        and all(
            all(entry.plan.get(field) == reference.get(field) for field in PROJECTION_FIELDS) for entry in plans[1:]
        ),
        "Shared plans differ in provider projection or repeat a cluster",
    )


def load_children(refs: list[dict], route: Path) -> tuple[ClusterPlan, ...]:
    """Load each ordinary plan through its existing original-row validator."""
    return tuple(ClusterPlan(original_rows.load_plan(ref["uri"], ref["sha256"], route), ref["sha256"]) for ref in refs)


def candidate_filters(
    plans: tuple[ClusterPlan, ...], work: Path, filter_memory_limit: int
) -> dict[str, Callable[[pa.ChunkedArray], pa.Array]]:
    """Load pinned filters once per native scan worker under a memory allowance."""
    if plans[0].plan["kind"] != "native-uuid":
        return {}
    keys = {entry.digest: original_rows.control(entry.root + "/partitioned-keys", entry.digest) for entry in plans}
    charged = 0
    for entry in plans:
        ref = keys[entry.digest]["filter"]
        if entry.plan.get("native_uuid_filter") == "bloom":
            charged += ref["size"]
        else:
            # Arrow temporarily builds a fixed-width membership hash table.
            charged += max(ref["size"], ref["rows"] * 48)
    require(
        0 < charged <= filter_memory_limit <= MAX_FILTER_MEMORY,
        f"Shared native filters require {charged:,} bytes, exceeding the worker allowance",
    )
    return {
        entry.digest: original_rows.native_candidate_offsets(entry.plan, keys[entry.digest], work) for entry in plans
    }


def _all_offsets(values: pa.ChunkedArray) -> pa.Array:
    return pa.array(np.arange(len(values), dtype=np.int64))


def scan_batch(
    plans: tuple[ClusterPlan, ...],
    batch_root: str,
    batch_digest: str,
    replicas: int,
    rank: int,
    work: Path,
    filter_memory_limit: int,
) -> None:
    """Read each original file once and retain separate cluster-bound file receipts."""
    validate_batch(plans, replicas)
    require(0 <= rank < replicas, "Shared provider rank lies outside the pinned assignment")
    reference = plans[0].plan
    files = reference["provider_files"]
    indices = range(rank, len(files), replicas)
    if "hub_provider" in reference:
        original_rows.verify_provider_pins(
            {**reference["hub_provider"], "files": files}, list(indices), verify_xet=False
        )
    range_overhead = RANGE_OVERHEAD_BYTES if "hub_provider" in reference else 0
    filters = None
    for index in indices:
        spec = files[index]
        paths = {entry.digest: f"{entry.root}/provider-file={index:06d}" for entry in plans}
        pending = []
        for entry in plans:
            path = paths[entry.digest]
            fs, key = filesystem_for(path + "/_complete.json")
            if not fs.exists(key):
                pending.append(entry)
                continue
            receipt = original_rows.control(path, entry.digest)
            require(
                receipt["file"] == spec
                and (spec["rows"] is None or receipt["raw_rows"] == spec["rows"])
                and 0 < receipt["read_bytes"] <= spec["max_bytes"] + range_overhead,
                "Existing cluster scan does not match the pinned original",
            )
            original_rows.read_table(receipt["rows"], original_rows.PROVIDER_SCHEMA, original_rows.MAX_FILE_WITNESSES)
        if not pending:
            continue
        if filters is None:
            filters = candidate_filters(plans, work, filter_memory_limit)
        if filters:
            projected, read_size, raw_rows = original_rows.provider_matches(reference, spec, _all_offsets)
            shared_table = None
        else:
            projected, read_size, raw_rows = original_rows.provider_matches(reference, spec, None)
            shared_table = original_rows.write_table(
                projected,
                work,
                "matches.parquet",
                f"{batch_root}/provider-file={index:06d}",
                original_rows.MAX_FILE_WITNESSES,
            )
        for entry in pending:
            path = paths[entry.digest]
            table = shared_table
            if table is None:
                offsets = filters[entry.digest](projected["provider_uuid"])
                table = original_rows.write_table(
                    projected.take(offsets), work, "matches.parquet", path, original_rows.MAX_FILE_WITNESSES
                )
            publish_marker(
                path + "/_complete.json",
                {
                    "plan_sha256": entry.digest,
                    "shared_scan_plan_sha256": batch_digest,
                    "file": spec,
                    "read_bytes": read_size,
                    "raw_rows": raw_rows,
                    "rows": table,
                },
            )
        LOG.info(
            "Projected original file %d once for %d cluster plans: %d rows, %d bytes",
            index,
            len(pending),
            raw_rows,
            read_size,
        )


def main() -> None:
    """Bind or execute a shared provider scan."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    bind = actions.add_parser("bind")
    bind.add_argument("--legacy-config", type=Path, required=True)
    bind.add_argument("--cluster-plan", nargs=2, action="append", required=True, metavar=("URI", "SHA256"))
    bind.add_argument("--scan-tasks", type=int, required=True)
    bind.add_argument("--filter-memory-limit", type=int, required=True)
    bind.add_argument("--output-root", required=True)
    bind.add_argument("--out", type=Path, required=True)
    scan = actions.add_parser("scan")
    scan.add_argument("--legacy-config", type=Path, required=True)
    scan.add_argument("--plan", required=True)
    scan.add_argument("--plan-sha256", required=True)
    scan.add_argument("--rank", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    worker_sha = sha256(Path(__file__).read_bytes())
    if args.action == "bind":
        refs = [{"uri": uri, "sha256": digest} for uri, digest in args.cluster_plan]
        validate_batch(load_children(refs, args.legacy_config), args.scan_tasks)
        require(
            args.output_root.startswith(original_rows.PRIVATE) and 0 < args.filter_memory_limit <= MAX_FILTER_MEMORY,
            "Expected a private output and bounded filter memory",
        )
        plan = {
            "schema": SCHEMA,
            "worker_sha256": worker_sha,
            "cluster_plans": refs,
            "scan_tasks": args.scan_tasks,
            "filter_memory_limit": args.filter_memory_limit,
            "output_root": args.output_root.rstrip("/"),
        }
        raw = stable_json(plan)
        with args.out.open("xb") as out:
            out.write(raw)
        print(json.dumps({"path": str(args.out), "sha256": sha256(raw)}))
        return
    plan = pinned_json(args.plan, args.plan_sha256)
    require(
        plan["schema"] == SCHEMA
        and plan["worker_sha256"] == worker_sha
        and plan["output_root"].startswith(original_rows.PRIVATE),
        "Expected a pinned shared provider scan plan",
    )
    plans = load_children(plan["cluster_plans"], args.legacy_config)
    rank = args.rank
    if rank is None:
        job = get_job_info()
        require(job is not None and job.num_tasks == plan["scan_tasks"], "Iris tasks differ from the shared assignment")
        assert job is not None
        rank = job.task_index
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with TemporaryDirectory(prefix="hero-shared-provider-") as temp:
        scan_batch(
            plans,
            f"{plan['output_root']}/plan={args.plan_sha256}",
            args.plan_sha256,
            plan["scan_tasks"],
            rank,
            Path(temp),
            plan["filter_memory_limit"],
        )


if __name__ == "__main__":
    main()
