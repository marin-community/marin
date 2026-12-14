# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover ordered archive parity from accepted HPLT original checkpoints."""

import argparse
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa

from experiments.datakit.scripts.hero_row_locations import (
    hplt_compact_ingress,
    hplt_frozen_ingress,
    hplt_frozen_ingress_scan,
    hplt_projection,
    hplt_projection_wave,
    original_rows,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    require,
    sha256,
)


def run(plan: dict, plan_sha: str, archive_byte_cap: int, work: Path) -> dict:
    """Verify exact production binding and run a disjoint recomposition with zero original bytes."""
    schedule_pin = plan["schedule"]
    schedule = pinned_json(schedule_pin["uri"], schedule_pin["sha256"], MIB)
    source_pin = plan["original_plan"]
    archive_pin = plan["archive_footers"]
    empty_pin = plan["empty_archive"]
    pilot_pin = plan["pilot_archive_parity"]
    for ref, key in (
        (source_pin, "source_plan"),
        (archive_pin, "archive_footer_plan"),
        (empty_pin, "archive_empty_audit"),
        (pilot_pin, "already_computed_pilot_order_parity"),
    ):
        require(
            ref["uri"].startswith(original_rows.PRIVATE) and ref["sha256"] == schedule[key]["sha256"],
            "HPLT cached repair changed a frozen source input binding",
        )
    original = hplt_projection.load_plan(source_pin["uri"], source_pin["sha256"])
    archives = pinned_json(archive_pin["uri"], archive_pin["sha256"], hplt_frozen_ingress_scan.MAX_PLAN_BYTES)["files"]
    empty = pinned_json(empty_pin["uri"], empty_pin["sha256"], MIB)["objects"]
    pilot = pinned_json(pilot_pin["uri"], pilot_pin["sha256"], MIB)
    hplt_frozen_ingress.validate_archived_inventory(original, empty, archives)
    archived = {item["index"]: item for item in archives}
    file_binding = hplt_projection_wave.file_binding(original, source_pin["sha256"])
    file_root = schedule["provider_checkpoint_root"]
    require(
        file_root.startswith(original_rows.PRIVATE)
        and file_root.endswith(f"/binding={file_binding}/files")
        and schedule["original_file_binding_sha256"] == file_binding,
        "Cached HPLT repair must reuse the exact private original file checkpoints",
    )
    hplt_frozen_ingress_scan.verify_execution_plan(schedule, original, archived, file_root)
    binding = {
        "source": original["source"],
        "provider_inventory_sha256": source_provider_projection.provider_identity(original),
        "schedule_sha256": schedule_pin["sha256"],
        "archive_sha256": archive_pin["sha256"],
        "archive_empty_sha256": empty_pin["sha256"],
        "file_binding_sha256": file_binding,
        "worker_sha256": sha256(Path(hplt_frozen_ingress_scan.__file__).read_bytes()),
    }
    assignments = list(schedule["assignments"])
    if schedule["deferred_original_indices"]:
        assignments.append({"rank": len(assignments), "indices": schedule["deferred_original_indices"]})
    rank = plan["task"]["rank"]
    require(0 <= rank < len(assignments), "Cached HPLT repair assigned outside the frozen ranks")
    root, task, task_binding = hplt_compact_ingress.cached_repair(
        plan, plan_sha, binding, file_root, assignments[rank], archived, set(plan["excluded_indices"])
    )
    require(
        archive_byte_cap == task["maximum_historical_uuid_body_bytes"],
        "HPLT cached repair archive-byte cap differs from the reviewed plan",
    )
    hplt_frozen_ingress_scan.project_rank(original, archived, pilot, task, task_binding, file_root, root, work)
    return {"output": f"{root}/task={rank:05d}/_complete.json", "maximum_new_original_bytes": 0}


def main() -> None:
    """Recompose one pinned partial HPLT rank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", nargs=2, required=True)
    parser.add_argument("--archive-byte-cap", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    uri, digest = args.plan
    require(uri.startswith(original_rows.PRIVATE), "HPLT cached repair plan must stay private")
    plan = pinned_json(uri, digest, MIB)
    with TemporaryDirectory(prefix="hplt-cache-archive-parity-") as temp:
        print(json.dumps(run(plan, digest, args.archive_byte_cap, Path(temp)), sort_keys=True))


if __name__ == "__main__":
    main()
