# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build FineTranslations join partitions from verified original coordinate checkpoints only."""

import argparse
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import (
    finetranslations_projection as projection,
)
from experiments.datakit.scripts.hero_row_locations import (
    original_rows,
    partitioned_projection,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)

LOG = logging.getLogger(__name__)


def read_rank_waves(
    binding: dict,
    footer_plan: dict,
    root: str,
    rank: int,
    waves: list[tuple[str, str, int]],
    retained: list[tuple[str, str]],
) -> dict:
    """Check that completed digest-pinned wave assignments partition this rank exactly."""
    expected = set(range(rank, len(footer_plan["files"]), binding["scan_tasks"]))
    reports = {}
    for path, digest in retained:
        audit = pinned_json(path, digest, projection.MAX_PLAN)
        pinned = audit["independently_digest_audited_retained_payloads"]
        require(
            audit["projection_root"] == root
            and audit["provider_original_body_reads"] == 0
            and [item["index"] for item in pinned] == audit["retained_indices"],
            "FineTranslations retained-file audit does not bind the verified production scope",
        )
        for item in pinned:
            index = item["index"]
            if index in expected:
                marker = item["marker"]
                require(
                    index not in reports
                    and marker["path"] == f"{root}/file={index:06d}/_complete.json"
                    and re.fullmatch(r"[0-9a-f]{64}", marker["sha256"]) is not None,
                    "FineTranslations retained-file audits overlap or reference another projection",
                )
                reports[index] = {"index": index, "marker_sha256": marker["sha256"]}
    for path, digest, limit in waves:
        wave = projection.load_wave(path, digest, binding, footer_plan, limit)
        for assignment in wave["ranks"]:
            if assignment["rank"] != rank:
                continue
            receipt_path = f"{root}/wave={digest}/rank={rank:05d}.json"
            raw = read_bytes(receipt_path, MIB)
            receipt = json.loads(raw)
            files = receipt["files"]
            require(
                raw == stable_json(receipt)
                and receipt["schema"] == projection.WAVE_RECEIPT_SCHEMA
                and receipt["wave_plan_sha256"] == digest
                and receipt["production_rank"] == rank
                and receipt["binding"] == binding
                and [file["index"] for file in files] == assignment["file_indices"],
                "FineTranslations bounded wave rank receipt changed",
            )
            for file in files:
                index = file["index"]
                require(
                    index not in reports and re.fullmatch(r"[0-9a-f]{64}", file["marker_sha256"]) is not None,
                    "FineTranslations wave assignments overlap or omit the original checkpoint digest",
                )
                reports[index] = file
    require(reports.keys() == expected, "FineTranslations wave assignments omit original files")
    return dict(sorted(reports.items()))


def partition_rank(
    inventory: dict, footer_plan: dict, binding: dict, root: str, rank: int, waves, work: Path, *, retained=()
) -> None:
    """Build a production rank from the bounded producers' immutable private outputs."""
    plans = projection.provider_scope(inventory)["files"]
    footers = footer_plan["files"]
    observed = read_rank_waves(binding, footer_plan, root, rank, waves, list(retained))
    prefix = f"{root}/task={rank:05d}"
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        receipt, _ = projection.verify_task(binding, root, rank, plans, footers)
        require(
            all(
                all(
                    value == observed[proof["index"]][field]
                    for field, value in proof.items()
                    if field in observed[proof["index"]]
                )
                for proof in receipt["files"]
            ),
            "FineTranslations completed rank differs from its wave proofs",
        )
        for part in receipt["parts"].values():
            original_rows.read_table(part, original_rows.PROVIDER_SCHEMA, source_provider_projection.MAX_PART_BYTES)
        return

    def missing(file, _footer):
        raise ValueError(f"Missing cached FineTranslations coordinate checkpoint {file['index']}")

    reports = []

    def tables():
        for index, proof in observed.items():
            table, report = projection.projection_report(
                index, root, binding, plans[index], footers[index], work=work, replay=missing
            )
            require(
                all(proof[field] == value for field, value in report.items() if field in proof),
                "FineTranslations coordinate checkpoint differs from its original wave proof",
            )
            reports.append(report)
            yield table

    parts = partitioned_projection.write_partitioned_tables(
        tables(),
        work,
        prefix,
        schema=original_rows.PROVIDER_SCHEMA,
        key_column="provider_uuid",
        partitions=binding["partitions"],
        max_part_bytes=source_provider_projection.MAX_PART_BYTES,
    )
    publish_marker(
        marker,
        {
            "schema": source_provider_projection.TASK_SCHEMA,
            "binding": binding,
            "rank": rank,
            "files": reports,
            "parts": parts,
        },
    )
    LOG.info("Verified cached FineTranslations rank %d from %d original checkpoints", rank, len(reports))


def main() -> None:
    """Read pinned inputs and write one cached-only rank of the source projection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--footer-plan", required=True)
    parser.add_argument("--footer-plan-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--tasks", type=int, required=True)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--wave", nargs=3, action="append", default=[], metavar=("PLAN", "SHA256", "MAX_BYTES"))
    parser.add_argument("--verified-retained", nargs=2, action="append", default=[], metavar=("AUDIT", "SHA256"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    require(args.output_root.startswith(original_rows.PRIVATE), "FineTranslations output must be private and regional")
    inventory = projection.load_inventory(args.inventory, args.inventory_sha256)
    footer = pinned_json(args.footer_plan, args.footer_plan_sha256, projection.MAX_PLAN)
    binding = projection.projection_binding(
        inventory, args.inventory_sha256, footer, args.footer_plan_sha256, args.tasks
    )
    root = f"{args.output_root.rstrip('/')}/projection/binding={sha256(stable_json(binding))}"
    waves = [(path, digest, int(limit)) for path, digest, limit in args.wave]
    rank = projection.rank_for_job(args.rank, args.tasks)
    with TemporaryDirectory(prefix="hero-finetranslations-partition-") as temp:
        partition_rank(inventory, footer, binding, root, rank, waves, Path(temp), retained=args.verified_retained)


if __name__ == "__main__":
    main()
