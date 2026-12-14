# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Determine which frozen HPLT keys an unavailable original may affect."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
from iris.cluster.client.job_info import get_job_info

from experiments.datakit.scripts.hero_row_locations import compact_selection_keys as keys
from experiments.datakit.scripts.hero_row_locations import (
    compact_source_replay as replay,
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

ARCHIVED_SCHEMA = pa.schema(
    [
        pa.field("provider_uuid", pa.binary(16), nullable=False),
        pa.field("archived_ingress_row", pa.int64(), nullable=False),
    ]
)
PLAN_SCHEMA = "hero-hplt-archived-only-exclusion-audit-plan-v1"
UNION_PLAN_SCHEMA = "hero-hplt-archived-only-exclusion-union-plan-v1"
PART_SCHEMA = "hero-hplt-archived-only-exclusion-audit-part-v1"
SEAL_SCHEMA = "hero-hplt-archived-only-exclusion-impact-v1"
UNION_SEAL_SCHEMA = "hero-hplt-archived-only-exclusion-union-impact-v1"
MAX_ARCHIVED_UUID_BYTES = 256 * MIB
PARTITIONS = source_provider_projection.PARTITIONS


def selected_on_excluded_keys(bindings: pa.Table, archived: pa.Table) -> pa.Table:
    """Return every frozen binding for the unavailable historical UUID set."""
    require(bindings.schema == keys.KEY_SCHEMA and archived.schema == ARCHIVED_SCHEMA, "Invalid HPLT audit columns")
    membership = pa.table({"provider_uuid": pc.unique(archived["provider_uuid"])})
    selected = bindings.join(membership, keys="provider_uuid", join_type="left semi").select(keys.KEY_SCHEMA.names)
    return selected.cast(keys.KEY_SCHEMA).sort_by(
        [
            (name, "ascending")
            for name in (
                "cluster_id",
                "quality_bucket",
                "ledger_index",
                "normalized_row",
                "is_main",
                "provider_uuid",
                "id",
            )
        ]
    )


def quality_counts(rows: pa.Table) -> dict[str, dict[str, int]]:
    """Count physical frozen bindings by cluster and quality bucket."""
    result: dict[str, dict[str, int]] = {}
    for row in rows.group_by(["cluster_id", "quality_bucket"]).aggregate([("provider_uuid", "count")]).to_pylist():
        result.setdefault(str(row["cluster_id"]), {})[str(row["quality_bucket"])] = row["provider_uuid_count"]
    return result


def prepare(archive: dict, archive_sha: str, cached_keys: dict, keys_sha: str, output: str, work: Path) -> dict:
    """Bind independently pinned cached keys and the ordered historical UUID vector."""
    archive_count = archive["historical_eligible_rows"]
    require(
        archive["schema"] == "hero-hplt-frozen-archive-only-uuid-readback-v1"
        and archive["authoritative_original_physical_coordinates"] is False
        and archive["original_provider_body_bytes"] == 0
        and cached_keys["schema"] == "hero-hplt-cached-replay-task-readback-v1"
        and cached_keys["stage"] == "keys"
        and cached_keys["original_provider_body_bytes"] == 0,
        "Archive exclusion audit must use only historical UUIDs and frozen keys",
    )
    order_pin = archive["ordered_uuid_file"]
    ordered = keys.read_artifact(order_pin, MAX_ARCHIVED_UUID_BYTES)
    require(len(ordered) == archive_count * 16 > 0, "Archive UUID vector differs from frozen row count")
    archived = pa.Table.from_arrays(
        [
            pa.Array.from_buffers(pa.binary(16), archive_count, [None, pa.py_buffer(ordered)]),
            pa.array(range(archive_count), type=pa.int64()),
        ],
        schema=ARCHIVED_SCHEMA,
    )
    readback = cached_keys["tasks"]

    def key_receipt(task):
        report = json.loads(keys.read_artifact(task["task"], 2 * MIB))
        require(
            report["schema"] == keys.SCHEMA
            and report["rank"] == task["rank"]
            and len(report["ledgers"]) == task["shards"]
            and sum(row["selected_occurrences"] for row in report["ledgers"]) == task["selected"]
            and sum(ref["rows"] for ref in report["parts"].values()) == task["bindings_or_duplicate_rows"],
            "HPLT cached frozen key task differs from independently read-back evidence",
        )
        return report

    with ThreadPoolExecutor(max_workers=12) as pool:
        reports = list(pool.map(key_receipt, readback))
    binding = reports[0]["run_binding"]
    require(
        [report["rank"] for report in reports] == list(range(binding["task_count"]))
        and all(
            report["run_binding"] == binding and report["source_index"] == reports[0]["source_index"]
            for report in reports
        ),
        "HPLT cached keys do not use one frozen source index",
    )
    audit_binding = {
        "source": "hplt_v3",
        "unverified_original_file_index": archive["index"],
        "archive_readback_sha256": archive_sha,
        "ordered_historical_uuid_sha256": order_pin["sha256"],
        "cached_keys_readback_sha256": keys_sha,
        "frozen_keys_binding": binding,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    root = f"{output.rstrip('/')}/binding={sha256(stable_json(audit_binding))}"
    archived_parts = partitioned_projection.write_partitioned_tables(
        [archived],
        work,
        root + "/historical",
        schema=ARCHIVED_SCHEMA,
        key_column="provider_uuid",
        partitions=PARTITIONS,
        max_part_bytes=source_provider_projection.MAX_PART_BYTES,
    )
    inputs = []
    for index in range(PARTITIONS):
        key_parts = replay._part_refs(reports, index)
        archived_part = archived_parts.get(str(index))
        sizes = sum(part["size"] for part in key_parts)
        require(
            sizes <= replay.MAX_JOIN_INPUT_BYTES and len(key_parts) == len({part["path"] for part in key_parts}),
            "HPLT cached exclusion inputs repeat or exceed the partition allowance",
        )
        data = {
            "partition": index,
            "frozen_keys": key_parts,
            "historical_uuid_rows": [archived_part] if archived_part else [],
        }
        path = f"{root}/inputs/part-{index:03d}.json"
        publish_marker(path, data)
        inputs.append({"uri": path, "sha256": sha256(stable_json(data)), "cached_key_bytes": sizes})
    plan = {
        "schema": PLAN_SCHEMA,
        "binding": audit_binding,
        "root": root,
        "parts": inputs,
        "historical_archive_rows": archive_count,
        "expected_frozen_main_rows": cached_keys["selected"],
        "expected_frozen_key_rows": cached_keys["bindings_or_duplicate_rows"],
        "original_provider_body_bytes": 0,
    }
    path = root + "/plan.json"
    publish_marker(path, plan)
    return {
        "uri": path,
        "sha256": sha256(stable_json(plan)),
        "cached_key_bytes": sum(part["cached_key_bytes"] for part in inputs),
    }


def prepare_union(file_pins: list[dict], output: str) -> dict:
    """Take one digest-pinned pass over the frozen keys for all omitted archive UUIDs."""
    plans = [pinned_json(pin["uri"], pin["sha256"], MIB) for pin in file_pins]
    indices = [plan["binding"]["unverified_original_file_index"] for plan in plans]
    require(len(plans) > 1 and indices == sorted(set(indices)), "HPLT union must contain distinct omitted files")
    first = plans[0]
    key_binding = first["binding"]["frozen_keys_binding"]
    require(
        all(
            plan["schema"] == PLAN_SCHEMA
            and plan["binding"]["source"] == "hplt_v3"
            and plan["binding"]["frozen_keys_binding"] == key_binding
            and plan["binding"]["cached_keys_readback_sha256"] == first["binding"]["cached_keys_readback_sha256"]
            and plan["expected_frozen_main_rows"] == first["expected_frozen_main_rows"]
            and plan["expected_frozen_key_rows"] == first["expected_frozen_key_rows"]
            and plan["original_provider_body_bytes"] == 0
            and len(plan["parts"]) == PARTITIONS
            for plan in plans
        ),
        "HPLT omitted archive members do not share one exact frozen key population",
    )
    binding = {
        "source": "hplt_v3",
        "unverified_original_file_indices": indices,
        "file_plans": file_pins,
        "frozen_keys_binding": key_binding,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    root = f"{output.rstrip('/')}/binding={sha256(stable_json(binding))}"

    def prepare_prefix(index):
        pins = [plan["parts"][index] for plan in plans]
        inputs = [pinned_json(pin["uri"], pin["sha256"], 2 * MIB) for pin in pins]
        refs = inputs[0]["frozen_keys"]
        total = sum(ref["size"] for ref in refs)
        historical = [ref for value in inputs for ref in value["historical_uuid_rows"]]
        require(
            all(value["partition"] == index and value["frozen_keys"] == refs for value in inputs)
            and all(pin["cached_key_bytes"] == total for pin in pins)
            and len({ref["path"] for ref in historical}) == len(historical)
            and sum(ref["size"] for ref in historical) <= replay.MAX_JOIN_INPUT_BYTES,
            "HPLT union changed frozen key parts or duplicated its historical UUID inputs",
        )
        data = {"partition": index, "frozen_keys": refs, "historical_uuid_rows": historical}
        uri = f"{root}/inputs/part-{index:03d}.json"
        publish_marker(uri, data)
        return {
            "uri": uri,
            "sha256": sha256(stable_json(data)),
            "cached_key_bytes": total,
            "cached_archive_uuid_bytes": sum(ref["size"] for ref in historical),
        }

    with ThreadPoolExecutor(max_workers=12) as pool:
        parts = list(pool.map(prepare_prefix, range(PARTITIONS)))
    plan = {
        "schema": UNION_PLAN_SCHEMA,
        "binding": binding,
        "root": root,
        "parts": parts,
        "historical_archive_rows": sum(plan["historical_archive_rows"] for plan in plans),
        "expected_frozen_main_rows": first["expected_frozen_main_rows"],
        "expected_frozen_key_rows": first["expected_frozen_key_rows"],
        "original_provider_body_bytes": 0,
    }
    uri = root + "/plan.json"
    publish_marker(uri, plan)
    return {
        "uri": uri,
        "sha256": sha256(stable_json(plan)),
        "cached_key_bytes": sum(part["cached_key_bytes"] for part in parts),
        "cached_archive_uuid_bytes": sum(part["cached_archive_uuid_bytes"] for part in parts),
        "omitted_original_indices": indices,
        "archived_ingress_rows": plan["historical_archive_rows"],
    }


def audit_partition(plan: dict, digest: str, index: int, work: Path) -> None:
    """Read pinned inputs and retain every affected frozen main or alternate row."""
    pin = plan["parts"][index]
    inputs = pinned_json(pin["uri"], pin["sha256"], 2 * MIB)
    require(inputs["partition"] == index, "HPLT exclusion input names a different UUID prefix")
    bindings = replay._read_part(inputs["frozen_keys"], keys.KEY_SCHEMA, index)
    archive = replay._read_part(inputs["historical_uuid_rows"], ARCHIVED_SCHEMA, index)
    positions = archive["archived_ingress_row"]
    require(
        not len(positions)
        or (pc.min(positions).as_py() >= 0 and pc.max(positions).as_py() < plan["historical_archive_rows"]),
        "HPLT exclusion input names a row outside the historical archive",
    )
    chosen = selected_on_excluded_keys(bindings, archive)
    base = f"{plan['root']}/part={index:03d}"
    proof = {
        "schema": PART_SCHEMA,
        "plan_sha256": digest,
        "input": pin,
        "partition": index,
        "frozen_rows_checked": len(bindings),
        "frozen_main_rows_checked": len(bindings.filter(bindings["is_main"])),
        "historical_archive_rows_checked": len(archive),
        "affected_bindings": original_rows.write_table(chosen, work, "affected.parquet", base, replay.MAX_LOCATOR_BYTES),
        "affected_main_counts": quality_counts(chosen.filter(chosen["is_main"])),
        "affected_alternate_counts": quality_counts(chosen.filter(pc.invert(chosen["is_main"]))),
    }
    publish_marker(base + "/_complete.json", proof)


def seal(plan: dict, digest: str) -> dict:
    """Independently read all affected Parquets and reconcile the input scopes."""

    def checked(index):
        marker = f"{plan['root']}/part={index:03d}/_complete.json"
        raw = read_bytes(marker, MIB)
        proof = json.loads(raw)
        require(
            raw == stable_json(proof)
            and proof["schema"] == PART_SCHEMA
            and proof["plan_sha256"] == digest
            and proof["input"] == plan["parts"][index]
            and proof["partition"] == index,
            "Wrong HPLT excluded historical UUID result",
        )
        affected = original_rows.read_table(proof["affected_bindings"], keys.KEY_SCHEMA, replay.MAX_LOCATOR_BYTES)
        require(
            quality_counts(affected.filter(affected["is_main"])) == proof["affected_main_counts"]
            and quality_counts(affected.filter(pc.invert(affected["is_main"]))) == proof["affected_alternate_counts"],
            "Affected HPLT frozen binding totals differ from private coordinate-independent evidence",
        )
        return proof, {"path": marker, "sha256": sha256(raw), "size": len(raw)}

    with ThreadPoolExecutor(max_workers=12) as pool:
        reports = list(pool.map(checked, range(PARTITIONS)))
    require(
        sum(proof["frozen_rows_checked"] for proof, _ in reports) == plan["expected_frozen_key_rows"]
        and sum(proof["frozen_main_rows_checked"] for proof, _ in reports) == plan["expected_frozen_main_rows"]
        and sum(proof["historical_archive_rows_checked"] for proof, _ in reports) == plan["historical_archive_rows"],
        "HPLT exclusion audit omitted original-independent historical or frozen key rows",
    )
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for name in ("affected_main_counts", "affected_alternate_counts"):
        flat: Counter[tuple[str, str]] = Counter()
        for report, _ in reports:
            flat.update(
                {
                    (cluster, bucket): count
                    for cluster, buckets in report[name].items()
                    for bucket, count in buckets.items()
                }
            )
        counts[name] = {}
        for (cluster, bucket), count in flat.items():
            counts[name].setdefault(cluster, {})[bucket] = count
    receipt = {
        "schema": SEAL_SCHEMA if plan["schema"] == PLAN_SCHEMA else UNION_SEAL_SCHEMA,
        "plan_sha256": digest,
        "binding": plan["binding"],
        **counts,
        "historical_archive_rows_checked": plan["historical_archive_rows"],
        "frozen_main_rows_checked": plan["expected_frozen_main_rows"],
        "frozen_key_rows_checked": plan["expected_frozen_key_rows"],
        "new_original_provider_body_bytes": 0,
        "original_locator_coverage_credit": 0,
        "tasks": [pin for _, pin in reports],
    }
    path = plan["root"] + "/_complete.json"
    publish_marker(path, receipt)
    return {"uri": path, "sha256": sha256(stable_json(receipt))}


def main() -> None:
    """Prepare, process, or seal an original-independent HPLT exclusion audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    compiler = commands.add_parser("prepare")
    compiler.add_argument("--archive-readback", nargs=2, required=True)
    compiler.add_argument("--cached-keys-readback", nargs=2, required=True)
    compiler.add_argument("--output-root", required=True)
    union = commands.add_parser("prepare-union")
    union.add_argument("--file-plan", nargs=2, required=True, action="append")
    union.add_argument("--output-root", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--plan", nargs=2, required=True)
    audit.add_argument("--task-count", type=int, required=True)
    finish = commands.add_parser("seal")
    finish.add_argument("--plan", nargs=2, required=True)
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with TemporaryDirectory(prefix="hplt-archived-exclusion-") as temp:
        if args.stage == "prepare-union":
            require(args.output_root.startswith(original_rows.PRIVATE), "HPLT union output must stay private")
            file_pins = [{"uri": uri, "sha256": digest} for uri, digest in args.file_plan]
            print(json.dumps(prepare_union(file_pins, args.output_root)))
            return
        if args.stage == "prepare":
            require(
                args.output_root.startswith(original_rows.PRIVATE), "HPLT archive exclusion output must stay private"
            )
            archive_path, archive_sha = args.archive_readback
            keys_path, keys_sha = args.cached_keys_readback
            archive = pinned_json(archive_path, archive_sha, MIB)
            cached_keys = pinned_json(keys_path, keys_sha, MIB)
            print(
                json.dumps(
                    prepare(
                        archive,
                        archive_sha,
                        cached_keys,
                        keys_sha,
                        args.output_root,
                        Path(temp),
                    )
                )
            )
            return
        plan_path, plan_sha = args.plan
        plan = pinned_json(plan_path, plan_sha, MIB)
        require(
            plan["schema"] in (PLAN_SCHEMA, UNION_PLAN_SCHEMA)
            and plan["root"].startswith(original_rows.PRIVATE)
            and len(plan["parts"]) == PARTITIONS
            and plan["original_provider_body_bytes"] == 0
            and plan["binding"]["worker_sha256"] == sha256(Path(__file__).read_bytes()),
            "HPLT archive exclusion plan changed or attempts an original read",
        )
        if args.stage == "seal":
            print(json.dumps(seal(plan, plan_sha)))
            return
        job = get_job_info()
        require(
            job is not None and 0 < job.num_tasks == args.task_count <= PARTITIONS, "Iris HPLT audit assignment changed"
        )
        assert job is not None
        for index in range(job.task_index, PARTITIONS, args.task_count):
            audit_partition(plan, plan_sha, index, Path(temp))


if __name__ == "__main__":
    main()
