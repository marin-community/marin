# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay frozen Software Heritage blob identities into byte-audited carriers."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.nemotron_code.identity import marker_for
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import (
    BoundedRemoteFile,
    parquet_footer,
    provider_snapshot,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MAX_LEDGER_CAP,
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.original_rows import (
    MAX_PART,
    PRIVATE,
    SOURCE_SCHEMA,
    control,
    read_table,
    write_table,
)
from experiments.datakit.store.software_heritage_empty_rows import SCHEMA, validate_empty_audit

SOURCES = ("nemotron_code_v1/content", "nemotron_code_v2/content")
RAW_PREFIX = "s3://marin-us-east-02a/marin/raw/"
PLAN_SCHEMA = "hero-software-heritage-locator-plan-v1"
IDENTITY_COLUMNS = ["sha1_git", "sha1", "present"]
NORMALIZED_COLUMNS = ["id", "source_id"]
MAX_PLAN = 8 * MIB
MAX_PROJECTION = 128 * MIB
MAX_SHARD_OUTPUT = 64 * MIB
SELECTION_FIELDS = pa.schema(
    [
        ("id", pa.binary(16)),
        ("sha1_git", pa.binary(20)),
        ("ledger_index", pa.int32()),
        ("normalized_row", pa.int64()),
        ("quality_bucket", pa.int32()),
    ]
)
CARRIER_FIELDS = pa.schema(
    [("sha1_git", pa.binary(20)), ("sha1", pa.binary(20)), ("file_index", pa.int32()), ("file_row", pa.int64())]
)


def make_plan(args: argparse.Namespace) -> None:
    """Bind the exact source ledger and carrier inventory to a fresh output root."""
    seal = pinned_json(args.selection_dir / "_complete.json", args.selection_sha256)
    summary_ref = seal["objects"]["selection-summary.json"]
    summary = pinned_json(args.selection_dir / "selection-summary.json", summary_ref["sha256"], 32 * MIB)
    inputs = pinned_json(
        args.selection_dir / "selection-inputs.json", seal["objects"]["selection-inputs.json"]["sha256"]
    )
    inventory = pinned_json(
        args.selection_dir / "inventory-v6.json", inputs["selection_inventory_byte_sha256"], 64 * MIB
    )
    history = pinned_json(args.history, args.history_sha256, 2 * MIB)
    source = history["source"]
    require(source in SOURCES, "The historical config must describe a Software Heritage carrier")
    (normalized,) = [record for record in inventory["sources"] if record["marin_source"] == source]
    selection = summary["sources"][source]
    first_version = source == SOURCES[0]
    entries = history["provider_files"]
    paths = [entry["path"] for entry in entries]
    rows = [entry["physical_rows" if first_version else "raw_rows"] for entry in entries]
    prefix = RAW_PREFIX + source.replace("_", "-").replace("/", "-") + "/"
    normalization = normalized["normalization_parameters"]
    require(
        args.output.startswith(PRIVATE)
        and seal["complete_frozen_selection"] is True
        and seal["cluster_id"] == summary["target_cluster"]
        and summary["complete_cluster"] is True
        and sum(selection["quality_counts"].values()) == selection["selected_occurrences"] > 0
        and len(selection["ledgers"]) == len(set(selection["ledgers"])) >= args.key_tasks > 0
        and 0 < args.scan_tasks <= len(paths) == len(set(paths))
        and [entry["file_index"] for entry in entries] == list(range(len(paths)))
        and all(path.startswith(prefix) and path.endswith(".parquet") for path in paths)
        and sum(rows) == normalized["normalized_outputs"]["counters"]["zephyr/records_in"]
        and normalization["id_field"] == "sha1_git"
        and normalization["text_field"] == "content"
        and normalization["bare"] is True
        and normalization["dedup_mode"] == "none",
        "Frozen selection or normalization differs from the audited Software Heritage inputs",
    )
    plan = {
        "schema": PLAN_SCHEMA,
        "source": source,
        "target_cluster": seal["cluster_id"],
        "selection_seal": {"uri": args.selection_seal, "sha256": args.selection_sha256},
        "selection_summary": summary_ref,
        "normalized_main": normalized["normalized_outputs"]["main_output_dir"],
        **selection,
        "history_sha256": args.history_sha256,
        "source_sha256": history["source_sha256"],
        "historical_plan_sha256": history["plan_sha256"],
        "worker_sha256": sha256(Path(__file__).read_bytes()),
        "carrier_row_counts": rows,
        "provider_files": [
            {
                "path": path,
                "rows": count,
                "history_marker": (
                    entry["archive_marker_uri"]
                    if first_version
                    else (f"{history['archive_root']}/candidates/file={index:06d}/_complete.json")
                ),
                "history_marker_sha256": entry["archive_marker_sha256" if first_version else "marker_sha256"],
            }
            for index, (path, count, entry) in enumerate(zip(paths, rows, entries, strict=True))
        ],
        "key_tasks": args.key_tasks,
        "scan_tasks": args.scan_tasks,
        "output_root": args.output,
    }
    raw = stable_json(plan)
    with args.plan.open("xb") as stream:
        stream.write(raw)
    print(
        json.dumps(
            {
                "sha256": sha256(raw),
                "provider_rows": sum(rows),
                "provider_files": len(paths),
                "selected_occurrences": selection["selected_occurrences"],
            }
        )
    )


def read_projected(uri: str, fields: list[str], before: dict, inspect):
    """Read projected columns with explicit byte and object-snapshot checks."""
    fs, key = filesystem_for(uri)
    require(provider_snapshot(fs, key) == before, f"Input changed before projection: {uri}")
    with fs.open(key, "rb", block_size=65_536, cache_type="none") as stream:
        with BoundedRemoteFile(stream, before["size"], MAX_PROJECTION) as reader:
            metadata = parquet_footer(reader)
            for index in range(metadata.num_row_groups):
                group = metadata.row_group(index)
                require(
                    all(
                        group.column(col).total_uncompressed_size <= MAX_PROJECTION
                        for col in range(group.num_columns)
                        if group.column(col).path_in_schema in fields
                    ),
                    f"Identity row group exceeds projection limit: {uri}",
                )
            with pq.ParquetFile(reader, metadata=metadata, pre_buffer=False) as parquet:
                result = inspect(parquet)
    require(provider_snapshot(fs, key) == before, f"Input changed during projection: {uri}")
    return result


def check_normalized(parquet: pq.ParquetFile, rows: list[int], expected: list[tuple[str, str]]) -> None:
    require(rows[-1] < parquet.metadata.num_rows, "Selected normalized row outside shard")
    offset = 0
    consumed = 0
    for group in range(parquet.num_row_groups):
        limit = offset + parquet.metadata.row_group(group).num_rows
        end = consumed
        while end < len(rows) and rows[end] < limit:
            end += 1
        if end > consumed:
            selected = parquet.read_row_group(group, columns=NORMALIZED_COLUMNS, use_threads=False).take(
                [row - offset for row in rows[consumed:end]]
            )
            observed = list(zip(selected["id"].to_pylist(), selected["source_id"].to_pylist(), strict=True))
            require(observed == expected[consumed:end], "Selected native blob ID differs from normalized row")
            consumed = end
        offset = limit
    require(consumed == len(rows), "Normalized verification omitted a selected occurrence")


def read_selection(plan: dict, index: int) -> tuple[pa.Table, dict]:
    uri = plan["ledgers"][index]
    marker_raw = read_bytes(marker_for(uri), MIB)
    marker = json.loads(marker_raw)
    normalized = marker["manifest"]["normalized"]
    require(
        normalized.startswith(plan["normalized_main"] + "/")
        and normalized.rsplit("/", 1)[-1] == marker["manifest"]["cluster"].rsplit("/", 1)[-1]
        and marker["manifest"]["marin_source"] == plan["source"]
        and marker["target_cluster"] == plan["target_cluster"]
        and marker["output"] == uri,
        "Selection ledger header does not belong to this source",
    )
    raw = read_bytes(uri, MAX_LEDGER_CAP)
    table = pq.read_table(
        pa.BufferReader(raw),
        columns=[
            "id",
            "source_id",
            "normalized_row",
            "marin_source",
            "normalized_shard",
            "quality_bucket",
            "cluster_id",
        ],
    )
    ids, offsets, bucket = (table[name].to_pylist() for name in ("id", "normalized_row", "quality_bucket"))
    native = [json.loads(value) for value in table["source_id"].to_pylist()]
    quality = Counter(map(str, bucket))
    ordered = b"".join(
        json.dumps([identifier, offset], separators=(",", ":")).encode() + b"\n"
        for identifier, offset in zip(ids, offsets, strict=True)
    )
    require(
        len(table) == marker["selected_occurrences"] > 0
        and offsets[0] >= 0
        and all(left < right for left, right in pairwise(offsets))
        and set(table["normalized_shard"].to_pylist()) == {normalized}
        and set(table["marin_source"].to_pylist()) == {plan["source"]}
        and set(table["cluster_id"].to_pylist()) == {plan["target_cluster"]}
        and marker["ordered_occurrences_sha256"] == sha256(ordered)
        and marker["quality_counts"] == quality,
        "Frozen selection ledger order, source or quality differs",
    )
    snapshot = provider_snapshot(*filesystem_for(normalized))
    read_projected(
        normalized,
        NORMALIZED_COLUMNS,
        snapshot,
        partial(check_normalized, rows=offsets, expected=list(zip(ids, native, strict=True))),
    )
    selected = pa.Table.from_arrays(
        [
            pa.array([bytes.fromhex(value) for value in ids], type=pa.binary(16)),
            pa.array([bytes.fromhex(value) for value in native], type=pa.binary(20)),
            pa.array([index] * len(table), type=pa.int32()),
            table["normalized_row"],
            table["quality_bucket"],
        ],
        schema=SELECTION_FIELDS,
    )
    return selected, {
        "ledger_index": index,
        "ledger_sha256": sha256(raw),
        "marker_sha256": sha256(marker_raw),
        "normalized_snapshot": snapshot,
        "selected_occurrences": len(table),
        "quality_counts": dict(quality),
    }


def selection_worker(plan: dict, digest: str, root: str, rank: int, work: Path) -> None:
    prefix = f"{root}/selection/task={rank:05d}"
    tables, ledgers = zip(
        *(read_selection(plan, index) for index in range(rank, len(plan["ledgers"]), plan["key_tasks"])), strict=True
    )
    selection = pa.concat_tables(tables)
    receipt = {
        "plan_sha256": digest,
        "rank": rank,
        "ledgers": list(ledgers),
        "selection": write_table(selection, work, "selection.parquet", prefix, MAX_SHARD_OUTPUT),
    }
    publish_marker(prefix + "/_complete.json", receipt)
    print(json.dumps({"rank": rank, "ledgers": len(ledgers), "selected_occurrences": len(selection)}), flush=True)


def load_selection(plan: dict, digest: str, root: str) -> tuple[pa.Table, list[dict]]:
    def read_rank(rank):
        prefix = f"{root}/selection/task={rank:05d}"
        marker = control(prefix, digest)
        selected = read_table(marker["selection"], SELECTION_FIELDS, MAX_SHARD_OUTPUT)
        ledgers = marker["ledgers"]
        require(
            marker["rank"] == rank
            and [ledger["ledger_index"] for ledger in ledgers]
            == list(range(rank, len(plan["ledgers"]), plan["key_tasks"]))
            and sum(ledger["selected_occurrences"] for ledger in ledgers) == len(selected),
            "Selection receipt does not cover the assigned ledgers",
        )
        return selected, marker

    with ThreadPoolExecutor(max_workers=12) as pool:
        tables, markers = zip(*pool.map(read_rank, range(plan["key_tasks"])), strict=True)
    selection = pa.concat_tables(tables)
    observed = Counter(map(str, selection["quality_bucket"].to_pylist()))
    require(
        len(selection) == plan["selected_occurrences"] and observed == plan["quality_counts"],
        "Selection does not reproduce frozen occurrence or quality totals",
    )
    return selection, list(markers)


def build_keys(plan: dict, digest: str, root: str, work: Path) -> None:
    selection, _ = load_selection(plan, digest, root)
    keys = selection.group_by("sha1_git").aggregate([("id", "count_distinct")])
    require(
        pc.all(pc.equal(keys["id_count_distinct"], 1)).as_py(), "One original byte identity has multiple canonical IDs"
    )
    table = keys.select(["sha1_git"]).sort_by("sha1_git")
    prefix = root + "/keys"
    receipt = {
        "plan_sha256": digest,
        "selected_occurrences": len(selection),
        "keys": write_table(table, work, "blobs.parquet", prefix, MAX_PART),
    }
    publish_marker(prefix + "/_complete.json", receipt)
    print(json.dumps({"selected_occurrences": len(selection), "distinct_blobs": len(table)}), flush=True)


def carrier_history(plan: dict, index: int) -> tuple[dict, list[dict]]:
    file = plan["provider_files"][index]
    marker = pinned_json(file["history_marker"], file["history_marker_sha256"], MIB)
    require(
        marker["complete"] is True
        and marker["scope"] == "provider_file_candidates"
        and marker["binding"]["source_sha256"] == plan["source_sha256"]
        and marker["binding"]["file_index"] == index
        and marker["binding"]["provider_path"] == file["path"]
        and (snapshot := marker["provider_snapshot"])["ETag"]
        and snapshot["size"] > 0,
        "Carrier original-byte audit does not match the pinned provider file",
    )
    excluded = []
    if plan["source"] == SOURCES[0]:
        audit = validate_empty_audit(marker["reader_audit"], file["path"], marker["raw_rows"], snapshot)
        excluded = audit["excluded_present_empty"]
        require(audit["total_rows"] == file["rows"], "Audited v1 input count differs")
    else:
        require(marker["raw_rows"] == file["rows"], "Audited v2 input count differs")
    return {"ETag": snapshot["ETag"], "size": snapshot["size"]}, excluded


def scan_identities(
    parquet: pq.ParquetFile, index: int, expected_rows: int, selected: set[str] | None, exclusions: list[dict]
) -> pa.Table:
    """Retain every physical row for selected blobs, or project all present blobs."""
    require(
        parquet.schema_arrow.equals(SCHEMA) and parquet.metadata.num_rows == expected_rows,
        "Carrier schema or row count differs",
    )
    excluded = {entry["raw_row"]: entry for entry in exclusions}
    witnessed_exclusions = set()
    rows = []
    offset = 0
    for batch in parquet.iter_batches(columns=IDENTITY_COLUMNS, batch_size=65_536, use_threads=False):
        git, plain, present = (batch.column(name) for name in IDENTITY_COLUMNS)
        require(not any(field.null_count for field in (git, plain, present)), "Carrier identity contains a null")
        for ordinal in excluded.keys() & range(offset, offset + batch.num_rows):
            row = ordinal - offset
            entry = excluded[ordinal]
            require(
                present[row].as_py() is True
                and git[row].as_py() == entry["expected_sha1_git"]
                and plain[row].as_py() == entry["expected_sha1"],
                "Audited empty exclusion differs",
            )
            witnessed_exclusions.add(ordinal)
        for row, blob in enumerate(git.to_pylist()):
            ordinal = row + offset
            if (selected is None or blob in selected) and ordinal not in excluded and present[row].as_py() is True:
                rows.append((bytes.fromhex(blob), bytes.fromhex(plain[row].as_py()), index, ordinal))
        offset += batch.num_rows
    require(
        offset == expected_rows and witnessed_exclusions == excluded.keys(),
        "Carrier scan does not cover the complete file or audited empty exclusions",
    )
    return pa.Table.from_arrays(
        [pa.array([row[i] for row in rows], type=field.type) for i, field in enumerate(CARRIER_FIELDS)],
        schema=CARRIER_FIELDS,
    )


def scan_worker(plan: dict, digest: str, root: str, rank: int, work: Path) -> None:
    keys = read_table(control(root + "/keys", digest)["keys"], pa.schema([("sha1_git", pa.binary(20))]), MAX_PART)
    selected = {value.hex() for value in keys["sha1_git"].to_pylist()}
    for index in range(rank, len(plan["provider_files"]), plan["scan_tasks"]):
        source = plan["provider_files"][index]
        prefix = f"{root}/carrier/file={index:06d}"
        snapshot, excluded = carrier_history(plan, index)
        positions = read_projected(
            source["path"],
            IDENTITY_COLUMNS,
            snapshot,
            partial(scan_identities, index=index, expected_rows=source["rows"], selected=selected, exclusions=excluded),
        )
        receipt = {
            "plan_sha256": digest,
            "file_index": index,
            "provider": source,
            "snapshot": snapshot,
            "excluded_present_empty": len(excluded),
            "positions": write_table(positions, work, "positions.parquet", prefix, MAX_SHARD_OUTPUT),
        }
        publish_marker(prefix + "/_complete.json", receipt)
        print(json.dumps({"file_index": index, "physical_witnesses": len(positions)}), flush=True)


def audit(plan: dict, digest: str, root: str, work: Path) -> None:
    """Read back all digests and independently reconcile physical and frozen occurrences."""
    seal_pin = plan["selection_seal"]
    seal = pinned_json(seal_pin["uri"], seal_pin["sha256"])
    summary_pin = plan["selection_summary"]
    require(
        seal["complete_frozen_selection"] is True
        and seal["cluster_id"] == plan["target_cluster"]
        and seal["objects"]["selection-summary.json"] == summary_pin,
        "Run binding does not reproduce the frozen selection seal",
    )
    summary = pinned_json(summary_pin["uri"], summary_pin["sha256"], 32 * MIB)
    require(
        summary["sources"][plan["source"]]
        == {key: plan[key] for key in ("ledgers", "quality_counts", "selected_occurrences")},
        "Run plan does not contain exactly the frozen source selection",
    )
    selection, selected_markers = load_selection(plan, digest, root)

    def read_file(index):
        marker = control(f"{root}/carrier/file={index:06d}", digest)
        table = read_table(marker["positions"], CARRIER_FIELDS, MAX_SHARD_OUTPUT)
        pin = plan["provider_files"][index]
        snapshot, excluded = carrier_history(plan, index)
        ordinals = table["file_row"].to_pylist()
        require(
            marker["provider"] == pin
            and marker["snapshot"] == snapshot
            and marker["file_index"] == index
            and marker["excluded_present_empty"] == len(excluded)
            and (
                not ordinals
                or (
                    set(table["file_index"].to_pylist()) == {index}
                    and 0 <= ordinals[0] <= ordinals[-1] < pin["rows"]
                    and all(left < right for left, right in pairwise(ordinals))
                    and not {entry["raw_row"] for entry in excluded}.intersection(ordinals)
                )
            ),
            "Audited carrier receipt differs from pinned coordinates",
        )
        return table, marker

    with ThreadPoolExecutor(max_workers=12) as pool:
        carriers, file_markers = zip(*pool.map(read_file, range(len(plan["provider_files"]))), strict=True)
    matches = pa.concat_tables(carriers)
    same_blob = matches.group_by("sha1_git").aggregate([("sha1", "count_distinct")])
    require(pc.all(pc.equal(same_blob["sha1_count_distinct"], 1)).as_py(), "Git blob SHA1 has conflicting byte identity")
    located = selection.join(same_blob.select(["sha1_git"]), keys="sha1_git", join_type="left semi")
    missing = selection.join(same_blob.select(["sha1_git"]), keys="sha1_git", join_type="left anti")
    require(len(located) + len(missing) == len(selection), "Carrier witness audit changed the number of occurrences")
    quality = Counter(map(str, located["quality_bucket"].to_pylist()))
    index_ref = write_table(matches, work, "carrier-index.parquet", root + "/audit", MAX_PART)
    missing_ref = write_table(missing, work, "missing.parquet", root + "/audit", MAX_PART)
    receipt = {
        "schema": SOURCE_SCHEMA,
        "source": plan["source"],
        "cluster": plan["target_cluster"],
        "selected_occurrences": len(selection),
        "quality_counts": dict(quality),
        "plan_sha256": digest,
        "selection_seal": plan["selection_seal"],
        "provider_files": len(file_markers),
        "provider_rows": sum(plan["carrier_row_counts"]),
        "provider_receipts_sha256": sha256(stable_json(file_markers)),
        "selection_receipts_sha256": sha256(stable_json(selected_markers)),
        "counts": {
            "selected_main_occurrences": len(located),
            "missing_occurrences": len(missing),
            "physical_carrier_witnesses": len(matches),
            "distinct_located_blobs": len(same_blob),
        },
        "complete_source_locators": len(missing) == 0,
        "complete_cluster": False,
        "identity_proof": "software-heritage-content",
        "coordinate_namespace": "marin_cached_original_byte_carrier_parquet_zero_based_row",
        "historical_repository_occurrence": "not_established",
        "carrier_index": index_ref,
        "missing": missing_ref,
        "selection_keys_prefix": root + "/selection",
    }
    uri = root + "/_complete.json" if not len(missing) else root + "/_partial.json"
    publish_marker(uri, receipt)
    print(json.dumps({"marker": uri, "sha256": sha256(stable_json(receipt)), "report": receipt}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "keys", "seal-keys", "scan", "audit"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--selection-dir", type=Path)
    parser.add_argument("--selection-seal")
    parser.add_argument("--selection-sha256")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--history-sha256")
    parser.add_argument("--output")
    parser.add_argument("--key-tasks", type=int)
    parser.add_argument("--scan-tasks", type=int)
    args = parser.parse_args()
    if args.stage == "plan":
        make_plan(args)
        return
    plan = pinned_json(args.plan, args.plan_sha256, MAX_PLAN)
    require(
        plan["schema"] == PLAN_SCHEMA and plan["worker_sha256"] == sha256(Path(__file__).read_bytes()),
        "The versioned replay worker differs from this plan",
    )
    root = f"{plan['output_root']}/plan={args.plan_sha256}"
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with TemporaryDirectory(prefix="software-heritage-locators-") as directory:
        work = Path(directory)
        if args.stage in {"keys", "scan"}:
            job = get_job_info()
            tasks = plan["key_tasks" if args.stage == "keys" else "scan_tasks"]
            require(job is not None and job.num_tasks == tasks, "Replica count differs from replay plan")
            worker = selection_worker if args.stage == "keys" else scan_worker
            worker(plan, args.plan_sha256, root, job.task_index, work)
        else:
            action = build_keys if args.stage == "seal-keys" else audit
            action(plan, args.plan_sha256, root, work)


if __name__ == "__main__":
    main()
