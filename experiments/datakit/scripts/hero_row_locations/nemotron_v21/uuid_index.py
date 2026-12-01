# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extract retained UUIDs from bounded ledger batches and seal audited indexes."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.store import normalized_provider_uuids
from experiments.datakit.store.normalized_provider_uuids import (
    NATIVE_UUID_BINDING_SCHEMA,
    ProviderUuidShard,
    append_provider_uuid_binding_group,
    initialize_provider_uuid_index,
    native_uuid_binding_digest,
    read_normalized_provider_uuids,
    summarize_provider_uuid_index,
)

HISTORICAL_TARGET_CLUSTER = 22
MIB = 1024**2
GIB = 1024**3
METADATA_CAP = 2 * MIB
LEDGER_CAP = 8 * MIB
MAX_LEDGER_CAP = 16 * MIB
BATCH_ARTIFACT_CAP = 64 * MIB
INDEX_CAP = 512 * MIB
MAX_BATCH_ROWS = 1_000_000
MAX_BATCH_BYTES = GIB
MAX_BATCH_SHARDS = 16
MAX_SHARD_BYTES = 64 * MIB
MAX_WORK_SECONDS = 7200
CHUNK = MIB
SELECTED_COLUMNS = ("id", "marin_source", "cluster_id", "quality_bucket", "normalized_shard", "normalized_row")
PACKED_SCHEMA = NATIVE_UUID_BINDING_SCHEMA.append(pa.field("ledger_index", pa.int64(), nullable=False))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stable_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(uri, cap):
    fs, key = filesystem_for(str(uri))
    with fs.open(key, "rb") as stream:
        result = stream.read(cap + 1)
    require(len(result) <= cap, f"Read exceeds the {cap}-byte cap: {uri}")
    return result


def pinned_json(uri, expected, cap=METADATA_CAP):
    raw = read_bytes(uri, cap)
    require(sha256(raw) == expected, f"Pinned JSON digest mismatch: {uri}")
    return json.loads(raw)


def snapshot(uri):
    fs, key = filesystem_for(uri)
    if hasattr(fs, "invalidate_cache"):
        fs.invalidate_cache(key)
    info = fs.info(key)
    return {field: str(info[field]) for field in ("size", "ETag", "etag", "version_id", "mtime") if field in info}


def transfer(reader, writer, cap):
    digest = hashlib.sha256()
    size = 0
    while block := reader.read(min(CHUNK, cap - size + 1)):
        size += len(block)
        require(size <= cap, f"Transfer exceeds the {cap}-byte cap")
        digest.update(block)
        if writer is not None:
            writer.write(block)
    return size, digest.hexdigest()


def download(uri, destination, size, digest, cap):
    require(0 < size <= cap, f"Invalid archived object size: {uri}")
    fs, key = filesystem_for(uri)
    require(fs.size(key) == size, f"Archived object size changed: {uri}")
    with fs.open(key, "rb") as source, destination.open("wb") as target:
        actual = transfer(source, target, size)
    require(actual == (size, digest), f"Archived object digest changed: {uri}")


def upload_content(source, output_root, name, cap):
    with source.open("rb") as stream:
        size, digest = transfer(stream, None, cap)
    uri = f"{output_root}/sha256={digest}/{name}"
    fs, key = filesystem_for(uri)
    if not fs.exists(key):
        fs.makedirs(key.rsplit("/", 1)[0], exist_ok=True)
        with source.open("rb") as stream, fs.open(key, "wb") as target:
            require(transfer(stream, target, cap) == (size, digest), f"Local file changed: {source}")
    with fs.open(key, "rb") as stream:
        require(transfer(stream, None, size) == (size, digest), f"Output readback differs: {uri}")
    return {"path": uri, "size": size, "sha256": digest}


def publish_marker(uri, report):
    raw = stable_json(report)
    require(len(raw) <= METADATA_CAP, f"Marker exceeds read budget: {uri}")
    fs, key = filesystem_for(uri)
    if fs.exists(key):
        require(read_bytes(uri, METADATA_CAP) == raw, f"Conflicting sealed receipt: {uri}")
        return
    fs.makedirs(key.rsplit("/", 1)[0], exist_ok=True)
    with fs.open(key, "wb") as stream:
        stream.write(raw)
    require(read_bytes(uri, METADATA_CAP) == raw, f"Marker readback differs: {uri}")


def load_job(plan_path, plan_sha, source_name, output):
    manifest = pinned_json(plan_path, plan_sha)
    matches = [source for source in manifest["sources"] if source["source"] == source_name]
    require(len(matches) == 1, "Source must occur exactly once in the production plan")
    target_cluster = manifest.get("target_cluster", HISTORICAL_TARGET_CLUSTER)
    require(type(target_cluster) is int and target_cluster >= 0, "Invalid frozen target cluster")
    source = {**matches[0], "target_cluster": target_cluster}
    ledger_ref = source["ledger_manifest"]
    providers = source["provider_manifest"]
    ledger_plan = pinned_json(plan_path.parent / Path(ledger_ref["path"]).name, ledger_ref["sha256"], 64 * MIB)
    provider_plan = pinned_json(plan_path.parent / Path(providers["path"]).name, providers["sha256"], 32 * MIB)
    for inventory in (provider_plan, ledger_plan):
        require(
            inventory["source"] == source_name and inventory["source_sha256"] == source["source_sha256"],
            "Input inventory belongs to a different source",
        )
    require(provider_plan["plan_sha256"] == manifest["plan_sha256"], "Candidate inventory has stale plan")
    require(ledger_plan["normalized_uuid_field"] == source["normalized_uuid_field"], "UUID column differs")
    ledgers = {entry["index"]: entry for entry in ledger_plan["ledgers"]}
    partitions = {part["batch"]: part for part in ledger_plan["normalized_uuid_partitions"]}
    partitioned = [index for part in partitions.values() for index in part["items"]]
    require(
        len(ledgers) == len(ledger_plan["ledgers"]) == len(partitioned) == source["selected_ledgers"]
        and set(partitioned) == ledgers.keys(),
        "Ledger partition has missing or repeated entries",
    )
    require(list(partitions) == list(range(source["normalized_uuid_partitions"])), "Partitions differ from plan")
    for part in partitions.values():
        charges = [ledgers[index]["provisioned_normalized_uuid_bytes"] for index in part["items"]]
        limit = sum(charges)
        require(
            0 < len(part["items"]) <= MAX_BATCH_SHARDS
            and 0 < limit <= MAX_BATCH_BYTES
            and limit == part["provisioned_bytes"]
            and all(0 < charge <= MAX_SHARD_BYTES for charge in charges),
            "Partition exceeds its frozen read envelope",
        )
    require(
        sum(ledger["selected_occurrences"] for ledger in ledgers.values())
        == source["selected_occurrences"]
        == provider_plan["selected_occurrences"],
        "Ledger counts differ from frozen source count",
    )
    historical = {
        key: provider_plan[key]
        for key in (
            "historical_selected_index_marker",
            "historical_selected_index_marker_sha256",
            "historical_selected_index_sha256",
        )
    }
    binding = {
        "worker_sha256": sha256(Path(__file__).read_bytes()),
        "native_uuid_helper_sha256": sha256(Path(normalized_provider_uuids.__file__).read_bytes()),
        "production_plan_sha256": plan_sha,
        "plan_sha256": manifest["plan_sha256"],
        "source": source_name,
        "source_sha256": source["source_sha256"],
        "normalized_artifact_sha256": source["normalized_artifact_sha256"],
        "provider_inventory_sha256": providers["sha256"],
        "ledger_inventory_sha256": ledger_ref["sha256"],
        **historical,
    }
    binding_sha = sha256(stable_json(binding))
    return source, ledgers, partitions, binding, binding_sha, f"{output.rstrip('/')}/uuid-index/binding={binding_sha}"


def selected_ledger(source, ledger, *, max_bytes=LEDGER_CAP):
    require(type(max_bytes) is int and 0 < max_bytes <= MAX_LEDGER_CAP, "Invalid selected ledger byte cap")
    target_cluster = source["target_cluster"]
    ledger_marker = read_bytes(ledger["selection_marker"], METADATA_CAP)
    marker = json.loads(ledger_marker)
    normalized = marker["manifest"]["normalized"]
    relative = normalized.removeprefix(source["normalized_main_output_dir"] + "/")
    require(
        relative != normalized and relative == ledger["cluster_path"].rsplit("/", 1)[-1],
        f"Ledger does not name a shard in the frozen normalized main directory: {normalized}",
    )
    require(
        marker["manifest"]["marin_source"] == source["source"]
        and marker["target_cluster"] == target_cluster
        and marker["output"] == ledger["selection_ledger"]
        and marker["ordered_occurrences_sha256"] == ledger["ordered_occurrences_sha256"]
        and marker["selected_occurrences"] == ledger["selected_occurrences"]
        and marker["quality_counts"] == ledger["quality_counts"],
        "Selection marker differs from ledger inventory",
    )
    raw = read_bytes(ledger["selection_ledger"], max_bytes)
    parquet = pq.ParquetFile(pa.BufferReader(raw), pre_buffer=False)
    require(parquet.metadata.num_rows == ledger["selected_occurrences"], "Selection Parquet row count differs")
    selected = parquet.read(columns=SELECTED_COLUMNS, use_threads=False)
    positions = selected["normalized_row"].to_pylist()
    require(
        selected.num_rows == ledger["selected_occurrences"]
        and set(selected["marin_source"].to_pylist()) == {source["source"]}
        and set(selected["cluster_id"].to_pylist()) == {target_cluster}
        and set(selected["normalized_shard"].to_pylist()) == {normalized}
        and Counter(map(str, selected["quality_bucket"].to_pylist())) == ledger["quality_counts"]
        and all(type(row) is int and row >= 0 for row in positions)
        and all(previous < current for previous, current in pairwise(positions)),
        "Selection bytes differ from the frozen source, coordinate order, or quality counts",
    )
    dupe = source["normalized_duplicate_output_dir"] + "/" + relative
    return selected, normalized, dupe, sha256(ledger_marker), sha256(raw)


def check_normalized_artifact(source):
    pinned_json(source["normalized_artifact"], source["normalized_artifact_sha256"])


def read_batch(path, report, part, binding_sha, ledgers):
    require(
        report["complete_uuid_batch"] is True
        and report["binding_sha256"] == binding_sha
        and report["batch"] == part["batch"]
        and report["ledger_indices"] == part["items"],
        "Sealed shard batch differs from the frozen binding",
    )
    rows = report["ledgers"]
    require([row["index"] for row in rows] == part["items"], "Batch receipt omits or repeats a ledger")
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        count = parquet.metadata.num_rows
        require(
            count == report["binding_rows"] == sum(row["binding_rows"] for row in rows)
            and 0 < count <= MAX_BATCH_ROWS
            and parquet.schema_arrow.equals(PACKED_SCHEMA),
            "UUID batch Parquet shape is invalid",
        )
        packed = parquet.read(use_threads=False)
    prior = 0
    for row in rows:
        ledger = ledgers[row["index"]]
        require(
            row["selected_main_rows"] == ledger["selected_occurrences"]
            and row["selected_order_sha256"] == ledger["ordered_occurrences_sha256"]
            and 0 <= row["projected_column_bytes"] <= ledger["provisioned_normalized_uuid_bytes"]
            and row["quality_counts"] == ledger["quality_counts"],
            "Batch row differs from frozen ledger",
        )
        count = row["binding_rows"]
        table = packed.slice(prior, count)
        require(set(table["ledger_index"].to_pylist()) == {row["index"]}, "UUID batch ledger tags are invalid")
        bindings = table.select(NATIVE_UUID_BINDING_SCHEMA.names)
        require(
            native_uuid_binding_digest(bindings) == row["ordered_bindings_sha256"],
            "UUID batch digest differs from ledger receipt",
        )
        prior += count
        yield ProviderUuidShard(str(row["index"]), bindings, row["ordered_bindings_sha256"], row["selected_main_rows"])


def extract(source, ledgers, part, binding_sha, root, scratch_dir, work_seconds=MAX_WORK_SECONDS):
    deadline = monotonic() + work_seconds
    batch = part["batch"]
    prefix = f"{root}/batches/{batch:05d}"
    marker = f"{prefix}/_complete.json"
    check_normalized_artifact(source)
    fs, key = filesystem_for(marker)
    with TemporaryDirectory(prefix="hero-nemotron-uuid-batch-", dir=scratch_dir) as work:
        local = Path(work) / "bindings.parquet"
        if fs.exists(key):
            report = json.loads(read_bytes(marker, METADATA_CAP))
            load_sealed_batch(local, report, prefix, part, binding_sha, ledgers)
            return report
        rows = []
        count = 0
        with pq.ParquetWriter(local, PACKED_SCHEMA, compression="zstd") as writer:
            for index in part["items"]:
                require(monotonic() < deadline, f"Extraction time cap before ledger {index}")
                ledger = ledgers[index]
                selected, main, dupes, marker_sha, ledger_sha = selected_ledger(source, ledger)
                before = (snapshot(main), snapshot(dupes))
                bindings, receipt = read_normalized_provider_uuids(
                    selected,
                    main,
                    dupes,
                    source["normalized_uuid_field"],
                    expected_order_sha256=ledger["ordered_occurrences_sha256"],
                    max_read_bytes=ledger["provisioned_normalized_uuid_bytes"],
                )
                require(
                    before
                    == (snapshot(main), snapshot(dupes))
                    == (receipt["normalized_snapshot"], receipt["duplicate_snapshot"]),
                    f"Normalized input changed while reading ledger {index}",
                )
                count += bindings.num_rows
                require(count <= MAX_BATCH_ROWS, "Batch retained UUID count exceeds memory budget")
                identifier = pa.array([index] * bindings.num_rows, type=pa.int64())
                writer.write_table(bindings.append_column(PACKED_SCHEMA.field("ledger_index"), identifier))
                rows.append(
                    {
                        **receipt,
                        "index": index,
                        "binding_rows": bindings.num_rows,
                        "selection_marker_sha256": marker_sha,
                        "selection_ledger_sha256": ledger_sha,
                        "quality_counts": ledger["quality_counts"],
                    }
                )
        check_normalized_artifact(source)
        report = {
            "complete_uuid_batch": True,
            "binding_sha256": binding_sha,
            "batch": batch,
            "ledger_indices": part["items"],
            "ledgers": rows,
            "binding_rows": count,
        }
        list(read_batch(local, report, part, binding_sha, ledgers))
        report["bindings"] = upload_content(local, prefix, "bindings.parquet", BATCH_ARTIFACT_CAP)
        publish_marker(marker, report)
        return report


def load_sealed_batch(local, report, prefix, part, binding_sha, ledgers):
    payload = report["bindings"]
    require(
        payload["path"] == f"{prefix}/sha256={payload['sha256']}/bindings.parquet",
        "UUID batch receipt points outside its content-addressed location",
    )
    download(payload["path"], local, payload["size"], payload["sha256"], BATCH_ARTIFACT_CAP)
    return list(read_batch(local, report, part, binding_sha, ledgers))


def reconcile_selected(index, historical, expected_occurrences, expected_distinct):
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=rw", uri=True)) as connection:
        connection.execute("ATTACH DATABASE ? AS historical", (historical.resolve().as_uri() + "?mode=ro",))
        historical_counts = connection.execute("SELECT SUM(occurrences),COUNT(*) FROM historical.selected").fetchone()
        observed_counts = connection.execute("SELECT SUM(occurrences),COUNT(*) FROM observed").fetchone()
        require(
            historical_counts == observed_counts == (expected_occurrences, expected_distinct),
            "Canonical selection totals differ from historical index",
        )
        mismatch = connection.execute(
            "SELECT 1 FROM historical.selected h LEFT JOIN observed o USING (id) "
            "WHERE o.id IS NULL OR o.occurrences != h.occurrences LIMIT 1"
        ).fetchone()
        require(mismatch is None, "Canonical selected IDs or their multiplicity differ from historical index")
        unmatched = connection.execute(
            "SELECT 1 FROM records r LEFT JOIN observed o USING (id) WHERE o.id IS NULL LIMIT 1"
        ).fetchone()
        main = connection.execute("SELECT COUNT(DISTINCT id) FROM records WHERE is_main=1").fetchone()[0]
        require(unmatched is None and main == expected_distinct, "Retained UUIDs do not cover the exact selected IDs")
        with connection:
            connection.execute("DROP TABLE observed")
        require(connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0, "WAL checkpoint blocked")
        require(connection.execute("PRAGMA quick_check").fetchone() == ("ok",), "SQLite integrity check failed")


def reduce_batches(source, ledgers, partitions, binding, binding_sha, root, scratch_dir, work_seconds):
    deadline = monotonic() + work_seconds
    check_normalized_artifact(source)
    historical_marker = pinned_json(
        binding["historical_selected_index_marker"], binding["historical_selected_index_marker_sha256"]
    )
    require(
        historical_marker["binding"] == {"source_sha256": source["source_sha256"]}
        and historical_marker["index_sha256"] == binding["historical_selected_index_sha256"]
        and historical_marker["selected_occurrences"] == source["selected_occurrences"],
        "Archived selected-index marker differs from frozen source",
    )
    summaries = []
    quality = Counter()
    with TemporaryDirectory(prefix="hero-nemotron-uuid-reduce-", dir=scratch_dir) as work:
        work = Path(work)
        index = work / "uuid.sqlite"
        output_marker = f"{root}/_complete.json"
        fs, key = filesystem_for(output_marker)
        if fs.exists(key):
            completed = json.loads(read_bytes(output_marker, METADATA_CAP))
            payload = completed["index"]
            require(
                completed["complete_uuid_index"] is True
                and completed["binding"] == binding
                and completed["binding_sha256"] == binding_sha
                and completed["historical_selected_multiset_verified"] is True
                and completed["historical_distinct_ids"] == historical_marker["distinct_ids"]
                and completed["quality_counts"] == source["expected_quality_counts"]
                and [entry["batch"] for entry in completed["batches"]] == list(partitions)
                and payload["path"] == f"{root}/sha256={payload['sha256']}/uuid.sqlite",
                "Existing source UUID index does not match the frozen inputs",
            )
            download(payload["path"], index, payload["size"], payload["sha256"], INDEX_CAP)
            require(
                summarize_provider_uuid_index(str(index), binding_sha) == completed["summary"],
                "Existing source UUID index differs from its sealed receipt",
            )
            return completed
        historical = work / "historical.sqlite"
        history_fs, history_key = filesystem_for(historical_marker["index_path"])
        download(
            historical_marker["index_path"],
            historical,
            history_fs.size(history_key),
            historical_marker["index_sha256"],
            INDEX_CAP,
        )
        initialize_provider_uuid_index(str(index), binding_sha)
        with closing(sqlite3.connect(index)) as connection, connection:
            connection.execute("CREATE TABLE observed (id BLOB PRIMARY KEY, occurrences INTEGER NOT NULL) WITHOUT ROWID")
        for batch, part in partitions.items():
            require(monotonic() < deadline, f"Reduction time cap before batch {batch}")
            prefix = f"{root}/batches/{batch:05d}"
            marker = f"{prefix}/_complete.json"
            raw = read_bytes(marker, METADATA_CAP)
            report = json.loads(raw)
            shards = load_sealed_batch(work / "bindings.parquet", report, prefix, part, binding_sha, ledgers)
            result = append_provider_uuid_binding_group(
                str(index),
                binding_sha,
                shards,
                max_group_rows=MAX_BATCH_ROWS,
                transaction_rows=50_000,
                work_deadline=deadline,
            )
            require(result["complete_group"], f"Reduction time cap during batch {batch}")
            with closing(sqlite3.connect(index)) as connection, connection:
                for shard in shards:
                    bindings = shard.bindings
                    main_ids = bindings.filter(pc.equal(bindings["normalized_branch"], "main"))["id"]
                    connection.executemany(
                        "INSERT INTO observed VALUES (?,1) ON CONFLICT(id) DO UPDATE SET occurrences=occurrences+1",
                        ((identity,) for identity in main_ids.to_pylist()),
                    )
            summaries.append({"batch": batch, "marker": marker, "marker_sha256": sha256(raw)})
            for row in report["ledgers"]:
                quality.update(row["quality_counts"])
        summary = summarize_provider_uuid_index(str(index), binding_sha)
        require(
            summary["indexed_shards"] == source["selected_ledgers"]
            and summary["selected_main_rows"] == source["selected_occurrences"]
            and quality == source["expected_quality_counts"],
            "Full UUID index differs from frozen source totals",
        )
        reconcile_selected(index, historical, source["selected_occurrences"], historical_marker["distinct_ids"])
        check_normalized_artifact(source)
        report = {
            "complete_uuid_index": True,
            "complete_source_locators": False,
            "complete_source": False,
            "binding": binding,
            "binding_sha256": binding_sha,
            "quality_counts": dict(quality),
            "summary": summary,
            "historical_distinct_ids": historical_marker["distinct_ids"],
            "historical_selected_multiset_verified": True,
            "batches": summaries,
            "index": upload_content(index, root, "uuid.sqlite", INDEX_CAP),
        }
        publish_marker(output_marker, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "extract"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True, help="Explicit local directory or reserved source S3 prefix")
    parser.add_argument("--scratch", type=Path, default=Path("/tmp"))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--work-seconds", type=int, default=MAX_WORK_SECONDS)
    args = parser.parse_args()
    source, ledgers, parts, _, binding_sha, root = load_job(args.plan, args.plan_sha256, args.source, args.output)
    if args.mode == "plan":
        print(
            json.dumps(
                {
                    "source": source["source"],
                    "binding_sha256": binding_sha,
                    "root": root,
                    "batches": len(parts),
                    "ledgers": len(ledgers),
                    "occurrences": source["selected_occurrences"],
                    "provisioned_normalized_uuid_bytes": sum(part["provisioned_bytes"] for part in parts.values()),
                }
            )
        )
        return
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    require(0 < args.work_seconds <= MAX_WORK_SECONDS, "Worker must use the planned time cap")
    if "://" in args.output:
        require(args.output == source["reserved_output_prefix"], "Remote output must use the reserved source prefix")
    require(args.batch in parts, "Extract requires one existing UUID batch")
    report = extract(source, ledgers, parts[args.batch], binding_sha, root, args.scratch, args.work_seconds)
    print(
        json.dumps(
            {
                "marker": f"{root}/batches/{args.batch:05d}/_complete.json",
                "marker_sha256": sha256(stable_json(report)),
                **{
                    key: report[key] for key in ("binding_sha256", "batch", "ledger_indices", "binding_rows", "bindings")
                },
            }
        )
    )


if __name__ == "__main__":
    main()
