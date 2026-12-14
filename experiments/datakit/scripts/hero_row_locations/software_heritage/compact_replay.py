# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile all-cluster Software Heritage keys against original carrier rows."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from iris.cluster.client.job_info import get_job_info

from experiments.datakit.scripts.hero_row_locations.compact_selection_keys import load_source_index
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.software_heritage import compact_keys, project_carriers
from experiments.datakit.scripts.hero_row_locations.software_heritage.replay import (
    CARRIER_FIELDS,
    MAX_PLAN,
    PRIVATE,
    read_table,
    write_table,
)

PLAN_SCHEMA = "hero-software-heritage-compact-replay-plan-v1"
PROJECTION_SCHEMA = "hero-software-heritage-source-projection-seal-v1"
SOURCE_SCHEMA = "hero-compact-source-locator-seal-v1"
PARTITIONS = project_carriers.PARTITIONS
MAX_TASK_RECEIPT = 2 * MIB
MAX_ARTIFACT = 256 * MIB
SELECTED_COORDINATE = ("ledger_index", "normalized_row")
CARRIER_COORDINATE = ("file_index", "file_row")


def quality_counts(table: pa.Table) -> dict:
    """Count occurrences, including repeated IDs, in each frozen cluster and bucket."""
    counts = {}
    for row in table.group_by(["cluster_id", "quality_bucket"]).aggregate([("id", "count")]).to_pylist():
        counts.setdefault(str(row["cluster_id"]), {})[str(row["quality_bucket"])] = row["id_count"]
    return counts


def add_counts(counts: Counter, additions: dict) -> None:
    counts.update(
        {(cluster, bucket): value for cluster, buckets in additions.items() for bucket, value in buckets.items()}
    )


def nested_counts(counts: Counter) -> dict:
    nested = {}
    for (cluster, bucket), value in counts.items():
        nested.setdefault(cluster, {})[bucket] = value
    return nested


def checked_parts(report: dict, prefix: str) -> dict:
    parts = report["parts"]
    for name, ref in parts.items():
        partition = int(name)
        require(
            str(partition) == name
            and 0 <= partition < PARTITIONS
            and len(ref["sha256"]) == 64
            and ref["path"] == f"{prefix}/partition={partition:03d}/sha256={ref['sha256']}/part-{partition:03d}.parquet"
            and 0 < ref["size"] <= MAX_ARTIFACT
            and ref["rows"] > 0,
            "Invalid content-addressed carrier replay input",
        )
    return parts


def prepare(plan: dict, reference_sha: str, selection: dict, projection_pin: dict, keys_root: str, output: str) -> dict:
    """Bind all normalized and original carrier partitions to one frozen locator run."""
    source = plan["source"]
    file_rows = plan["carrier_row_counts"]
    project_carriers.validate_reference(plan, 1)
    source_index, index = load_source_index(selection["uri"], selection["sha256"], source)
    shards = index["shards"]
    provider = pinned_json(projection_pin["uri"], projection_pin["sha256"])
    tasks = provider["tasks"]
    require(
        provider["schema"] == PROJECTION_SCHEMA
        and provider["source"] == source
        and provider["reference_plan_sha256"] == reference_sha
        and provider["partitions"] == PARTITIONS
        and provider["complete_provider_projection"] is True
        and provider["original_provider_files"] == len(file_rows)
        and provider["original_provider_rows"] == sum(file_rows)
        and len({task["uri"] for task in tasks}) == len(tasks) > 0,
        "Provider receipt belongs to another carrier scope",
    )
    key_binding = json.loads(read_bytes(f"{keys_root}/task=00000/_complete.json", MAX_TASK_RECEIPT))["binding"]
    key_tasks = key_binding["task_count"]
    require(
        key_binding
        == {
            "selection_seal": selection,
            "reference_plan_sha256": reference_sha,
            "source": source,
            "task_count": key_tasks,
            "partitions": PARTITIONS,
        }
        and 0 < key_tasks <= len(shards),
        "Keys belong to another frozen selection or source",
    )

    def read_key_parts(rank: int) -> dict:
        prefix = f"{keys_root}/task={rank:05d}"
        receipt = json.loads(read_bytes(prefix + "/_complete.json", MAX_TASK_RECEIPT))
        members = receipt["ledgers"]
        ordinals = list(range(rank, len(shards), key_tasks))
        require(
            receipt["schema"] == compact_keys.SCHEMA
            and receipt["binding"] == key_binding
            and receipt["source_index"] == source_index
            and receipt["task_index"] == rank
            and [item["ledger_index"] for item in members] == ordinals,
            "Carrier key task does not cover its assigned source shards",
        )
        for item, ordinal in zip(members, ordinals, strict=True):
            shard = shards[ordinal]
            quality = shard["selected_quality_counts"]
            require(
                item["marker_sha256"] == shard["marker_sha256"]
                and item["ledger_sha256"] == shard["output"]["sha256"]
                and item["selected_quality_counts"] == quality
                and item["rows"] == sum(sum(buckets.values()) for buckets in quality.values()),
                "Carrier keys changed a frozen source shard or its selected counts",
            )
        parts = checked_parts(receipt, prefix)
        require(sum(ref["rows"] for ref in parts.values()) == sum(item["rows"] for item in members), "Lost keys")
        return parts

    def read_provider_parts(rank: int) -> dict:
        pin = tasks[rank]
        report = pinned_json(pin["uri"], pin["sha256"], MAX_TASK_RECEIPT)
        require(
            report["schema"] == project_carriers.SCHEMA
            and report["source"] == source
            and report["reference_plan_sha256"] == reference_sha
            and report["partitions"] == PARTITIONS
            and report["task_count"] == len(tasks)
            and report["task_index"] == rank
            and [item["index"] for item in report["files"]] == list(range(rank, len(file_rows), len(tasks))),
            "Carrier projection omitted an original file",
        )
        parts = checked_parts(report, pin["uri"].removesuffix("/_complete.json"))
        require(sum(ref["rows"] for ref in parts.values()) == pin["rows"], "Lost original carrier witnesses")
        return parts

    with ThreadPoolExecutor(max_workers=12) as pool:
        key_parts = list(pool.map(read_key_parts, range(key_tasks)))
        provider_parts = list(pool.map(read_provider_parts, range(len(tasks))))
    expected = Counter()
    normalized_rows = []
    for shard in shards:
        add_counts(expected, shard["selected_quality_counts"])
        normalized_rows.append(shard["normalized_rows"])
    return {
        "schema": PLAN_SCHEMA,
        "binding": {
            "source": source,
            "kind": "software-heritage-content",
            "selection_seal": selection,
            "source_index": source_index,
            "provider_projection": projection_pin,
            "sidecar_proof": None,
            "reference_plan_sha256": reference_sha,
            "worker_sha256": sha256(Path(__file__).read_bytes()),
        },
        "root": output,
        "selected_occurrences": sum(expected.values()),
        "quality_counts_by_cluster": nested_counts(expected),
        "normalized_rows": normalized_rows,
        "file_rows": file_rows,
        "provider_rows": provider["original_provider_rows"],
        "projected_witnesses": provider["projected_physical_witnesses"],
        "parts": [
            {
                "keys": [task[key] for task in key_parts if key in task],
                "provider": [task[key] for task in provider_parts if key in task],
            }
            for key in map(str, range(PARTITIONS))
        ],
    }


def check_ordinals(table: pa.Table, field: str, row_field: str, bounds: list[int]) -> None:
    if len(table):
        indices = table[field].to_numpy()
        rows = table[row_field].to_numpy()
        require(
            indices.min() >= 0
            and indices.max() < len(bounds)
            and rows.min() >= 0
            and np.all(rows < np.asarray(bounds)[indices]),
            "A replay coordinate is outside its pinned file",
        )
        require(
            len(table.group_by([field, row_field]).aggregate([])) == len(table),
            "One replay coordinate appears multiple times",
        )


def reconcile(
    selected: pa.Table, carrier: pa.Table, normalized_rows: list[int], file_rows: list[int]
) -> tuple[dict[str, pa.Table], dict]:
    """Maintain selected multiplicities and keep all original candidates for each blob."""
    check_ordinals(selected, *SELECTED_COORDINATE, normalized_rows)
    check_ordinals(carrier, *CARRIER_COORDINATE, file_rows)
    blobs = selected.group_by("sha1_git").aggregate([("id", "count_distinct")])
    require(pc.all(pc.equal(blobs["id_count_distinct"], 1)).as_py() is not False, "Blob has conflicting canonical IDs")
    matches = carrier.join(blobs.select(["sha1_git"]), keys="sha1_git", join_type="left semi")
    witnesses = matches.group_by("sha1_git").aggregate([("sha1", "count_distinct"), ("sha1", "count")])
    require(pc.all(pc.equal(witnesses["sha1_count_distinct"], 1)).as_py() is not False, "Blob has conflicting bytes")
    matched_ids = witnesses.select(["sha1_git"])
    matched = selected.join(matched_ids, keys="sha1_git", join_type="left semi")
    missing = selected.join(matched_ids, keys="sha1_git", join_type="left anti")
    require(len(matched) + len(missing) == len(selected), "Carrier join changed frozen multiplicities")
    choices = dict(zip(witnesses["sha1_git"].to_pylist(), witnesses["sha1_count"].to_pylist(), strict=True))
    counts = {
        "selected_occurrences": len(selected),
        "matched_occurrences": len(matched),
        "unmatched_occurrences": len(missing),
        "projected_witnesses": len(carrier),
        "matched_physical_witnesses": len(matches),
        "ambiguous_matched_occurrences": sum(choices[key] > 1 for key in matched["sha1_git"].to_pylist()),
        "matched_quality_counts_by_cluster": quality_counts(matched),
        "unmatched_quality_counts_by_cluster": quality_counts(missing),
    }
    tables = {
        "matched": matched.sort_by([(field, "ascending") for field in SELECTED_COORDINATE]),
        "missing": missing.sort_by([(field, "ascending") for field in SELECTED_COORDINATE]),
        "carrier": matches.sort_by([(field, "ascending") for field in CARRIER_COORDINATE]),
    }
    return tables, counts


def read_parts(refs: list[dict], schema: pa.Schema, partition: int) -> pa.Table:
    with ThreadPoolExecutor(max_workers=8) as pool:
        tables = list(pool.map(lambda ref: read_table(ref, schema, MAX_ARTIFACT), refs))
    table = pa.concat_tables(tables) if tables else pa.Table.from_batches([], schema=schema)
    require(all(not table[column].null_count for column in table.column_names), "Null replay field")
    for chunk in table["sha1_git"].chunks:
        if len(chunk):
            raw = np.frombuffer(chunk.buffers()[1], dtype=np.uint8, offset=chunk.offset * 20, count=len(chunk) * 20)
            require(np.all(raw[::20] == partition), "Carrier key is in the wrong partition")
    return table


def partition_replay(plan: dict, digest: str, partition: int, work: Path, *, audit: bool) -> None:
    entry = plan["parts"][partition]
    selected = read_parts(entry["keys"], compact_keys.KEYS, partition)
    carrier = read_parts(entry["provider"], CARRIER_FIELDS, partition)
    tables, counts = reconcile(selected, carrier, plan["normalized_rows"], plan["file_rows"])
    prefix = f"{plan['root']}/partition={partition:03d}"
    output_uri = prefix + "/join.json"
    identity = {"plan_sha256": digest, "partition": partition, "counts": counts}
    if audit:
        raw = read_bytes(output_uri, MIB)
        receipt = json.loads(raw)
        require(all(receipt[name] == value for name, value in identity.items()), "Carrier join counts changed")
        for name, table in tables.items():
            prior = read_table(receipt["artifacts"][name], table.schema, MAX_ARTIFACT)
            require(prior.equals(table), f"Carrier join readback differs for {name}")
        publish_marker(prefix + "/audit.json", {**identity, "join_sha256": sha256(raw)})
    else:
        artifacts = {
            name: write_table(table, work, name + ".parquet", prefix, MAX_ARTIFACT) for name, table in tables.items()
        }
        publish_marker(output_uri, {**identity, "artifacts": artifacts})


def seal(
    plan: dict,
    digest: str,
    *,
    coordinate_namespace: str = "marin_cached_original_byte_carrier_parquet_zero_based_row",
    historical_repository_occurrence: str = "unestablished",
) -> dict:
    """Reconcile every independent partition audit against the frozen source denominator."""

    def check(partition: int) -> tuple[dict, dict]:
        prefix = f"{plan['root']}/partition={partition:03d}"
        audit_uri, join_uri = prefix + "/audit.json", prefix + "/join.json"
        raw = read_bytes(audit_uri, MIB)
        audit = json.loads(raw)
        join = pinned_json(join_uri, audit["join_sha256"])
        require(
            audit["plan_sha256"] == join["plan_sha256"] == digest
            and audit["partition"] == join["partition"] == partition
            and audit["counts"] == join["counts"],
            "Missing independent audit of the exact carrier join",
        )
        pin = {"audit": {"uri": audit_uri, "sha256": sha256(raw)}, "locators": join["artifacts"]}
        return pin, join["counts"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        partitions, reports = zip(*pool.map(check, range(PARTITIONS)), strict=True)
    matched, missing, totals = Counter(), Counter(), Counter()
    for report in reports:
        add_counts(matched, report["matched_quality_counts_by_cluster"])
        add_counts(missing, report["unmatched_quality_counts_by_cluster"])
        totals.update({key: value for key, value in report.items() if isinstance(value, int)})
    require(
        nested_counts(matched + missing) == plan["quality_counts_by_cluster"]
        and totals["selected_occurrences"] == plan["selected_occurrences"]
        and totals["matched_occurrences"] == sum(matched.values())
        and totals["unmatched_occurrences"] == sum(missing.values())
        and totals["projected_witnesses"] == plan["projected_witnesses"],
        "Locator audits do not close the frozen or original-witness counts",
    )
    receipt = {
        "schema": SOURCE_SCHEMA,
        "plan_sha256": digest,
        "binding": plan["binding"],
        "provider_files": len(plan["file_rows"]),
        "provider_rows": plan["provider_rows"],
        "quality_counts_by_cluster": plan["quality_counts_by_cluster"],
        "matched_quality_counts_by_cluster": nested_counts(matched),
        "unmatched_quality_counts_by_cluster": nested_counts(missing),
        **{key: totals[key] for key in ("selected_occurrences", "matched_occurrences", "unmatched_occurrences")},
        "counts": dict(totals),
        "partitions": list(partitions),
        "complete_audit": True,
        "complete_source_locators": not missing,
        "coordinate_namespace": coordinate_namespace,
        "historical_repository_occurrence": historical_repository_occurrence,
    }
    marker = "_partial.json" if missing else "_complete.json"
    uri = f"{plan['root']}/{marker}"
    publish_marker(uri, receipt)
    return {"uri": uri, "sha256": sha256(stable_json(receipt)), **receipt}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    compile_plan = commands.add_parser("prepare")
    for argument in ("reference", "selection", "projection"):
        compile_plan.add_argument(f"--{argument}", nargs=2, required=True, metavar=("URI", "SHA256"))
    compile_plan.add_argument("--keys-root", required=True)
    compile_plan.add_argument("--output-root", required=True)
    for stage in ("join", "audit", "seal"):
        action = commands.add_parser(stage)
        action.add_argument("--plan", nargs=2, required=True, metavar=("URI", "SHA256"))
        action.add_argument("--partition", type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        require(args.output_root.startswith(PRIVATE), "Use a private regional output")
        plan = prepare(
            pinned_json(args.reference[0], args.reference[1], MAX_PLAN),
            args.reference[1],
            dict(zip(("uri", "sha256"), args.selection, strict=True)),
            dict(zip(("uri", "sha256"), args.projection, strict=True)),
            args.keys_root,
            args.output_root.rstrip("/"),
        )
        print(stable_json(plan).decode())
        return
    plan = pinned_json(args.plan[0], args.plan[1], 32 * MIB)
    require(
        plan["schema"] == PLAN_SCHEMA
        and plan["root"].startswith(PRIVATE)
        and plan["binding"]["worker_sha256"] == sha256(Path(__file__).read_bytes())
        and len(plan["parts"]) == PARTITIONS,
        "Expected a pinned carrier replay plan",
    )
    if args.stage == "seal":
        report = seal(plan, args.plan[1])
        print(json.dumps({key: value for key, value in report.items() if key != "partitions"}))
        return
    if args.partition is None:
        job = get_job_info()
        if job is None or not 0 < job.num_tasks <= PARTITIONS:
            parser.error("Expected bounded Iris tasks or an explicit partition")
        partitions = range(job.task_index, PARTITIONS, job.num_tasks)
    else:
        require(0 <= args.partition < PARTITIONS, "Invalid carrier partition")
        partitions = (args.partition,)
    pa.set_cpu_count(4)
    pa.set_io_thread_count(4)
    with TemporaryDirectory(prefix="hero-swh-compact-replay-") as temporary:
        for partition in partitions:
            partition_replay(plan, args.plan[1], partition, Path(temporary), audit=args.stage == "audit")


if __name__ == "__main__":
    main()
