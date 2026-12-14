# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit known HPLT original witnesses when the provider scope has an explicit omission."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from iris.cluster.client.job_info import get_job_info

from experiments.datakit.scripts.hero_row_locations import (
    compact_selection_keys as keys,
)
from experiments.datakit.scripts.hero_row_locations import (
    compact_sidecar_audit as sidecars,
)
from experiments.datakit.scripts.hero_row_locations import (
    compact_source_replay as replay,
)
from experiments.datakit.scripts.hero_row_locations import (
    hplt_partial_projection as projection,
)
from experiments.datakit.scripts.hero_row_locations import (
    original_rows,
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

PLAN_SCHEMA = "hero-hplt-v3-partial-witness-plan-v1"
SEAL_SCHEMA = "hero-hplt-v3-partial-witness-seal-v1"
COORDINATE_ORDER = [(field, "ascending") for field in (*replay.COORDINATES, "provider_uuid", "is_main")]


def compile_plan(
    carrier: dict,
    carrier_digest: str,
    selection: dict,
    provider_pin: dict,
    key_root: str,
    sidecar_pin: dict,
    output: str,
) -> dict:
    """Bind the exact frozen keys and independent sidecars to the partial original proof."""
    source = carrier["source"]
    index_pin, index = keys.load_source_index(selection["uri"], selection["sha256"], source)
    provider = pinned_json(provider_pin["uri"], provider_pin["sha256"])
    sidecar = pinned_json(sidecar_pin["uri"], sidecar_pin["sha256"])
    provider_binding = provider["binding"]
    files = carrier["provider_files"]
    omitted = {item["index"]: item for item in provider["excluded_original_files"]}
    included = [i for i in range(len(files)) if i not in omitted]
    require(
        source == "hplt_v3"
        and carrier["kind"] == "native-uuid"
        and provider["schema"] == projection.SEAL_SCHEMA
        and provider["complete_original_scope"] is False
        and provider_binding["source"] == source
        and provider_binding["provider_inventory_sha256"] == source_provider_projection.provider_identity(carrier)
        and len(provider["file_rows"]) == len(files)
        and provider["projected_original_file_indices"] == included
        and sum(provider["file_rows"][i] for i in included) == provider["provider_rows"]
        and sum(files[i]["original_pin"]["size"] for i in included) == provider["provider_bytes_read"]
        and provider["partitions"] == source_provider_projection.PARTITIONS
        and omitted
        and all(
            0 <= i < len(files)
            and files[i]["original_pin"] == item["frozen_original_pin"]
            and provider["file_rows"][i] == item["historical_raw_rows"]
            for i, item in omitted.items()
        )
        and provider["projected_rows"] + provider["frozen_eligible_rows_outside_verified_scope"]
        == carrier["provider_eligibility"]["projected_rows"],
        "HPLT partial projection does not reconcile to the exact full provider carrier",
    )
    require(
        sidecar["schema"] == sidecars.SEAL_SCHEMA
        and sidecar["binding"]["source"] == source
        and sidecar["binding"]["source_index_sha256"] == index_pin["sha256"]
        and sidecar["binding"]["selection_seal_sha256"] == selection["sha256"]
        and sidecar["duplicate_shards_audited"] == len(index["shards"])
        and sidecar["all_sidecar_rows_in_exact_id_shard"] is True
        and sidecar["all_selected_rows_in_exact_id_shard"] is True,
        "HPLT partial witness join lacks the independent native sidecar placement proof",
    )
    first = json.loads(read_bytes(key_root + "/task=00000/_complete.json", 2 * MIB))
    key_binding = first["run_binding"]
    require(
        key_binding["provider_plan_sha256"] == carrier_digest
        and key_binding["selection_seal_sha256"] == selection["sha256"]
        and key_binding["source_index_sha256"] == index_pin["sha256"]
        and 0 < key_binding["task_count"] <= len(index["shards"]),
        "HPLT partial join keys use a different frozen selection or provider plan",
    )

    def key_task(rank):
        task = json.loads(read_bytes(f"{key_root}/task={rank:05d}/_complete.json", 2 * MIB))
        replay._check_key_task(task, index, index_pin, key_binding, rank)
        return task

    def provider_task(pin):
        task = json.loads(keys.read_artifact(pin, 2 * MIB))
        require(
            task["schema"] == projection.TASK_SCHEMA and task["binding"] == provider_binding,
            "HPLT coordinate partition came from another partial provider scope",
        )
        return task

    def sidecar_task(pin):
        task = json.loads(keys.read_artifact(pin, 2 * MIB))
        require(
            task["schema"] == sidecars.TASK_SCHEMA and task["binding"] == sidecar["binding"],
            "HPLT duplicate placement differs from its sealed sidecar scope",
        )
        return task["ledgers"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        key_reports = list(pool.map(key_task, range(key_binding["task_count"])))
        provider_reports = list(pool.map(provider_task, provider["tasks"]))
        sidecar_reports = [item for group in pool.map(sidecar_task, sidecar["tasks"]) for item in group]
    duplicate_pins = {item["ledger"]: item["duplicate_pin"] for item in sidecar_reports}
    require(
        len(duplicate_pins) == len(sidecar_reports) == len(index["shards"])
        and all(
            item["normalized_binding"]["duplicate_snapshot"] == duplicate_pins[item["ledger"]]
            for report in key_reports
            for item in report["ledgers"]
            if item["selected_occurrences"]
        ),
        "HPLT selected keys and native placement proof read different duplicate artifacts",
    )
    observed = sorted((item for task in provider_reports for item in task["files"]), key=lambda item: item["index"])
    require(
        [item["index"] for item in observed] == included
        and sum(item["projected_rows"] for item in observed) == provider["projected_rows"]
        and all(
            sum(ref["rows"] for ref in task["parts"].values()) == sum(item["projected_rows"] for item in task["files"])
            for task in provider_reports
        )
        and all(
            item["raw_rows"] == provider["file_rows"][item["index"]]
            and 0 <= item["projected_rows"] <= item["raw_rows"]
            and item["read_bytes"] == files[item["index"]]["original_pin"]["size"]
            and item["original_md5"] == files[item["index"]]["original_pin"]["md5"]
            for item in observed
        ),
        "HPLT partial provider tasks do not prove the entire non-quarantined scope",
    )
    quality: dict[str, Counter] = defaultdict(Counter)
    for shard in index["shards"]:
        for cluster, counts in shard["selected_quality_counts"].items():
            quality[cluster].update(counts)
    selected = sum(sum(counts.values()) for counts in quality.values())
    require(sidecar["selected_rows_audited"] == selected, "HPLT partial join sidecar did not audit the frozen selection")

    binding = {
        "source": source,
        "selection": selection,
        "source_index": index_pin,
        "carrier_sha256": carrier_digest,
        "provider": provider_pin,
        "key_root": key_root,
        "key_binding": key_binding,
        "sidecar": sidecar_pin,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    root = f"{output.rstrip('/')}/binding={sha256(stable_json(binding))}"

    def write_inputs(partition):
        value = {
            "partition": partition,
            "keys": replay._part_refs(key_reports, partition),
            "provider": replay._part_refs(provider_reports, partition),
        }
        for refs in (value["keys"], value["provider"]):
            require(
                len(refs) == len({ref["path"] for ref in refs})
                and sum(ref["size"] for ref in refs) <= replay.MAX_JOIN_INPUT_BYTES,
                "HPLT partial join partition repeats or exceeds its original inputs",
            )
        path = f"{root}/inputs/part-{partition:03d}.json"
        publish_marker(path, value)
        return {"path": path, "sha256": sha256(stable_json(value))}

    with ThreadPoolExecutor(max_workers=12) as pool:
        parts = list(pool.map(write_inputs, range(source_provider_projection.PARTITIONS)))
    plan = {
        "schema": PLAN_SCHEMA,
        "binding": binding,
        "root": root,
        "parts": parts,
        "file_rows": provider["file_rows"],
        "excluded_original_files": provider["excluded_original_files"],
        "frozen_eligible_rows_outside_verified_scope": provider["frozen_eligible_rows_outside_verified_scope"],
        "selected_occurrences": selected,
        "selected_quality_counts_by_cluster": {cluster: dict(counts) for cluster, counts in quality.items()},
    }
    publish_marker(root + "/join-plan.json", plan)
    return {"path": root + "/join-plan.json", "sha256": sha256(stable_json(plan))}


def witnesses(
    bindings: pa.Table, provider: pa.Table, file_rows: list[int], omitted: set[int]
) -> tuple[pa.Table, pa.Table]:
    """Retain all known physical evidence and credit only unshared selected main bindings."""
    file = provider["file_index"].to_numpy()
    row = provider["file_row"].to_numpy()
    mains = bindings.filter(bindings["is_main"])
    require(
        np.all((file >= 0) & (file < len(file_rows)))
        and not np.isin(file, sorted(omitted)).any()
        and np.all((row >= 0) & (row < np.asarray(file_rows, dtype=np.int64)[file]))
        and provider.group_by(["file_index", "file_row"]).aggregate([]).num_rows == provider.num_rows
        and bindings.group_by(keys.KEY_SCHEMA.names).aggregate([]).num_rows == bindings.num_rows
        and mains.group_by(replay.COORDINATES[:2]).aggregate([]).num_rows == mains.num_rows,
        "HPLT partial join received unpinned or duplicated coordinates",
    )
    groups = bindings.group_by("provider_uuid").aggregate([("id", "count_distinct")])
    unique_canonical = groups.filter(pc.equal(groups["id_count_distinct"], 1)).select(["provider_uuid"])
    main_groups = mains.group_by("provider_uuid").aggregate([("id", "count")])
    unique_main = main_groups.filter(pc.equal(main_groups["id_count"], 1)).select(["provider_uuid"])
    original_keys = provider.group_by("provider_uuid").aggregate([])
    credible = unique_main.join(unique_canonical, "provider_uuid", join_type="left semi").join(
        original_keys, "provider_uuid", join_type="left semi"
    )
    main_scope = mains.append_column(
        "credited_witness", pc.is_in(mains["provider_uuid"], value_set=credible["provider_uuid"])
    )
    physical = bindings.join(provider, "provider_uuid", join_type="inner").select(replay.LOCATOR_SCHEMA.names)
    return physical.sort_by(
        [*COORDINATE_ORDER, ("file_index", "ascending"), ("file_row", "ascending")]
    ), main_scope.sort_by(COORDINATE_ORDER)


def partition(plan: dict, digest: str, rank: int, work: Path, *, independent_audit: bool) -> None:
    """Produce or independently rederive one partial witness and selected-scope partition."""
    pin = plan["parts"][rank]
    inputs = pinned_json(pin["path"], pin["sha256"])
    require(inputs["partition"] == rank, "HPLT partial inputs belong to another partition")
    bindings = replay._read_part(inputs["keys"], keys.KEY_SCHEMA, rank)
    provider = replay._read_part(inputs["provider"], original_rows.PROVIDER_SCHEMA, rank)
    physical, scope = witnesses(
        bindings, provider, plan["file_rows"], {item["index"] for item in plan["excluded_original_files"]}
    )
    base = f"{plan['root']}/part={rank:03d}"
    report = {
        "plan_sha256": digest,
        "partition": rank,
        "input": pin,
        "physical_witness_rows": len(physical),
        "selected_quality_counts_by_cluster": replay._quality(scope),
        "witnessed_quality_counts_by_cluster": replay._quality(scope.filter(scope["credited_witness"])),
        "unverified_quality_counts_by_cluster": replay._quality(scope.filter(pc.invert(scope["credited_witness"]))),
    }
    tables = {"known-witnesses": physical, "selected-scope": scope}
    if independent_audit:
        marker = original_rows.control(base, digest)
        require(
            all(marker[field] == value for field, value in report.items())
            and all(
                original_rows.read_table(marker["artifacts"][name], table.schema, replay.MAX_LOCATOR_BYTES).equals(table)
                for name, table in tables.items()
            ),
            "Readback differs from independently rederived HPLT partial witnesses",
        )
        publish_marker(base + "/audit.json", {"plan_sha256": digest, "partition": rank, "verified": marker})
        return
    artifacts = {
        name: original_rows.write_table(table, work, name + ".parquet", base, replay.MAX_LOCATOR_BYTES)
        for name, table in tables.items()
    }
    publish_marker(base + "/_complete.json", {**report, "artifacts": artifacts})


def seal_witnesses(plan: dict, digest: str) -> dict:
    """Reconcile every frozen selected occurrence and publish partial witness counts."""

    def check(rank):
        base = f"{plan['root']}/part={rank:03d}"
        raw = read_bytes(base + "/audit.json", MIB)
        audit = json.loads(raw)
        receipt = original_rows.control(base, digest)
        require(
            audit == {"plan_sha256": digest, "partition": rank, "verified": receipt}
            and receipt["input"] == plan["parts"][rank],
            "Missing independently verified HPLT partial witness partition",
        )
        return receipt, {"path": base + "/audit.json", "sha256": sha256(raw), "size": len(raw)}

    with ThreadPoolExecutor(max_workers=12) as pool:
        audits = list(pool.map(check, range(len(plan["parts"]))))
    all_counts: dict[str, Counter] = defaultdict(Counter)
    witnessed: dict[str, Counter] = defaultdict(Counter)
    unverified: dict[str, Counter] = defaultdict(Counter)
    for report, _ in audits:
        for counts, field in (
            (all_counts, "selected_quality_counts_by_cluster"),
            (witnessed, "witnessed_quality_counts_by_cluster"),
            (unverified, "unverified_quality_counts_by_cluster"),
        ):
            for cluster, buckets in report[field].items():
                counts[cluster].update(buckets)
    require(
        all_counts == plan["selected_quality_counts_by_cluster"]
        and sum(sum(counter.values()) for counter in all_counts.values()) == plan["selected_occurrences"]
        and all(witnessed[cluster] + unverified[cluster] == all_counts[cluster] for cluster in all_counts),
        "Audited HPLT partial witness counts differ from the frozen occurrences",
    )
    result = {
        "schema": SEAL_SCHEMA,
        "plan_sha256": digest,
        "binding": plan["binding"],
        "complete_original_scope": False,
        "complete_source_locators": False,
        "excluded_original_files": plan["excluded_original_files"],
        "frozen_eligible_rows_outside_verified_scope": plan["frozen_eligible_rows_outside_verified_scope"],
        "selected_occurrences": plan["selected_occurrences"],
        "witnessed_occurrences_lower_bound": sum(sum(counter.values()) for counter in witnessed.values()),
        "witnessed_quality_counts_by_cluster": {
            cluster: dict(counter) for cluster, counter in witnessed.items() if counter
        },
        "unverified_quality_counts_by_cluster": {
            cluster: dict(counter) for cluster, counter in unverified.items() if counter
        },
        "parts": [pin for _, pin in audits],
    }
    publish_marker(plan["root"] + "/_complete.json", result)
    return result


def main() -> None:
    """Prepare, witness, audit, or seal an explicitly partial HPLT run."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare")
    for name in (
        "carrier",
        "carrier-sha256",
        "selection",
        "selection-sha256",
        "provider",
        "provider-sha256",
        "key-root",
        "sidecar",
        "sidecar-sha256",
        "output",
    ):
        prepare.add_argument(f"--{name}", required=True)
    for stage in ("join", "audit", "seal"):
        command = commands.add_parser(stage)
        command.add_argument("--plan", required=True)
        command.add_argument("--plan-sha256", required=True)
        if stage != "seal":
            command.add_argument("--partition", type=int)
    args = parser.parse_args()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    if args.stage == "prepare":
        require(args.output.startswith(original_rows.PRIVATE), "HPLT partial witness output must stay private")
        carrier = source_provider_projection.load_carrier(args.carrier, args.carrier_sha256, None)
        result = compile_plan(
            carrier,
            args.carrier_sha256,
            {"uri": args.selection, "sha256": args.selection_sha256},
            {"uri": args.provider, "sha256": args.provider_sha256},
            args.key_root,
            {"uri": args.sidecar, "sha256": args.sidecar_sha256},
            args.output,
        )
        print(json.dumps(result, sort_keys=True))
        return
    plan = pinned_json(args.plan, args.plan_sha256)
    require(
        plan["schema"] == PLAN_SCHEMA
        and plan["root"].startswith(original_rows.PRIVATE)
        and plan["binding"]["worker_sha256"] == sha256(Path(__file__).read_bytes())
        and len(plan["parts"]) == source_provider_projection.PARTITIONS,
        "Invalid HPLT partial witness plan",
    )
    if args.stage == "seal":
        sealed = seal_witnesses(plan, args.plan_sha256)
        print(
            json.dumps({"path": plan["root"] + "/_complete.json", "sha256": sha256(stable_json(sealed))}, sort_keys=True)
        )
        return
    index = args.partition
    if index is None:
        job = get_job_info()
        require(job is not None and job.num_tasks == len(plan["parts"]), "HPLT partial join rank count changed")
        assert job is not None
        index = job.task_index
    require(0 <= index < len(plan["parts"]), "HPLT partial witness partition outside its plan")
    with TemporaryDirectory(prefix="hero-hplt-partial-witnesses-") as directory:
        partition(plan, args.plan_sha256, index, Path(directory), independent_audit=args.stage == "audit")


if __name__ == "__main__":
    main()
