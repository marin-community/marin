# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join and independently audit frozen compact keys against projected originals."""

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
    original_rows,
)
from experiments.datakit.scripts.hero_row_locations import (
    source_provider_projection as projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_code.join_partition import (
    BINDING_FIELDS,
    audit_partition,
    join_partition,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_code.join_partition import (
    PARTITIONS as JOIN_PARTITIONS,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    GIB,
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)

PLAN_SCHEMA = "hero-compact-source-join-plan-v1"
SEAL_SCHEMA = "hero-compact-source-locator-seal-v1"
COORDINATES = ["ledger_index", "normalized_row", "cluster_id"]
LOCATOR_SCHEMA = pa.schema(
    [*BINDING_FIELDS.items(), ("file_index", pa.int32()), ("file_row", pa.int64()), ("cluster_id", pa.uint8())]
)
MAX_JOIN_INPUT_BYTES = 2 * GIB
MAX_LOCATOR_BYTES = GIB
FINEPDFS_IDENTITY_POLICY = "finepdfs-unique-original-uuid-v1"
HPLT_IDENTITY_POLICY = "hplt-unique-frozen-ingress-uuid-v1"
HPLT_INGRESS_PROOF_SCHEMA = "hero-hplt-v3-frozen-ingress-compact-proof-v1"
HPLT_PARTIAL_INGRESS_PROOF_SCHEMA = "hero-hplt-v3-partial-frozen-ingress-compact-proof-v1"


def _quality(table: pa.Table) -> dict:
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    for row in table.group_by(["cluster_id", "quality_bucket"]).aggregate([("id", "count")]).to_pylist():
        counts[str(row["cluster_id"])][str(row["quality_bucket"])] = row["id_count"]
    return dict(counts)


def _part_refs(reports: list[dict], partition: int) -> list[dict]:
    key = str(partition)
    return [report["parts"][key] for report in reports if key in report["parts"]]


def _check_key_task(report: dict, index: dict, index_pin: dict, binding: dict, rank: int) -> None:
    shards = index["shards"]
    assigned = range(rank, len(shards), binding["task_count"])
    ledger_reports = report["ledgers"]
    require(
        report["schema"] == keys.SCHEMA
        and report["rank"] == rank
        and report["source_index"] == index_pin
        and report["run_binding"] == binding
        and [item["ledger"] for item in ledger_reports] == list(assigned),
        "Compact key receipt differs from its frozen shard assignment",
    )
    for item, ordinal in zip(ledger_reports, assigned, strict=True):
        shard = shards[ordinal]
        expected = sum(sum(value.values()) for value in shard["selected_quality_counts"].values())
        require(
            item["manifest_shard_index"] == shard["index"]
            and item["marker_sha256"] == shard["marker_sha256"]
            and item["ledger_sha256"] == shard["output"]["sha256"]
            and item["selected_quality_counts"] == shard["selected_quality_counts"]
            and item["selected_occurrences"] == expected
            and item["binding_rows"] >= expected,
            "Compact key receipt names different frozen shard bytes or counts",
        )
    require(
        sum(item["binding_rows"] for item in ledger_reports) == sum(ref["rows"] for ref in report["parts"].values()),
        "Compact key partition layout omits or repeats bindings",
    )


def _check_projection_files(carrier: dict, provider: dict, reports: list[dict]) -> int:
    """Reconcile full physical reads and the exact set of eligible emitted rows."""
    eligibility = projection.provider_eligibility(carrier)
    files = carrier["provider_files"]
    observed = sorted((item for report in reports for item in report["files"]), key=lambda item: item["index"])
    file_rows = [item["raw_rows"] for item in observed]
    require(
        [item["index"] for item in observed] == list(range(len(files)))
        and file_rows == provider["file_rows"]
        and all(type(count) is int and count >= 0 for count in file_rows)
        and sum(file_rows)
        == provider["provider_rows"]
        == carrier.get("expected_provider_rows", provider["provider_rows"])
        and all(file["rows"] is None or file["rows"] == count for file, count in zip(files, file_rows, strict=True)),
        "Provider task receipts do not exhaust the original physical rows",
    )
    if carrier["source"] == "nsf_awards":
        from experiments.datakit.scripts.hero_row_locations import nsf_awards_projection  # noqa: PLC0415

        for file, row in zip(files, observed, strict=True):
            nsf_awards_projection.validate_report(file, row)
    if eligibility:
        require(
            provider["binding"].get("provider_eligibility") == eligibility
            and all(
                "projected_rows" in row
                and row["read_bytes"] == file["original_pin"]["size"]
                and row["original_md5"] == file["original_pin"]["md5"]
                for file, row in zip(files, observed, strict=True)
            ),
            "HPLT projection does not prove the named exact original eligibility or raw compressed bytes",
        )
    require_native_exhaustion = carrier["kind"] == "native-uuid" and eligibility is None
    projected_total = 0
    for report in reports:
        projected = [item.get("projected_rows", item["raw_rows"]) for item in report["files"]]
        require(
            all(
                type(count) is int
                and 0 <= count <= item["raw_rows"]
                and (not require_native_exhaustion or count == item["raw_rows"])
                for count, item in zip(projected, report["files"], strict=True)
            )
            and sum(ref["rows"] for ref in report["parts"].values()) == sum(projected),
            "Provider projection partition payload counts differ from its read rows",
        )
        projected_total += sum(projected)
    if eligibility:
        require(
            projected_total == provider["projected_rows"] == eligibility["projected_rows"],
            "HPLT eligible original rows differ from the exact replay scope",
        )
    elif "projected_rows" in provider or "expected_projected_rows" in carrier:
        require(
            projected_total == provider["projected_rows"] == carrier.get("expected_projected_rows", projected_total),
            "Provider emitted row total differs from its seal or frozen normalization input",
        )
    return projected_total


def prepare_join(
    carrier: dict,
    carrier_sha: str,
    selection: dict,
    provider_pin: dict,
    keys_root: str,
    sidecar_pin: dict | None,
    output: str,
) -> dict:
    """Compile bounded, digest-pinned partition inputs from complete independent evidence."""
    source = carrier["source"]
    index_pin, index = keys.load_source_index(selection["uri"], selection["sha256"], source)
    provider = pinned_json(provider_pin["uri"], provider_pin["sha256"])
    native = carrier["kind"] == "native-uuid"
    frozen_ingress = None
    if source == "hplt_v3" and provider["schema"] in (HPLT_INGRESS_PROOF_SCHEMA, HPLT_PARTIAL_INGRESS_PROOF_SCHEMA):
        from experiments.datakit.scripts.hero_row_locations import hplt_compact_ingress  # noqa: PLC0415

        frozen_ingress = hplt_compact_ingress.verify(carrier, provider)
    else:
        require(
            provider["schema"] == projection.SEAL_SCHEMA
            and provider["binding"]["source"] == source
            and provider["binding"]["provider_inventory_sha256"] == projection.provider_identity(carrier)
            and provider["binding"].get("provider_eligibility") == projection.provider_eligibility(carrier)
            and provider["partitions"] == projection.PARTITIONS
            and provider["files"] == len(carrier["provider_files"]) == len(provider["file_rows"])
            and len(provider["tasks"]) == len({ref["path"] for ref in provider["tasks"]}),
            "Provider projection does not bind every pinned original file",
        )
    sidecar = None
    if native:
        require(sidecar_pin is not None, "Native sources require an independent compact sidecar proof")
        assert sidecar_pin is not None
        sidecar = pinned_json(sidecar_pin["uri"], sidecar_pin["sha256"])
        require(
            sidecar["schema"] == sidecars.SEAL_SCHEMA
            and sidecar["binding"]["source"] == source
            and sidecar["binding"]["source_index_sha256"] == index_pin["sha256"]
            and sidecar["binding"]["selection_seal_sha256"] == selection["sha256"]
            and sidecar["duplicate_shards_audited"] == len(index["shards"])
            and sidecar["all_sidecar_rows_in_exact_id_shard"] is True
            and sidecar["all_selected_rows_in_exact_id_shard"] is True,
            "Native sidecar proof does not cover the exact compact shard index",
        )
    first = json.loads(read_bytes(keys_root + "/task=00000/_complete.json", 2 * MIB))
    key_binding = first["run_binding"]
    require(
        key_binding["provider_plan_sha256"] == carrier_sha
        and key_binding["selection_seal_sha256"] == selection["sha256"]
        and key_binding["source_index_sha256"] == index_pin["sha256"]
        and 0 < key_binding["task_count"] <= len(index["shards"]),
        "Compact keys target a different carrier or frozen selection",
    )

    def load_key(rank):
        report = json.loads(read_bytes(f"{keys_root}/task={rank:05d}/_complete.json", 2 * MIB))
        _check_key_task(report, index, index_pin, key_binding, rank)
        return report

    def load_provider(ref):
        task = json.loads(keys.read_artifact(ref, 2 * MIB))
        require(
            task["schema"] == projection.TASK_SCHEMA and task["binding"] == provider["binding"],
            "Provider task receipt belongs to another projection",
        )
        return task

    sidecar_binding = sidecar["binding"] if sidecar else None

    def load_sidecar(ref):
        task = json.loads(keys.read_artifact(ref, 2 * MIB))
        require(
            task["schema"] == sidecars.TASK_SCHEMA and task["binding"] == sidecar_binding,
            "Sidecar task receipt belongs to another compact audit",
        )
        return task["ledgers"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        key_reports = list(pool.map(load_key, range(key_binding["task_count"])))
        provider_reports = frozen_ingress.reports if frozen_ingress else list(pool.map(load_provider, provider["tasks"]))
        sidecar_reports = list(pool.map(load_sidecar, sidecar["tasks"])) if sidecar else []
    if sidecar:
        duplicate_pins = {item["ledger"]: item["duplicate_pin"] for group in sidecar_reports for item in group}
        require(
            len(duplicate_pins) == sum(map(len, sidecar_reports)) == len(index["shards"])
            and all(
                item["normalized_binding"]["duplicate_snapshot"] == duplicate_pins[item["ledger"]]
                for report in key_reports
                for item in report["ledgers"]
                if item["selected_occurrences"]
            ),
            "Selected binding and independent placement read different normalized duplicate objects",
        )
    if frozen_ingress:
        file_rows = frozen_ingress.file_rows
        provider_rows = frozen_ingress.provider_rows
        projected_rows = frozen_ingress.projected_rows
    else:
        file_rows = provider["file_rows"]
        provider_rows = provider["provider_rows"]
        projected_rows = _check_projection_files(carrier, provider, provider_reports)
    quality: dict[str, Counter] = defaultdict(Counter)
    for shard in index["shards"]:
        for cluster, counts in shard["selected_quality_counts"].items():
            quality[cluster].update(counts)
    total_selected = sum(sum(counts.values()) for counts in quality.values())
    if sidecar:
        require(sidecar["selected_rows_audited"] == total_selected, "Native sidecar selected count changed")
    binding = {
        "source": source,
        "kind": carrier["kind"],
        "selection_seal": selection,
        "source_index": index_pin,
        "provider_projection": provider_pin,
        "carrier_sha256": carrier_sha,
        "keys_root": keys_root,
        "key_binding": key_binding,
        "sidecar_proof": sidecar_pin,
        "worker_sha256": sha256(Path(__file__).read_bytes()),
    }
    if "provider_eligibility" in carrier:
        binding["provider_eligibility"] = carrier["provider_eligibility"]
    if native and carrier.get("hub_provider", {}).get("dataset") == "HuggingFaceFW/finepdfs":
        require(source == "finepdfs" or source.startswith("finepdfs/"), "Unexpected FinePDFs selection source")
        binding["identity_policy"] = FINEPDFS_IDENTITY_POLICY
    if frozen_ingress:
        binding["identity_policy"] = HPLT_IDENTITY_POLICY
        binding["frozen_ingress_scope"] = frozen_ingress.scope
    root = f"{output}/binding={sha256(stable_json(binding))}"

    def publish_inputs(partition):
        value = {
            "partition": partition,
            "keys": _part_refs(key_reports, partition),
            "provider": _part_refs(provider_reports, partition),
        }
        if frozen_ingress and frozen_ingress.excluded_uuid_parts:
            value["excluded_hplt_uuid_rows"] = frozen_ingress.excluded_uuid_parts[partition]
        for refs in (value["keys"], value["provider"], value.get("excluded_hplt_uuid_rows", [])):
            require(
                len({ref["path"] for ref in refs}) == len(refs)
                and sum(ref["size"] for ref in refs) <= MAX_JOIN_INPUT_BYTES,
                "Repeated or oversized join partition inputs",
            )
        path = f"{root}/inputs/part-{partition:03d}.json"
        publish_marker(path, value)
        return {"uri": path, "sha256": sha256(stable_json(value))}

    with ThreadPoolExecutor(max_workers=12) as pool:
        part_pins = list(pool.map(publish_inputs, range(projection.PARTITIONS)))
    plan = {
        "schema": PLAN_SCHEMA,
        "binding": binding,
        "root": root,
        "parts": part_pins,
        "provider_files": len(file_rows),
        "provider_rows": provider_rows,
        "projected_provider_rows": projected_rows,
        "file_rows": file_rows,
        "selected_occurrences": total_selected,
        "quality_counts_by_cluster": {cluster: dict(counts) for cluster, counts in quality.items()},
    }
    publish_marker(root + "/join-plan.json", plan)
    return {"uri": root + "/join-plan.json", "sha256": sha256(stable_json(plan))}


def _read_part(refs: list[dict], schema: pa.Schema, partition: int) -> pa.Table:
    with ThreadPoolExecutor(max_workers=12) as pool:
        tables = list(pool.map(lambda ref: original_rows.read_table(ref, schema, projection.MAX_PART_BYTES), refs))
    table = pa.concat_tables(tables) if tables else pa.Table.from_batches([], schema=schema)
    require(all(table[field].null_count == 0 for field in table.column_names), "Projection contains null coordinates")
    for chunk in table["provider_uuid"].chunks:
        offset = chunk.offset * 16
        raw = np.frombuffer(chunk.buffers()[1], dtype=np.uint8, count=len(chunk) * 16, offset=offset)
        require(np.all(raw[::16] == partition), "Provider UUID appears in the wrong projection partition")
    return table


def _matched_bindings(plan: dict, bindings: pa.Table, provider: pa.Table) -> tuple[pa.Table, pa.Table]:
    """Derive all missing canonical keys and require native main and alternate lookup."""
    if plan["binding"]["kind"] == "native-uuid":
        return bindings, bindings.slice(0, 0)
    require(
        len(bindings.filter(bindings["is_main"])) == len(bindings)
        and bindings.group_by(COORDINATES[:2]).aggregate([]).num_rows == len(bindings)
        and (not len(bindings) or pc.all(pc.equal(bindings["provider_uuid"], bindings["id"])).as_py()),
        "Canonical replay requires exactly one main key per selected occurrence",
    )
    present = provider.select(["provider_uuid"]).group_by("provider_uuid").aggregate([])
    matched = bindings.join(present, keys="provider_uuid", join_type="left semi").select(keys.KEY_SCHEMA.names)
    missing = bindings.join(present, keys="provider_uuid", join_type="left anti").select(keys.KEY_SCHEMA.names)
    require(len(matched) + len(missing) == len(bindings), "Canonical key membership does not exhaust the input")
    return matched, missing.sort_by([(field, "ascending") for field in COORDINATES])


def _unique_native_identity_bindings(
    bindings: pa.Table, provider: pa.Table, *, excluded_hplt: pa.Table | None = None
) -> tuple[pa.Table, pa.Table, dict[str, pa.Table]]:
    """Match only unique identities while preserving every inconclusive original candidate."""
    canonical = bindings.group_by("provider_uuid").aggregate([("id", "count_distinct")])
    physical = provider.group_by("provider_uuid").aggregate([("file_row", "count")])
    one_identity = canonical.filter(pc.equal(canonical["id_count_distinct"], 1)).select(["provider_uuid"])
    one_original = physical.filter(pc.equal(physical["file_row_count"], 1)).select(["provider_uuid"])
    unique = one_identity.join(one_original, keys="provider_uuid", join_type="left semi")
    if excluded_hplt is not None:
        mains = bindings.filter(bindings["is_main"]).group_by("provider_uuid").aggregate([("id", "count")])
        repeated = mains.filter(pc.greater(mains["id_count"], 1)).select(["provider_uuid"])
        unique = unique.join(repeated, keys="provider_uuid", join_type="left anti")
        unique = unique.join(excluded_hplt.select(["provider_uuid"]), keys="provider_uuid", join_type="left anti")
    matched = bindings.join(unique, keys="provider_uuid", join_type="left semi").select(keys.KEY_SCHEMA.names)
    deferred = bindings.join(unique, keys="provider_uuid", join_type="left anti").select(keys.KEY_SCHEMA.names)
    deferred = deferred.sort_by([(field, "ascending") for field in (*COORDINATES, "id", "provider_uuid", "is_main")])
    original_candidates = provider.join(
        deferred.select(["provider_uuid"]), keys="provider_uuid", join_type="left semi"
    ).select(original_rows.PROVIDER_SCHEMA.names)
    original_candidates = original_candidates.sort_by(
        [(field, "ascending") for field in ("provider_uuid", "file_index", "file_row")]
    )
    require(len(matched) + len(deferred) == len(bindings), "Native identity partition changed frozen bindings")
    return (
        matched,
        deferred.filter(deferred["is_main"]),
        {
            "deferred_bindings": deferred,
            "deferred_candidates": original_candidates,
        },
    )


def partition_locations(plan: dict, digest: str, partition: int, work: Path, *, verify: bool) -> dict:
    """Join or audit one full UUID prefix while preserving cluster attribution."""
    part_pin = plan["parts"][partition]
    part = pinned_json(part_pin["uri"], part_pin["sha256"])
    require(part["partition"] == partition, "Projection input names another partition")
    bindings = _read_part(part["keys"], keys.KEY_SCHEMA, partition)
    provider = _read_part(part["provider"], original_rows.PROVIDER_SCHEMA, partition)
    base = f"{plan['root']}/part={partition:03d}"
    cluster_keys = bindings.select(COORDINATES).group_by(COORDINATES).aggregate([])
    require(
        cluster_keys.num_rows == cluster_keys.group_by(COORDINATES[:2]).aggregate([]).num_rows,
        "One normalized coordinate appears in multiple clusters",
    )
    identity_policy = plan["binding"].get("identity_policy")
    require(
        identity_policy in (None, FINEPDFS_IDENTITY_POLICY, HPLT_IDENTITY_POLICY),
        "Unknown compact locator identity policy",
    )
    if identity_policy in (FINEPDFS_IDENTITY_POLICY, HPLT_IDENTITY_POLICY):
        excluded_hplt = None
        if identity_policy == HPLT_IDENTITY_POLICY:
            scope = plan["binding"]["frozen_ingress_scope"]
            if not scope["complete_frozen_ingress_uuid_scope"]:
                from experiments.datakit.scripts.hero_row_locations.hplt_excluded_uuid_audit import (  # noqa: PLC0415
                    ARCHIVED_SCHEMA,
                )

                excluded_hplt = _read_part(part["excluded_hplt_uuid_rows"], ARCHIVED_SCHEMA, partition)
        matched, missing, evidence = _unique_native_identity_bindings(bindings, provider, excluded_hplt=excluded_hplt)
    else:
        matched, missing = _matched_bindings(plan, bindings, provider)
        evidence = {}
    if identity_policy == HPLT_IDENTITY_POLICY:
        file_indices = provider["file_index"].to_numpy()
        rows = provider["file_row"].to_numpy()
        bounds = np.asarray(plan["file_rows"])
        require(
            np.all((file_indices >= 0) & (file_indices < len(bounds))), "HPLT original file is outside frozen ingress"
        )
        require(
            np.all((rows >= 0) & (rows < bounds[file_indices])),
            "HPLT original positions are outside verified contributing files",
        )
    binding_table = matched.select(list(BINDING_FIELDS))
    original_partition = partition % JOIN_PARTITIONS
    matched_quality = _quality(matched.filter(matched["is_main"]))
    missing_quality = _quality(missing)
    if verify:
        joined = original_rows.control(base, digest)
        table = original_rows.read_table(joined["locators"], LOCATOR_SCHEMA, MAX_LOCATOR_BYTES)
        require(
            table.select(COORDINATES).join(cluster_keys, keys=COORDINATES, join_type="left anti").num_rows == 0,
            "Output original witness is attributed to a different cluster",
        )
        unmatched_ref = joined["unmatched"]
        require(
            (not missing.num_rows and unmatched_ref is None)
            or (
                unmatched_ref is not None
                and original_rows.read_table(unmatched_ref, keys.KEY_SCHEMA, MAX_LOCATOR_BYTES).equals(missing)
            ),
            "Unmatched keys differ from an independent original membership check",
        )
        observed_evidence = joined.get("identity_evidence", {})
        require(observed_evidence.keys() == evidence.keys(), "Compact locator identity evidence is incomplete")
        for name, expected in evidence.items():
            observed = original_rows.read_table(observed_evidence[name], expected.schema, MAX_LOCATOR_BYTES)
            require(observed.equals(expected), f"Ambiguous native identity readback differs for {name}")
        counts = audit_partition(table.drop(["cluster_id"]), binding_table, provider, original_partition)
        require(
            joined["partition"] == partition
            and joined["input"] == part_pin
            and counts == joined["counts"]
            and matched_quality == joined["matched_quality_counts_by_cluster"]
            and missing_quality == joined["unmatched_quality_counts_by_cluster"]
            and len(missing) == joined["unmatched_occurrences"],
            "Independent compact locator proof differs from the join",
        )
        proof = {"plan_sha256": digest, "partition": partition, "audited": True, "join": joined}
        publish_marker(base + "/audit.json", proof)
        return proof
    table, counts = join_partition(binding_table, provider, original_partition, plan["file_rows"])
    table = table.join(cluster_keys, keys=COORDINATES[:2], join_type="left outer").select(LOCATOR_SCHEMA.names)
    require(table["cluster_id"].null_count == 0, "Missing output cluster attribution")
    table = table.sort_by([(field, "ascending") for field in (*COORDINATES, "file_index", "file_row", "provider_uuid")])
    receipt = {
        "plan_sha256": digest,
        "partition": partition,
        "input": part_pin,
        "counts": counts,
        "matched_quality_counts_by_cluster": matched_quality,
        "unmatched_quality_counts_by_cluster": missing_quality,
        "unmatched_occurrences": len(missing),
        "locators": original_rows.write_table(table, work, "locations.parquet", base, MAX_LOCATOR_BYTES),
        "unmatched": (
            original_rows.write_table(missing, work, "unmatched.parquet", base, MAX_LOCATOR_BYTES)
            if len(missing)
            else None
        ),
    }
    if evidence:
        receipt["identity_evidence"] = {
            name: original_rows.write_table(data, work, name + ".parquet", base, MAX_LOCATOR_BYTES)
            for name, data in evidence.items()
        }
    publish_marker(base + "/_complete.json", receipt)
    return receipt


def seal_source(plan: dict, digest: str) -> dict:
    """Seal the complete per-cluster coverage for one original provider source."""
    matched: dict[str, Counter] = defaultdict(Counter)
    missing: dict[str, Counter] = defaultdict(Counter)
    counts: Counter = Counter()
    unmatched_count = 0

    def check_partition(partition):
        base = f"{plan['root']}/part={partition:03d}"
        joined = original_rows.control(base, digest)
        raw = read_bytes(base + "/audit.json", MIB)
        audit = json.loads(raw)
        require(
            audit == {"plan_sha256": digest, "partition": partition, "audited": True, "join": joined}
            and joined["partition"] == partition
            and joined["input"] == plan["parts"][partition],
            "Missing or inconsistent independent compact partition audit",
        )
        artifacts = {
            "audit": {"uri": base + "/audit.json", "sha256": sha256(raw)},
            "locators": joined["locators"],
            "unmatched": joined["unmatched"],
        }
        if "identity_evidence" in joined:
            artifacts["identity_evidence"] = joined["identity_evidence"]
        return artifacts, joined

    with ThreadPoolExecutor(max_workers=12) as pool:
        audited = list(pool.map(check_partition, range(projection.PARTITIONS)))
    for _, joined in audited:
        for cluster, buckets in joined["matched_quality_counts_by_cluster"].items():
            matched[cluster].update(buckets)
        for cluster, buckets in joined["unmatched_quality_counts_by_cluster"].items():
            missing[cluster].update(buckets)
        unmatched_count += joined["unmatched_occurrences"]
        counts.update(
            {name: value for name, value in joined["counts"].items() if name not in {"quality_counts", "partition"}}
        )
    observed = {
        cluster: dict(matched[cluster] + missing[cluster]) for cluster in sorted(matched.keys() | missing.keys())
    }
    matched_quality = {cluster: dict(buckets) for cluster, buckets in matched.items() if buckets}
    missing_quality = {cluster: dict(buckets) for cluster, buckets in missing.items() if buckets}
    require(
        observed == plan["quality_counts_by_cluster"]
        and counts["selected_main_occurrences"] + unmatched_count
        == plan["selected_occurrences"]
        == sum(sum(buckets.values()) for buckets in observed.values())
        and sum(sum(buckets.values()) for buckets in missing_quality.values()) == unmatched_count,
        "Audited original row coordinates do not reproduce compact selection totals",
    )
    hplt_scope = plan["binding"].get("frozen_ingress_scope")
    complete_original_scope = hplt_scope is None or hplt_scope["complete_frozen_ingress_uuid_scope"]
    receipt = {
        "schema": SEAL_SCHEMA,
        "plan_sha256": digest,
        "binding": plan["binding"],
        "provider_files": plan["provider_files"],
        "provider_rows": plan["provider_rows"],
        "projected_provider_rows": plan.get("projected_provider_rows", plan["provider_rows"]),
        "selected_occurrences": plan["selected_occurrences"],
        "quality_counts_by_cluster": observed,
        "matched_occurrences": counts["selected_main_occurrences"],
        "unmatched_occurrences": unmatched_count,
        "matched_quality_counts_by_cluster": matched_quality,
        "unmatched_quality_counts_by_cluster": missing_quality,
        "counts": dict(counts),
        "partitions": [part for part, _ in audited],
        "complete_audit": True,
        "complete_source_locators": unmatched_count == 0 and complete_original_scope,
    }
    publish_marker(plan["root"] + "/_complete.json", receipt)
    return receipt


def main() -> None:
    """Prepare, run, or seal a shared compact locator join."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare")
    for name in (
        "carrier-plan",
        "carrier-plan-sha256",
        "selection-seal",
        "selection-seal-sha256",
        "provider-projection",
        "provider-projection-sha256",
        "keys-root",
        "output-root",
    ):
        prepare.add_argument(f"--{name}", required=True)
    prepare.add_argument("--legacy-config", type=Path)
    prepare.add_argument("--sidecar-proof", nargs=2, metavar=("URI", "SHA256"))
    for stage in ("join", "audit", "seal"):
        command = commands.add_parser(stage)
        command.add_argument("--plan", required=True)
        command.add_argument("--plan-sha256", required=True)
        command.add_argument("--rank", type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        carrier = projection.load_carrier(args.carrier_plan, args.carrier_plan_sha256, args.legacy_config)
        require(args.output_root.startswith(original_rows.PRIVATE), "Compact replay needs a private output root")
        sidecar = None if args.sidecar_proof is None else dict(zip(("uri", "sha256"), args.sidecar_proof, strict=True))
        print(
            json.dumps(
                prepare_join(
                    carrier,
                    args.carrier_plan_sha256,
                    {"uri": args.selection_seal, "sha256": args.selection_seal_sha256},
                    {"uri": args.provider_projection, "sha256": args.provider_projection_sha256},
                    args.keys_root,
                    sidecar,
                    args.output_root.rstrip("/"),
                )
            )
        )
        return
    plan = pinned_json(args.plan, args.plan_sha256)
    require(
        plan["schema"] == PLAN_SCHEMA
        and plan["binding"]["worker_sha256"] == sha256(Path(__file__).read_bytes())
        and len(plan["parts"]) == projection.PARTITIONS
        and plan["root"].startswith(original_rows.PRIVATE),
        "Expected a digest-pinned compact locator join",
    )
    if args.stage == "seal":
        receipt = seal_source(plan, args.plan_sha256)
        print(json.dumps({"uri": plan["root"] + "/_complete.json", "sha256": sha256(stable_json(receipt))}))
        return
    rank = args.rank
    if rank is None:
        job = get_job_info()
        require(job is not None and 0 < job.num_tasks <= projection.PARTITIONS, "Expected bounded Iris tasks")
        assert job is not None
        ranks = range(job.task_index, projection.PARTITIONS, job.num_tasks)
    else:
        require(0 <= rank < projection.PARTITIONS, "Invalid compact replay partition")
        ranks = (rank,)
    pa.set_cpu_count(4)
    pa.set_io_thread_count(4)
    with TemporaryDirectory(prefix="hero-compact-locators-") as temp:
        for partition in ranks:
            partition_locations(plan, args.plan_sha256, partition, Path(temp), verify=args.stage == "audit")


if __name__ == "__main__":
    main()
