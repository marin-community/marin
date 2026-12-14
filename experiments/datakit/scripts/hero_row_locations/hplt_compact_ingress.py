# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independently check frozen HPLT ingress before compact locator replay."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments.datakit.scripts.hero_row_locations import hplt_frozen_ingress as archive
from experiments.datakit.scripts.hero_row_locations import (
    hplt_frozen_ingress_scan as scan,
)
from experiments.datakit.scripts.hero_row_locations import (
    hplt_projection,
    hplt_projection_wave,
    original_rows,
    source_provider_projection,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    read_bytes,
    require,
    sha256,
    stable_json,
)

BUNDLE_SCHEMA = "hero-hplt-v3-frozen-ingress-compact-proof-v1"
PARTIAL_BUNDLE_SCHEMA = "hero-hplt-v3-partial-frozen-ingress-compact-proof-v1"
PARITY_REPAIR_SCHEMA = "hero-hplt-v3-cached-ingress-parity-repair-plan-v1"
HEX_SHA256 = re.compile(r"[0-9a-f]{64}")


class VerifiedIngress(NamedTuple):
    """Independently verified source bounds for the downstream physical join."""

    reports: list[dict]
    file_rows: list[int]
    provider_rows: int
    projected_rows: int
    scope: dict
    excluded_uuid_parts: list[list[dict]] | None = None


def _load(pin: dict, limit: int = MIB) -> dict:
    require(pin["uri"].startswith(original_rows.PRIVATE), "HPLT evidence must stay in private east storage")
    return pinned_json(pin["uri"], pin["sha256"], limit)


def _read_rank(ref: dict, root: str, assignment: dict, binding: dict) -> dict:
    rank = assignment["rank"]
    prefix = f"{root}/task={rank:05d}"
    require(ref["path"] == prefix + "/_complete.json" and 0 < ref["size"] <= 2 * MIB, "Invalid HPLT rank reference")
    raw = read_bytes(ref["path"], ref["size"])
    require(len(raw) == ref["size"] and sha256(raw) == ref["sha256"], "HPLT rank receipt changed")
    task = json.loads(raw)
    require(
        raw == stable_json(task)
        and task["schema"] == scan.TASK_SCHEMA
        and task["binding"] == binding
        and task["rank"] == rank
        and [report["index"] for report in task["files"]] == assignment["indices"],
        "HPLT rank differs from its frozen ingress assignment",
    )
    for key, part in task["parts"].items():
        bucket = int(key)
        digest = part["sha256"]
        require(
            key == str(bucket)
            and 0 <= bucket < source_provider_projection.PARTITIONS
            and HEX_SHA256.fullmatch(digest) is not None
            and part["path"] == f"{prefix}/partition={bucket:03d}/sha256={digest}/part-{bucket:03d}.parquet"
            and type(part["size"]) is int
            and 0 < part["size"] <= source_provider_projection.MAX_PART_BYTES
            and type(part["rows"]) is int
            and part["rows"] > 0,
            "HPLT archived-eligibility partition differs from its frozen rank",
        )
    require(
        sum(part["rows"] for part in task["parts"].values()) == sum(file["projected_rows"] for file in task["files"]),
        "HPLT archived-eligibility partitions omit or duplicate projected rows",
    )
    return task


def _verify_excluded_files(
    bundle: dict, archives: dict, schedule: dict, files: list[dict]
) -> tuple[set[int], list[list[dict]]]:
    """Independent UUID-vector readback for every omitted, historically nonempty file."""
    from experiments.datakit.scripts.hero_row_locations import hplt_excluded_uuid_audit as exclusion  # noqa: PLC0415

    exclusions = bundle["excluded_originals"]
    omitted = {entry["index"] for entry in exclusions}
    require(omitted and len(omitted) == len(exclusions) and omitted < archives.keys(), "Invalid HPLT omitted scope")
    if len(omitted) > 1:
        union = _load(bundle["archived_omission_union_impact"])
        require(
            union["schema"] == exclusion.UNION_SEAL_SCHEMA
            and union["binding"]["unverified_original_file_indices"] == sorted(omitted)
            and union["binding"]["file_plans"] == [entry["impact_plan"] for entry in exclusions]
            and union["historical_archive_rows_checked"] == sum(archives[index]["eligible_rows"] for index in omitted)
            and union["new_original_provider_body_bytes"] == union["original_locator_coverage_credit"] == 0,
            "HPLT omitted UUID proofs differ from the independent union audit",
        )
    parts: list[list[dict]] = [[] for _ in range(source_provider_projection.PARTITIONS)]
    for entry in exclusions:
        index = entry["index"]
        archive_readback = _load(entry["archive_readback"])
        file_plan_pin = entry["archive_file_plan"]
        file_plan = _load(file_plan_pin, scan.MAX_PLAN_BYTES)
        quarantine = _load(entry["quarantine"])
        audit_pin = entry["impact_plan"]
        impact = _load(audit_pin)
        count = archives[index]["eligible_rows"]
        digest = archive_readback["ordered_uuid_file"]["sha256"]
        require(
            quarantine["schema"] == "hero-hplt-quarantined-contributing-original-v1"
            and quarantine["quarantined_file_index"] == index
            and quarantine["no_accepted_original_checkpoint"] is True
            and quarantine["schedule_sha256"] == bundle["schedule"]["sha256"]
            and quarantine["source_plan_sha256"] == schedule["source_plan"]["sha256"]
            and quarantine["expected_original_pin"] == files[index]["original_pin"]
            and quarantine["expected_physical_original_rows"] == files[index]["rows"]
            and file_plan["schema"] == "hero-hplt-historical-only-uuid-file-read-plan-v1"
            and file_plan["source_schedule_sha256"] == bundle["schedule"]["sha256"]
            and file_plan["frozen_source_plan"]["sha256"] == schedule["source_plan"]["sha256"]
            and file_plan["archive_footer_inventory"]["sha256"] == schedule["archive_footer_plan"]["sha256"]
            and file_plan["ingress_mapping"]["sha256"] == schedule["frozen_ingress_index_mapping"]["sha256"]
            and file_plan["quarantine_proof"]["sha256"] == entry["quarantine"]["sha256"]
            and file_plan["archive_file"] == archives[index]
            and file_plan["maximum_historical_uuid_body_bytes"] == archive.archived_id_body_budget(archives[index])
            and file_plan["no_original_row_position_claim"] is True
            and file_plan["original_provider_body_bytes"] == 0
            and archive_readback["schema"] == "hero-hplt-frozen-archive-only-uuid-readback-v1"
            and archive_readback["index"] == index
            and archive_readback["archive_file_plan"]["sha256"] == file_plan_pin["sha256"]
            and archive_readback["historical_eligible_rows"] == count
            and archive_readback["authoritative_original_physical_coordinates"] is False
            and archive_readback["original_provider_body_bytes"] == 0
            and archive_readback["historical_uuid_body_bytes"] == file_plan["maximum_historical_uuid_body_bytes"]
            and archive_readback["ordered_uuid_file"]["size"] == count * 16
            and impact["schema"] == exclusion.PLAN_SCHEMA
            and impact["binding"]["unverified_original_file_index"] == index
            and impact["binding"]["archive_readback_sha256"] == entry["archive_readback"]["sha256"]
            and impact["binding"]["ordered_historical_uuid_sha256"] == digest
            and impact["historical_archive_rows"] == count
            and impact["original_provider_body_bytes"] == 0
            and len(impact["parts"]) == source_provider_projection.PARTITIONS,
            "HPLT omitted input does not bind the immutable archived file UUIDs",
        )
        ordered = np.empty((count, 16), dtype=np.uint8)
        present = np.zeros(count, dtype=bool)

        def read_ids(item, impact_root=impact["root"]):
            prefix, pin = item
            data = _load(pin, 2 * MIB)
            require(data["partition"] == prefix, "HPLT omitted UUID prefix differs from pinned input")
            refs = data["historical_uuid_rows"]
            prefix_root = f"{impact_root}/historical/partition={prefix:03d}"
            require(
                len(refs) <= 1
                and all(
                    ref["path"].startswith(original_rows.PRIVATE)
                    and ref["path"] == f"{prefix_root}/sha256={ref['sha256']}/part-{prefix:03d}.parquet"
                    and HEX_SHA256.fullmatch(ref["sha256"]) is not None
                    for ref in refs
                ),
                "Repartitioned HPLT archive fragment leaves its private checksum path",
            )
            tables = [
                original_rows.read_table(ref, exclusion.ARCHIVED_SCHEMA, source_provider_projection.MAX_PART_BYTES)
                for ref in refs
            ]
            return prefix, refs, tables

        with ThreadPoolExecutor(max_workers=8) as pool:
            for prefix, refs, tables in pool.map(read_ids, enumerate(impact["parts"])):
                parts[prefix].extend(refs)
                for table in tables:
                    require(
                        len(table) > 0
                        and table["provider_uuid"].null_count == 0
                        and table["archived_ingress_row"].null_count == 0,
                        "HPLT omitted UUID fragment is empty or contains nulls",
                    )
                    positions = table["archived_ingress_row"].to_numpy()
                    ids = table["provider_uuid"].combine_chunks()
                    uuid_bytes = np.frombuffer(
                        ids.buffers()[1], dtype=np.uint8, count=len(ids) * 16, offset=ids.offset * 16
                    ).reshape(-1, 16)
                    require(
                        np.all((positions >= 0) & (positions < count))
                        and np.unique(positions).size == len(positions)
                        and not np.any(present[positions])
                        and np.all(uuid_bytes[:, 0] == prefix),
                        "HPLT omitted UUID fragments duplicate, omit or misplace archived coordinates",
                    )
                    ordered[positions] = uuid_bytes
                    present[positions] = True
        require(np.all(present) and sha256(ordered.tobytes()) == digest, "HPLT omitted ordered UUID digest changed")
    return omitted, parts


def cached_repair(
    repair: dict, digest: str, binding: dict, file_root: str, assignment: dict, archives: dict, omitted: set[int]
) -> tuple[str, dict, dict]:
    """Validate cached repair inputs without resolving or opening any original provider body."""
    indices = assignment["indices"]
    included = sorted(set(indices) - omitted)
    task = repair["task"]
    require(
        repair["schema"] == PARITY_REPAIR_SCHEMA
        and repair["original_binding"] == binding
        and task["rank"] == assignment["rank"]
        and task["indices"] == included
        and included
        and repair["excluded_indices"] == sorted(set(indices) & omitted)
        and repair["maximum_new_original_body_bytes"] == 0
        and task["maximum_historical_uuid_body_bytes"]
        == sum(archive.archived_id_body_budget(archives[index]) for index in included if index != 192)
        and [item["index"] for item in task["reused_original_markers"]] == included
        and all(
            item["path"] == f"{file_root}/file={item['index']:06d}/_complete.json"
            and HEX_SHA256.fullmatch(item["sha256"]) is not None
            for item in task["reused_original_markers"]
        ),
        "HPLT replacement rank must use only its exact retained original checkpoints",
    )
    task_binding = {**binding, "cached_repair_sha256": digest}
    task_root = file_root.rsplit("/binding=", 1)[0] + "/partial-archive-parity/binding="
    task_root += sha256(stable_json(task_binding))
    return task_root, task, task_binding


def _partial_task_inputs(bundle, binding, root, file_root, assignments, archives, omitted) -> list[tuple]:
    """Reuse intact ranks and check replacement parity only for affected ranks."""
    task_pins = bundle["tasks"]
    require(len(task_pins) == len(assignments), "HPLT partial archive parity rank population changed")
    tasks = []
    for receipt, assignment in zip(task_pins, assignments, strict=True):
        indices = assignment["indices"]
        included = sorted(set(indices) - omitted)
        if not included:
            require(receipt is None, "Entirely omitted HPLT task may not supply coordinate evidence")
        elif "repair" in receipt:
            repair_pin = receipt["repair"]
            repair = _load(repair_pin)
            task = cached_repair(repair, repair_pin["sha256"], binding, file_root, assignment, archives, omitted)
            tasks.append((receipt["task"], *task))
        else:
            require(included == indices, "An omitted HPLT file requires a corrected cached rank receipt")
            tasks.append((receipt["task"], root, assignment, binding))
    return tasks


def verify(carrier: dict, bundle: dict) -> VerifiedIngress:
    """Verify the full contributing scope, or an explicit exact-partial complement."""
    eligibility = source_provider_projection.provider_eligibility(carrier)
    partial = bundle["schema"] == PARTIAL_BUNDLE_SCHEMA
    require((partial or bundle["schema"] == BUNDLE_SCHEMA) and eligibility is not None, "Expected HPLT ingress proof")
    assert eligibility is not None
    source_pin = bundle["original_plan"]
    original = _load(source_pin, 8 * MIB)
    identity = source_provider_projection.provider_identity(carrier)
    require(
        source_provider_projection.provider_identity(original) == identity,
        "Frozen HPLT ingress describes a different original provider inventory",
    )
    schedule_pin = bundle["schedule"]
    schedule = _load(schedule_pin)
    for bundle_key, schedule_key in (
        ("original_plan", "source_plan"),
        ("empty_archive", "archive_empty_audit"),
        ("archive_footers", "archive_footer_plan"),
        ("archive_mapping", "frozen_ingress_index_mapping"),
        ("pilot_archive_parity", "already_computed_pilot_order_parity"),
        ("quarantined_checksum", "quarantined_707_checksum_discrepancy"),
    ):
        require(bundle[bundle_key]["sha256"] == schedule[schedule_key]["sha256"], "HPLT ingress evidence pin changed")
    empty_proof = _load(bundle["empty_archive"])
    empty = empty_proof["objects"]
    exclusions = [file["index"] for file in empty]
    archive_plan = _load(bundle["archive_footers"], scan.MAX_PLAN_BYTES)
    archives = {file["index"]: file for file in archive_plan["files"]}
    archive.validate_archived_inventory(original, empty, archive_plan["files"])
    require(
        empty_proof["schema"] == "hero-hplt-frozen-ingress-empty-file-audit-v1"
        and empty_proof["eligible_rows"] == 0
        and empty_proof["body_bytes"] == len(empty) * archive.EMPTY_SIZE
        and exclusions == schedule["verified_unchanged_empty_archived_indices"],
        "HPLT archive-empty files are not independently verified for the exact replay scope",
    )
    control_pin = bundle["archive_empty_control_failures"]
    controls = _load(control_pin)
    control_indices = [row["index"] for row in controls["controls"]]
    require(
        controls["schema"] == "hero-hplt-frozen-ingress-archive-empty-controls-terminal-v1"
        and control_indices == [330, 1119]
        and set(control_indices) <= set(exclusions)
        and controls["archived_empty_scope_retained"] is True
        and all(
            row["historical_archive_verified_empty"] is True
            and row["provider_checkpoint_accepted"] is False
            and row["errors"] == ["ValueError: Original HPLT compressed MD5 or byte size differs"]
            for row in controls["controls"]
        ),
        "HPLT archive-empty size or MD5 failures must remain unverified original hashes",
    )
    mapping = _load(bundle["archive_mapping"])
    controls = mapping["actual_frozen_normalization_controls"]
    normalized = carrier["normalized_main_output_dir"].removesuffix("/outputs/main").rsplit("/", 1)[-1]
    archived_normalized = f"s3://marin-na/marin/normalized/{normalized}"
    require(
        mapping["all_1294_provider_index_uris_match_archived_enumeration"] is True
        and mapping["three_critical_historical_implementations_match_current_frozen_ast"] is True
        and mapping["observed_raw_files"] == len(original["provider_files"])
        and controls[archived_normalized + "/.executor_status"]["status"] == "SUCCESS"
        and controls[archived_normalized + "/.executor_info"]["executor_info"]["dependencies"] == [archive.ROOT],
        "HPLT archive does not prove the actual frozen normalized input mapping",
    )
    files = original["provider_files"]
    quarantine = _load(bundle["quarantined_checksum"])
    require(
        707 in exclusions
        and quarantine["provider_file_index"] == 707
        and quarantine["provider_uri"] == files[707]["uri"]
        and quarantine["expected_body_bytes"] == files[707]["original_pin"]["size"]
        and quarantine["official_md5"] == files[707]["original_pin"]["md5"]
        and quarantine["observed_full_body_md5"] != quarantine["official_md5"]
        and quarantine["coordinate_checkpoint_accepted"] is False,
        "HPLT checksum-mismatched original must remain quarantined with no credited row positions",
    )
    file_binding = hplt_projection_wave.file_binding(original, source_pin["sha256"])
    file_root = schedule["provider_checkpoint_root"]
    suffix = f"/binding={file_binding}/files"
    require(
        file_root.startswith(original_rows.PRIVATE)
        and file_root.endswith(suffix)
        and schedule["original_file_binding_sha256"] == file_binding,
        "HPLT ingress names a different original coordinate checkpoint",
    )
    scan.verify_execution_plan(schedule, original, archives, file_root)
    projected_rows = eligibility["projected_rows"]
    binding = {
        "source": carrier["source"],
        "provider_inventory_sha256": identity,
        "schedule_sha256": schedule_pin["sha256"],
        "archive_sha256": bundle["archive_footers"]["sha256"],
        "archive_empty_sha256": bundle["empty_archive"]["sha256"],
        "file_binding_sha256": file_binding,
        "worker_sha256": sha256(Path(scan.__file__).read_bytes()),
    }
    root = file_root.removesuffix(suffix) + f"/frozen-ingress/binding={sha256(stable_json(binding))}"
    assignments = list(schedule["assignments"])
    deferred = schedule["deferred_original_indices"]
    if deferred:
        assignments.append({"rank": len(assignments), "indices": deferred})
    pilot = _load(bundle["pilot_archive_parity"])

    if partial:
        omitted, excluded_parts = _verify_excluded_files(bundle, archives, schedule, files)
        tasks = _partial_task_inputs(bundle, binding, root, file_root, assignments, archives, omitted)
    else:
        omitted, excluded_parts = set(), None
        seal_pin = bundle["frozen_ingress_seal"]
        seal = _load(seal_pin)
        require(
            seal_pin["uri"] == root + "/_complete.json"
            and seal["schema"] == scan.SEAL_SCHEMA
            and seal["binding"] == binding
            and seal["independently_ordered_archived_uuid_parity"] is True
            and seal["complete_frozen_ingress_uuid_scope"] is True
            and seal["complete_unfiltered_original_scope"] is False
            and seal["archive_empty_indices"] == exclusions
            and seal["quarantined_707_checksum_discrepancy"] == schedule["quarantined_707_checksum_discrepancy"]
            and seal["contributing_original_indices"] == sorted(archives)
            and seal["file_rows"] == [file["rows"] for file in files]
            and seal["partitions"] == source_provider_projection.PARTITIONS
            and seal["projected_rows"] == projected_rows == schedule["expected_eligible_original_occurrences"],
            "HPLT ingress seal does not establish all and only the historical eligible rows",
        )
        tasks = [(ref, root, assignment, binding) for ref, assignment in zip(seal["tasks"], assignments, strict=True)]

    def check_rank(inputs):
        ref, task_root, assignment, task_binding = inputs
        task = _read_rank(ref, task_root, assignment, task_binding)
        reused = {}
        if "cached_repair_sha256" in task_binding:
            reused = {item["index"]: item["sha256"] for item in assignment["reused_original_markers"]}
        for report in task["files"]:
            index = report["index"]
            item = archives[index]
            prefix = f"{file_root}/file={index:06d}"
            require(index not in reused or report["marker_sha256"] == reused[index], "HPLT cached original pin changed")
            original_pin = pinned_json(prefix + "/_complete.json", report["marker_sha256"], MIB)
            observed = hplt_projection.validate_file_report(original_pin, files[index], file_binding, prefix)
            historical_body_budget = 0 if index == 192 else archive.archived_id_body_budget(item)
            require(
                all(report[field] == value for field, value in observed.items())
                and report["projected_rows"] == item["eligible_rows"]
                and HEX_SHA256.fullmatch(report["ordered_uuid_sha256"]) is not None
                and report["historical_uuid_body_bytes"] == historical_body_budget,
                "HPLT original MD5, physical positions, or ordered archival UUID proof differs",
            )
            if index == 192:
                require(
                    report["ordered_uuid_sha256"] == pilot["ordered_id_sha256"]
                    and pilot["original_projection_checkpoint"]["sha256"] == report["marker_sha256"],
                    "HPLT rank used a different independent archive parity pilot",
                )
        return task

    with ThreadPoolExecutor(max_workers=12) as pool:
        reports = list(pool.map(check_rank, tasks))
    observed = [proof for task in reports for proof in task["files"]]
    included = sorted(archives.keys() - omitted)
    expected_projected = sum(archives[index]["eligible_rows"] for index in included)
    require(
        sorted(proof["index"] for proof in observed) == included
        and sum(proof["projected_rows"] for proof in observed) == expected_projected
        and expected_projected + sum(archives[index]["eligible_rows"] for index in omitted) == projected_rows
        and sum(proof["read_bytes"] for proof in observed)
        == sum(files[index]["original_pin"]["size"] for index in included)
        and sum(proof["historical_uuid_body_bytes"] for proof in observed)
        == sum(archive.archived_id_body_budget(archives[index]) for index in included if index != 192),
        "HPLT rank proofs do not reconcile the frozen original eligibility scope",
    )
    if not partial:
        require(
            seal["original_body_bytes_verified"] == schedule["exact_total_nonempty_original_bytes"]
            and seal["historical_uuid_body_bytes_verified"]
            == schedule["maximum_historical_uuid_body_bytes"] + schedule["deferred_historical_uuid_body_bytes"],
            "Complete HPLT ingress seal changed original or archived read totals",
        )
    included_set = set(included)
    file_rows = [file["rows"] if index in included_set else 0 for index, file in enumerate(files)]
    scope = {
        "complete_frozen_ingress_uuid_scope": not partial,
        "complete_unfiltered_original_scope": False,
        "original_files_verified": len(included),
        "historical_archive_empty_original_indices": exclusions,
        "checksum_discrepancy": bundle["quarantined_checksum"],
        "archived_empty_controls_with_unverified_original_hashes": control_indices,
        "archived_empty_original_control_failure_proof": control_pin,
    }
    if partial:
        scope.update(
            {
                "excluded_contributing_original_indices": sorted(omitted),
                "excluded_historical_uuid_rows": projected_rows - expected_projected,
                "contributing_original_exclusion_proofs": bundle["excluded_originals"],
                "included_original_ordinal_bounds_verified": True,
            }
        )
        if len(omitted) > 1:
            scope["archived_omission_union_impact"] = bundle["archived_omission_union_impact"]
    else:
        scope["archived_uuid_parity_seal"] = bundle["frozen_ingress_seal"]
    return VerifiedIngress(
        reports,
        file_rows,
        sum(file_rows),
        expected_projected,
        scope,
        excluded_parts,
    )
