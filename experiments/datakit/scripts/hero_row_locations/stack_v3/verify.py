# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate a sealed Stack v3 recovery against its pinned inputs and evidence."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    download,
    publish_marker,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.stack_v3 import frozen_selection as frozen
from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import (
    CLUSTER,
    CONFIG_LIMIT,
    EXPECTED_FILES,
    EXPECTED_OCCURRENCES,
    EXPECTED_QUALITY_COUNTS,
    MIB,
    RECOVERY_FILE_LIMITS,
    RECOVERY_PUBLICATION_SCHEMA,
    REQUEST_COLUMNS,
    SOURCE,
    file_sha256,
    read_pinned,
    read_requests,
    reduce,
)

AUDIT_LIMIT = 32 * MIB
SOURCE_SCHEMA = "hero-stack-v3-audited-row-locations-v1"
AUDIT_SCHEMA = "hero-stack-v3-row-location-audit-v1"


def coordinate(row):
    return row["normalized_shard"], row["normalized_row"]


def ordered_requests(pin: dict):
    """Stream request witnesses in the reducer's frozen occurrence order."""
    raw = read_requests(pin)
    with pq.ParquetFile(io.BytesIO(raw)) as parquet:
        for batch in parquet.iter_batches(columns=REQUEST_COLUMNS, batch_size=16384):
            yield from batch.to_pylist()


def verify(
    output: Path,
    config_uri: str,
    config_sha256: str,
    *,
    trial_audit: tuple[str, str] | None = None,
    transition_inventory: tuple[str, str] | None = None,
) -> dict:
    """Check report hashes, per-occurrence outcomes, and optional historical evidence."""
    marker_path = output / "_complete.json"
    marker = json.loads(marker_path.read_bytes())
    config = json.loads(read_pinned(config_uri, CONFIG_LIMIT, config_sha256))
    scope = config.get("sealed_selection")
    cluster = CLUSTER if scope is None else scope["cluster"]
    expected_occurrences = EXPECTED_OCCURRENCES if scope is None else scope["selected_occurrences"]
    expected_qualities = (
        EXPECTED_QUALITY_COUNTS
        if scope is None
        else {int(bucket): count for bucket, count in scope["quality_counts"].items()}
    )
    manifest = marker["source_manifest"]
    manifest_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    inventory_path = output / "receipt-inventory.json"
    report_path = output / "recovery.jsonl"
    if (
        marker["complete_revision"] is not True
        or marker.get("cluster", CLUSTER) != cluster
        or marker["replacement_revision"] != config["revision"]
        or marker["config_sha256"] != config_sha256
        or marker["requests"] != config["requests"]
        or marker["provider_file_pins"] != config["files"]
        or marker["recipe"] != config["recipe"]
        or manifest["source_ref"]["revision"] != config["revision"]
        or marker["source_manifest_sha256"] != manifest_sha
        or marker["file_count"] != EXPECTED_FILES
        or marker["occurrences"] != expected_occurrences
        or marker["receipt_inventory_sha256"] != file_sha256(inventory_path)
        or marker["recovery_sha256"] != file_sha256(report_path)
    ):
        raise ValueError("The sealed report differs from the production inputs or evidence")
    files = json.loads(inventory_path.read_bytes())
    offsets = {}
    total = 0
    for index, (item, pin, manifest_file) in enumerate(zip(files, config["files"], manifest["files"], strict=True)):
        if (
            item["file_index"] != index
            or item["first_split_row"] != total
            or manifest_file != {"path": pin["path"], "num_rows": item["rows"]}
        ):
            raise ValueError("Provider file offsets or manifest rows disagree")
        offsets[pin["path"]] = total, item["rows"]
        total += item["rows"]
    if total != marker["rows_read"] or len(manifest["files"]) != EXPECTED_FILES:
        raise ValueError("Provider coverage is incomplete")

    reused_count = 0
    if transition_inventory is not None:
        uri, digest = transition_inventory
        reused = json.loads(read_pinned(uri, AUDIT_LIMIT, digest))
        indexes = {item["file_index"] for item in reused}
        if len(indexes) != len(reused) or any(not 0 <= index < len(files) for index in indexes):
            raise ValueError("Invalid pre-resume checkpoint inventory")
        for item in reused:
            current = files[item["file_index"]]
            if (item["sha256"], item["rows"], item["candidate_rows"]) != (
                current["sha256"],
                current["rows"],
                current["candidates"],
            ):
                raise ValueError("A verified pre-resume checkpoint changed")
        reused_count = len(reused)

    expected = {}
    if trial_audit is not None:
        uri, digest = trial_audit
        trial_rows = json.loads(read_pinned(uri, AUDIT_LIMIT, digest))["occurrences"]
        expected = {coordinate(row): row for row in trial_rows}
        if len(expected) != len(trial_rows):
            raise ValueError("Repeated coordinates in historical trial audit")
    trial_count = len(expected)
    verified_trial_matches = 0
    shard = None
    previous_offset = -1
    seen_shards = set()
    qualities = Counter()
    outcomes = Counter()
    quality_outcomes = {}
    total = 0
    with report_path.open() as report:
        for ordinal, (line, request) in enumerate(zip(report, ordered_requests(config["requests"]), strict=True)):
            row = json.loads(line)
            location = coordinate(row)
            if location[0] != shard:
                if location[0] in seen_shards:
                    raise ValueError("Repeated frozen normalized shard in recovery report")
                shard, previous_offset = location[0], -1
                seen_shards.add(shard)
            if (
                row["occurrence"] != ordinal
                or location[1] <= previous_offset
                or row["cluster_id"] != cluster
                or row["marin_source"] != SOURCE
                or any(row[field] != request[field] for field in REQUEST_COLUMNS if field != "repo_id")
                or row["source_id"] != request["repo_id"]
            ):
                raise ValueError("Reported frozen occurrence order or coordinates are invalid")
            previous_offset = location[1]
            status = row["status"]
            hits = row["matching_rows"]
            checked = row["candidates_checked"]
            if (
                (status == "recovered" and not (len(hits) == 1 <= checked))
                or (status == "ambiguous" and not (2 <= len(hits) <= checked))
                or (status == "changed_content" and (hits or checked <= 0))
                or (status == "missing_identity" and (hits or checked != 0))
                or status not in {"recovered", "ambiguous", "changed_content", "missing_identity"}
            ):
                raise ValueError(f"Outcome {status} disagrees with the candidate evidence")
            candidate_locations = set()
            for hit in hits:
                start, length = offsets[hit["file"]]
                offset = hit["file_row_offset"]
                if (
                    not 0 <= offset < length
                    or hit["row_offset"] != start + offset
                    or hit["source_ref"] != marker["source_manifest_sha256"]
                ):
                    raise ValueError("Reported replacement coordinate is out of bounds")
                candidate_locations.add((hit["file"], offset))
            if len(candidate_locations) != len(hits):
                raise ValueError("Repeated physical replacement coordinate")
            if old_row := expected.pop(location, None):
                old_coords = {
                    (candidate["replacement_file"], candidate["replacement_file_row"])
                    for candidate in old_row["exact_candidates"]
                }
                if not old_coords <= candidate_locations or (
                    row["id"],
                    row["commit_id"],
                    row["source_id"],
                    row["quality_bucket"],
                ) != (old_row["id"], old_row["commit_id"], old_row["repo_id"], old_row["quality_bucket"]):
                    raise ValueError("A previously verified frozen match was lost")
                verified_trial_matches += 1
            total += 1
            qualities[row["quality_bucket"]] += 1
            outcomes[status] += 1
            quality_outcomes.setdefault(str(row["quality_bucket"]), Counter())[status] += 1
    if (
        expected
        or verified_trial_matches != trial_count
        or total != expected_occurrences
        or qualities != expected_qualities
        or outcomes != marker["outcomes"]
        or {str(bucket): count for bucket, count in qualities.items()} != marker["quality_counts"]
        or quality_outcomes != marker["quality_outcomes"]
    ):
        raise ValueError("Frozen coverage, quality buckets, outcome counts, or trial parity disagree")
    return {
        "complete_marker_sha256": file_sha256(marker_path),
        "verified_trial_matches": verified_trial_matches,
        "verified_reused_checkpoints": reused_count,
        "occurrences": total,
        "outcomes": dict(outcomes),
        "quality_counts": dict(qualities),
        "quality_outcomes": quality_outcomes,
    }


def verify_published(publication_pin: dict, output_prefix: str, workers: int) -> dict:
    """Reconcile published witnesses to file receipts and seal exact recovered coverage."""
    publication = json.loads(read_pinned(publication_pin["uri"], MIB, publication_pin["sha256"]))
    if (
        publication["schema"] != RECOVERY_PUBLICATION_SCHEMA
        or publication["objects"].keys() != RECOVERY_FILE_LIMITS.keys()
    ):
        raise ValueError("Recovery publication does not contain the expected sealed artifacts")
    config_pin = publication["config"]
    config = json.loads(read_pinned(config_pin["uri"], CONFIG_LIMIT, config_pin["sha256"]))
    scope = config["sealed_selection"]
    selection = scope["selection_seal"]
    seal, source, _ = frozen.read_sealed_selection(selection)
    if (
        scope["cluster"] != seal["cluster_id"]
        or scope["selected_occurrences"] != source["selected_occurrences"]
        or scope["quality_counts"] != source["quality_counts"]
    ):
        raise ValueError("Recovery config differs from the sealed source")
    with TemporaryDirectory(prefix="stack-v3-audit-") as directory:
        work = Path(directory)
        recorded = work / "published"
        recorded.mkdir()
        for name, cap in RECOVERY_FILE_LIMITS.items():
            pin = publication["objects"][name]
            download(pin["path"], recorded / name, pin["size"], pin["sha256"], cap)
        observed = verify(recorded, config_pin["uri"], config_pin["sha256"])
        replayed = work / "reconciled"
        marker = reduce(
            config_pin["uri"],
            config_pin["sha256"],
            publication["receipt_prefix"],
            replayed,
            workers=workers,
            expected_files=EXPECTED_FILES,
        )
        if any(file_sha256(replayed / name) != publication["objects"][name]["sha256"] for name in RECOVERY_FILE_LIMITS):
            raise ValueError("Published coordinates do not reproduce from the pinned file receipts")

    # A unique match supplies a row locator at the replacement revision. More
    # than one matching row is retained as evidence but does not choose an origin.
    verified_quality_counts = {
        bucket: observed["quality_outcomes"][bucket].get("recovered", 0) for bucket in scope["quality_counts"]
    }
    verified = sum(verified_quality_counts.values())
    common = {
        "source": SOURCE,
        "cluster": scope["cluster"],
        "selection_seal": selection,
        "provider_files": marker["file_count"],
        "selected_occurrences": scope["selected_occurrences"],
        "quality_counts": scope["quality_counts"],
        "verified_occurrences": verified,
        "verified_quality_counts": verified_quality_counts,
    }
    audit = {
        **common,
        "schema": AUDIT_SCHEMA,
        "audited": True,
        "outcomes": observed["outcomes"],
        "quality_outcomes": observed["quality_outcomes"],
        "replacement_revision": marker["replacement_revision"],
        "coordinate_scope": "verified_replacement_revision",
        "historical_origin": "unresolved",
        "source_manifest_sha256": marker["source_manifest_sha256"],
        "recovery_publication": publication_pin,
        "config": config_pin,
        "request_manifest": config["request_manifest"],
    }
    audit_sha = sha256(stable_json(audit))
    audit_uri = prefix_join(output_prefix, f"sha256={audit_sha}/verification-audit.json")
    publish_marker(audit_uri, audit)
    receipt = {
        **common,
        "schema": SOURCE_SCHEMA,
        "complete_source_locators": verified == scope["selected_occurrences"],
        "complete_cluster": False,
        "counts": {"selected_main_occurrences": scope["selected_occurrences"]},
        "verification_audit": {"uri": audit_uri, "sha256": audit_sha},
    }
    receipt_uri = prefix_join(output_prefix, "_complete.json")
    publish_marker(receipt_uri, receipt)
    return {"receipt": {"uri": receipt_uri, "sha256": sha256(stable_json(receipt))}, **common}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--config-sha256")
    parser.add_argument("--trial-audit", nargs=2, metavar=("URI", "SHA256"))
    parser.add_argument("--transition-inventory", nargs=2, metavar=("URI", "SHA256"))
    parser.add_argument("--published-recovery", nargs=2, metavar=("URI", "SHA256"))
    parser.add_argument("--publish-prefix")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.published_recovery:
        if not args.publish_prefix:
            parser.error("Provide a publish prefix for audited recovery")
        uri, digest = args.published_recovery
        print(json.dumps(verify_published({"uri": uri, "sha256": digest}, args.publish_prefix, args.workers), indent=2))
        return
    if not (args.output and args.config and args.config_sha256):
        parser.error("Provide the local output directory and pinned configuration")
    print(
        json.dumps(
            verify(
                args.output,
                args.config,
                args.config_sha256,
                trial_audit=tuple(args.trial_audit) if args.trial_audit else None,
                transition_inventory=tuple(args.transition_inventory) if args.transition_inventory else None,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
