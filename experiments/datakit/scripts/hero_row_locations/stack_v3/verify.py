# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate a sealed Stack v3 recovery against its pinned inputs and evidence."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import (
    CONFIG_LIMIT,
    EXPECTED_FILES,
    EXPECTED_OCCURRENCES,
    EXPECTED_QUALITY_COUNTS,
    MIB,
    file_sha256,
    read_pinned,
)

AUDIT_LIMIT = 32 * MIB


def coordinate(row):
    return row["normalized_shard"], row["normalized_row"]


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
    manifest = marker["source_manifest"]
    manifest_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    inventory_path = output / "receipt-inventory.json"
    report_path = output / "recovery.jsonl"
    if (
        marker["complete_revision"] is not True
        or marker["replacement_revision"] != config["revision"]
        or marker["config_sha256"] != config_sha256
        or marker["requests"] != config["requests"]
        or marker["provider_file_pins"] != config["files"]
        or marker["recipe"] != config["recipe"]
        or manifest["source_ref"]["revision"] != config["revision"]
        or marker["source_manifest_sha256"] != manifest_sha
        or marker["file_count"] != EXPECTED_FILES
        or marker["occurrences"] != EXPECTED_OCCURRENCES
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
    seen = set()
    qualities = Counter()
    outcomes = Counter()
    quality_outcomes = {}
    total = 0
    with report_path.open() as report:
        for ordinal, line in enumerate(report):
            row = json.loads(line)
            location = coordinate(row)
            if row["occurrence"] != ordinal or location in seen:
                raise ValueError("Reported frozen occurrence order or coordinates are invalid")
            seen.add(location)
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
        or total != EXPECTED_OCCURRENCES
        or qualities != EXPECTED_QUALITY_COUNTS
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
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--trial-audit", nargs=2, metavar=("URI", "SHA256"))
    parser.add_argument("--transition-inventory", nargs=2, metavar=("URI", "SHA256"))
    args = parser.parse_args()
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
