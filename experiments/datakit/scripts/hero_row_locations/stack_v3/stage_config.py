# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind digest-verified requests to the pinned Stack v3 replacement inventory."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq

from experiments.datakit.scripts.hero_row_locations.stack_v3 import frozen_selection as frozen
from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import (
    CONFIG_LIMIT,
    EXPECTED_FILES,
    EXPECTED_OCCURRENCES,
    EXPECTED_QUALITY_COUNTS,
    MIB,
    REQUEST_COLUMNS,
    REQUEST_LIMIT,
    read_pinned,
)
from experiments.datakit.store.stack_v3_recovery import ParquetPin, Snapshot

SNAPSHOT_SHA256 = "6cbfffd97b5c6dae51bcaea747d5f680c130412726d4e6c124da2d24b7d00e0f"
REQUEST_MANIFEST_LIMIT = 24 * MIB
FROZEN_LEDGER_COUNT = 12818


def stage_config(
    snapshot_uri: str,
    frozen_plan_uri: str,
    manifest_uri: str,
    manifest_sha256: str,
    requests_uri: str,
    output: Path,
) -> dict:
    """Write a config only after reading back the bound request table."""
    snapshot = json.loads(read_pinned(snapshot_uri, CONFIG_LIMIT, SNAPSHOT_SHA256))
    inventory = Snapshot(snapshot["revision"], tuple(ParquetPin(**item) for item in snapshot["files"]))
    if len(inventory.files) != EXPECTED_FILES:
        raise ValueError("Pinned Stack v3 provider inventory is incomplete")
    frozen_source = frozen.source_plan(frozen_plan_uri)
    evidence = json.loads(read_pinned(manifest_uri, REQUEST_MANIFEST_LIMIT, manifest_sha256))
    if (
        evidence["request_count"] != EXPECTED_OCCURRENCES
        or evidence["distinct_canonical_ids"] != EXPECTED_OCCURRENCES
        or evidence["frozen_plan_sha256"] != frozen.PLAN_SHA256
        or evidence["frozen_inventory_sha256"] != frozen.INVENTORY_SHA256
        or evidence["frozen_source_sha256"] != frozen.FROZEN_SOURCE_SHA256
        or evidence["frozen_index_sha256"] != frozen.SELECTED_INDEX_SHA256
        or evidence["quality_counts"] != {str(key): count for key, count in EXPECTED_QUALITY_COUNTS.items()}
        or not (len(evidence["shards"]) == evidence["frozen_ledger_count"] == FROZEN_LEDGER_COUNT)
    ):
        raise ValueError("Prepared requests do not correspond to the frozen Stack v3 selection")
    request_sha256 = evidence["parquet_sha256"]
    requests = read_pinned(requests_uri, REQUEST_LIMIT, request_sha256)
    with pq.ParquetFile(io.BytesIO(requests)) as parquet:
        if (
            parquet.metadata.num_rows != EXPECTED_OCCURRENCES
            or len(requests) != evidence["parquet_bytes"]
            or parquet.schema_arrow.names != REQUEST_COLUMNS
        ):
            raise ValueError("Prepared request table differs from its manifest")
    pin = {"uri": requests_uri, "sha256": request_sha256, "count": EXPECTED_OCCURRENCES}
    config = snapshot | {
        "recipe": frozen_source["recipe"],
        "requests": pin,
        "requests_manifest_sha256": manifest_sha256,
        "snapshot_sha256": SNAPSHOT_SHA256,
    }
    raw = (json.dumps(config, indent=2) + "\n").encode()
    with output.open("xb") as stream:
        stream.write(raw)
    return {"config_sha256": hashlib.sha256(raw).hexdigest(), "requests": pin}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--frozen-plan", required=True)
    parser.add_argument("--request-manifest", required=True)
    parser.add_argument("--request-manifest-sha256", required=True)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            stage_config(
                args.snapshot,
                args.frozen_plan,
                args.request_manifest,
                args.request_manifest_sha256,
                args.requests,
                args.output,
            )
        )
    )


if __name__ == "__main__":
    main()
