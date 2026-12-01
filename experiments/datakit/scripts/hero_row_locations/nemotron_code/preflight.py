# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify original-provider object pins and UUID projection budgets."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem import cluster_config
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import (
    FOOTER_CAP,
    BoundedRemoteFile,
    add_input_arguments,
    load_inputs,
    parquet_footer,
    projected_uuid_bytes,
    provider_snapshot,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import require, sha256


def check(item, route):
    """Read one pinned file's metadata without scanning its data columns."""
    with cluster_config.use_data_config(route):
        fs, key = filesystem_for(item["path"])
        observed = provider_snapshot(fs, key)
        require(observed == item["provider_snapshot"], f"Pinned R2 object changed: {item['file_index']}")
        with fs.open(key, "rb", cache_type="none", block_size=65536) as stream:
            with BoundedRemoteFile(stream, observed["size"], FOOTER_CAP) as reader:
                metadata = parquet_footer(reader)
                with pq.ParquetFile(reader, metadata=metadata, pre_buffer=False) as parquet:
                    projected = projected_uuid_bytes(parquet, item["raw_rows"], item["provider_uuid_field"])
                footer_bytes = reader.bytes_read
        require(provider_snapshot(fs, key) == observed, "Original object changed while verifying metadata")
    return {
        "file_index": item["file_index"],
        "provider_rows": metadata.num_rows,
        "projected_uuid_bytes": projected,
        "footer_bytes": footer_bytes,
        "provider_snapshot": observed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files, route = load_inputs(args.inventory, args.inventory_sha256, args.legacy_config, args.legacy_config_sha256)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(partial(check, route=route), files))
    report = {
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "source": files[0]["source"],
        "target_cluster": files[0]["target_cluster"],
        "files": results,
        "provider_files": len(results),
        "provider_rows": sum(r["provider_rows"] for r in results),
        "projected_uuid_bytes": sum(r["projected_uuid_bytes"] for r in results),
        "footer_bytes": sum(r["footer_bytes"] for r in results),
        "inventory_sha256": args.inventory_sha256,
        "legacy_route_sha256": args.legacy_config_sha256,
    }
    raw = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    with args.output.open("xb") as stream:
        stream.write(raw)
    print(json.dumps({key: value for key, value in report.items() if key != "files"} | {"sha256": sha256(raw)}))


if __name__ == "__main__":
    main()
