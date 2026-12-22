# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region probe of the component B2 and C build inputs.

Reads listings and one Parquet schema per component; nothing is copied. Prints one JSON
document so a Mac-side reader never lists or downloads store objects itself.

    uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --extra=cpu \
        --priority batch -- python experiments/lce_mix_natural/probe_inputs.py
"""

from __future__ import annotations

import json

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

CROSSREPO_ROOT = "s3://marin-us-east-02a/marin/experiments/crossrepo-longctx"
SYNTH_ROOT = "s3://marin-us-east-02a/marin/experiments/lcsynth/component-c-2026.12.22"
FAMILIES = ("instance_recall", "state_tracking", "aggregation", "doc_qa", "structure_queries")
BUCKETS = ("32k", "64k", "128k", "256k")


def listing(path: str, limit: int = 60) -> list[str] | str:
    storage = StoragePath(path)
    if not storage.exists():
        return "MISSING"
    return sorted(str(entry).rstrip("/").split("/")[-1] for entry in list(storage.ls())[:limit])


def first_parquet(root: str) -> str | None:
    for pattern in ("*.parquet", "*/*.parquet", "*/*/*.parquet"):
        matches = sorted(str(entry) for entry in StoragePath(prefix_join(root, pattern)).glob())
        if matches:
            return matches[0]
    return None


def schema(path: str) -> dict:
    with StoragePath(path).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        return {
            "path": path,
            "columns": [field.name for field in parquet.schema_arrow],
            "rows": parquet.metadata.num_rows,
        }


def main() -> None:
    configure_coreweave_s3()
    report: dict = {"crossrepo": {}, "synth": {}}
    for name in ("data", "stats", "index"):
        report["crossrepo"][name] = listing(prefix_join(CROSSREPO_ROOT, f"prod_v1/{name}"))
    report["crossrepo"]["topup"] = listing(prefix_join(CROSSREPO_ROOT, "prod_v1_topup"))
    report["crossrepo"]["topup_data"] = listing(prefix_join(CROSSREPO_ROOT, "prod_v1_topup/data"))
    for name in ("data", "cells", "SUMMARY.json", "SUMMARY.md"):
        path = prefix_join(CROSSREPO_ROOT, f"prod_v1/{name}")
        report["crossrepo"][f"prod_v1/{name}"] = "FILE" if StoragePath(path).isfile() else listing(path)

    sample = first_parquet(prefix_join(CROSSREPO_ROOT, "prod_v1/data"))
    if sample is not None:
        report["crossrepo"]["sample"] = schema(sample)
    topup_sample = first_parquet(prefix_join(CROSSREPO_ROOT, "prod_v1_topup/data"))
    if topup_sample is not None:
        report["crossrepo"]["topup_sample"] = schema(topup_sample)

    report["synth"]["root"] = listing(SYNTH_ROOT)
    for family in FAMILIES:
        for bucket in BUCKETS:
            cell = prefix_join(prefix_join(prefix_join(SYNTH_ROOT, "data"), family), bucket)
            files = (
                [str(entry) for entry in StoragePath(prefix_join(cell, "*.parquet")).glob()]
                if StoragePath(cell).exists()
                else []
            )
            report["synth"][f"{family}/{bucket}"] = {"files": len(files)}
    summary = prefix_join(SYNTH_ROOT, "SUMMARY.json")
    report["synth"]["SUMMARY.json"] = "PRESENT" if StoragePath(summary).exists() else "absent"
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
