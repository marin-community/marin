# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure byte-pinned, conditional original Dolma4PDFs replay in Iris east."""

import argparse
import json
from time import monotonic

import numpy as np
import pyarrow as pa
from iris.cluster.client.job_info import get_job_info
from marin.datakit.download.dolma4pdfs import COMPONENTS

from experiments.datakit.scripts.hero_row_locations import original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    pinned_json,
    publish_marker,
    sha256,
    stable_json,
)

ORIGINAL_PREFIX = "s3://marin-us-east-02a/marin/raw/dolma3_5_pool-d2bf6ae/dolma4pdfs/"


def replay_file(plan, file):
    """Consume every compressed byte and retain only a digest of the ordered coordinates."""
    started = monotonic()
    coordinates, read_bytes, physical_rows = original_rows.provider_matches(plan, file, None)
    offsets = coordinates["file_row"].to_numpy()
    assert len(coordinates) <= physical_rows
    assert len(offsets) == 0 or (np.all(np.diff(offsets) > 0) and 0 <= offsets[0] <= offsets[-1] < physical_rows)
    assert np.all(coordinates["file_index"].to_numpy() == file["index"])
    assert read_bytes == file["max_bytes"] == file["original_pin"]["size"]
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, coordinates.schema) as stream:
        stream.write_table(coordinates)
    return {
        "physical_rows": physical_rows,
        "projected_rows": len(coordinates),
        "provider_bytes_read": read_bytes,
        "ordered_coordinate_sha256": sha256(sink.getvalue().to_pybytes()),
        "full_original_sha256_verified": True,
        "elapsed_seconds": monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--prior-canary", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    plan = pinned_json(args.plan, args.plan_sha256)
    assert plan["schema"] == "hero-dolma4pdfs-regional-capacity-plan-v1"
    assert plan["verified_full_source"] is False and plan["verified_selection_coverage"] is False
    files = plan["provider_files"]
    assert plan["ranks"] == len(files) == 16 and plan["cpu_total"] == 32 and plan["gpu_total"] == 0
    assert args.output_root.startswith("s3://marin-us-east-02a/marin/user/")
    job = get_job_info()
    assert job is not None and job.num_tasks == plan["ranks"]
    rank = job.task_index
    assert 0 <= rank < len(files)
    file = files[rank]
    assert file["rows"] is None and file["uri"].startswith(ORIGINAL_PREFIX)
    repo_path = file["uri"].removeprefix(ORIGINAL_PREFIX)
    prefix, component, _ = repo_path.split("/", 2)
    assert prefix == "dolma4pdfs" and component in COMPONENTS and repo_path.endswith(".jsonl.zst")
    assert file["origin"] == f"hf://datasets/allenai/dolma3.5_pool@{plan['provider_revision']}/{repo_path}"
    verdict = replay_file(plan, file)
    if file["prior_canonical_canary"]:
        prior = pinned_json(args.prior_canary, file["prior_canonical_canary"])
        assert prior["file_index"] == file["index"] and prior["expected_full_sha256"] == file["original_pin"]["sha256"]
        assert verdict["ordered_coordinate_sha256"] == prior["ordered_coordinates_sha256"]
        assert verdict["physical_rows"] == prior["raw_rows"] and verdict["projected_rows"] == prior["projected_rows"]
    receipt = {
        "schema": "hero-dolma4pdfs-regional-capacity-receipt-v1",
        "plan_sha256": args.plan_sha256,
        "rank": rank,
        "component": component,
        "file": file,
        "selection_verified": False,
        **verdict,
    }
    uri = f"{args.output_root.rstrip('/')}/plan={args.plan_sha256}/task={rank:02d}/_complete.json"
    publish_marker(uri, receipt)
    print(json.dumps({"uri": uri, "sha256": sha256(stable_json(receipt)), **receipt}))


if __name__ == "__main__":
    main()
