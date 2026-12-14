# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay a bounded set of signed original Common Corpus files in their physical row order."""

import argparse
import hashlib
import json
from functools import partial
from time import monotonic

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from marin.datakit.download.common_corpus import OPEN_TYPES

from experiments.datakit.scripts.hero_row_locations.finetranslations_projection import open_original
from experiments.datakit.scripts.hero_row_locations.finetranslations_resolver import ScheduledResolver
from experiments.datakit.scripts.hero_row_locations.nemotron_code.project import parquet_footer
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.provider_locators import verified_cdn_location
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.hero_row_locations.original_rows import PROVIDER_SCHEMA
from experiments.datakit.scripts.metadata_cluster_external_reconstruction import common_corpus_recipe
from experiments.datakit.store.provider_reconstruction import provider_normalizer

RETAINED_BLOCK_BYTES = 4 * MIB
MAX_CACHED_ORIGINAL_BYTES = 512 * MIB


def project_original(
    scope: dict,
    file: dict,
    *,
    resolver: ScheduledResolver | None = None,
    cache_block_size: int | None = None,
) -> tuple[pa.Table, dict]:
    """Replay every eligible original record once and retain its physical coordinate."""
    normalize = provider_normalizer(common_corpus_recipe())
    started = monotonic()
    if cache_block_size is not None:
        require(
            cache_block_size == RETAINED_BLOCK_BYTES and file["provider_size"] <= MAX_CACHED_ORIGINAL_BYTES,
            "Common Corpus retained blocks exceed the source read or memory scope",
        )
    resolve = partial(verified_cdn_location, scope, file)
    original = resolve() if resolver is None else resolver.resolve(resolve, file["index"])
    digest = hashlib.sha256()
    groups = []
    coordinates = []
    file_row = 0
    with open_original(
        scope,
        file,
        read_cap=file["payload_read_cap"],
        signed_location=original,
        retry_body_bytes=file["retry_read_cap"],
        cache_block_size=cache_block_size,
    ) as (reader, transfer):
        footer = parquet_footer(reader)
        row_groups = [footer.row_group(rank).num_rows for rank in range(footer.num_row_groups)]
        if file.get("rows") is not None:
            assert footer.num_rows == file["rows"] and row_groups == file["row_group_rows"]
        with pq.ParquetFile(reader, metadata=footer, pre_buffer=False) as parquet:
            for group, rows in enumerate(row_groups):
                eligibility = parquet.read_row_group(group, columns=["language", "open_type"], use_threads=False)
                eligible_offsets = {
                    index
                    for index, item in enumerate(eligibility.to_pylist())
                    if item["language"] == "English" and item["open_type"] in OPEN_TYPES
                }
                assert len(eligibility) == rows
                projected = 0
                if eligible_offsets:
                    position = 0
                    for batch in parquet.iter_batches(
                        columns=["identifier", "text"], row_groups=[group], batch_size=256, use_threads=False
                    ):
                        for row in batch.to_pylist():
                            if position in eligible_offsets:
                                docs = list(normalize([row]))
                                assert len(docs) <= 1
                                for doc in docs:
                                    document_id = bytes.fromhex(doc["id"])
                                    physical_row = file_row + position
                                    digest.update(document_id)
                                    digest.update(physical_row.to_bytes(8, "big"))
                                    coordinates.append((document_id, file["index"], physical_row))
                                    projected += 1
                            position += 1
                    assert position == rows
                groups.append(
                    {
                        "row_group": group,
                        "raw_rows": rows,
                        "eligible_rows": len(eligible_offsets),
                        "projected": projected,
                    }
                )
                file_row += rows
    assert file_row == footer.num_rows
    table = (
        pa.Table.from_arrays(list(zip(*coordinates, strict=True)), schema=PROVIDER_SCHEMA)
        if coordinates
        else pa.Table.from_batches([], schema=PROVIDER_SCHEMA)
    )
    assert len(table) == sum(group["projected"] for group in groups)
    return table, {
        "physical_rows": file_row,
        "eligibility": groups,
        "projected_rows": sum(group["projected"] for group in groups),
        "ordered_coordinate_sha256": digest.hexdigest(),
        "transfer": transfer,
        "elapsed_seconds": monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--prior-canary", required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    plan = pinned_json(args.plan, args.plan_sha256)
    assert plan["schema"] == "hero-common-corpus-regional-capacity-plan-v1"
    assert plan["verified_full_source"] is False and plan["verified_selection_coverage"] is False
    assert plan["ranks"] == len(plan["files"]) <= 8 and plan["cpu_total"] == 2 * plan["ranks"] and plan["gpu_total"] == 0
    assert args.output_root.startswith("s3://marin-us-east-02a/marin/user/")
    rank = args.rank
    if rank is None:
        job = get_job_info()
        assert job is not None and job.num_tasks == plan["ranks"]
        rank = job.task_index
    assert 0 <= rank < plan["ranks"]
    file = plan["files"][rank]
    _, verdict = project_original(plan["scope"], file)
    if file["prior_canonical_canary"]:
        canary = pinned_json(args.prior_canary, file["prior_canonical_canary"])
        assert len(file["row_group_rows"]) == 1
        assert canary["file"]["provider_sha256"] == file["provider_sha256"]
        assert verdict["ordered_coordinate_sha256"] == canary["ordinal_projection_sha256"]
        assert verdict["projected_rows"] == canary["canary_group"]["projected_rows"]
    report = {
        "schema": "hero-common-corpus-regional-capacity-receipt-v1",
        "plan_sha256": args.plan_sha256,
        "rank": rank,
        "file": file,
        "scope": plan["scope"],
        "selection_verified": False,
        **verdict,
    }
    path = f"{args.output_root.rstrip('/')}/plan={args.plan_sha256}/task={rank:02d}/_complete.json"
    publish_marker(path, report)
    print(json.dumps({"uri": path, "sha256": sha256(stable_json(report)), **report}))


if __name__ == "__main__":
    main()
