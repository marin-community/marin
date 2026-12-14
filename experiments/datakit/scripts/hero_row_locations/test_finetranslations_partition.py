# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pytest

from experiments.datakit.scripts.hero_row_locations import (
    finetranslations_partition,
    finetranslations_projection,
    original_rows,
)
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.provider_locators import RANGE_OVERHEAD_BYTES
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import publish_marker, sha256, stable_json


def test_partition_rank_requires_and_verifies_every_cached_wave_file(tmp_path):
    inventory = {
        "dataset": "sample",
        "provider_revision": "revision",
        "provider_files": [
            {
                "index": i,
                "uri": f"https://example.invalid/file-{i}.parquet",
                "repository_path": f"file-{i}.parquet",
                "original_pin": {"size": 1, "blob_id": "blob", "lfs_sha256": "lfs"},
            }
            for i in range(2)
        ],
    }
    binding = {"scan_tasks": 1, "partitions": 256, "original_inventory_sha256": "input", "footer_plan_sha256": "footer"}
    footer = {"raw_rows": 2, "footer_bytes": 10, "projected_bytes": 20}
    footers = {"files": [footer, footer]}
    plans = finetranslations_projection.provider_scope(inventory)["files"]
    root = str(tmp_path / "provider")
    work = tmp_path / "temp"
    work.mkdir()
    key = bytes.fromhex("ab" * 16)

    def project(file, _footer):
        table = pa.Table.from_arrays([[key], [file["index"]], [1]], schema=original_rows.PROVIDER_SCHEMA)
        return table, {"read_bytes": 30, "range_requests": 2, "range_throttles": 0, "range_transient_errors": 0}

    waves = []
    for index, plan in enumerate(plans):
        _, report = finetranslations_projection.projection_report(
            index, root, binding, plan, footer, work=work, replay=project
        )
        byte_limit = 30 + RANGE_OVERHEAD_BYTES
        wave = {
            "schema": finetranslations_projection.WAVE_PLAN_SCHEMA,
            "original_inventory_sha256": "input",
            "footer_plan_sha256": "footer",
            "scan_tasks": 1,
            "ranks": [{"rank": 0, "file_indices": [index]}],
            "maximum_provider_body_bytes": byte_limit,
        }
        wave_path = tmp_path / f"wave-{index}.json"
        wave_bytes = stable_json(wave)
        digest = sha256(wave_bytes)
        wave_path.write_bytes(wave_bytes)
        publish_marker(
            f"{root}/wave={digest}/rank=00000.json",
            {
                "schema": finetranslations_projection.WAVE_RECEIPT_SCHEMA,
                "wave_plan_sha256": digest,
                "production_rank": 0,
                "binding": binding,
                "files": [report],
            },
        )
        waves.append((str(wave_path), digest, byte_limit))

    with pytest.raises(ValueError, match="omit original files"):
        finetranslations_partition.partition_rank(inventory, footers, binding, root, 0, waves[:1], work)

    missing_marker = tmp_path / "provider" / "file=000001" / "_complete.json"
    saved = missing_marker.read_bytes()
    missing_marker.unlink()
    with pytest.raises(ValueError, match="Missing cached FineTranslations coordinate checkpoint 1"):
        finetranslations_partition.partition_rank(inventory, footers, binding, root, 0, waves, work)
    missing_marker.write_bytes(saved)

    retained_path = tmp_path / "retained-audit.json"
    retained_raw = stable_json(
        {
            "projection_root": root,
            "provider_original_body_reads": 0,
            "retained_indices": [1],
            "independently_digest_audited_retained_payloads": [
                {"index": 1, "marker": {"path": str(missing_marker), "sha256": sha256(saved)}}
            ],
        }
    )
    retained_path.write_bytes(retained_raw)
    retained = [(str(retained_path), sha256(retained_raw))]
    finetranslations_partition.partition_rank(inventory, footers, binding, root, 0, waves[:1], work, retained=retained)
    proof, _ = finetranslations_projection.verify_task(binding, root, 0, plans, footers["files"])
    part = original_rows.read_table(proof["parts"]["171"], original_rows.PROVIDER_SCHEMA, 16_384)
    assert part["provider_uuid"].to_pylist() == [key, key]
    assert part["file_index"].to_pylist() == [0, 1]
    assert part["file_row"].to_pylist() == [1, 1]
