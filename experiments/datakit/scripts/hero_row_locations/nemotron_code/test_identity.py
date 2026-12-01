# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise a sparse selection with original UUIDs in every normalization shard."""

import json
from pathlib import Path
from time import monotonic
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
from marin.datakit import partition_filename

from experiments.datakit.scripts.hero_row_locations.nemotron_code.identity import duplicate_stage, extract_task
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256, stable_json


def test_sparse_selection_retains_duplicates_from_unselected_shards(tmp_path: Path):
    source = "test/source"
    uuid_field = "source_uuid"
    main = tmp_path / "main"
    duplicates = tmp_path / "dups"
    selection = tmp_path / "selection"
    work = tmp_path / "work"
    for path in (main, duplicates, selection, work):
        path.mkdir()
    selected_id = "ab" * 16
    main_uuid, alternate_uuid = UUID(int=1), UUID(int=2)
    selected_shard, unselected_shard = (partition_filename(index, 2) for index in range(2))
    original = str(main / selected_shard)
    pq.write_table(pa.table({"id": [selected_id], uuid_field: [str(main_uuid)]}), original)
    pq.write_table(pa.table({"id": [], uuid_field: []}), duplicates / selected_shard)
    pq.write_table(
        pa.table(
            {
                "id": [selected_id, *[f"{i:032x}" for i in range(5000)]],
                uuid_field: [str(alternate_uuid), *[str(UUID(int=i + 3)) for i in range(5000)]],
            }
        ),
        duplicates / unselected_shard,
    )
    ledger = selection / "metadata.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [selected_id],
                "marin_source": [source],
                "cluster_id": [13],
                "quality_bucket": [1],
                "normalized_shard": [original],
                "normalized_row": [0],
            }
        ),
        ledger,
    )
    (selection / "_complete.json").write_bytes(
        stable_json(
            {
                "manifest": {"marin_source": source, "normalized": original, "cluster": original},
                "target_cluster": 13,
                "output": str(ledger),
                "selected_occurrences": 1,
                "quality_counts": {"1": 1},
                "ordered_occurrences_sha256": sha256(stable_json([selected_id, 0])),
            }
        )
    )
    plan = {
        "normalized_main_output_dir": str(main),
        "normalized_duplicate_output_dir": str(duplicates),
        "normalization_shards": 2,
        "ledgers": [str(ledger)],
        "tasks": 1,
        "source": source,
        "target_cluster": 13,
        "uuid_field": uuid_field,
        "duplicate_rows": 5001,
        "selected_occurrences": 1,
        "quality_counts": {"1": 1},
    }
    output = str(tmp_path / "output")
    binding, deadline = "a" * 64, monotonic() + 30
    scanned = duplicate_stage(plan, binding, output, work, deadline)
    assert scanned["duplicate_rows"] == 5001
    assert scanned["duplicate_shards"] == 2
    assert duplicate_stage(plan, binding, output, work, deadline) == scanned
    unused = Path(scanned["unselected_duplicate_pins"]["uri"])
    assert [entry["uri"] for entry in json.loads(unused.read_bytes())] == [str(duplicates / unselected_shard)]
    pin = sha256((Path(output) / "duplicates/_complete.json").read_bytes())
    bound = extract_task(plan, binding, output, work, 0, pin, deadline)
    assert bound["selected_main_rows"] == bound["alternate_rows"] == 1
    (part,) = bound["parts"]
    assert pq.read_table(part["uri"]).select(["provider_uuid", "is_main"]).to_pylist() == [
        {"provider_uuid": main_uuid.bytes, "is_main": True},
        {"provider_uuid": alternate_uuid.bytes, "is_main": False},
    ]
