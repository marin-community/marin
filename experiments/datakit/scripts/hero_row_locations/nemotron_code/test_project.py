# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test bounded provider projections and marker reuse against local storage."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations.nemotron_code import project


@pytest.fixture(
    params=[
        ("synthetic_question_answering", project.QA_MARKER_SCHEMA),
        ("synthetic_code_review", project.MARKER_SCHEMA),
    ]
)
def pinned_source(tmp_path, monkeypatch, request):
    split, schema = request.param
    source = tmp_path / "provider.parquet"
    uuids = [
        "00000000-0000-0000-0000-000000000001",
        "01000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000001",
        "41000000-0000-0000-0000-000000000001",
        "3f000000-0000-0000-0000-000000000001",
        "ff000000-0000-0000-0000-000000000001",
    ]
    random = Random(1)
    table = pa.table(
        {
            "content": [random.randbytes(128 * 1024).hex() for _ in uuids],
            project.PROVIDER_FIELD: uuids,
        }
    )
    pq.write_table(table, source, row_group_size=2)
    item = {
        "file_index": 2,
        "raw_rows": len(uuids),
        "path": f"{project.ORIGINAL_ROOT}/{split.replace('_', '-')}/part_00002.parquet",
        "source": project.SOURCE_PREFIX + split,
        "target_cluster": 13,
        "provider_snapshot": {"ETag": '"content-etag"', "size": source.stat().st_size},
        "historical_marker_sha256": "1" * 64,
    }
    output = tmp_path / "result"
    route = project.cluster_config.DataConfig(region_buckets={})
    local_filesystem = project.filesystem_for

    class Provider:
        etag = '"content-etag"'

        def invalidate_cache(self, key):
            pass

        def info(self, key):
            return {"ETag": self.etag, "size": source.stat().st_size}

        def open(self, key, mode, **kwargs):
            return source.open(mode)

    provider = Provider()

    def route_filesystem(uri):
        if uri == item["path"]:
            return provider, "provider"
        return local_filesystem(uri)

    monkeypatch.setattr(project, "filesystem_for", route_filesystem)
    return source, uuids, item, output, route, provider, schema


def test_projection_preserves_repeated_physical_uuids_and_reuses_checkpoint(tmp_path, pinned_source):
    source, uuids, item, output, route, _, schema = pinned_source
    args = item, "a" * 64, route, "b" * 64, str(output), tmp_path
    project.project_one_file(*args)
    marker_path = output / "providers/file=000002/_complete.json"
    raw = marker_path.read_bytes()
    marker = json.loads(raw)
    assert marker["schema"] == schema
    assert marker["source"] == item["source"] and marker["cluster"] == item["target_cluster"]
    assert marker["provider_rows"] == len(uuids)
    assert marker["provider_range_read_bytes"] < source.stat().st_size // 4
    assert marker["complete_provider_file"] is True and marker["text_read"] is False
    expected = defaultdict(list)
    for row, uid in enumerate(uuids):
        native = UUID(uid).bytes
        expected[native[0] % 64].append({"provider_uuid": native, "file_index": 2, "file_row": row})
    assert {part["partition"] for part in marker["parts"]} == expected.keys()
    for part in marker["parts"]:
        path = Path(part["uri"])
        with pq.ParquetFile(path) as parquet:
            table = parquet.read()
        assert table.schema.equals(project.UUID_SCHEMA)
        assert table.to_pylist() == expected[part["partition"]]
        assert sha256(path.read_bytes()).hexdigest() == part["sha256"]
    source.unlink()
    project.project_one_file(*args)
    assert marker_path.read_bytes() == raw

    leaf = Path(marker["parts"][0]["uri"])
    payload = leaf.read_bytes()
    leaf.write_bytes(b"X" + payload[1:])
    with pytest.raises(ValueError, match="checkpoint part changed"):
        project.project_one_file(*args)


def test_differing_r2_pin_cannot_publish_checkpoint(tmp_path, pinned_source):
    _, _, item, output, route, provider, _ = pinned_source
    provider.etag = '"changed-etag"'
    with pytest.raises(ValueError, match="differs from its historical pin"):
        project.project_one_file(item, "a" * 64, route, "b" * 64, str(output), tmp_path)
    assert not (output / "providers/file=000002/_complete.json").exists()
