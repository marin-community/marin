# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test Stack v3 identity and replay receipts with local Parquet fixtures."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.datakit.normalize import generate_id

from experiments.datakit.scripts.hero_row_locations.stack_v3 import scan as worker
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    reconstruction_code_digests,
)


def repository(content, repo_id, commit_id):
    return {
        "repo_path": f"example/repository-{repo_id}",
        "commit_id": commit_id,
        "repo_id": repo_id,
        "num_files": 1,
        "github_metadata": {"branch": "main"},
        "files": [{"file_path": "file.py", "content_id": content, "content": content}],
    }


def hero_hash(repo_id, content):
    return generate_id(f"Repository: example/repository-{repo_id}\n\nFile: file.py\n{content}")


def test_identity_scan_preserves_candidate_rows_and_reuses_receipts(tmp_path, monkeypatch):
    rows = [
        repository("matching", 5, "commit-1"),
        repository("changed", 5, "commit-1"),
        repository("matching", 5, "wrong-commit"),
        repository("unrequested", 6, "commit-1"),
        repository("more matching", 7, None),
        repository("matching", 5, "commit-1"),
    ]
    data = tmp_path / "data"
    data.mkdir()
    path = data / "part-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)

    requests = tmp_path / "requests.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": hero_hash(5, "matching"),
                    "repo_id": 5,
                    "commit_id": "commit-1",
                    "normalized_shard": "frozen-0",
                    "normalized_row": 0,
                    "quality_bucket": 1,
                },
                {
                    "id": hero_hash(7, "more matching"),
                    "repo_id": 7,
                    "commit_id": None,
                    "normalized_shard": "frozen-1",
                    "normalized_row": 2,
                    "quality_bucket": 4,
                },
            ]
        ),
        requests,
    )
    transform = ProviderTransform.STACK_V3
    recipe = ReconstructionRecipe(transform, "text", "repo_id", 128, *reconstruction_code_digests(transform))
    config = tmp_path / "config.json"
    pin = {
        "path": path.relative_to(tmp_path).as_posix(),
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    config.write_text(
        json.dumps(
            {
                "revision": "1" * 40,
                "files": [pin],
                "recipe": asdict(recipe),
                "requests": {
                    "uri": str(requests),
                    "sha256": hashlib.sha256(requests.read_bytes()).hexdigest(),
                    "count": 2,
                },
            }
        )
    )
    config_sha256 = hashlib.sha256(config.read_bytes()).hexdigest()

    @contextmanager
    def open_local(snapshot, provider_pin):
        with (tmp_path / provider_pin.path).open("rb") as stream:
            yield pq.ParquetFile(stream)

    monkeypatch.setattr(worker, "open_parquet", open_local)
    output = tmp_path / "output"
    worker.run(str(config), config_sha256, str(output), file_indexes=[0])
    receipt = output / "files" / "00000.json"
    report = json.loads(receipt.read_bytes())
    assert report["rows_read"] == 6
    assert [
        (group["first_file_row"], group["rows"], group["replay_projected_bytes"] > 0) for group in report["row_groups"]
    ] == [(0, 2, True), (2, 2, False), (4, 2, True)]
    assert report["candidates"] == [
        {"file_row": 0, "repo_id": 5, "commit_id": "commit-1", "id": hero_hash(5, "matching")},
        {"file_row": 1, "repo_id": 5, "commit_id": "commit-1", "id": hero_hash(5, "changed")},
        {"file_row": 4, "repo_id": 7, "commit_id": None, "id": hero_hash(7, "more matching")},
        {"file_row": 5, "repo_id": 5, "commit_id": "commit-1", "id": hero_hash(5, "matching")},
    ]
    assert "more matching" not in receipt.read_text()

    class SingleIrisTask:
        num_tasks = 1
        task_index = 0

    monkeypatch.setattr(worker, "get_job_info", SingleIrisTask)
    path.unlink()
    worker.run(str(config), config_sha256, str(output), partition_offset=0, partitions=1)
    assert json.loads(receipt.read_bytes()) == report
    report["row_groups"][1]["first_file_row"] = 1
    receipt.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Non-contiguous"):
        worker.run(str(config), config_sha256, str(output), partition_offset=0, partitions=1)
