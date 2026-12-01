# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import reduce


@pytest.fixture
def reduction(tmp_path):
    revision = "1" * 40
    good, duplicated, stale, absent = (digit * 32 for digit in "abcd")
    request_rows = [
        (good, 100, "a", 3, 1),
        (good, 100, "a", 4, 3),
        (duplicated, 101, None, 5, 2),
        (stale, 102, "b", 6, 1),
        (absent, 100, "other", 7, 4),
    ]
    request_file = tmp_path / "requests.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": canonical,
                    "repo_id": repo,
                    "commit_id": commit,
                    "normalized_shard": "s3://pinned/frozen.parquet",
                    "normalized_row": row,
                    "quality_bucket": bucket,
                }
                for canonical, repo, commit, row, bucket in request_rows
            ]
        ),
        request_file,
    )
    provider_files = [
        {"path": f"data/part-{file:05d}.parquet", "size": 1024, "sha256": digest * 64}
        for file, digest in enumerate("de")
    ]
    request_sha = hashlib.sha256(request_file.read_bytes()).hexdigest()
    config = {
        "requests": {"uri": str(request_file), "sha256": request_sha, "count": len(request_rows)},
        "recipe": {"transform": "stack_v3"},
        "revision": revision,
        "files": provider_files,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    receipt_prefix = tmp_path / "receipts"
    (receipt_prefix / "files").mkdir(parents=True)
    rows_per_file = [3, 4]
    candidate_sets = [
        [(100, "a", 0, good), (101, "c", 2, duplicated)],
        [(102, "b", 0, None), (101, "d", 3, duplicated)],
    ]
    for index, (rows, candidates) in enumerate(zip(rows_per_file, candidate_sets, strict=True)):
        receipt = {
            "file_index": index,
            "pin": provider_files[index],
            "config_sha256": config_sha,
            "revision": revision,
            "requests_sha256": request_sha,
            "complete": True,
            "rows_read": rows,
            "identity_projected_bytes": 50,
            "replay_projected_bytes": 700,
            "row_groups": [
                {
                    "index": 0,
                    "first_file_row": 0,
                    "rows": rows,
                    "identity_projected_bytes": 50,
                    "replay_projected_bytes": 700,
                }
            ],
            "candidates": [
                {"repo_id": repo, "commit_id": commit, "file_row": row, "id": canonical}
                for repo, commit, row, canonical in candidates
            ],
            "elapsed_seconds": 0.5,
        }
        (receipt_prefix / "files" / f"{index:05d}.json").write_text(json.dumps(receipt))
    return str(config_path), config_sha, str(receipt_prefix), tmp_path / "output"


def test_reduce_complete_receipts_reconcile_frozen_occurrences(reduction):
    reduce(*reduction, expected_files=2, expected_occurrences=5)
    _, config_sha, receipt_prefix, output = reduction
    complete = json.loads((output / "_complete.json").read_bytes())
    report = (output / "recovery.jsonl").read_bytes()
    inventory_bytes = (output / "receipt-inventory.json").read_bytes()
    assert complete["complete_revision"]
    assert complete["config_sha256"] == config_sha
    assert complete["recovery_sha256"] == hashlib.sha256(report).hexdigest()
    assert complete["receipt_inventory_sha256"] == hashlib.sha256(inventory_bytes).hexdigest()
    assert [item["sha256"] for item in json.loads(inventory_bytes)] == [
        hashlib.sha256((Path(receipt_prefix) / "files" / f"{index:05d}.json").read_bytes()).hexdigest()
        for index in range(2)
    ]
    assert complete["outcomes"] == {"recovered": 2, "ambiguous": 1, "changed_content": 1, "missing_identity": 1}
    assert complete["quality_outcomes"] == {
        "1": {"recovered": 1, "changed_content": 1},
        "2": {"ambiguous": 1},
        "3": {"recovered": 1},
        "4": {"missing_identity": 1},
    }
    recovered, repeated, ambiguous, changed, missing = map(json.loads, report.splitlines())
    assert recovered["matching_rows"] == repeated["matching_rows"]
    assert recovered["normalized_row"] == 3 and repeated["normalized_row"] == 4
    assert recovered["matching_rows"][0]["source_ref"] == complete["source_manifest_sha256"]
    assert [match["row_offset"] for match in ambiguous["matching_rows"]] == [2, 6]
    assert [match["file_row_offset"] for match in ambiguous["matching_rows"]] == [2, 3]
    assert changed["candidates_checked"] == 1 and missing["candidates_checked"] == 0
    assert changed["matching_rows"] == missing["matching_rows"] == []


def test_reduce_missing_receipt_cannot_publish_absence_claim(reduction):
    receipt_prefix, output = reduction[2:]
    (Path(receipt_prefix) / "files" / "00001.json").unlink()
    with pytest.raises(FileNotFoundError):
        reduce(*reduction, expected_files=2, expected_occurrences=5)
    assert not output.exists()


@pytest.mark.parametrize("corruption", ["wrong_request_pin", "physical_row_repeated"])
def test_reduce_corrupt_receipt_cannot_publish_outcomes(reduction, corruption):
    receipt_prefix, output = reduction[2:]
    path = Path(receipt_prefix) / "files" / "00001.json"
    value = json.loads(path.read_bytes())
    if corruption == "wrong_request_pin":
        value["requests_sha256"] = "0" * 64
    else:
        value["candidates"].append(value["candidates"][0])
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        reduce(*reduction, expected_files=2, expected_occurrences=5)
    assert not output.exists()
