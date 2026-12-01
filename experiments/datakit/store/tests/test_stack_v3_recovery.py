# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from contextlib import contextmanager
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.datakit.normalize import generate_id

from experiments.datakit.store import stack_v3_recovery
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    reconstruction_code_digests,
)
from experiments.datakit.store.stack_v3_recovery import ParquetPin, Snapshot, build_index, recover
from experiments.datakit.store.upstream_locators import validate_locator_mapping


def _repo(repo_id, content, commit="commit-1"):
    return {
        "repo_path": f"org/repo-{repo_id}",
        "repo_id": repo_id,
        "commit_id": commit,
        "github_metadata": {"branch": "main"},
        "num_files": 1,
        "files": [{"file_path": "a.py", "content_id": content, "content": content}],
    }


def _id(repo_id, content):
    return generate_id(f"Repository: org/repo-{repo_id}\n\nFile: a.py\n{content}")


def _request(repo_id, content, commit="commit-1", **metadata):
    return {
        "marin_source": "stack-v3",
        "id": _id(repo_id, content),
        "source_id": json.dumps(repo_id),
        "commit_id": commit,
        **metadata,
    }


def _snapshot(tmp_path):
    pins = []
    for name, repos in [
        ("00", [_repo(2, "changed"), _repo(3, "same"), _repo(1, "same", "other-commit")]),
        ("01", [_repo(3, "same"), _repo(4, "same"), _repo(1, "same")]),
    ]:
        relative = f"data/{name}.parquet"
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist(repos), path, row_group_size=2)
        payload = path.read_bytes()
        pins.append(ParquetPin(relative, len(payload), hashlib.sha256(payload).hexdigest()))
    return Snapshot("2" * 40, tuple(pins))


def _recipe():
    transform = ProviderTransform.STACK_V3
    return ReconstructionRecipe(transform, "text", "repo_id", 128, *reconstruction_code_digests(transform))


def test_recovery_keeps_occurrences_and_rechecks_moved_repositories(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path)

    @contextmanager
    def open_fixture(_snapshot, pin):
        yield pq.ParquetFile(tmp_path / pin.path)

    monkeypatch.setattr(stack_v3_recovery, "open_parquet", open_fixture)
    index = tmp_path / "index.sqlite"
    manifest = build_index(snapshot, index)
    requests = tmp_path / "requests.parquet"
    old_rows = [{"source_ref": "historical", "file": "old.parquet", "file_row_offset": 0, "row_offset": 0}]
    rows = [
        _request(1, "same", source_rows=old_rows, quality_bucket=0, text="internal text"),
        _request(1, "same", commit=None, quality_bucket=1),
        _request(1, "same", quality_bucket=2),
        _request(2, "historical"),
        _request(3, "same"),
        _request(4, "same", commit="missing-commit"),
        _request(9, "missing"),
    ]
    pq.write_table(pa.Table.from_pylist(rows), requests)
    output = tmp_path / "recovered"
    result = recover(index, [str(requests)], _recipe(), output)
    assert result["outcomes"] == {"recovered": 2, "ambiguous": 2, "changed_content": 1, "missing_identity": 2}
    assert result["source_manifest_sha256"] == manifest.sha256
    report = (output / "recovery.jsonl").read_bytes()
    assert hashlib.sha256(report).hexdigest() == result["recovery_sha256"]
    assert (output / "_complete.json").is_file()
    occurrences = [json.loads(line) for line in report.splitlines()]
    assert [row["occurrence"] for row in occurrences] == list(range(len(rows)))
    assert occurrences[0]["historical_source_rows"] == old_rows
    assert occurrences[0]["quality_bucket"] == 0
    assert occurrences[2]["quality_bucket"] == 2
    assert "text" not in occurrences[0]
    (locator,) = occurrences[0]["matching_rows"]
    assert validate_locator_mapping(manifest, locator).file_path == "data/01.parquet"
    assert locator["file_row_offset"] == 2
    assert locator["row_offset"] == 5
    assert {hit["commit_id"] for hit in occurrences[1]["matching_rows"]} == {"commit-1", "other-commit"}
    assert len(occurrences[4]["matching_rows"]) == 2
    assert requests.exists()


def test_partial_index_refuses_recovery_and_resumes_with_the_same_pins(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path)
    fail_second = True
    opened = []

    @contextmanager
    def open_fixture(_snapshot, pin):
        opened.append(pin.path)
        if fail_second and pin == snapshot.files[1]:
            raise OSError("Provider read failed")
        yield pq.ParquetFile(tmp_path / pin.path)

    monkeypatch.setattr(stack_v3_recovery, "open_parquet", open_fixture)
    index = tmp_path / "index.sqlite"
    with pytest.raises(OSError, match="Provider read failed"):
        build_index(snapshot, index)
    output = tmp_path / "result"
    with pytest.raises(ValueError, match="requires a complete"):
        recover(index, [], _recipe(), output)
    assert not output.exists()
    with pytest.raises(ValueError, match="different Stack v3 snapshot"):
        build_index(replace(snapshot, revision="3" * 40), index)
    fail_second = False
    opened.clear()
    assert [file.num_rows for file in build_index(snapshot, index).files] == [3, 3]
    assert opened == ["data/01.parquet"]
