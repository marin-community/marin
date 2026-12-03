# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate the verified-download Stack v3 reader without network calls."""

import hashlib
import tempfile
from types import SimpleNamespace

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub.utils import _http

from experiments.datakit.scripts.hero_row_locations.stack_v3 import scan as worker_staged
from experiments.datakit.store.stack_v3_recovery import ParquetPin, Snapshot


class FakeDownload:
    status_code = 200

    def __init__(self, chunks):
        self.chunks = chunks
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        pass

    def iter_raw(self, chunk_size):
        yield from self.chunks


@pytest.fixture
def pinned_file(tmp_path):
    rows = [
        {
            "repo_path": "example/repository",
            "commit_id": commit,
            "repo_id": 7,
            "num_files": 1,
            "github_metadata": {"branch": "main"},
            "files": [{"file_path": "test.py", "content_id": "id", "content": "payload"}],
        }
        for commit in ("requested", "other")
    ]
    local = tmp_path / "file.parquet"
    pq.write_table(pa.Table.from_pylist(rows), local, row_group_size=1)
    data = local.read_bytes()
    pin = ParquetPin("data/part-00000.parquet", len(data), hashlib.sha256(data).hexdigest())
    return local, data, pin, Snapshot("a" * 40, (pin,))


def test_verified_staged_transfer_preserves_provider_content(tmp_path, pinned_file, monkeypatch):
    local, data, pin, snapshot = pinned_file
    monkeypatch.setattr(worker_staged, "build_hf_headers", lambda **_: {})
    monkeypatch.setattr(
        worker_staged, "http_stream_backoff", lambda *args, **kwargs: FakeDownload([data[:500], data[500:]])
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    with worker_staged.open_parquet(snapshot, pin) as parquet:
        assert parquet.read().equals(pq.read_table(local))
    assert list(tmp_path.iterdir()) == [local]


def test_interrupted_body_restarts_from_a_clean_file(tmp_path, pinned_file, monkeypatch):
    _, data, pin, snapshot = pinned_file
    monkeypatch.setattr(worker_staged, "build_hf_headers", lambda **_: {})
    monkeypatch.setattr(worker_staged, "sleep", lambda _: None)

    def interrupted():
        yield data[:500]
        raise httpx.RemoteProtocolError("remote closed an incomplete file")

    transfers = iter((FakeDownload(interrupted()), FakeDownload([data])))
    monkeypatch.setattr(worker_staged, "http_stream_backoff", lambda *args, **kwargs: next(transfers))
    destination = tmp_path / "downloaded.parquet"
    worker_staged.download_pinned_file(snapshot, pin, destination)
    assert destination.read_bytes() == data


@pytest.mark.parametrize(
    ("altered", "error"),
    [
        (lambda data: data + b"extra", "exceeded its byte limit"),
        (lambda data: b"X" + data[1:], "LFS SHA-256 verification"),
    ],
)
def test_unverified_payload_is_removed_without_opening_parquet(tmp_path, pinned_file, monkeypatch, altered, error):
    local, data, pin, snapshot = pinned_file
    monkeypatch.setattr(worker_staged, "build_hf_headers", lambda **_: {})
    monkeypatch.setattr(worker_staged, "http_stream_backoff", lambda *args, **kwargs: FakeDownload([altered(data)]))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(ValueError, match=error), worker_staged.open_parquet(snapshot, pin):
        pytest.fail("Unverified payload was opened")
    assert list(tmp_path.iterdir()) == [local]


def test_hub_backoff_honors_reset_and_keeps_token_at_the_hub(tmp_path, pinned_file, monkeypatch):
    _, data, pin, snapshot = pinned_file
    monkeypatch.setattr(worker_staged, "build_hf_headers", lambda **_: {"Authorization": "Bearer fake"})
    delays = []
    monkeypatch.setattr(_http, "time", SimpleNamespace(sleep=delays.append))
    requests = []

    def reply(request):
        requests.append((request.url.host, request.headers.get("Authorization")))
        if len(requests) == 1:
            return httpx.Response(429, headers={"RateLimit": '"resolvers";r=0;t=13'})
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"Location": "https://cdn.example/file?signature=fake"})
        return httpx.Response(200, headers={"Content-Length": str(len(data))}, stream=httpx.ByteStream(data))

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        monkeypatch.setattr(_http, "get_session", lambda: client)
        downloaded = tmp_path / "downloaded.parquet"
        worker_staged.download_pinned_file(snapshot, pin, downloaded)
    assert delays == [14]
    assert requests == [("huggingface.co", "Bearer fake"), ("huggingface.co", "Bearer fake"), ("cdn.example", None)]
    assert downloaded.read_bytes() == data
