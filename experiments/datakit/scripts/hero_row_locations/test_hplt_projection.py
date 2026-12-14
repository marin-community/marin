# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json

import pytest
import requests
import urllib3
import zstandard

from experiments.datakit.scripts.hero_row_locations import hplt_projection as projection
from experiments.datakit.scripts.hero_row_locations import hplt_projection_wave as wave


def test_hplt_concatenated_frames_and_filtered_lines_keep_original_ordinals():
    common_crawl = {"id": "a" * 32, "crawl_id": "CC-MAIN-2025-10", "text": "discard this"}
    eligible = {"id": "b" * 32, "crawl_id": "wide17", "text": "keep this"}
    pii = {"id": "c" * 32, "crawl_id": "survey", "pii": [[3, 9]], "text": "discard this too"}

    def document(record):
        return json.dumps(record).encode() + b"\n"

    compressor = zstandard.ZstdCompressor()
    body = compressor.compress(document(common_crawl) + document(eligible)) + compressor.compress(
        document(pii) + document(eligible).rstrip(b"\n")
    )
    spec = {
        "index": 7,
        "tier": 8,
        "rows": 4,
        "original_pin": {"size": len(body), "md5": hashlib.md5(body, usedforsecurity=False).hexdigest()},
    }
    with projection.HpltCompressedStream(io.BytesIO(body), len(body)) as stream:
        output, report = projection.project_stream(stream, spec, None, {})
    assert output["file_row"].to_pylist() == [1, 3]
    assert output["file_index"].to_pylist() == [7, 7]
    assert output["provider_uuid"].to_pylist() == [bytes.fromhex(eligible["id"])] * 2
    assert report["read_bytes"] == len(body) and report["raw_rows"] == 4 and report["projected_rows"] == 2

    corrupt = {**spec, "original_pin": {**spec["original_pin"], "md5": "b" * 32}}
    with projection.HpltCompressedStream(io.BytesIO(body), len(body)) as stream:
        with pytest.raises(ValueError, match="compressed MD5"):
            projection.project_stream(stream, corrupt, None, {})


def test_capacity_transfer_proof_keeps_original_bytes_and_permits_one_get(monkeypatch):
    body = b"compressed test bytes"
    file = {"index": 7, "uri": "https://example.invalid/original.jsonl.zst", "max_bytes": len(body)}

    def response(_session, url, **kwargs):
        assert url == file["uri"]
        result = requests.Response()
        result.raw = urllib3.HTTPResponse(
            body=io.BytesIO(body),
            headers={"Content-Length": str(len(body))},
            preload_content=False,
            decode_content=False,
        )
        return result

    monkeypatch.setattr(requests.Session, "get", response)
    with wave.WaveSession(file) as session, session.get(file["uri"], stream=True) as http:
        with projection.HpltCompressedStream(http.raw, len(body)) as compressed:
            assert compressed.read(5) + compressed.read(999) == body
            assert compressed.digest.hexdigest() == hashlib.md5(body, usedforsecurity=False).hexdigest()
            assert http.raw.completed == len(body)
            assert http.raw.digest.hexdigest() == compressed.digest.hexdigest()
        with pytest.raises(ValueError, match="unplanned original body read"):
            session.get(file["uri"], stream=True)
