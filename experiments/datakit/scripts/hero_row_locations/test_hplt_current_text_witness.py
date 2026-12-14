# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
from contextlib import closing, contextmanager
from types import SimpleNamespace
from uuid import UUID

import pyarrow.parquet as pq
import pytest
import zstandard

from experiments.datakit.scripts.hero_row_locations import hplt_current_text_witness as witness
from experiments.datakit.scripts.hero_row_locations.hplt_current_coordinates import CURRENT_SCHEMA, current_coordinates
from experiments.datakit.scripts.hero_row_locations.hplt_frozen_ingress import archived_file
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    publish_marker,
    sha256,
    stable_json,
    upload_content,
)

NATIVE_ID = "ab1790fa-7d22-4438-b68d-81dbce5463e4"


def raw_line(text, *, eligible=True):
    row = {
        "id": NATIVE_ID,
        "text": text,
        "crawl_id": "wide-2020" if eligible else "cc-2020",
        "web-register": {"ra": 0.9},
    }
    return json.dumps(row, ensure_ascii=False).encode("utf-8")


def compress(*chunks):
    compressor = zstandard.ZstdCompressor(write_checksum=True)
    return b"".join(compressor.compress(chunk) for chunk in chunks)


def test_current_md5_difference_preserves_exact_bytes_and_text(tmp_path, monkeypatch):
    monkeypatch.setattr(witness, "PART_ROWS", 2)
    monkeypatch.setattr(witness, "TRANSFER_CHUNK", 11)
    decomposed = "e\u0301\r\n  "
    composed = "é\n  "
    lines = [raw_line(decomposed), b"", raw_line("discard", eligible=False), raw_line(composed), raw_line(decomposed)]
    decoded = b"\n".join(lines)
    compressed = compress(decoded[:39], decoded[39:])
    capture = witness.capture_projection(io.BytesIO(compressed), len(compressed), 7, tmp_path)
    report = witness.capture_report(capture, "1" * 32, 8)
    assert report["matches_published_md5"] is False
    assert report["observed_current_md5"] == hashlib.md5(compressed, usedforsecurity=False).hexdigest()
    assert report["observed_current_body_sha256"] == hashlib.sha256(compressed).hexdigest()
    assert report["observed_current_decoded_bytes"] == len(decoded)
    assert report["observed_complete_zstd_frames"] == 2
    assert report["observed_current_raw_rows"] == 5
    assert report["observed_current_decoded_rows"] == 4
    assert report["observed_current_eligible_rows"] == 3
    assert report["observed_current_ordered_uuid_sha256"] == hashlib.sha256(UUID(NATIVE_ID).bytes * 3).hexdigest()
    assert report["historical_row_position_credit"] == report["original_locator_coverage_credit"] == 0
    assert [part.rows for part in capture.parts] == [2, 1]
    entries = []
    for part in capture.parts:
        table = pq.read_table(part.path)
        assert table.schema == witness.SCHEMA
        entries.extend(table.to_pylist())
    assert [row["provider_uuid"] for row in entries] == [UUID(NATIVE_ID).bytes] * 3
    assert [row["file_row"] for row in entries] == [0, 3, 4]
    assert [row["text_sha256"] for row in entries] == [
        hashlib.sha256(text.encode("utf-8")).digest() for text in (decomposed, composed, decomposed)
    ]


def test_declared_body_length_rejects_transport_short_read(tmp_path):
    raw = compress(raw_line("current") + b"\n")
    with pytest.raises(ValueError, match="compressed body is truncated"):
        witness.capture_projection(io.BytesIO(raw[:-1]), len(raw), 7, tmp_path)


def test_exact_length_body_still_rejects_incomplete_zstd_frame(tmp_path):
    incomplete = compress(raw_line("current") + b"\n")[:-1]
    with pytest.raises(ValueError, match="ended inside a zstd frame"):
        witness.capture_projection(io.BytesIO(incomplete), len(incomplete), 7, tmp_path)


def test_hard_cap_does_not_read_past_declared_representation(tmp_path, monkeypatch):
    monkeypatch.setattr(witness, "TRANSFER_CHUNK", 13)
    raw = compress(raw_line("current"))
    excess = b"another response would exceed the cap"
    body = io.BytesIO(raw + excess)
    capture = witness.capture_projection(body, len(raw), 7, tmp_path)
    assert body.tell() == len(raw)
    assert body.read() == excess
    assert capture.current_sha256 == hashlib.sha256(raw).hexdigest()


def test_capture_parts_repeat_and_matched_checksum_requires_historical_count(tmp_path, monkeypatch):
    monkeypatch.setattr(witness, "PART_ROWS", 1)
    raw = compress(raw_line("one") + b"\n", raw_line("two") + b"\n")
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    left = witness.capture_projection(io.BytesIO(raw), len(raw), 7, first)
    right = witness.capture_projection(io.BytesIO(raw), len(raw), 7, second)
    assert [part.path.read_bytes() for part in left.parts] == [part.path.read_bytes() for part in right.parts]
    assert witness.capture_report(left, left.current_md5, 2)["matches_published_md5"] is True
    with pytest.raises(ValueError, match="frozen raw-line count"):
        witness.capture_report(left, left.current_md5, 3)


def test_http_identity_rejects_partial_and_unpinned_response():
    size, etag = 25_622_033_910, '"5f73135f6-63d24a800b6c0"'
    headers = {"Content-Length": str(size), "ETag": etag}
    valid = SimpleNamespace(status=200, getheader=headers.get)
    assert witness.response_identity(valid, size, etag)["size"] == size
    partial = SimpleNamespace(status=206, getheader=headers.get)
    with pytest.raises(ValueError, match="full-body framing"):
        witness.response_identity(partial, size, etag)
    conflicting = {**headers, "Transfer-Encoding": "chunked"}
    invalid = SimpleNamespace(status=200, getheader=conflicting.get)
    with pytest.raises(ValueError, match="full-body framing"):
        witness.response_identity(invalid, size, etag)


def test_range_reconnect_resumes_inside_a_zstd_frame(tmp_path, monkeypatch):
    body = compress(raw_line("before") + b"\n", raw_line("after"))
    requests = []
    break_at = 13

    @contextmanager
    def request(method, uri, etag, byte_range):
        start, end = byte_range
        requests.append((start, end))
        stream = io.BytesIO(body[start:end])

        def read1(size):
            if start == 0 and stream.tell() == break_at:
                raise BrokenPipeError("connection dropped")
            return stream.read(min(size, break_at - stream.tell()) if start == 0 else size)

        headers = {
            "Content-Length": str(end - start),
            "Content-Range": f"bytes {start}-{end - 1}/{len(body)}",
            "ETag": etag,
        }
        yield SimpleNamespace(status=206, getheader=headers.get, read1=read1)

    monkeypatch.setattr(witness, "original_request", request)
    monkeypatch.setattr(witness, "sleep", lambda delay: None)
    before = {"size": len(body), "etag": '"same"', "last_modified": None}
    with closing(witness.RangedBody("fixture", before, 70, 2)) as reader:
        capture = witness.capture_projection(reader, len(body), 7, tmp_path)
    assert requests[:3] == [(0, 70), (break_at, 70), (70, 140)]
    assert reader.reconnects == 1
    assert capture.current_sha256 == hashlib.sha256(body).hexdigest()
    rows = pq.read_table(capture.parts[0].path).to_pylist()
    assert [row["text_sha256"] for row in rows] == [hashlib.sha256(text).digest() for text in (b"before", b"after")]


def test_range_rejects_changed_boundaries_before_read(monkeypatch):
    @contextmanager
    def request(method, uri, etag, byte_range):
        headers = {"Content-Length": "7", "Content-Range": "bytes 1-7/12", "ETag": etag}
        yield SimpleNamespace(status=206, getheader=headers.get)

    monkeypatch.setattr(witness, "original_request", request)
    before = {"size": 12, "etag": '"same"', "last_modified": None}
    with closing(witness.RangedBody("fixture", before, 7, 2)) as reader:
        with pytest.raises(ValueError, match="pinned identity or byte boundaries"):
            reader.read(7)
    assert reader.requests == 1


def test_current_coordinates_bind_duplicate_occurrences_to_archived_text(tmp_path, monkeypatch):
    monkeypatch.setattr(witness, "PART_ROWS", 1)
    body = compress(b"\n".join([b"", raw_line("a"), raw_line("ignored", eligible=False), raw_line("b")]))
    capture = witness.capture_projection(io.BytesIO(body), len(body), 7, tmp_path)
    scope = "3" * 64
    prefix = str(tmp_path / "file=000005" / f"binding={scope}")
    identity = UUID(NATIVE_ID).bytes
    order = sha256(identity * 2)
    marker = {
        **witness.capture_report(capture, "1" * 32, 8),
        "schema": CURRENT_SCHEMA,
        "scope_sha256": scope,
        "source_plan_sha256": witness.SOURCE_PLAN_SHA,
        "archived_eligible_uuid_order_verified": True,
        "historical_eligible_uuid_order": {"sha256": order, "rows": 2},
        "file": {"index": 5, "original_pin": {"size": len(body), "ETag": '"body"'}},
        "http_representation": {"size": len(body), "etag": '"body"'},
        "parts": [
            {**upload_content(part.path, prefix, part.path.name, witness.MAX_PART_BYTES), "rows": part.rows}
            for part in capture.parts
        ],
    }
    path = prefix + "/_complete.json"
    publish_marker(path, marker)
    entry = {
        "archive": {"index": 5, "eligible_rows": 2, "uri": archived_file(5)},
        "current": {"path": path, "sha256": sha256(stable_json(marker))},
        "uuid_sha256": order,
    }
    plan = sha256(stable_json({"files": [entry]}))
    first = identity + hashlib.sha256(b"a").digest()
    second = identity + hashlib.sha256(b"b").digest()
    comparison = {
        "index": 5,
        "plan": plan,
        "binding": sha256(stable_json(entry)),
        "rows": 2,
        "exact_text_rows": 2,
        "different_text_rows": 0,
        "uuid_sha256": order,
        "archive_pair_sha256": sha256(first + second),
        "historical_physical_offsets_verified": False,
    }
    table, report = current_coordinates(entry, comparison, plan)
    assert table.to_pydict() == {"provider_uuid": [identity, identity], "file_index": [5, 5], "file_row": [1, 3]}
    assert report["raw_rows"] == 4
    assert report["observed_current_body_sha256"] == sha256(body)
    assert report["historical_physical_offsets_verified"] is False
    with pytest.raises(ValueError):
        current_coordinates(entry, {**comparison, "archive_pair_sha256": sha256(second + first)}, plan)
