# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Capture ordered UUID and text hashes from one current, pinned HPLT HTTP representation."""

import argparse
import hashlib
import http.client
import json
import logging
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from ssl import SSLEOFError
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Protocol
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from iris.cluster.client.job_info import get_job_info
from marin.datakit.download import hplt
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import hplt_projection
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    require,
    sha256,
    upload_content,
)
from experiments.datakit.store.normalized_provider_uuids import provider_identity_key

LOG = logging.getLogger(__name__)
SOURCE_PLAN_SHA = "36156aefc9b8a2a4d0cf487f7efffc75c46a2178bc8f289d79c7800cca6ecaa6"
SOURCE_HOST = "data.hplt-project.org"
SOURCE_PATH = "/three/sorted/eng_Latn/7_166.jsonl.zst"
INDEX = 358
TIER = 7
EXPECTED_BYTES = 25_767_072_379
EXPECTED_ETAG = '"5ffd6527b-63d37a4a471c0"'
PUBLISHED_MD5 = "f5f9935df3a1bc8be16ecc695d9ff3e8"
HISTORICAL_RAW_ROWS = 19_038_328
SCOPE_SCHEMA = "hero-hplt-shard-358-current-text-witness-scope-v1"
RECEIPT_SCHEMA = "hero-hplt-shard-358-current-text-witness-v1"
PRIVATE_OUTPUT = "s3://marin-us-east-02a/marin/user/dlwh/hero-all-clusters-20261204/hplt-shard358-text-pilot/"
HTTP_TIMEOUT = 90
TRANSFER_CHUNK = 64 * 1024
RANGE_BYTES = 1024 * MIB
MAX_RANGE_RECONNECTS = 8
TRANSIENT_HTTP = {429, 500, 502, 503, 504}
TRANSIENT_READ = (ConnectionError, TimeoutError, http.client.IncompleteRead, SSLEOFError)
PROGRESS_INTERVAL = 1024 * MIB
PART_ROWS = 262_144
MAX_PART_BYTES = 32 * MIB
MAX_TYPED_BYTES = 2 * 1024 * MIB
SCHEMA = pa.schema(
    [
        pa.field("provider_uuid", pa.binary(16), nullable=False),
        pa.field("text_sha256", pa.binary(32), nullable=False),
        pa.field("file_row", pa.int64(), nullable=False),
    ]
)


@dataclass(frozen=True)
class Part:
    path: Path
    rows: int


@dataclass(frozen=True)
class Capture:
    parts: list[Part]
    compressed_bytes: int
    current_md5: str
    current_sha256: str
    decoded_bytes: int
    raw_rows: int
    decoded_rows: int
    eligible_rows: int
    ordered_uuid_sha256: str
    frames: int


class ReadableBody(Protocol):
    def read(self, size: int, /) -> bytes: ...


class MeteredBody:
    """Bound and hash raw HTTP representation bytes before zstd decoding."""

    def __init__(self, stream: ReadableBody, maximum: int):
        self.stream = stream
        self.maximum = maximum
        self.consumed = 0
        self.md5 = hashlib.md5(usedforsecurity=False)
        self.sha256 = hashlib.sha256()
        self.next_report = PROGRESS_INTERVAL
        self.started = monotonic()

    def __iter__(self) -> Iterator[bytes]:
        while self.consumed < self.maximum:
            size = min(TRANSFER_CHUNK, self.maximum - self.consumed)
            chunk = self.stream.read(size)
            require(0 < len(chunk) <= size, "HPLT current compressed body is truncated or exceeded its permitted call")
            self.md5.update(chunk)
            self.sha256.update(chunk)
            self.consumed += len(chunk)
            if self.consumed >= self.next_report:
                LOG.info(
                    "HPLT current body bytes=%d expected=%d elapsed=%.2f",
                    self.consumed,
                    self.maximum,
                    monotonic() - self.started,
                )
                self.next_report += PROGRESS_INTERVAL
            yield chunk


class DecodedFrames:
    """Stream decoded chunks and require every zstd frame to complete."""

    def __init__(self, compressed: Iterator[bytes]):
        self.compressed = compressed
        self.frames = 0
        self.decoded_bytes = 0

    def __iter__(self) -> Iterator[bytes]:
        decoder = None
        for chunk in self.compressed:
            while chunk:
                if decoder is None:
                    decoder = zstandard.ZstdDecompressor().decompressobj()
                decoded = decoder.decompress(chunk)
                self.decoded_bytes += len(decoded)
                if decoded:
                    yield decoded
                if not decoder.eof:
                    require(not decoder.unconsumed_tail, "HPLT decoder left an unconsumed zstd input tail")
                    break
                chunk = decoder.unused_data
                self.frames += 1
                decoder = None
        require(self.frames > 0 and decoder is None, "HPLT current body ended inside a zstd frame")


def physical_lines(chunks: Iterator[bytes]) -> Iterator[bytes]:
    """Yield every physical line, including blank lines and a final unterminated line."""
    tail = bytearray()
    for chunk in chunks:
        lines = chunk.split(b"\n")
        if len(lines) == 1:
            tail.extend(chunk)
            continue
        tail.extend(lines[0])
        yield bytes(tail)
        yield from lines[1:-1]
        tail = bytearray(lines[-1])
    if tail:
        yield bytes(tail)


def write_part(work: Path, index: int, uuids: list[bytes], hashes: list[bytes], offsets: list[int]) -> Part:
    path = work / f"part-{index:05d}.parquet"
    table = pa.Table.from_arrays([uuids, hashes, offsets], schema=SCHEMA)
    pq.write_table(table, path, compression="zstd", row_group_size=65_536)
    require(path.stat().st_size <= MAX_PART_BYTES, "HPLT typed part exceeds the staged output limit")
    return Part(path, table.num_rows)


def capture_projection(body: ReadableBody, size: int, tier: int, work: Path) -> Capture:
    """Project canonical eligibility into ordered typed parts, preserving every occurrence."""
    meter = MeteredBody(body, size)
    decoded = DecodedFrames(iter(meter))
    uuid_digest = hashlib.sha256()
    parts = []
    uuid_keys, text_hashes, offsets = [], [], []
    raw_rows = decoded_rows = eligible_rows = output_bytes = 0
    for raw_rows, line in enumerate(physical_lines(iter(decoded)), start=1):
        if not line.strip():
            continue
        row = json.loads(line.decode("utf-8"))
        decoded_rows += 1
        if not hplt._is_non_cc_source(row.get("crawl_id", "")) or not hplt.passes_quality_filter(row, tier):
            continue
        text = row.get("text", "")
        require(isinstance(text, str), "Eligible HPLT record does not carry UTF-8 text")
        uuid = provider_identity_key(row["id"])
        uuid_keys.append(uuid)
        uuid_digest.update(uuid)
        text_hashes.append(hashlib.sha256(text.encode("utf-8")).digest())
        offsets.append(raw_rows - 1)
        eligible_rows += 1
        if len(offsets) == PART_ROWS:
            part = write_part(work, len(parts), uuid_keys, text_hashes, offsets)
            output_bytes += part.path.stat().st_size
            require(output_bytes <= MAX_TYPED_BYTES, "HPLT typed capture exceeds the staged disk limit")
            parts.append(part)
            uuid_keys, text_hashes, offsets = [], [], []
    if offsets or not parts:
        last = write_part(work, len(parts), uuid_keys, text_hashes, offsets)
        require(
            output_bytes + last.path.stat().st_size <= MAX_TYPED_BYTES,
            "HPLT typed capture exceeds the staged disk limit",
        )
        parts.append(last)
    require(meter.consumed == size and sum(part.rows for part in parts) == eligible_rows, "HPLT capture is incomplete")
    return Capture(
        parts,
        meter.consumed,
        meter.md5.hexdigest(),
        meter.sha256.hexdigest(),
        decoded.decoded_bytes,
        raw_rows,
        decoded_rows,
        eligible_rows,
        uuid_digest.hexdigest(),
        decoded.frames,
    )


@contextmanager
def original_request(
    method: str, uri: str, etag: str, byte_range: tuple[int, int] | None = None
) -> Iterator[http.client.HTTPResponse]:
    """Issue one direct conditional TLS request without redirects or retry machinery."""
    require(hplt_projection.RAW_ORIGIN.fullmatch(uri) is not None, "Invalid HPLT original provider URI")
    url = urlsplit(uri)
    connection = http.client.HTTPSConnection(url.netloc, timeout=HTTP_TIMEOUT)
    headers = {
        "If-Match": etag,
        "Accept-Encoding": "identity",
        "Connection": "close",
        "User-Agent": "marin-hplt-current-text-witness/1.0",
    }
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end - 1}"
    try:
        connection.request(method, url.path, headers=headers)
        with connection.getresponse() as response:
            yield response
    finally:
        connection.close()


def response_identity(response: http.client.HTTPResponse, size: int, etag: str) -> dict:
    """Enforce the conditional size and representation pin at each HTTP boundary."""
    require(
        response.status == 200
        and response.getheader("Content-Length") == str(size)
        and response.getheader("ETag") == etag
        and response.getheader("Content-Encoding", "identity") == "identity"
        and response.getheader("Content-Range") is None
        and response.getheader("Transfer-Encoding") is None,
        f"HPLT current shard HTTP {response.status} changed its pinned identity or full-body framing",
    )
    return {
        "status": response.status,
        "etag": etag,
        "size": size,
        "content_encoding": "identity",
        "last_modified": response.getheader("Last-Modified"),
    }


def fetch_current(file: dict, before: dict, work: Path) -> Capture:
    """Read the one pinned current body and recheck its representation after decoding."""
    uri = file["uri"]
    size, etag = file["original_pin"]["size"], file["original_pin"]["ETag"]
    with original_request("GET", uri, etag) as response:
        require(response_identity(response, size, etag) == before, "HPLT current GET differs from its preflight HEAD")
        capture = capture_projection(response, size, file["tier"], work)
        require(response.length == 0, "HPLT current GET did not consume its declared HTTP body")
    with original_request("HEAD", uri, etag) as response:
        require(response_identity(response, size, etag) == before, "HPLT representation changed across the read")
    return capture


class RangedBody:
    """Resume an interrupted range at the first byte the decoder has not received."""

    def __init__(self, uri: str, before: dict, range_bytes: int, max_reconnects: int):
        require(range_bytes > 0 and max_reconnects >= 0, "Invalid HPLT range envelope")
        self.uri = uri
        self.before = before
        self.range_bytes = range_bytes
        self.max_reconnects = max_reconnects
        self.position = self.end = self.requests = self.reconnects = 0
        self.connection = ExitStack()
        self.response = None

    def close(self) -> None:
        self.response = None
        self.connection.close()

    def open_range(self) -> None:
        start, end = self.position, self.end
        size, etag = self.before["size"], self.before["etag"]
        self.requests += 1
        response = self.connection.enter_context(original_request("GET", self.uri, etag, (start, end)))
        if response.status in TRANSIENT_HTTP:
            raise ConnectionError(f"HPLT range returned HTTP {response.status}")
        require(
            response.status == 206
            and response.getheader("Content-Length") == str(end - start)
            and response.getheader("Content-Range") == f"bytes {start}-{end - 1}/{size}"
            and response.getheader("ETag") == etag
            and response.getheader("Last-Modified") == self.before["last_modified"]
            and response.getheader("Content-Encoding", "identity") == "identity"
            and response.getheader("Transfer-Encoding") is None,
            "HPLT range changed its pinned identity or byte boundaries",
        )
        self.response = response

    def read(self, size: int, /) -> bytes:
        total = self.before["size"]
        if not size or self.position == total:
            return b""
        while True:
            if self.position == self.end:
                self.close()
                self.end = min(self.position + self.range_bytes, total)
            count = min(size, self.end - self.position)
            try:
                if self.response is None:
                    self.open_range()
                data = self.response.read1(count)
                if not data:
                    raise ConnectionError("HPLT range closed before its declared end")
            except TRANSIENT_READ as error:
                self.close()
                if self.reconnects == self.max_reconnects:
                    raise
                self.reconnects += 1
                LOG.warning("HPLT range reconnect %d at byte %d: %s", self.reconnects, self.position, error)
                sleep(min(2**self.reconnects, 60))
                continue
            require(len(data) <= count, "HPLT range exceeded its requested bytes")
            self.position += len(data)
            return data


def fetch_current_ranges(file: dict, before: dict, work: Path) -> tuple[Capture, int, int]:
    """Keep the capture and decoder alive across bounded conditional range requests."""
    uri = file["uri"]
    size, etag = file["original_pin"]["size"], file["original_pin"]["ETag"]
    with closing(RangedBody(uri, before, RANGE_BYTES, MAX_RANGE_RECONNECTS)) as body:
        capture = capture_projection(body, size, file["tier"], work)
    with original_request("HEAD", uri, etag) as response:
        require(response_identity(response, size, etag) == before, "HPLT representation changed across the read")
    return capture, body.requests, body.reconnects


def capture_report(capture: Capture, published_md5: str, historical_rows: int) -> dict:
    """Describe exact current evidence while keeping historical claims outside this pilot."""
    matched = capture.current_md5 == published_md5
    require(
        not matched or capture.raw_rows == historical_rows,
        "Published HPLT bytes disagree with the frozen raw-line count",
    )
    return {
        "expected_published_md5": published_md5,
        "observed_current_md5": capture.current_md5,
        "observed_current_body_sha256": capture.current_sha256,
        "observed_current_compressed_bytes": capture.compressed_bytes,
        "matches_published_md5": matched,
        "expected_historical_raw_rows": historical_rows,
        "observed_current_raw_rows": capture.raw_rows,
        "observed_current_decoded_rows": capture.decoded_rows,
        "observed_current_blank_rows": capture.raw_rows - capture.decoded_rows,
        "observed_current_decoded_bytes": capture.decoded_bytes,
        "observed_current_eligible_rows": capture.eligible_rows,
        "observed_current_ordered_uuid_sha256": capture.ordered_uuid_sha256,
        "observed_complete_zstd_frames": capture.frames,
        "evidence_scope": "current_provider_representation_only",
        "historical_row_position_credit": 0,
        "original_locator_coverage_credit": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope")
    parser.add_argument("scope_sha256")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    job = get_job_info()
    require(
        job is not None and job.num_tasks == 1 and job.task_index == 0,
        "Current text witness requires its single exact Iris task",
    )
    scope = pinned_json(args.scope, args.scope_sha256, MIB)
    plan = hplt_projection.load_plan(scope["source_plan"]["path"], SOURCE_PLAN_SHA)
    file = plan["provider_files"][INDEX]
    source = {
        "index": INDEX,
        "tier": TIER,
        "uri": f"https://{SOURCE_HOST}{SOURCE_PATH}",
        "ETag": EXPECTED_ETAG,
        "size": EXPECTED_BYTES,
        "published_md5": PUBLISHED_MD5,
        "expected_historical_raw_rows": HISTORICAL_RAW_ROWS,
    }
    require(
        scope["schema"] == SCOPE_SCHEMA
        and scope["source_plan"]["sha256"] == SOURCE_PLAN_SHA
        and scope["worker_sha256"] == sha256(Path(__file__).read_bytes())
        and scope["maximum_original_body_bytes"] == EXPECTED_BYTES
        and scope["body_gets"] == 1
        and scope["heads"] == 2
        and scope["output_base"].startswith(PRIVATE_OUTPUT)
        and scope["archived_body_bytes"] == 0
        and file["index"] == INDEX
        and file["tier"] == TIER
        and file["uri"] == source["uri"]
        and file["rows"] == HISTORICAL_RAW_ROWS
        and file["original_pin"] == {"ETag": EXPECTED_ETAG, "size": EXPECTED_BYTES, "md5": PUBLISHED_MD5},
        "Current HPLT witness drifted from the reviewed source, worker or read envelope",
    )
    output = scope["output_base"].rstrip("/") + f"/binding={args.scope_sha256}"
    filesystem, key = filesystem_for(output)
    require(not filesystem.find(key, detail=False), "A prior HPLT current-body capture already owns this output")
    with original_request("HEAD", file["uri"], EXPECTED_ETAG) as response:
        before = response_identity(response, EXPECTED_BYTES, EXPECTED_ETAG)
    publish_marker(
        output + "/_attempt.json",
        {
            "scope_sha256": args.scope_sha256,
            "source_pin": source,
            "before": before,
            "max_original_body_bytes": EXPECTED_BYTES,
            "maximum_body_gets": 1,
        },
    )
    started = monotonic()
    with TemporaryDirectory(prefix="hero-hplt-current-text-hashes-") as directory:
        work = Path(directory)
        capture = fetch_current(file, before, work)
        report = capture_report(capture, PUBLISHED_MD5, HISTORICAL_RAW_ROWS)
        parts = [
            {**upload_content(part.path, output, part.path.name, MAX_PART_BYTES), "rows": part.rows}
            for part in capture.parts
        ]
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "scope_sha256": args.scope_sha256,
        "source_plan_sha256": SOURCE_PLAN_SHA,
        "source_pin": source,
        "eligibility": plan["provider_eligibility"],
        "expected_original_compressed_bytes": EXPECTED_BYTES,
        "http_before": before,
        "http_get": before,
        "http_after": before,
        "http_body_gets": 1,
        "http_heads": 2,
        "http_transport": "stdlib_https_one_attempt_per_request",
        "archive_reads": 0,
        "elapsed_seconds": monotonic() - started,
        "parts": parts,
        **report,
    }
    target = output + "/_complete.json"
    publish_marker(target, receipt)
    print(json.dumps({"output": target, "parts": len(parts), **report}, sort_keys=True))


if __name__ == "__main__":
    main()
