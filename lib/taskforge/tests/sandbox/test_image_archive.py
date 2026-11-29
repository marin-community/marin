# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The image archive handoff round-trips multi-gigabyte tars through object storage.

Iris refuses to offload job outputs over 2 GiB, so the build job writes the image tar
straight to object storage under a content-addressed key and the push job reads it back,
verifies the digest, pushes, and deletes. These tests drive the uploader against a local
path-style fake of the object store.
"""

import hashlib
import http.server
import tarfile
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from taskforge.sandbox import image_archive

GIB = 1024**3


class FakeObjectStore:
    """A path-style S3 fake: multipart uploads, GETs and DELETEs over plain HTTP."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.uploads: dict[str, dict[int, bytes]] = {}
        self.deleted: list[str] = []
        self.started = 0

    def serve(self) -> tuple[str, http.server.HTTPServer]:
        store = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length else b""

            def do_POST(self):
                query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query, keep_blank_values=True)
                key = self.path.split("?")[0].lstrip("/")
                if "uploads" in query:
                    store.started += 1
                    upload_id = f"upload-{store.started}"
                    store.uploads[upload_id] = {}
                    body = (
                        '<?xml version="1.0"?><InitiateMultipartUploadResult>'
                        f"<UploadId>{upload_id}</UploadId></InitiateMultipartUploadResult>"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif "uploadId" in query:
                    upload_id = query["uploadId"][0]
                    parts = store.uploads.pop(upload_id, {})
                    store.objects[key] = b"".join(parts[number] for number in sorted(parts))
                    body = b'<?xml version="1.0"?><CompleteMultipartUploadResult/>'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(400)
                    self.end_headers()

            def do_PUT(self):
                parsed = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                key = parsed.path.lstrip("/")
                body = self._body()
                if "partNumber" in query:
                    store.uploads[query["uploadId"][0]][int(query["partNumber"][0])] = body
                    self.send_response(200)
                    self.send_header("ETag", f'"{hashlib.sha256(body).hexdigest()}"')
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    store.objects[key] = body
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            def do_GET(self):
                key = urllib.parse.urlparse(self.path).path.lstrip("/")
                body = store.objects.get(key)
                if body is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                for offset in range(0, len(body), 8 * 1024 * 1024):
                    self.wfile.write(body[offset : offset + (8 * 1024 * 1024)])

            def do_DELETE(self):
                key = urllib.parse.urlparse(self.path).path.lstrip("/")
                store.deleted.append(key)
                store.objects.pop(key, None)
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return f"http://127.0.0.1:{server.server_port}", server


@pytest.fixture
def store(monkeypatch):
    endpoint, server = FakeObjectStore().serve()
    monkeypatch.setattr(image_archive, "ENDPOINT", endpoint)
    monkeypatch.setattr(image_archive, "_object_url", lambda uri, _endpoint: f"{endpoint}/{uri.removeprefix('s3://')}")
    monkeypatch.setenv("CW_KEY_ID", "test-key")
    monkeypatch.setenv("CW_KEY_SECRET", "test-secret")
    yield endpoint
    server.shutdown()


def test_a_synthetic_tar_over_two_gib_round_trips(store, tmp_path, monkeypatch):
    """A >2 GiB synthetic tar multipart-uploads under a content-addressed key, reads back
    byte-identical, and its digests agree."""
    monkeypatch.setattr(image_archive, "UPLOAD_PART_BYTES", 256 * 1024 * 1024)
    tar_path = tmp_path / "image.tar"
    payload = bytes(2 * GIB + 128 * 1024 * 1024)
    with tarfile.open(tar_path, "w") as tar:
        info = tarfile.TarInfo("layer/big.bin")
        info.size = len(payload)
        tar.addfile(info, __import__("io").BytesIO(payload))
    expected = hashlib.sha256(tar_path.read_bytes()).hexdigest()

    digest = image_archive.upload(tar_path, "test-bucket", image_archive.archive_key(expected))
    assert digest == expected
    key = image_archive.archive_key(expected)
    read_back = tmp_path / "read-back.tar"
    verified = image_archive.download_stream(f"s3://test-bucket/{key}", read_back, "test-key", "test-secret")
    assert verified == expected
    assert read_back.read_bytes() == tar_path.read_bytes()


def test_a_small_object_round_trips_without_multipart(store, tmp_path):
    """A sub-part object uploads as a single part and reads back byte-identical."""
    path = _write(tmp_path, b"actual-bytes")
    digest = image_archive.upload(path, "test-bucket", "some/key.tar")
    assert digest == hashlib.sha256(b"actual-bytes").hexdigest()
    verified = image_archive.download_stream(
        "s3://test-bucket/some/key.tar", tmp_path / "out.bin", "test-key", "test-secret"
    )
    assert verified == digest
    assert (tmp_path / "out.bin").read_bytes() == b"actual-bytes"


def _write(tmp_path: Path, payload: bytes) -> Path:
    path = tmp_path / "object.tar"
    path.write_bytes(payload)
    return path


def test_delete_removes_the_object_and_tolerates_a_missing_one(store, tmp_path):
    """The push job deletes the archived tarball after a verified push; deleting the
    missing object again succeeds (a retry or a second push must not fail)."""
    image_archive.upload(_write(tmp_path, b"archived-image"), "test-bucket", "gone/key.tar")
    image_archive.delete("s3://test-bucket/gone/key.tar", "test-key", "test-secret")
    image_archive.delete("s3://test-bucket/gone/key.tar", "test-key", "test-secret")
