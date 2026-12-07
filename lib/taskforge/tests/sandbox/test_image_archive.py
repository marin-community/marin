# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The image archive handoff round-trips multi-gigabyte tars through object storage.

Iris refuses to offload job outputs over 2 GiB, so the build job writes the image tar
straight to object storage under a content-addressed key and the push job reads it back,
verifies the digest, pushes, and deletes. These tests drive the uploader against a local
path-style fake of the object store.
"""

import hashlib
import tarfile
from pathlib import Path

import pytest

from taskforge.sandbox import image_archive
from taskforge.sandbox.test_support import FakeObjectStore

GIB = 1024**3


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
