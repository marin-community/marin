# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The push job verifies the archived image's digest before it pushes, and a failed push
deletes nothing.

The image handoff (ruling 2026-11-29): the build job archives the image tar to object
storage and records a manifest in its outputs; the push job — the only zstd-capable
side — reads the outputs archive, fetches the tarball from the manifest, verifies the
digest, pushes with crane, and deletes the object. These tests drive
``image_push.main`` against a served outputs archive and a fake crane, so the digest
gates and the delete-after-push policy are behavior, not aspiration.
"""

import hashlib
import io
import json
import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import pytest

from taskforge.sandbox import image_push

ARCHIVE_BYTES = b"synthetic-image-tar-bytes"
MANIFEST = {
    "uri": "s3://bucket/image-archives/x.tar",
    "sha256": hashlib.sha256(ARCHIVE_BYTES).hexdigest(),
    "size": len(ARCHIVE_BYTES),
}


def outputs_archive(path: Path) -> bytes:
    """A synthetic build outputs archive carrying only the image manifest. Production
    archives are zstd-compressed (the push job is the only zstd-capable side); the test
    serves an uncompressed one and the archive's name selects the read mode."""
    archive = path / "outputs.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo(image_push.MANIFEST_NAME)
        payload = json.dumps(MANIFEST, indent=2, sort_keys=True).encode()
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return archive.read_bytes()


def write_secrets(directory: Path) -> None:
    (directory / "CW_KEY_ID").write_text("test-key")
    (directory / "CW_KEY_SECRET").write_text("test-secret")
    (directory / image_push.REGISTRY_AUTH_SECRET).write_text(json.dumps({"auths": {}}))


def crane_tgz(path: Path, script: str) -> Path:
    crane = path / "crane"
    crane.write_text(script)
    crane.chmod(0o755)
    archive = path / "crane.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(crane, arcname="crane")
    return archive


@pytest.fixture
def push_env(monkeypatch, tmp_path):
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    write_secrets(secrets)
    monkeypatch.setenv(image_push.SECRETS_DIR_ENV, str(secrets))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", os.environ.get("PATH", "/usr/bin:/bin"))
    monkeypatch.setenv(image_push.OUTPUTS_URI_ENV, "s3://bucket/outputs/x.tar")
    fixture_dir = tmp_path / "fixture-outputs"
    fixture_dir.mkdir()
    served_archive = outputs_archive(fixture_dir)
    monkeypatch.setenv(image_push.OUTPUTS_SHA256_ENV, hashlib.sha256(served_archive).hexdigest())
    monkeypatch.setenv(image_push.DESTINATION_ENV, "registry.example/example/repo:tag")
    deleted: list[str] = []

    payload = tmp_path / "image.tar"
    payload.write_bytes(ARCHIVE_BYTES)

    def fake_object_request(method, uri):
        if method == "DELETE":
            deleted.append(uri)
        return urllib.request.Request(f"file://{payload}")

    monkeypatch.setattr(image_push, "archive_request", lambda: io.BytesIO(served_archive))
    monkeypatch.setattr(image_push, "object_request", fake_object_request)
    return deleted


def _payload_file(tmp_path: Path) -> Path:
    payload = tmp_path / "image.tar"
    payload.write_bytes(ARCHIVE_BYTES)
    return payload


def test_the_push_verifies_the_outputs_digest_before_it_pushes(push_env, monkeypatch, tmp_path):
    """A recorded outputs digest that differs from the served archive refuses before
    crane runs."""
    archive = crane_tgz(tmp_path, "#!/bin/sh\necho pushed\nexit 0\n")
    payload_file = tmp_path / "image.tar"
    payload_file.write_bytes(ARCHIVE_BYTES)
    monkeypatch.setattr(image_push, "download", _download_that_serves(archive, payload_file))
    monkeypatch.setenv(image_push.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_push.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setenv(image_push.OUTPUTS_SHA256_ENV, "0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        image_push.main()


def test_the_push_verifies_the_image_digest_before_it_pushes(push_env, monkeypatch, tmp_path):
    """A manifest digest that differs from the archived tarball refuses before crane
    pushes."""
    archive = crane_tgz(tmp_path, "#!/bin/sh\necho pushed > " + str(tmp_path / "pushed.log") + "\nexit 0\n")
    payload_file = tmp_path / "image.tar"
    payload_file.write_bytes(ARCHIVE_BYTES)
    monkeypatch.setattr(image_push, "download", _download_that_serves(archive, payload_file))
    monkeypatch.setenv(image_push.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_push.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(image_push, "read_manifest", lambda _archive: {**MANIFEST, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):
        image_push.main()
    assert not (tmp_path / "pushed.log").exists()


def test_a_failed_push_deletes_nothing(push_env, monkeypatch, tmp_path):
    """crane failing after the digest checks raises and leaves the object undeleted: no
    partial push, no object removal."""
    deleted = push_env
    archive = crane_tgz(tmp_path, "#!/bin/sh\nexit 1\n")
    payload_file = tmp_path / "image.tar"
    payload_file.write_bytes(ARCHIVE_BYTES)
    monkeypatch.setattr(image_push, "download", _download_that_serves(archive, payload_file))
    monkeypatch.setenv(image_push.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_push.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(subprocess.CalledProcessError):
        image_push.main()
    assert deleted == []


def test_a_verified_push_deletes_the_archive(push_env, monkeypatch, tmp_path):
    """Both digests match, crane pushes, and the archived tarball is deleted."""
    deleted = push_env
    pushed_log = tmp_path / "pushed.log"
    archive = crane_tgz(tmp_path, f"#!/bin/sh\necho pushed > {pushed_log}\nexit 0\n")
    payload_file = tmp_path / "image.tar"
    payload_file.write_bytes(ARCHIVE_BYTES)
    monkeypatch.setattr(image_push, "download", _download_that_serves(archive, payload_file))
    monkeypatch.setenv(image_push.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_push.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())
    image_push.main()
    assert deleted == [MANIFEST["uri"]]
    assert "pushed" in pushed_log.read_text()


def _download_that_serves(archive: Path, payload_file: Path):
    """A download stand-in: the crane URL installs the fake crane; a BytesIO request
    streams the outputs archive it carries; the manifest's object URL serves the image
    tarball."""

    def fake_download(request_or_payload, target: Path) -> str:
        if isinstance(request_or_payload, io.BytesIO):
            payload = request_or_payload.getvalue()
        elif getattr(request_or_payload, "full_url", "") == f"file://{archive}":
            target.write_bytes(archive.read_bytes())
            return hashlib.sha256(archive.read_bytes()).hexdigest()
        else:
            payload = payload_file.read_bytes()
        target.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    return fake_download
