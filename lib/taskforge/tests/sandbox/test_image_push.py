# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The push job verifies the archived image's digest before it pushes, and a failed push
deletes nothing.

The image handoff (ruling 2026-11-29): the build job archives the image tar to object
storage; the push job reads it back, verifies the digest, pushes with crane, and deletes
the object. These tests drive ``image_push.main`` against a served archive and a fake
crane, so the digest gate and the delete-after-push policy are behavior, not aspiration.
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
    monkeypatch.setenv(image_push.ARCHIVE_URI_ENV, "s3://bucket/image-archives/x.tar")
    monkeypatch.setenv(image_push.ARCHIVE_SHA256_ENV, hashlib.sha256(ARCHIVE_BYTES).hexdigest())
    monkeypatch.setenv(image_push.DESTINATION_ENV, "registry.example/example/repo:tag")
    deleted: list[str] = []
    monkeypatch.setattr(image_push, "archive_request", lambda: io.BytesIO(ARCHIVE_BYTES))
    monkeypatch.setattr(image_push, "delete_archive", lambda: deleted.append("x.tar"))
    return deleted


def test_the_push_verifies_the_digest_before_it_pushes(push_env, monkeypatch, tmp_path):
    """A recorded digest that differs from the archived bytes refuses before crane runs."""
    deleted = push_env
    pushed_log = tmp_path / "pushed.log"
    archive = crane_tgz(tmp_path, "#!/bin/sh\necho pushed > " + str(pushed_log) + "\nexit 0\n")
    monkeypatch.setattr(image_push, "download", _download_that_installs(archive))
    monkeypatch.setenv(image_push.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_push.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setenv(image_push.ARCHIVE_SHA256_ENV, "0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        image_push.main()
    assert deleted == []
    assert not (tmp_path / "pushed.log").exists()


def test_a_failed_push_deletes_nothing(push_env, monkeypatch, tmp_path):
    """crane failing after the digest check raises and leaves the archive undeleted: no
    partial push, no object removal."""
    deleted = push_env
    archive = crane_tgz(tmp_path, "#!/bin/sh\nexit 1\n")
    monkeypatch.setattr(image_push, "download", _download_that_installs(archive))
    monkeypatch.setenv(image_push.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_push.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(subprocess.CalledProcessError):
        image_push.main()
    assert deleted == []


def test_a_verified_push_deletes_the_archive(push_env, monkeypatch, tmp_path):
    """The digest matches, crane pushes with the destination, and the archived tarball
    is deleted."""
    deleted = push_env
    pushed_log = tmp_path / "pushed.log"
    archive = crane_tgz(tmp_path, f"#!/bin/sh\necho pushed > {pushed_log}\nexit 0\n")
    monkeypatch.setattr(image_push, "download", _download_that_installs(archive))
    monkeypatch.setenv(image_push.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_push.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())
    image_push.main()
    assert deleted == ["x.tar"]
    assert "pushed" in pushed_log.read_text()


def _download_that_installs(archive: Path):
    """A download stand-in: the crane URL installs the fake crane; the archive request
    serves the archived image bytes."""

    def fake_download(request: urllib.request.Request, target: Path) -> str:
        payload = getattr(request, "full_url", None)
        if payload is not None and payload.startswith("file://"):
            target.write_bytes(archive.read_bytes())
            return hashlib.sha256(archive.read_bytes()).hexdigest()
        target.write_bytes(ARCHIVE_BYTES)
        return hashlib.sha256(ARCHIVE_BYTES).hexdigest()

    return fake_download
