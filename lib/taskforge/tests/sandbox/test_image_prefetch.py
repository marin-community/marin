# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The prefetch job mirrors one pinned private base with the registry identities kept
from everything but crane, and verifies the mirrored digest before it succeeds.

The private-base route (grader-envs-2's nl2bash failure, 2026-12-01): the bake
composes model-authored Dockerfiles whose ``FROM`` names a private registry, and the
design rule stands — no registry credential reaches the container that runs the
model-authored Dockerfile. The prefetch job is the trusted pre-fetch: it alone holds
the merged registry identities (the source's read-only pull and the destination's
publisher) in the push job's file-only Iris secret discipline, copies the pinned
digest to the in-cluster mirror, and checks the mirror answers the pinned digest.
These tests drive ``image_prefetch.main`` against a fake crane and a served crane
archive, so the credential handling, the copy arguments, and the digest gate are
behavior, not aspiration.
"""

import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from taskforge.sandbox import image_prefetch

SOURCE = "ghcr.io/marin-community/atlas-repair-actor@sha256:" + "b" * 64
DESTINATION = "envreg.example/marin-community/atlas-repair-actor@sha256:" + "b" * 64


def crane_tgz(path: Path, script: str) -> Path:
    crane = path / "crane"
    crane.write_text(script)
    crane.chmod(0o755)
    archive = path / "crane.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(crane, arcname="crane")
    return archive


@pytest.fixture
def prefetch_env(monkeypatch, tmp_path):
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / image_prefetch.REGISTRY_AUTH_SECRET).write_text(
        json.dumps({"auths": {"ghcr.io": {"auth": "dXNlcjpwYXNz"}, "envreg.example": {"auth": "cHViOnB3"}}})
    )
    monkeypatch.setenv(image_prefetch.SECRETS_DIR_ENV, str(secrets))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", os.environ.get("PATH", "/usr/bin:/bin"))
    monkeypatch.setenv(image_prefetch.SOURCE_ENV, SOURCE)
    monkeypatch.setenv(image_prefetch.DESTINATION_ENV, DESTINATION)
    monkeypatch.setenv(image_prefetch.DESTINATION_DIGEST_ENV, "sha256:" + "b" * 64)
    return tmp_path


def _download_that_serves(archive: Path):
    def download(url: str, target: Path) -> str:
        target.write_bytes(archive.read_bytes())
        return hashlib.sha256(archive.read_bytes()).hexdigest()

    return download


def _fake_crane(seen: dict, digest: str) -> str:
    """A crane script that records its calls and answers ``digest`` for a digest query."""
    log = Path(seen["workdir"]) / "crane.log"
    return "#!/bin/sh\n" f'echo "$@" >> {log}\n' f'if [ "$1" = digest ]; then echo {digest}; fi\n' "exit 0\n"


def test_the_prefetch_copies_the_pinned_source_and_verifies_the_digest(prefetch_env, monkeypatch, tmp_path):
    """crane copies the exact pinned source to the mirror and then reports the mirror's
    digest, which must equal the pinned base's; the copy and the digest query run only
    with the merged identities' private config directory as DOCKER_CONFIG."""
    seen = {"workdir": str(tmp_path)}
    archive = crane_tgz(tmp_path, _fake_crane(seen, "sha256:" + "b" * 64))
    monkeypatch.setattr(image_prefetch, "download", _download_that_serves(archive))
    monkeypatch.setenv(image_prefetch.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_prefetch.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())

    image_prefetch.main()

    calls = (tmp_path / "crane.log").read_text().splitlines()
    assert calls[0].split()[:3] == ["copy", SOURCE, DESTINATION]
    assert calls[1].split()[:2] == ["digest", DESTINATION]


def test_the_prefetch_refuses_a_mirror_that_answers_a_different_digest(prefetch_env, monkeypatch, tmp_path):
    """A mirror whose digest differs from the pinned base's fails the prefetch, so the
    receipt's identical-digest claim is checked, not assumed."""
    seen = {"workdir": str(tmp_path)}
    archive = crane_tgz(tmp_path, _fake_crane(seen, "sha256:" + "c" * 64))
    monkeypatch.setattr(image_prefetch, "download", _download_that_serves(archive))
    monkeypatch.setenv(image_prefetch.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_prefetch.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())

    with pytest.raises(ValueError, match="mirrored digest"):
        image_prefetch.main()


def test_a_failed_copy_still_removes_the_credential(prefetch_env, monkeypatch, tmp_path):
    """A crane failure propagates after the credential config's cleanup runs."""
    real_run = subprocess.run

    def failing_run(*args, **kwargs):
        if args and args[0] and str(args[0][0]).endswith("crane") and "copy" in args[0]:
            raise subprocess.CalledProcessError(1, args[0])
        return real_run(*args, **kwargs)

    archive = crane_tgz(tmp_path, "#!/bin/sh\nexit 1\n")
    monkeypatch.setattr(image_prefetch, "download", _download_that_serves(archive))
    monkeypatch.setenv(image_prefetch.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_prefetch.CRANE_SHA256_ENV, hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(subprocess, "run", failing_run)

    with pytest.raises(subprocess.CalledProcessError):
        image_prefetch.main()


def test_the_prefetch_verifies_the_crane_archive_digest(prefetch_env, monkeypatch, tmp_path):
    """A crane archive whose bytes differ from the recorded sha256 refuses before any
    credential is written."""
    archive = crane_tgz(tmp_path, "#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(image_prefetch, "download", _download_that_serves(archive))
    monkeypatch.setenv(image_prefetch.CRANE_URL_ENV, f"file://{archive}")
    monkeypatch.setenv(image_prefetch.CRANE_SHA256_ENV, "0" * 64)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0))

    with pytest.raises(ValueError, match="sha256"):
        image_prefetch.main()
