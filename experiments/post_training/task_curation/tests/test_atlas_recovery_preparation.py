# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Thread
from zipfile import ZipFile

import pytest
from iris.cluster.client.bundle import create_workspace_zip
from rigging.filesystem.cluster_config import StoreType, store_config

from experiments.post_training.task_curation.atlas_recovery.preparation import reviewed_code


@pytest.mark.parametrize(
    ("target_kind", "repository_form"),
    [
        ("included", "canonical"),
        ("included", "relative"),
        ("included", "linked"),
        ("excluded", "canonical"),
        ("external", "canonical"),
    ],
)
def test_reviewed_workspace_links_require_an_included_target(tmp_path, monkeypatch, target_kind, repository_form):
    repository = tmp_path / "repository"
    repository.mkdir()
    target = {
        "included": repository / "entry.sh",
        "excluded": repository / "tests" / "entry.sh",
        "external": tmp_path / "outside.sh",
    }[target_kind]
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = b"#!/bin/sh\nexit 0\n"
    target.write_bytes(payload)
    (repository / "alias.sh").symlink_to(target.relative_to(repository) if target_kind != "external" else target)
    subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
    subprocess.run(["git", "add", "."], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "Fixture",
        ],
        cwd=repository,
        check=True,
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    landing_log = tmp_path / "landings.jsonl"
    landing_log.write_text(json.dumps({"sha": revision}) + "\n")
    monkeypatch.setenv("ATLAS_PUSH_LOG", str(landing_log))

    if target_kind != "included":
        with pytest.raises(ValueError):
            reviewed_code(repository)
        return

    identity = reviewed_code(repository)
    if repository_form == "relative":
        monkeypatch.chdir(tmp_path)
        repository_argument = Path("repository")
    elif repository_form == "linked":
        parent = tmp_path / "linked-parent"
        parent.symlink_to(tmp_path, target_is_directory=True)
        repository_argument = parent / "repository"
    else:
        repository_argument = repository
    assert reviewed_code(repository_argument) == identity
    with ZipFile(BytesIO(create_workspace_zip(repository))) as archive:
        assert archive.read("alias.sh") == payload
        assert archive.read("entry.sh") == payload


@pytest.mark.parametrize(
    ("prior_window_seconds", "completed_build_seconds", "accepted"),
    [(60, 1, True), (2100, 1, False), (60, 1200, False)],
)
def test_prepare_build_cli_uses_named_coreweave_credentials_and_refuses_exhausted_history(
    tmp_path, prior_window_seconds, completed_build_seconds, accepted
):
    repository = tmp_path / "repository"
    iris = repository / "lib" / "iris"
    iris.mkdir(parents=True)
    (iris / "fixture.py").write_text("# runtime context fixture\n")
    (repository / "uv.lock").write_text("# immutable lock fixture; never installed\n")
    subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
    subprocess.run(["git", "add", "."], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "Fixture",
        ],
        cwd=repository,
        check=True,
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    landing_log = tmp_path / "landings.jsonl"
    landing_log.write_text(json.dumps({"sha": revision}) + "\n")
    objects = {}
    authorizations = []

    class Storage(BaseHTTPRequestHandler):
        def do_HEAD(self):
            authorizations.append(self.headers.get("Authorization", ""))
            self.send_response(404)
            self.end_headers()

        def do_PUT(self):
            authorizations.append(self.headers.get("Authorization", ""))
            assert self.headers["If-None-Match"] == "*"
            data = self.rfile.read(int(self.headers["Content-Length"]))
            objects[self.path] = data
            self.send_response(200)
            self.send_header("ETag", '"' + sha256(data).hexdigest() + '"')
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, fmt, *args):
            pass

    environment = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "FSSPEC_", "CW_"))}
    environment.update(
        CW_KEY_ID="fixture-cw-key",
        CW_KEY_SECRET="fixture-cw-secret",
        AWS_EC2_METADATA_DISABLED="true",
        ATLAS_TEST_HISTORY_WINDOW_SECONDS=str(prior_window_seconds),
        ATLAS_TEST_COMPLETED_BUILD_SECONDS=str(completed_build_seconds),
        RIGGING_SECRETS_DIR=str(tmp_path / "empty-secrets"),
        ATLAS_PUSH_LOG=str(landing_log),
        PYTHONPATH=str(Path(__file__).resolve().parents[4]),
    )
    output = tmp_path / "prepared"
    with ThreadingHTTPServer(("127.0.0.1", 0), Storage) as server:
        environment[store_config(StoreType.COREWEAVE).endpoint_env] = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.post_training.task_curation.tests.atlas_recovery_preparation_boundary",
                    "prepare-build",
                    "--repository",
                    str(repository),
                    "--output",
                    str(output),
                ],
                cwd=tmp_path,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
            )
        finally:
            server.shutdown()
            thread.join()
    if not accepted:
        assert result.returncode != 0
        assert not objects
        assert not output.exists()
        return
    assert result.returncode == 0, result.stderr
    plan = json.loads((output / "build-plan.json").read_bytes())
    assert plan["code"]["revision"] == revision
    assert len(objects) == 3
    assert all("Credential=fixture-cw-key/" in value for value in authorizations)
    assert all("/marin-us-east-02a/atlas-db-recovery/" in path for path in objects)
    assert all(b"fixture-cw-secret" not in data for data in objects.values())
    spec = json.loads(next(data for path, data in objects.items() if "/runtime-build/spec/" in path))
    assert spec["prior_build"]["metering_state"] == "unavailable"
    assert spec["prior_build"]["submitted_at"] != spec["prior_build"]["terminal_at"]
    assert spec["completed_build"]["root"]["state"] == "complete"
    assert spec["completed_build"]["build"]["state"] == "complete"
