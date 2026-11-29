# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from io import BytesIO
from zipfile import ZipFile

import pytest
from iris.cluster.client.bundle import create_workspace_zip

from experiments.post_training.task_curation.atlas_recovery.preparation import reviewed_code


@pytest.mark.parametrize("target_kind", ["included", "excluded", "external"])
def test_reviewed_workspace_links_require_an_included_target(tmp_path, monkeypatch, target_kind):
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

    reviewed_code(repository)
    with ZipFile(BytesIO(create_workspace_zip(repository))) as archive:
        assert archive.read("alias.sh") == payload
        assert archive.read("entry.sh") == payload
