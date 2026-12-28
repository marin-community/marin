# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A pinned Harbor repository is staged from a git checkout, with a snapshot fallback."""

import shutil
import tarfile
from pathlib import Path

import pytest
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation import harbor_packages
from experiments.post_training.task_curation.harbor_packages import (
    LFS_POINTER,
    stage_repository_packages,
)

REVISION = "0" * 40
PACKAGES = {
    "tasks/task_001": {
        "task.toml": 'schema_version = "1.4"\n',
        "instruction.md": "first\n",
        "tests/test.sh": "echo 1\n",
    },
    "tasks/task_002": {
        "task.toml": 'schema_version = "1.4"\n',
        "instruction.md": "second\n",
    },
    "other/task_003": {"task.toml": 'schema_version = "1.4"\n'},
}


def _write_repository(root: Path) -> Path:
    for package, files in PACKAGES.items():
        for name, content in files.items():
            path = root / package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    return root


def _members(archive: Path) -> dict[str, bytes]:
    with tarfile.open(archive) as package:
        return {member.name: package.extractfile(member).read() for member in package if member.isfile()}


def test_a_validated_checkout_is_archived_without_a_snapshot_download(tmp_path, monkeypatch):
    (manifest := tmp_path / "checkout").mkdir()
    _write_repository(manifest)
    (manifest / "manifest.parquet").write_bytes(LFS_POINTER + b"\noid sha256:" + b"0" * 64)
    monkeypatch.setattr(
        harbor_packages, "git_checkout_repository", lambda repo, rev, directory: _copy(manifest, directory)
    )
    monkeypatch.setattr(
        harbor_packages, "_stage_snapshot", lambda *args: pytest.fail("snapshot download was not needed")
    )
    output = tmp_path / "staged"

    stage_repository_packages("org/fixture", REVISION, StoragePath(str(output)), root="tasks")

    assert _members(output / "tasks/task_001.tar.gz") == {
        "instruction.md": b"first\n",
        "task.toml": b'schema_version = "1.4"\n',
        "tests/test.sh": b"echo 1\n",
    }
    assert sorted(path.name for path in (output / "tasks").iterdir()) == ["task_001.tar.gz", "task_002.tar.gz"]


def test_a_package_file_left_as_an_lfs_pointer_falls_back_to_the_snapshot(tmp_path, monkeypatch):
    checkout = _write_repository(tmp_path / "checkout")
    (checkout / "tasks/task_001/environment").mkdir()
    (checkout / "tasks/task_001/environment/weights.bin").write_bytes(LFS_POINTER + b"\noid sha256:" + b"0" * 64)
    snapshot = _write_repository(tmp_path / "snapshot")
    (snapshot / "tasks/task_001/environment").mkdir()
    (snapshot / "tasks/task_001/environment/weights.bin").write_bytes(b"real weights")
    monkeypatch.setattr(
        harbor_packages, "git_checkout_repository", lambda repo, rev, directory: _copy(checkout, directory)
    )
    monkeypatch.setattr(harbor_packages, "_stage_snapshot", lambda repo, rev, directory: snapshot)
    output = tmp_path / "staged"

    stage_repository_packages("org/fixture", REVISION, StoragePath(str(output)), root="tasks")

    assert _members(output / "tasks/task_001.tar.gz")["environment/weights.bin"] == b"real weights"


def test_a_failed_fetch_falls_back_to_the_snapshot(tmp_path, monkeypatch):
    snapshot = _write_repository(tmp_path / "snapshot")
    monkeypatch.setattr(harbor_packages, "git_checkout_repository", lambda repo, rev, directory: False)
    monkeypatch.setattr(harbor_packages, "_stage_snapshot", lambda repo, rev, directory: snapshot)
    output = tmp_path / "staged"

    stage_repository_packages("org/fixture", REVISION, StoragePath(str(output)), root="tasks")

    assert sorted(path.name for path in (output / "tasks").iterdir()) == ["task_001.tar.gz", "task_002.tar.gz"]


def _copy(source: Path, directory: Path) -> bool:
    shutil.copytree(source, directory, dirs_exist_ok=True)
    return True
