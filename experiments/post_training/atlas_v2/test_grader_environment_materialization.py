# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A uv-lock grader environment with placed files materializes the lock, files archive and manifest together."""

import hashlib
import tarfile

from taskcompendium.runtime.local import (
    ENVIRONMENT_MANIFEST,
    FILES_ARCHIVE,
    LOCK_FILE,
    load_manifest,
)

from experiments.post_training.atlas_v2.adapters import main_converter
from experiments.post_training.task_curation.environment import Archive, Environment


def test_existing_lock_still_gets_placed_files_and_manifest(tmp_path, monkeypatch):
    grader = Environment(
        apt=("build-essential",),
        files={
            "/srv/testlib/testlib.h": Archive(
                "https://example.invalid/testlib.zip",
                "0" * 64,
                "testlib.h",
            )
        },
        env={"TESTLIB_DIR": "/srv/testlib"},
    )
    lock_path = tmp_path / "images" / "env-test" / "2026.10.08" / LOCK_FILE
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text("# existing lock\n")

    def materialize(archive, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"#pragma once\n")

    def unexpected_compile(*args, **kwargs):
        raise AssertionError("the existing lock must not be recompiled")

    monkeypatch.setattr(main_converter, "materialize", materialize)
    monkeypatch.setattr(main_converter, "compile_lock", unexpected_compile)

    main_converter._ensure_lock_materialized(grader, str(lock_path))

    assert lock_path.read_text() == "# existing lock\n"
    files_path = lock_path.parent / FILES_ARCHIVE
    manifest = load_manifest((lock_path.parent / ENVIRONMENT_MANIFEST).read_text())
    assert manifest.files == ("/srv/testlib/testlib.h",)
    assert manifest.files_sha256 == hashlib.sha256(files_path.read_bytes()).hexdigest()
    assert manifest.env == {"TESTLIB_DIR": "/srv/testlib"}
    with tarfile.open(files_path) as archive:
        assert archive.getnames() == ["srv/testlib/testlib.h"]
        assert archive.extractfile("srv/testlib/testlib.h").read() == b"#pragma once\n"

    monkeypatch.setattr(
        main_converter,
        "materialize",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("already materialized")),
    )
    main_converter._ensure_lock_materialized(grader, str(lock_path))
