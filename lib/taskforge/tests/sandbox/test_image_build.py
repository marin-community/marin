# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The build driver's full archive path runs end to end on synthetic tars.

Each mix_h8 verification failure was a packaging or extraction detail (a missing sibling
module, a ``./`` member prefix, a doubled ``kaniko/`` root); these tests exercise the
whole path locally — crane fetch, rootfs extraction, executor placement, the kaniko
invocation, the sized upload, and the manifest — against synthetic kaniko-style and image
tars with fake crane and executor scripts, before any cluster submission.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

from taskforge.sandbox import image_archive, image_build
from taskforge.sandbox.test_support import FakeObjectStore


def rootfs_tar(path: Path, argv: Path | None = None) -> Path:
    """A synthetic kaniko-style rootfs: an executor script and its ssl certs under kaniko/.

    With ``argv``, the executor also records its invocation (its kaniko command line).
    """
    record = f'echo "$@" > {argv}\n' if argv else ""
    executor = path / "executor"
    executor.write_text(
        "#!/bin/sh\n" + record + 'for arg in "$@"; do case $arg in --tar-path=*) out=${arg#--tar-path=};; esac; done\n'
        'mkdir -p "$(dirname "$out")"\ntar -cf "$out" -C /etc hosts\n'
    )
    executor.chmod(0o755)
    (path / "ca-certificates.crt").write_bytes(b"synthetic-cert\n")
    with tarfile.open(path / "rootfs.tar", "w") as tar:
        tar.add(executor, arcname="kaniko/executor")
        tar.add(path / "ca-certificates.crt", arcname="kaniko/ssl/certs/ca-certificates.crt")
    return path / "rootfs.tar"


def crane_tgz(path: Path, rootfs: Path) -> Path:
    """A synthetic crane whose export writes the rootfs tar to stdout."""
    crane = path / "crane"
    crane.write_text(f"#!/bin/sh\ncat {rootfs}\n")
    crane.chmod(0o755)
    archive = path / "crane.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(crane, arcname="crane")
    return archive


def context_tgz(path: Path) -> Path:
    context = path / "ctx"
    context.mkdir(exist_ok=True)
    (context / "Dockerfile").write_text("FROM scratch\n")
    (context / "locks").mkdir(exist_ok=True)
    (context / "locks" / "actor.lock").write_bytes(b"lock-bytes\n")
    archive = path / "context.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(context / "Dockerfile", arcname="Dockerfile")
        tar.add(context / "locks" / "actor.lock", arcname="locks/actor.lock")
    return archive


def test_extract_prefix_lands_the_executor_in_place(tmp_path):
    """The rootfs members carry their own kaniko/ prefix (optionally with ./): extracting
    at the work root puts the executor at kaniko/executor, not kaniko/kaniko/executor."""
    rootfs = rootfs_tar(tmp_path)
    target = tmp_path / "work"
    target.mkdir()
    image_build.extract_prefix(rootfs, "kaniko", target)
    executor = target / "kaniko" / "executor"
    assert executor.exists() and executor.stat().st_mode & 0o111


def test_extract_prefix_matches_dot_slash_members(tmp_path):
    """crane-exported members may carry a ./ prefix; the matcher normalizes."""
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"executor-bytes\n")
    archive = tmp_path / "rootfs.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo("./kaniko/executor")
        info.size = payload.stat().st_size
        tar.addfile(info, payload.open("rb"))
    target = tmp_path / "work"
    target.mkdir()
    image_build.extract_prefix(archive, "kaniko", target)
    assert (target / "kaniko" / "executor").read_bytes() == b"executor-bytes\n"


def test_the_full_archive_path_runs_end_to_end(tmp_path, monkeypatch):
    """crane fetch, rootfs extraction, executor placement, the kaniko invocation, the
    upload, and the manifest — one local pass, no cluster."""
    endpoint, _server = FakeObjectStore().serve()
    monkeypatch.setattr(image_archive, "ENDPOINT", endpoint)
    monkeypatch.setattr(
        image_archive,
        "_object_url",
        lambda uri, _endpoint: f"{endpoint}/{uri.removeprefix('s3://')}",
    )
    monkeypatch.setenv("CW_KEY_ID", "test-key")
    monkeypatch.setenv("CW_KEY_SECRET", "test-secret")
    monkeypatch.setattr(shutil, "copy", lambda src, dst: (Path(dst) / Path(src).name).write_bytes(b"synthetic-cert\n"))

    argv = tmp_path / "kaniko-argv.txt"
    rootfs = rootfs_tar(tmp_path, argv)
    crane_archive = crane_tgz(tmp_path, rootfs)
    context_tgz(tmp_path)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    monkeypatch.setenv("CRANE_URL", f"file://{crane_archive}")
    monkeypatch.setenv("CRANE_SHA256", hashlib.sha256(crane_archive.read_bytes()).hexdigest())
    monkeypatch.setenv("KANIKO_IMAGE", "ghcr.io/osscontainertools/kaniko@sha256:" + "0" * 64)
    monkeypatch.setenv("CONTEXT_FILE", "context.tar.gz")
    monkeypatch.setenv("DOCKERFILE", "Dockerfile")
    monkeypatch.setenv("DESTINATION", "registry.example/example/repo:build-x")
    monkeypatch.setenv("ARCHIVE_BUCKET", "test-bucket")
    monkeypatch.setenv("IRIS_OUTPUT_DIR", str(output_dir))
    monkeypatch.chdir(tmp_path)

    image_build.main()

    manifest = json.loads((output_dir / image_build.MANIFEST_NAME).read_text())
    assert manifest["uri"].startswith("s3://test-bucket/marin/rl-data/atlas/taskforge/image-archives/")
    read_back = tmp_path / "read-back.tar"
    verified = image_archive.download_stream(manifest["uri"], read_back, "test-key", "test-secret")
    assert verified == manifest["sha256"]
    # The fake executor ran: the image tar it wrote contains the file it archived from /etc.
    with tarfile.open(read_back, "r") as tar:
        assert "hosts" in tar.getnames()
    # And the driver invoked it with the context, dockerfile, destination and tar path.
    command = argv.read_text().split()
    assert any(arg.startswith("--context=dir://") and arg.endswith("context") for arg in command)
    assert any(arg.startswith("--dockerfile=") and arg.endswith("Dockerfile") for arg in command)
    assert "--destination=registry.example/example/repo:build-x" in command
    assert any(arg.startswith("--tar-path=") for arg in command)


def test_the_driver_imports_its_sibling_without_the_package(tmp_path):
    """The build job ships the driver and the archive module as workdir files with no
    taskforge installed: the sibling import must resolve there too."""
    for source in (image_build.__file__, image_archive.__file__):
        shutil.copy(source, tmp_path / Path(source).name)
    result = subprocess.run(
        ["python3", "-m", "image_build"],
        env={
            **os.environ,
            "CRANE_URL": "file:///nonexistent/crane.tgz",
            "CRANE_SHA256": "0" * 64,
            "KANIKO_IMAGE": "ghcr.io/osscontainertools/kaniko@sha256:" + "0" * 64,
            "CONTEXT_FILE": "context.tar.gz",
            "DOCKERFILE": "Dockerfile",
            "DESTINATION": "registry.example/example/repo:1",
            "ARCHIVE_BUCKET": "test-bucket",
            "IRIS_OUTPUT_DIR": str(tmp_path / "output"),
            "PYTHONPATH": str(tmp_path),
        },
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert "ModuleNotFoundError: No module named 'image_archive'" not in result.stdout
    assert "ModuleNotFoundError: No module named 'image_archive'" not in result.stderr
