# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The build job of ``image_builder.IrisImageBuilder``: runs kaniko and hands off the tar.

Runs in a pinned python:3.14 container on CoreWeave. The job unpacks kaniko and the build
context, builds ``linux/amd64`` with ``--no-push``, and uploads ``image.tar`` straight to
in-region CoreWeave object storage under a content-addressed key — Iris refuses to offload
job outputs over 2 GiB, and a full ML stack image is far larger. The job then writes a
small ``manifest.json`` into ``$IRIS_OUTPUT_DIR`` naming the object and its digest; the
push job reads the object back, verifies the digest, pushes, and deletes it. The job
carries CoreWeave storage credentials but never registry credentials, so the untrusted
build stays isolated from the registry.

Standard library only. Python 3.14 to match the push job's pinned image.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# The pinned build image ships this module and ``image_archive.py`` as workdir files;
# in the installed package the same module arrives through taskforge. The two contexts
# share one file, so the import tries the package first and falls back to the sibling.
try:
    from taskforge.sandbox import image_archive
except ModuleNotFoundError:  # the build job's workdir: the sibling ships beside this file
    import image_archive  # pyrefly: ignore[missing-import]

CHUNK_BYTES = 1 << 20
# The variables ``image_builder`` sets for this job.
CRANE_URL_ENV = "CRANE_URL"
CRANE_SHA256_ENV = "CRANE_SHA256"
KANIKO_IMAGE_ENV = "KANIKO_IMAGE"
CONTEXT_FILE_ENV = "CONTEXT_FILE"
DOCKERFILE_ENV = "DOCKERFILE"
DESTINATION_ENV = "DESTINATION"
OUTPUT_DIR_ENV = "IRIS_OUTPUT_DIR"
BUCKET_ENV = "ARCHIVE_BUCKET"
ARCHIVE_NAME = "image.tar"
MANIFEST_NAME = "manifest.json"


def fetch(url: str, target: Path) -> str:
    """Stream ``url`` to ``target`` and return its sha256 hex."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=300) as response, target.open("wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def extract_prefix(archive: Path, prefix: str, target: Path) -> None:
    """Extract every ``archive`` member under ``prefix`` into ``target``.

    crane-exported rootfs members may carry a ``./`` prefix; normalize before matching.
    """
    with tarfile.open(archive, "r|") as tar:
        for entry in tar:
            name = entry.name[2:] if entry.name.startswith("./") else entry.name
            if name == prefix or name.startswith(prefix + "/"):
                tar.extract(entry, target, filter="data")


def unpack_file(archive: Path, member: str, target: Path) -> None:
    """Copy the regular-file member ``member`` of ``archive`` to ``target``."""
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            if entry.name != member:
                continue
            if not entry.isreg():
                raise ValueError(f"{member} in {archive} is not a regular file")
            source = tar.extractfile(entry)
            assert source is not None
            with source, target.open("wb") as out:
                shutil.copyfileobj(source, out, CHUNK_BYTES)
            return
    raise ValueError(f"{archive} has no member {member}")


def digest_file(path: Path) -> str:
    """The sha256 hex of ``path``'s bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def build(destination: str, context_file: Path, work: Path) -> tuple[Path, str]:
    """Run kaniko toward ``destination`` and return the local image tar with its sha256."""
    crane_archive = work / "crane.tgz"
    crane_sha256 = fetch(os.environ[CRANE_URL_ENV], crane_archive)
    if crane_sha256 != os.environ[CRANE_SHA256_ENV]:
        raise ValueError(f"crane archive sha256 {crane_sha256} != {os.environ[CRANE_SHA256_ENV]}")
    crane = work / "crane"
    unpack_file(crane_archive, "crane", crane)
    crane.chmod(0o700)

    kaniko_root = work / "kaniko"
    kaniko_archive = work / "kaniko.tar"
    with kaniko_archive.open("wb") as out:
        subprocess.run((str(crane), "export", os.environ[KANIKO_IMAGE_ENV], "-"), check=True, stdout=out)
    # The rootfs members carry the kaniko/ prefix themselves: extracting into the work
    # root lands the executor at work/kaniko/executor (the bash original copied
    # /tmp/kroot/kaniko/. into /kaniko the same way).
    extract_prefix(kaniko_archive, "kaniko", work)
    (kaniko_root / "ssl" / "certs").mkdir(parents=True, exist_ok=True)
    shutil.copy("/etc/ssl/certs/ca-certificates.crt", kaniko_root / "ssl" / "certs/")

    context = work / "context"
    context.mkdir()
    with tarfile.open(context_file, "r|gz") as tar:
        tar.extractall(context, filter="data")

    image_tar = work / ARCHIVE_NAME
    subprocess.run(
        (
            str(kaniko_root / "executor"),
            f"--context=dir://{context}",
            f"--dockerfile={context / os.environ[DOCKERFILE_ENV]}",
            "--pre-cleanup",
            f"--destination={destination}",
            "--no-push",
            f"--tar-path={image_tar}",
            "--custom-platform=linux/amd64",
        ),
        check=True,
    )
    return image_tar, digest_file(image_tar)


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="build-"))
    image_tar, digest = build(os.environ[DESTINATION_ENV], Path(os.environ[CONTEXT_FILE_ENV]), work)
    bucket = os.environ[BUCKET_ENV]
    key = image_archive.archive_key(digest)
    uploaded = image_archive.upload(image_tar, bucket, key)
    if uploaded != digest:
        raise ValueError(f"uploaded archive digest {uploaded} != the local {digest}")
    manifest = {"uri": f"s3://{bucket}/{key}", "sha256": digest, "size": image_tar.stat().st_size}
    output = Path(os.environ[OUTPUT_DIR_ENV]) / MANIFEST_NAME
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    image_tar.unlink()
    print(f"image tarball {manifest['size']} bytes archived as {manifest['uri']}", flush=True)


if __name__ == "__main__":
    import sys
    import traceback

    try:
        main()
    except BaseException:
        # The job's diagnostic captures stdout only; a build failure (a kaniko error, a
        # snapshot OOM, an upload refusal) must land there to be diagnosable.
        traceback.print_exc(file=sys.stdout)
        raise SystemExit(1) from None
