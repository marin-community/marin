# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The prefetch job of the private-base route: mirrors one pinned base image in-region.

The bake composes model-authored Dockerfiles whose ``FROM`` bases are digest-pinned
references to private registries (ghcr's ``atlas-repair-actor-*`` images), and the design
rule stands: no registry credential reaches the container that runs the model-authored
Dockerfile. This job is the trusted pre-fetch instead. It runs in a fresh, pinned Python
container on CoreWeave, downloads and sha256-checks ``crane``, and reads the read-only
GHCR pull credential from the Iris secret file ``REGISTRY_AUTH_SECRET`` — copied to a
private config directory only ``crane`` reads and removed afterwards, exactly the push
job's discipline. ``crane copy`` streams the pinned digest between registries
registry-side, so the image never lands on this job's disk either.

The destination is the in-cluster envreg registry, which serves pulls to the cluster
without credentials; the copy preserves the digest (the manifest bytes move verbatim),
so the build job's rewritten ``FROM`` names the same digest at the mirror and the
receipt records both references name identical bytes.

Standard library only (no ``rigging``); Python 3.14 to match the push job's pinned
image. Nothing the build produces runs here.
"""

import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

CHUNK_BYTES = 1 << 20
# The variables crane may see; everything else in the task env stays out.
CRANE_ENV = ("PATH", "HOME")
# The variables ``image_builder`` sets for this job.
CRANE_URL_ENV = "CRANE_URL"
CRANE_SHA256_ENV = "CRANE_SHA256"
SOURCE_ENV = "PREFETCH_SOURCE"
DESTINATION_ENV = "PREFETCH_DESTINATION"
DESTINATION_DIGEST_ENV = "PREFETCH_DESTINATION_DIGEST"
REGISTRY_AUTH_SECRET = "REGISTRY_AUTH"
SECRETS_DIR_ENV = "RIGGING_SECRETS_DIR"
"""``rigging.secrets.SECRETS_DIR_ENV``, which this stdlib-only module cannot import."""


def secret(name: str) -> str:
    """The value of the job's Iris secret ``name``, from its file."""
    return (Path(os.environ[SECRETS_DIR_ENV]) / name).read_text()


def download(url: str, target: Path) -> str:
    """Stream ``url`` to ``target`` and return the sha256 hex of the bytes."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(url), timeout=300) as response, target.open("wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def extract_member(archive: Path, name: str, target: Path) -> None:
    """Stream ``archive`` and copy its regular file member ``name`` to ``target``."""
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.name != name:
                continue
            if not member.isreg():
                raise ValueError(f"{name} in {archive} is not a regular file")
            source = tar.extractfile(member)
            assert source is not None
            with source, target.open("wb") as out:
                shutil.copyfileobj(source, out, CHUNK_BYTES)
            return
    raise ValueError(f"{archive} has no member {name}")


def crane_copy(crane: Path, config_dir: Path, source: str, destination: str) -> None:
    """Run ``crane copy`` with the merged registry identities as its only credential input."""
    env = {name: os.environ[name] for name in CRANE_ENV if name in os.environ} | {"DOCKER_CONFIG": str(config_dir)}
    subprocess.run((str(crane), "copy", source, destination), env=env, check=True)


def crane_digest(crane: Path, config_dir: Path, reference: str) -> str:
    """The digest ``crane`` reports for ``reference``, with trailing whitespace removed."""
    env = {name: os.environ[name] for name in CRANE_ENV if name in os.environ} | {"DOCKER_CONFIG": str(config_dir)}
    completed = subprocess.run((str(crane), "digest", reference), env=env, check=True, capture_output=True, text=True)
    return completed.stdout.strip()


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="prefetch-"))
    crane_archive = work / "crane.tgz"
    crane_sha256 = download(os.environ[CRANE_URL_ENV], crane_archive)
    if crane_sha256 != os.environ[CRANE_SHA256_ENV]:
        raise ValueError(f"crane archive sha256 {crane_sha256} != {os.environ[CRANE_SHA256_ENV]}")
    crane = work / "crane"
    extract_member(crane_archive, "crane", crane)
    crane.chmod(0o700)

    config_dir = work / "docker"
    config_dir.mkdir(mode=0o700)
    config = config_dir / "config.json"
    config.touch(mode=0o600)
    config.write_text(secret(REGISTRY_AUTH_SECRET))
    try:
        source = os.environ[SOURCE_ENV]
        destination = os.environ[DESTINATION_ENV]
        crane_copy(crane, config_dir, source, destination)
        # The receipt records the mirrored base names the same digest; verify it
        # rather than assume the copy preserved it.
        mirrored_digest = crane_digest(crane, config_dir, destination)
        expected = os.environ[DESTINATION_DIGEST_ENV]
        if mirrored_digest != expected:
            raise ValueError(f"the mirrored digest {mirrored_digest} != the pinned base digest {expected}")
    finally:
        config.unlink()
    print("prefetched", os.environ[SOURCE_ENV], "->", os.environ[DESTINATION_ENV], flush=True)


if __name__ == "__main__":
    import sys
    import traceback

    try:
        main()
    except BaseException:
        # The job's diagnostic captures stdout only; a prefetch failure must land
        # there to be diagnosable.
        traceback.print_exc(file=sys.stdout)
        raise SystemExit(1) from None
