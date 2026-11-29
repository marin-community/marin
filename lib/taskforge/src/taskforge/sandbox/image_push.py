# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The push job of ``image_builder.IrisImageBuilder``: runs in a fresh, pinned Python 3.14 container on CoreWeave.

The builder ships this file alone to the job's working directory and runs ``python3 -m image_push``.

Nothing the build produced runs here. The job downloads the build job's output archive —
which carries only the image manifest now (the tarball went to object storage) — reads the
manifest, fetches the image tarball from it, checks the manifest's digest, fetches and
sha256-checks ``crane``, pushes, and deletes the archived tarball. The registry credential
arrives as a docker config in the Iris secret file ``REGISTRY_AUTH_SECRET``; it is copied to a
private config directory that only ``crane`` reads, and removed afterwards. The CoreWeave
storage credentials that read the archive are Iris secret files as well.

Standard library only (no ``rigging``), so secret files are read from ``$RIGGING_SECRETS_DIR``, which
Iris sets whenever a job has secrets. Python 3.14 is required for zstd (the output archive is
``.tar.zst``, and this is the only zstd-capable side of the handoff).
"""

import datetime
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Literal

CHUNK_BYTES = 1 << 20
IMAGE_MEMBER = "image.tar"
UNSIGNED_PAYLOAD = "UNSIGNED-PAYLOAD"
SIGNED_HEADERS = "host;x-amz-content-sha256;x-amz-date"
# The variables crane may see; everything else in the task env stays out.
CRANE_ENV = ("PATH", "HOME")
# The variables ``image_builder`` sets for this job.
CRANE_URL_ENV = "CRANE_URL"
CRANE_SHA256_ENV = "CRANE_SHA256"
OUTPUTS_URI_ENV = "OUTPUTS_URI"
OUTPUTS_SHA256_ENV = "OUTPUTS_SHA256"
DESTINATION_ENV = "DESTINATION"
MANIFEST_NAME = "manifest.json"
REGISTRY_AUTH_SECRET = "REGISTRY_AUTH"
SECRETS_DIR_ENV = "RIGGING_SECRETS_DIR"
"""``rigging.secrets.SECRETS_DIR_ENV``, which this stdlib-only module cannot import."""


def secret(name: str) -> str:
    """The value of the job's Iris secret ``name``, from its file."""
    return (Path(os.environ[SECRETS_DIR_ENV]) / name).read_text()


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode(), hashlib.sha256).digest()


def s3_request(
    method: Literal["GET", "DELETE"], uri: str, endpoint: str, region: str, key_id: str, secret: str
) -> urllib.request.Request:
    """A SigV4-signed, virtual-hosted request for ``s3://bucket/key`` (CoreWeave accepts no path style)."""
    parsed = urllib.parse.urlparse(uri)
    assert parsed.scheme == "s3", uri
    endpoint_url = urllib.parse.urlparse(endpoint)
    host = f"{parsed.netloc}.{endpoint_url.netloc}"
    path = urllib.parse.quote(parsed.path, safe="/-_.~")
    now = datetime.datetime.now(datetime.UTC)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    scope = f"{amz_date[:8]}/{region}/s3/aws4_request"
    canonical = "\n".join(
        (
            method,
            path,
            "",
            f"host:{host}\nx-amz-content-sha256:{UNSIGNED_PAYLOAD}\nx-amz-date:{amz_date}\n",
            SIGNED_HEADERS,
            UNSIGNED_PAYLOAD,
        )
    )
    to_sign = "\n".join(("AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()))
    key = _hmac(f"AWS4{secret}".encode(), amz_date[:8])
    for part in (region, "s3", "aws4_request"):
        key = _hmac(key, part)
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return urllib.request.Request(
        f"{endpoint_url.scheme}://{host}{path}",
        method=method,
        headers={
            "x-amz-content-sha256": UNSIGNED_PAYLOAD,
            "x-amz-date": amz_date,
            "Authorization": (
                f"AWS4-HMAC-SHA256 Credential={key_id}/{scope}, SignedHeaders={SIGNED_HEADERS}, Signature={signature}"
            ),
        },
    )


def download(request: urllib.request.Request, target: Path) -> str:
    """Stream ``request`` to ``target`` and return the sha256 hex of the bytes."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=300) as response, target.open("wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def extract_member(archive: Path, name: str, target: Path, mode: Literal["r|gz", "r|zst"]) -> None:
    """Stream ``archive`` and copy its regular-file member ``name`` to ``target``."""
    with tarfile.open(archive, mode) as tar:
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


def archive_request() -> urllib.request.Request:
    """A signed GET for the outputs archive at ``$OUTPUTS_URI``, with the submitter's CoreWeave keys."""
    return s3_request(
        "GET",
        os.environ[OUTPUTS_URI_ENV],
        "https://cwobject.com",
        "auto",
        secret("CW_KEY_ID"),
        secret("CW_KEY_SECRET"),
    )


def object_request(method: Literal["GET", "DELETE"], uri: str) -> urllib.request.Request:
    """A signed request for an object-store URI named in the manifest."""
    return s3_request(method, uri, "https://cwobject.com", "auto", secret("CW_KEY_ID"), secret("CW_KEY_SECRET"))


def read_manifest(archive: Path) -> dict:
    """The image manifest inside the build job's outputs archive.

    Iris compresses job outputs with zstd; the archive's name selects the mode, so the
    flow is testable with an uncompressed synthetic.
    """
    mode = "r|zst" if archive.name.endswith(".zst") else "r|"
    with tarfile.open(archive, mode) as tar:
        for entry in tar:
            if entry.name != MANIFEST_NAME:
                continue
            if not entry.isreg():
                raise ValueError(f"{MANIFEST_NAME} in {archive} is not a regular file")
            source = tar.extractfile(entry)
            assert source is not None
            manifest = json.loads(source.read())
            if manifest.get("uri") is None or manifest.get("sha256") is None:
                raise ValueError(f"the build's {MANIFEST_NAME} is incomplete")
            return manifest
    raise ValueError(f"{archive} has no member {MANIFEST_NAME}")


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="push-"))
    crane_archive = work / "crane.tgz"
    crane_sha256 = download(urllib.request.Request(os.environ[CRANE_URL_ENV]), crane_archive)
    if crane_sha256 != os.environ[CRANE_SHA256_ENV]:
        raise ValueError(f"crane archive sha256 {crane_sha256} != {os.environ[CRANE_SHA256_ENV]}")
    crane = work / "crane"
    extract_member(crane_archive, "crane", crane, "r|gz")
    crane.chmod(0o700)

    outputs = work / Path(os.environ[OUTPUTS_URI_ENV]).name
    outputs_sha256 = download(archive_request(), outputs)
    if outputs_sha256 != os.environ[OUTPUTS_SHA256_ENV]:
        raise ValueError(f"outputs archive sha256 {outputs_sha256} != the {os.environ[OUTPUTS_SHA256_ENV]} recorded")
    manifest = read_manifest(outputs)
    image = work / IMAGE_MEMBER
    image_sha256 = download(object_request("GET", manifest["uri"]), image)
    if image_sha256 != manifest["sha256"]:
        raise ValueError(f"image tarball sha256 {image_sha256} != the {manifest['sha256']} the build recorded")
    print(f"image tarball {image.stat().st_size} bytes", flush=True)

    config_dir = work / "docker"
    config_dir.mkdir(mode=0o700)
    config = config_dir / "config.json"
    config.touch(mode=0o600)
    config.write_text(secret(REGISTRY_AUTH_SECRET))
    try:
        env = {name: os.environ[name] for name in CRANE_ENV if name in os.environ} | {"DOCKER_CONFIG": str(config_dir)}
        subprocess.run((str(crane), "push", str(image), os.environ[DESTINATION_ENV]), env=env, check=True)
    finally:
        config.unlink()
    try:
        urllib.request.urlopen(object_request("DELETE", manifest["uri"]), timeout=300)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
    print("pushed", flush=True)


if __name__ == "__main__":
    main()
