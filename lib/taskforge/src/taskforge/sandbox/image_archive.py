# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The object-store handoff between an image build job and its push job.

Iris refuses to offload any job output file over 2 GiB, and an environment image with a
full ML stack is far larger, so the build job writes ``image.tar`` straight to in-region
CoreWeave object storage under a content-addressed key and records the object in a small
manifest that rides the normal job outputs. The push job reads the object back, verifies
the digest, pushes, and deletes it. Standard library only, mirroring ``image_push``.

The build job carries CoreWeave storage credentials but never registry credentials, so
the untrusted build stays isolated from the registry.
"""

import datetime
import hashlib
import hmac
import os
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

CHUNK_BYTES = 1 << 20
UPLOAD_PART_BYTES = 64 << 20
UNSIGNED_PAYLOAD = "UNSIGNED-PAYLOAD"
STREAMING_PAYLOAD = "STREAMING-UNSIGNED-PAYLOAD-TRAILER"
SIGNED_HEADERS = "host;x-amz-content-sha256;x-amz-date"
ENDPOINT = "https://cwobject.com"
REGION = "auto"
SECRETS_DIR_ENV = "RIGGING_SECRETS_DIR"
"""``rigging.secrets.SECRETS_DIR_ENV``: the jobs read their CoreWeave keys as Iris
secret files under this directory; the submitter carries them in its environment."""
NAMESPACE = "marin/rl-data/atlas/taskforge/image-archives"
"""The object key prefix under the region's bucket; the key's tail is the tar's sha256."""


def archive_key(sha256: str) -> str:
    """The content-addressed object key for an image tar with digest ``sha256``."""
    return f"{NAMESPACE}/{sha256}.tar"


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode(), hashlib.sha256).digest()


def _signature(
    method: str, path: str, query: str, host: str, payload_hash: str, region: str, access_key: str, secret: str
) -> str:
    now = datetime.datetime.now(datetime.UTC)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    scope = f"{amz_date[:8]}/{region}/s3/aws4_request"
    canonical = "\n".join(
        (
            method,
            path,
            query,
            f"host:{host}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n",
            SIGNED_HEADERS,
            payload_hash,
        )
    )
    to_sign = "\n".join(("AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()))
    key = _hmac(f"AWS4{secret}".encode(), amz_date[:8])
    for part in (region, "s3", "aws4_request"):
        key = _hmac(key, part)
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={SIGNED_HEADERS}, Signature={signature}"


def key_id() -> str:
    return _credential("CW_KEY_ID")


def key_secret() -> str:
    return _credential("CW_KEY_SECRET")


def _credential(name: str) -> str:
    """The CoreWeave storage credential: the submitter's environment, or the job's Iris
    secret file (``$RIGGING_SECRETS_DIR``), which the jobs get instead of an env var."""
    if value := os.environ.get(name):
        return value
    directory = os.environ.get(SECRETS_DIR_ENV)
    if directory:
        return (Path(directory) / name).read_text().strip()
    raise KeyError(name)


def _signed(
    method: Literal["GET", "PUT", "POST", "DELETE"],
    uri: str,
    key_id: str,
    secret: str,
    *,
    query: str = "",
    payload_hash: str = UNSIGNED_PAYLOAD,
) -> urllib.request.Request:
    request = urllib.request.Request(
        _object_url(uri, ENDPOINT) + (f"?{query}" if query else ""),
        method=method,
        headers={
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ"),
        },
    )
    parsed = urllib.parse.urlparse(uri)
    endpoint_url = urllib.parse.urlparse(ENDPOINT)
    host = f"{parsed.netloc}.{endpoint_url.netloc}"
    path = urllib.parse.quote(parsed.path, safe="/-_.~")
    request.add_header(
        "Authorization",
        _signature(method, path, query, host, payload_hash, REGION, key_id, secret),
    )
    return request


def _object_url(uri: str, endpoint: str) -> str:
    """The request URL for ``s3://bucket/key``: the bucket names the virtual host."""
    parsed = urllib.parse.urlparse(uri)
    endpoint_url = urllib.parse.urlparse(endpoint)
    host = f"{parsed.netloc}.{endpoint_url.netloc}"
    return f"{endpoint_url.scheme}://{host}{urllib.parse.quote(parsed.path, safe='/-_.~')}"


def upload(source: Path, bucket: str, key: str) -> str:
    """Multipart-PUT ``source`` to ``s3://bucket/key`` and return the sha256 hex of its bytes.

    CoreWeave accepts no path-style requests, so the bucket names the virtual host.
    """
    digest = hashlib.sha256()
    size = source.stat().st_size
    part_count = max(1, -(-size // UPLOAD_PART_BYTES))
    initiated = _signed(
        "POST",
        f"s3://{bucket}/{key}",
        key_id(),
        key_secret(),
        query="uploads=",
        payload_hash=hashlib.sha256(b"").hexdigest(),
    )
    with urllib.request.urlopen(initiated, timeout=300) as response:
        upload_id = ET.fromstring(response.read()).findtext("{*}UploadId")
    assert upload_id
    parts = []
    with source.open("rb") as stream:
        for number in range(1, part_count + 1):
            part = stream.read(UPLOAD_PART_BYTES)
            digest.update(part)
            part_hash = hashlib.sha256(part).hexdigest()
            part_request = _signed(
                "PUT",
                f"s3://{bucket}/{key}",
                key_id(),
                key_secret(),
                query=f"partNumber={number}&uploadId={urllib.parse.quote(upload_id, safe='')}",
                payload_hash=part_hash,
            )
            part_request.data = part
            with urllib.request.urlopen(part_request, timeout=600) as response:
                etag = response.headers.get("ETag", "").strip('"')
            parts.append((number, etag))
    query = urllib.parse.urlencode({"uploadId": upload_id})
    completion = (
        '<?xml version="1.0" encoding="UTF-8"?><CompleteMultipartUpload>'
        + "".join(f"<Part><PartNumber>{number}</PartNumber><ETag>{etag}</ETag></Part>" for number, etag in parts)
        + "</CompleteMultipartUpload>"
    )
    body = completion.encode()
    complete = _signed(
        "POST",
        f"s3://{bucket}/{key}",
        key_id(),
        key_secret(),
        query=query,
        payload_hash=hashlib.sha256(body).hexdigest(),
    )
    complete.data = body
    with urllib.request.urlopen(complete, timeout=600) as response:
        ET.fromstring(response.read())
    return digest.hexdigest()


def download_stream(uri: str, target: Path, key_id: str, secret: str) -> str:
    """Stream ``s3://bucket/key`` to ``target`` and return the sha256 hex of the bytes."""
    digest = hashlib.sha256()
    request = _signed("GET", uri, key_id, secret)
    with urllib.request.urlopen(request, timeout=600) as response, target.open("wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def delete(uri: str, key_id: str, secret: str) -> None:
    """Delete ``s3://bucket/key``; a missing object deletes successfully."""
    try:
        urllib.request.urlopen(_signed("DELETE", uri, key_id, secret), timeout=300)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
