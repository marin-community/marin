# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face transfer destinations: private creation, and verified uploads into a bucket."""

import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import hf_xet
from huggingface_hub import (
    BucketFile,
    HfApi,
    HfUri,
    bucket_info,
    create_bucket,
    create_repo,
    parse_hf_uri,
    repo_exists,
)
from huggingface_hub.errors import BucketNotFoundError, HfUriError

from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import TransferError

XET_IDENTITY_PREFIX = "xet_hash="


def prepare_hf_destination(url: str) -> None:
    """Create a missing HF bucket or repository privately before writing into it.

    Existing destinations retain their visibility.
    """
    if StoragePath(url).scheme != "hf":
        return

    uri = _hf_uri(url)
    if uri.is_bucket:
        try:
            bucket_info(uri.id)
        except BucketNotFoundError:
            create_bucket(uri.id, private=True, exist_ok=True)
        return

    if not repo_exists(uri.id, repo_type=uri.type):
        create_repo(uri.id, repo_type=uri.type, private=True, exist_ok=True)


def _hf_uri(url: str) -> HfUri:
    try:
        return parse_hf_uri(url)
    except HfUriError as error:
        raise TransferError(f"Invalid HF destination: {error}") from error


def parse_bucket_url(url: str) -> HfUri:
    """Parse ``hf://buckets/<owner>/<bucket>/<path>``, or raise if *url* names anything else.

    The returned ``path_in_repo`` has no leading or trailing slash.
    """
    uri = _hf_uri(url)
    path = uri.path_in_repo.strip("/")
    if not uri.is_bucket or not path:
        raise TransferError(f"{url}: expected hf://buckets/<owner>/<bucket>/<path>")
    return replace(uri, path_in_repo=path)


def _bucket_key(uri: HfUri, path: str) -> str:
    return f"{uri.path_in_repo}/{path}"


def bucket_file_info(url: str, paths: Iterable[str]) -> dict[str, BucketFile]:
    """Map each of *paths*, relative to the bucket prefix *url*, to its listing; missing files are left out."""
    uri = parse_bucket_url(url)
    root = _bucket_key(uri, "")
    listed = HfApi().get_bucket_paths_info(uri.id, [_bucket_key(uri, path) for path in paths])
    return {file.path.removeprefix(root): file for file in listed}


def read_bucket_file(url: str) -> bytes:
    """Return the content of one bucket file."""
    uri = parse_bucket_url(url)
    with tempfile.TemporaryDirectory() as scratch:
        local = Path(scratch) / "file"
        HfApi().download_bucket_files(uri.id, [(uri.path_in_repo, local)], raise_on_missing_files=True)
        return local.read_bytes()


def write_bucket_file(url: str, content: bytes) -> None:
    """Write one small bucket file."""
    uri = parse_bucket_url(url)
    HfApi().batch_bucket_files(uri.id, add=[(content, uri.path_in_repo)])


def delete_bucket_files(url: str, paths: Sequence[str]) -> None:
    """Delete *paths*, relative to the bucket prefix *url*."""
    uri = parse_bucket_url(url)
    HfApi().batch_bucket_files(uri.id, delete=[_bucket_key(uri, path) for path in paths])


def upload_verified_bucket_files(url: str, files: Mapping[str, Path]) -> dict[str, str]:
    """Upload local files below the bucket prefix *url* and return each one's Xet hash.

    Each file's Xet hash is computed from the local bytes. A bucket file that already has that
    size and hash is left alone. After the upload, every file's listed size and hash must match
    the local ones; an uploaded file that does not is deleted.

    Args:
        files: Local file for each path relative to *url*.

    Raises:
        TransferError: If a file is missing from the bucket or differs after the upload.
    """
    uri = parse_bucket_url(url)
    api = HfApi()
    local = dict(zip(files, hf_xet.hash_files([str(path) for path in files.values()]), strict=True))

    def differing() -> list[str]:
        listed = bucket_file_info(url, files)
        return [
            path
            for path, expected in local.items()
            if (file := listed.get(path)) is None or file.size != expected.file_size or file.xet_hash != expected.hash
        ]

    pending = differing()
    if pending:
        api.batch_bucket_files(uri.id, add=[(files[path], _bucket_key(uri, path)) for path in pending])
        failed = differing()
        if failed:
            delete_bucket_files(url, failed)
            raise TransferError(f"{len(failed)} uploaded file(s) differ at {url}: {', '.join(failed[:3])}")
    return {path: expected.hash for path, expected in local.items()}
