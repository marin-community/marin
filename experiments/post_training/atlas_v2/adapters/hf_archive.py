# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve pinned Hugging Face dataset files for streaming into the raw archive."""

import fnmatch
import re
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path
from typing import BinaryIO, Protocol

from huggingface_hub import HfApi, HfFileSystem

from experiments.post_training.atlas_v2.models import (
    IntegrityError,
    UpstreamHost,
    UpstreamPin,
)
from experiments.post_training.atlas_v2.stages.archive import RemoteFile

_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_DEFAULT_SKIP_FILENAMES: frozenset[str] = frozenset({".gitattributes", ".DS_Store"})

type FileOpener = Callable[[str, str, str], AbstractContextManager[BinaryIO]]


class HfLfsInfo(Protocol):
    """Minimal LFS metadata protocol matching huggingface_hub BlobLfsInfo."""

    @property
    def sha256(self) -> str | None: ...


class HfRepoSibling(Protocol):
    """Minimal repo sibling protocol matching huggingface_hub RepoSibling."""

    @property
    def rfilename(self) -> str: ...

    @property
    def size(self) -> int | None: ...

    @property
    def lfs(self) -> HfLfsInfo | Mapping[str, object] | None: ...


class HfDatasetInfo(Protocol):
    """Minimal dataset info protocol matching huggingface_hub DatasetInfo."""

    @property
    def sha(self) -> str | None: ...

    @property
    def siblings(self) -> Sequence[HfRepoSibling] | None: ...


class HfApiClient(Protocol):
    """Minimal Hugging Face Hub client surface needed by Stage 2 archive."""

    def dataset_info(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        files_metadata: bool = True,
    ) -> HfDatasetInfo: ...


def _open_hf_file(repo_id: str, filename: str, revision: str) -> AbstractContextManager[BinaryIO]:
    return HfFileSystem().open(f"datasets/{repo_id}/{filename}", "rb", revision=revision, block_size=0)


def _open_url_file(url: str) -> AbstractContextManager[BinaryIO]:
    return urllib.request.urlopen(url, timeout=120)


def _extract_lfs_sha256(lfs: HfLfsInfo | Mapping[str, object] | None) -> str | None:
    if lfs is None:
        return None
    if isinstance(lfs, Mapping):
        val = lfs.get("sha256")
        return str(val).lower() if val is not None else None
    return lfs.sha256.lower() if lfs.sha256 is not None else None


class HuggingFaceUpstreamFetcher:
    """Resolve a dataset revision and defer opening files until the archive copies them."""

    def __init__(
        self,
        *,
        api: HfApiClient | None = None,
        file_opener: FileOpener = _open_hf_file,
        max_files: int | None = None,
        allowed_extensions: Sequence[str] | None = None,
    ) -> None:
        self._api: HfApiClient = api if api is not None else HfApi()
        self._file_opener = file_opener
        self._max_files = max_files
        self._allowed_extensions = tuple(ext.lower() for ext in allowed_extensions) if allowed_extensions else None

    def resolve_and_list(
        self, upstream: UpstreamPin, *, files: Sequence[str] | None = None
    ) -> tuple[str, list[RemoteFile]]:
        if upstream.host == UpstreamHost.URL:
            url = upstream.repo
            relpath = upstream.subpath or Path(urllib.parse.urlparse(url).path).name or "source.bin"
            raw_rev = (upstream.revision or "").strip().lower()
            expected_sha256 = raw_rev if re.fullmatch(r"[0-9a-f]{64}", raw_rev) else None
            resolved_sha = raw_rev[:40]
            if not _SHA40_RE.match(resolved_sha):
                raise IntegrityError(
                    f"URL upstream {url!r}@{upstream.revision!r} did not provide a valid SHA revision"
                )
            return resolved_sha, [
                RemoteFile(
                    relpath=relpath,
                    open=partial(_open_url_file, url),
                    expected_sha256=expected_sha256,
                )
            ]
        if upstream.host != UpstreamHost.HF:
            raise ValueError(f"HuggingFaceUpstreamFetcher requires UpstreamHost.HF or URL, got {upstream.host.value!r}")

        revision = None if upstream.revision in ("", "unpinned") else upstream.revision
        info = self._api.dataset_info(repo_id=upstream.repo, revision=revision, files_metadata=True)
        resolved_sha = (info.sha or "").strip().lower()
        if not _SHA40_RE.match(resolved_sha):
            raise IntegrityError(
                f"Hugging Face dataset {upstream.repo!r}@{upstream.revision!r} did not resolve to a 40-char SHA: "
                f"{resolved_sha!r}"
            )

        declared_patterns = tuple(p.strip().lstrip("/") for p in files or () if p and p.strip())
        subpath_prefix = None if declared_patterns else (upstream.subpath.strip("/") + "/" if upstream.subpath else None)
        siblings = sorted(info.siblings or (), key=lambda s: s.rfilename)

        selected: list[HfRepoSibling] = []
        for sibling in siblings:
            rfilename = sibling.rfilename
            if Path(rfilename).name in _DEFAULT_SKIP_FILENAMES:
                continue
            if declared_patterns:
                if not any(rfilename == pat or fnmatch.fnmatch(rfilename, pat) for pat in declared_patterns):
                    continue
            elif subpath_prefix is not None and not rfilename.startswith(subpath_prefix):
                continue
            if self._allowed_extensions is not None and not rfilename.lower().endswith(self._allowed_extensions):
                continue
            selected.append(sibling)
            if self._max_files is not None and len(selected) > self._max_files:
                raise IntegrityError(f"Hugging Face dataset {upstream.repo!r} exceeds the {self._max_files} file limit")

        remote_files: list[RemoteFile] = []
        for sibling in selected:
            rfilename = sibling.rfilename
            relpath = rfilename[len(subpath_prefix) :] if subpath_prefix is not None else rfilename
            remote_files.append(
                RemoteFile(
                    relpath=relpath,
                    open=partial(self._file_opener, upstream.repo, rfilename, resolved_sha),
                    expected_sha256=_extract_lfs_sha256(sibling.lfs),
                    expected_bytes=sibling.size,
                )
            )

        return resolved_sha, remote_files
