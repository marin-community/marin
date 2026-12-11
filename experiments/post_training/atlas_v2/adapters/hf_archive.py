# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Concrete Stage 2 UpstreamFetcher adapter reusing task_curation.pipeline downloads."""

import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.models import (
    IntegrityError,
    UpstreamHost,
    UpstreamPin,
    sha256_bytes,
)
from experiments.post_training.atlas_v2.stages.archive import RemoteFile
from experiments.post_training.task_curation.pipeline import download_verified

_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_DEFAULT_SKIP_FILENAMES: frozenset[str] = frozenset({".gitattributes", ".DS_Store"})

type FileDownloader = Callable[[str, str, str], bytes]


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


def _download_hf_file(repo_id: str, filename: str, revision: str, *, expected_sha256: str | None) -> bytes:
    """Download one HF dataset file, delegating verified streaming to task_curation.pipeline.download_verified."""
    if expected_sha256 is not None:
        url = hf_hub_url(repo_id=repo_id, filename=filename, revision=revision, repo_type="dataset")
        with tempfile.TemporaryDirectory() as tmp_dir:
            dest = Path(tmp_dir) / Path(filename).name
            download_verified(url, expected_sha256, StoragePath.parse(str(dest)))
            return dest.read_bytes()
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type="dataset",
    )
    return Path(local_path).read_bytes()


def _extract_lfs_sha256(lfs: HfLfsInfo | Mapping[str, object] | None) -> str | None:
    if lfs is None:
        return None
    if isinstance(lfs, Mapping):
        val = lfs.get("sha256")
        return str(val).lower() if val is not None else None
    return lfs.sha256.lower() if lfs.sha256 is not None else None


class HuggingFaceUpstreamFetcher:
    """Resolves a Hugging Face dataset ref to a 40-char commit SHA and fetches bounded file payloads.

    Intended for Iris worker execution or bounded smoke runs (via ``max_files`` / ``subpath``),
    never bulk Mac-to-S3 transfers.
    """

    def __init__(
        self,
        *,
        api: HfApiClient | None = None,
        downloader: FileDownloader | None = None,
        max_files: int | None = None,
        allowed_extensions: Sequence[str] | None = None,
    ) -> None:
        self._api: HfApiClient = api if api is not None else HfApi()
        self._downloader: FileDownloader | None = downloader
        self._max_files = max_files
        self._allowed_extensions = tuple(ext.lower() for ext in allowed_extensions) if allowed_extensions else None

    def resolve_and_list(self, upstream: UpstreamPin) -> tuple[str, list[RemoteFile]]:
        if upstream.host != UpstreamHost.HF:
            raise ValueError(f"HuggingFaceUpstreamFetcher requires UpstreamHost.HF, got {upstream.host.value!r}")

        revision = None if upstream.revision in ("", "unpinned") else upstream.revision
        info = self._api.dataset_info(repo_id=upstream.repo, revision=revision, files_metadata=True)
        resolved_sha = (info.sha or "").strip().lower()
        if not _SHA40_RE.match(resolved_sha):
            raise IntegrityError(
                f"Hugging Face dataset {upstream.repo!r}@{upstream.revision!r} did not resolve to a 40-char SHA: "
                f"{resolved_sha!r}"
            )

        subpath_prefix = upstream.subpath.strip("/") + "/" if upstream.subpath else None
        siblings = sorted(info.siblings or (), key=lambda s: s.rfilename)

        selected: list[HfRepoSibling] = []
        for sibling in siblings:
            rfilename = sibling.rfilename
            if Path(rfilename).name in _DEFAULT_SKIP_FILENAMES:
                continue
            if subpath_prefix is not None and not rfilename.startswith(subpath_prefix):
                continue
            if self._allowed_extensions is not None and not rfilename.lower().endswith(self._allowed_extensions):
                continue
            selected.append(sibling)
            if self._max_files is not None and len(selected) >= self._max_files:
                break

        files: list[RemoteFile] = []
        for sibling in selected:
            rfilename = sibling.rfilename
            relpath = rfilename[len(subpath_prefix) :] if subpath_prefix is not None else rfilename
            lfs_sha = _extract_lfs_sha256(sibling.lfs)
            if self._downloader is not None:
                data = self._downloader(upstream.repo, rfilename, resolved_sha)
            else:
                data = _download_hf_file(upstream.repo, rfilename, resolved_sha, expected_sha256=lfs_sha)

            expected_sha = lfs_sha or sha256_bytes(data)
            expected_size = sibling.size if sibling.size is not None else len(data)

            files.append(
                RemoteFile(
                    relpath=relpath,
                    data=data,
                    expected_sha256=expected_sha,
                    expected_bytes=expected_size,
                )
            )

        return resolved_sha, files
