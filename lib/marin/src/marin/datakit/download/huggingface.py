#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""
A script to download a HuggingFace dataset and upload it to a specified fsspec path,
using HfFileSystem for direct streaming of data transfer.
"""

import hashlib
import logging
import os
import random
import socket
import time
from dataclasses import dataclass, field

import huggingface_hub
from fray.types import ResourceConfig
from huggingface_hub.errors import HfHubHTTPError
from packaging.version import Version
from rigging.filesystem.atomic import atomic_rename
from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging
from rigging.secrets import get_secret
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from marin.execution.step_spec import StepSpec
from marin.utilities.provenance import write_provenance_json

logger = logging.getLogger(__name__)

HF_PROTOCOL_PREFIX = "hf://"
HF_BUCKET_PATH_PREFIX = "buckets/"
HF_DATASET_REPO_TYPE_PREFIX = "datasets"

# HF returns 401 when no credentials are sent and 403 when the caller's token
# lacks access (e.g. gated dataset, accept-license required). Neither is fixed
# by retrying — fail fast so the worker surfaces an actionable error instead of
# stalling for hours behind exponential backoff.
_HF_AUTH_ERROR_STATUSES = frozenset({401, 403})


def _hf_auth_error(exc: BaseException, file_path: str) -> str | None:
    """Return an actionable error message if `exc` is an unrecoverable HF auth failure, else None."""
    if not isinstance(exc, HfHubHTTPError) or exc.response is None:
        return None
    status_code = exc.response.status_code
    if status_code not in _HF_AUTH_ERROR_STATUSES:
        return None
    if get_secret("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        hint = (
            "An HF credential is available but lacks access — confirm the token's account has accepted "
            "the dataset license and has read access."
        )
    else:
        hint = (
            "No HF credential is available in the worker's secret files or environment. `huggingface-cli login` only "
            "writes ~/.cache/huggingface/token, which iris does not forward to workers; "
            "Submit HF_TOKEN through the parent job's secrets map so Fray/Zephyr workers inherit it, "
            "or supply it explicitly in the worker environment."
        )
    return f"HuggingFace returned HTTP {status_code} for {file_path} (gated/auth-required). {hint}"


@dataclass(frozen=True)
class DownloadConfig:
    # fmt: off

    # HuggingFace Dataset Parameters
    hf_dataset_id: str                                      # HF Dataset to Download (as `$ORG/$DATASET` on HF Hub)

    revision: str  # (Short) Commit Hash (from HF Dataset Repo; 7 characters)
    hf_urls_glob: list[str] = field(default_factory=list)
    # List of Glob Patterns to Match Files in HF Dataset, If empty we get all the files in a hf repo

    gcs_output_path: str = ""
    """
    Path to store raw data in persistent storage (e.g. gs://$BUCKET/...).
    This works with any fsspec-compatible path, but for backwards compatibility, we call it gcs_output_path.
    """

    append_sha_to_path: bool = False
    """If true, write outputs under ``gcs_output_path/<revision>`` instead of directly under ``gcs_output_path``."""

    # Job Control Parameters, used only for non-gated dataset transfers done via STS
    wait_for_completion: bool = True                        # if True, will block until job completes

    # fmt: on
    hf_repo_type_prefix: str = (
        HF_DATASET_REPO_TYPE_PREFIX  # The repo_type_prefix is datasets/ for datasets,
        # spaces/ for spaces, and models do not need a prefix in the URL.
    )

    zephyr_max_parallelism: int = 8
    """Maximum parallelism of the Zephyr download job"""

    worker_resources: ResourceConfig | None = None
    """Optional Zephyr worker resource pinning for the download workers."""

    read_timeout_seconds: float = 120.0
    """Socket read timeout while streaming each HF file. Timeout failures trigger retries."""

    progress_log_interval_seconds: float = 60.0
    """Log a heartbeat for each in-flight shard every N seconds while bytes are flowing."""

    read_chunk_size_mib: int = 8
    """Chunk size for each streaming read from HF."""

    source_url_override: str | None = None
    """Optional fsspec URL to read from instead of HuggingFace. Bypasses HF-specific
    listing and revision handling; mainly intended for hermetic tests."""

    worker_resources: ResourceConfig | None = None
    """Per-worker resources for the Zephyr download workers. None falls back to
    ZephyrContext defaults (1 CPU / 1 GB RAM). Bump for large parquet shards or
    when HF streaming buffers spike memory."""

    expected_source_xet_fingerprint: str | None = None
    """Expected SHA-256 fingerprint of the selected files' paths, sizes, and Xet
    hashes. Use this to pin mutable Hugging Face bucket contents."""


def _strip_hf_protocol(path: str) -> str:
    return path.removeprefix(HF_PROTOCOL_PREFIX).lstrip("/")


def _resolve_hf_source_path(cfg: DownloadConfig) -> str:
    source_path = (
        os.path.join(cfg.hf_repo_type_prefix, cfg.hf_dataset_id) if cfg.hf_repo_type_prefix else cfg.hf_dataset_id
    )
    return _strip_hf_protocol(source_path)


def _assert_bucket_support_available(source_path: str) -> None:
    if not source_path.startswith(HF_BUCKET_PATH_PREFIX):
        return

    if Version(huggingface_hub.__version__) < Version("1.6.0"):
        raise RuntimeError(
            f"Bucket paths require huggingface_hub>=1.6.0, found {huggingface_hub.__version__}. "
            "Upgrade the runtime environment to a buckets-capable huggingface_hub version."
        )


def _relative_path_in_source(file_path: str, source_path: str) -> str:
    normalized_file = _strip_hf_protocol(file_path)
    normalized_source = _strip_hf_protocol(source_path).rstrip("/")

    source_prefix = f"{normalized_source}/"
    if normalized_file.startswith(source_prefix):
        return normalized_file.removeprefix(source_prefix)

    source_parts = [segment for segment in normalized_source.split("/") if segment]
    file_parts = [segment for segment in normalized_file.split("/") if segment]

    if len(file_parts) >= len(source_parts):
        matches_source = True
        for source_segment, file_segment in zip(source_parts, file_parts, strict=False):
            if source_segment == file_segment:
                continue
            if file_segment.split("@", 1)[0] == source_segment:
                continue
            matches_source = False
            break

        if matches_source:
            return "/".join(file_parts[len(source_parts) :])

    # Backwards-compatible fallback for historical dataset path layout.
    return normalized_file.split("/", 3)[-1]


def _source_xet_fingerprint(source_path: str, file_info: dict[str, dict]) -> str:
    """Fingerprint an HF source tree from relative paths, sizes, and Xet hashes."""
    entries: list[str] = []
    for file_path, info in file_info.items():
        relative_path = _relative_path_in_source(file_path, source_path)
        size = info.get("size")
        xet_hash = info.get("xet_hash")
        if size is None or not xet_hash:
            raise ValueError(f"Cannot fingerprint {file_path}: Hugging Face did not return size and Xet hash metadata")
        entries.append(f"{relative_path}\t{size}\t{xet_hash}")
    return hashlib.sha256("\n".join(sorted(entries)).encode()).hexdigest()


def ensure_fsspec_path_writable(output_path: str) -> None:
    """Check if the fsspec path is writable by trying to create and delete a temporary file."""
    try:
        StoragePath(output_path).mkdirs()
        test_path = prefix_join(output_path, "test_write_access")
        StoragePath(test_path).write_text("test")
        StoragePath(test_path).rm()
    except Exception as e:
        raise ValueError(f"No write access to fsspec path: {output_path} ({e})") from e


@dataclass(frozen=True)
class FileDownloadTask:
    """One source file to stream into the download output tree."""

    source_url: str
    """Fully-qualified fsspec URL of the source file (``hf://…`` in production)."""

    destination_path: str
    """Target path on the destination filesystem."""

    expected_size: int | None = None
    """Source size in bytes. When set, a size mismatch fails the download."""

    read_timeout_seconds: float = 120.0
    progress_log_interval_seconds: float = 60.0
    read_chunk_size_mib: int = 8


def stream_file_to_fsspec(task: FileDownloadTask) -> dict:
    """Reuse a complete destination or stream one file using an atomic write.

    Existing files are reused when their size matches the pinned source listing.
    New transfers write to a temp file before renaming on success.
    """
    file_path = task.source_url
    fsspec_file_path = task.destination_path
    progress_log_interval_seconds = task.progress_log_interval_seconds

    chunk_size = max(1, int(task.read_chunk_size_mib)) * 1024 * 1024
    max_retries = 20
    # 15 minutes max sleep
    max_sleep = 15 * 60
    # Minimum base wait time to avoid too-fast retries
    min_base_wait = 5

    # Retry when there is an error, such as hf rate limit
    last_exception = None
    for attempt in range(max_retries):
        try:
            if task.expected_size is not None:
                destination_fs, destination = url_to_fs(fsspec_file_path)
                try:
                    destination_info = destination_fs.info(destination)
                except FileNotFoundError:
                    pass
                else:
                    if (
                        destination_info.get("type") != "directory"
                        and destination_info.get("size") == task.expected_size
                    ):
                        logger.info("Reusing %s (%s bytes)", fsspec_file_path, task.expected_size)
                        return {"file_path": file_path, "status": "skipped", "size": task.expected_size}

            StoragePath(os.path.dirname(fsspec_file_path)).mkdirs()
            bytes_written = 0
            with atomic_rename(fsspec_file_path) as temp_path:
                previous_socket_timeout = socket.getdefaulttimeout()
                socket.setdefaulttimeout(task.read_timeout_seconds)
                try:
                    with (
                        open_url(file_path, "rb", block_size=chunk_size) as src_file,
                        open_url(temp_path, "wb") as dest_file,
                    ):
                        start_time = time.monotonic()
                        next_progress_log = start_time + progress_log_interval_seconds
                        while True:
                            try:
                                chunk = src_file.read(chunk_size)
                            except TimeoutError as timeout_error:
                                raise TimeoutError(
                                    f"Timed out reading from {file_path} after "
                                    f"{task.read_timeout_seconds:.1f}s with {bytes_written} bytes written"
                                ) from timeout_error
                            if not chunk:
                                break
                            dest_file.write(chunk)
                            bytes_written += len(chunk)
                            now = time.monotonic()
                            if progress_log_interval_seconds > 0 and now >= next_progress_log:
                                elapsed = max(now - start_time, 1e-9)
                                speed_mib_s = (bytes_written / (1024**2)) / elapsed
                                logger.info(
                                    f"Streaming {file_path}: {bytes_written / (1024**2):.1f} MiB written "
                                    f"in {elapsed:.1f}s ({speed_mib_s:.2f} MiB/s)"
                                )
                                next_progress_log = now + progress_log_interval_seconds
                finally:
                    socket.setdefaulttimeout(previous_socket_timeout)

                # Validate file size BEFORE atomic_rename commits the file
                if task.expected_size is not None and bytes_written != task.expected_size:
                    raise ValueError(
                        f"Size mismatch for {file_path}: expected {task.expected_size} bytes, "
                        f"got {bytes_written} bytes"
                    )

            logger.info(f"Streamed {file_path} successfully to {fsspec_file_path} ({bytes_written} bytes)")
            return {"file_path": file_path, "status": "success", "size": bytes_written}
        except Exception as e:
            auth_error = _hf_auth_error(e, file_path)
            if auth_error:
                raise RuntimeError(auth_error) from e

            last_exception = e
            # Base wait: min 5s, then exponential: 5, 10, 20, 40, 80, 160, 320, 600 (capped)
            wait_base = max(min_base_wait, min_base_wait * (2**attempt))

            error_type = type(e).__name__
            error_msg = str(e)
            status_code = -1

            if isinstance(e, HfHubHTTPError):
                status_code = e.response.status_code
                TOO_MANY_REQUESTS = 429
                if status_code == TOO_MANY_REQUESTS:
                    # NOTE: RateLimit "api\|pages\|resolvers";r=[remaining];t=[seconds remaining until reset]
                    try:
                        rate_limit_wait = int(e.response.headers["RateLimit"].split(";")[-1].split("=")[-1])
                        wait_base = max(wait_base, rate_limit_wait + 10)  # Add buffer to rate limit wait
                    except Exception:
                        logger.warning("Failed to parse rate limit header, using default wait period")

            logger.warning(
                f"Attempt {attempt + 1}/{max_retries} failed for {file_path}: "
                f"{error_type} (status={status_code}): {error_msg}"
            )

            # Nothing follows the last attempt, so sleeping there would only stall the
            # worker for up to `max_sleep` before the failure surfaces.
            if attempt + 1 == max_retries:
                break

            jitter = random.uniform(0, min(wait_base * 0.25, 30))  # Up to 25% jitter, max 30s
            wait_time = min(wait_base + jitter, max_sleep)

            logger.info(f"Retrying {file_path} in {wait_time:.1f}s...")
            time.sleep(wait_time)

    raise RuntimeError(
        f"Failed to download {file_path} after {max_retries} attempts. "
        f"Last error: {type(last_exception).__name__}: {last_exception}"
    )


@dataclass(frozen=True)
class DownloadPlan:
    """Pinned file transfers and provenance to commit after completion."""

    tasks: tuple[FileDownloadTask, ...]
    output_path: str
    metrics_path: str
    provenance: dict


def plan_download(cfg: DownloadConfig) -> DownloadPlan:
    """List pinned source files and prepare their validated transfer tasks."""

    configure_logging(level=logging.INFO)

    # Set cfg.append_sha_to_path=True to mimic the older behavior of writing to gcs_output_path/<revision>.
    # Some historical datasets were written that way, so this flag keeps backwards compatibility when needed.

    # Ensure the output path is writable
    output_path = prefix_join(cfg.gcs_output_path, cfg.revision) if cfg.append_sha_to_path else cfg.gcs_output_path
    ensure_fsspec_path_writable(output_path)

    # Resolve source URL and filesystem. For production this is an hf:// URL backed
    # by HfFileSystem; tests can set source_url_override to a local/fsspec path.
    logger.info("Identifying files to download...")
    if cfg.source_url_override is not None:
        source_url = cfg.source_url_override
        list_kwargs: dict = {}
    else:
        hf_source_path = _resolve_hf_source_path(cfg)
        _assert_bucket_support_available(hf_source_path)
        source_url = f"hf://{hf_source_path}"
        list_kwargs = {"revision": cfg.revision}
    source_fs, source_root = url_to_fs(source_url)

    # `detail=True` carries the sizes (download validation) and Xet hashes (source
    # fingerprinting) in the listing itself, avoiding a per-file `info()` round
    # trip. Overlapping glob patterns collapse into one task per path.
    file_info: dict[str, dict] = {}
    if not cfg.hf_urls_glob:
        file_info.update(source_fs.find(source_root, detail=True, **list_kwargs))
    else:
        for url_glob in cfg.hf_urls_glob:
            pattern = os.path.join(source_root, url_glob)
            file_info.update(source_fs.glob(pattern, detail=True, **list_kwargs))
    files = sorted(file_info)

    if not files:
        raise ValueError(f"No files found for dataset `{cfg.hf_dataset_id}. Used glob patterns: {cfg.hf_urls_glob}")

    source_xet_fingerprint = None
    if cfg.expected_source_xet_fingerprint is not None:
        source_xet_fingerprint = _source_xet_fingerprint(source_root, file_info)
        if source_xet_fingerprint != cfg.expected_source_xet_fingerprint:
            raise ValueError(
                f"Hugging Face source changed: expected Xet fingerprint "
                f"{cfg.expected_source_xet_fingerprint}, got {source_xet_fingerprint}"
            )

    download_tasks = []

    for file in files:
        relative_file_path = _relative_path_in_source(file, source_root)
        if relative_file_path.startswith(".."):
            raise ValueError(f"Computed path escapes source root: source={source_root}, file={file}")
        # Fully-qualify the source URL so subprocess workers can open it via fsspec
        # without having to reconstruct HfFileSystem / revision state.
        worker_source_url = file if cfg.source_url_override is not None else f"hf://{file}"
        download_tasks.append(
            FileDownloadTask(
                source_url=worker_source_url,
                destination_path=prefix_join(output_path, relative_file_path),
                expected_size=file_info[file].get("size"),
                read_timeout_seconds=cfg.read_timeout_seconds,
                progress_log_interval_seconds=cfg.progress_log_interval_seconds,
                read_chunk_size_mib=cfg.read_chunk_size_mib,
            )
        )

    total_files = len(download_tasks)
    total_size_gb = sum(info["size"] for info in file_info.values() if info.get("size") is not None) / (1024**3)
    logger.info(f"Total number of files to process: {total_files} ({total_size_gb:.2f} GB)")

    return DownloadPlan(
        tuple(download_tasks),
        output_path,
        prefix_join(cfg.gcs_output_path, ".metrics/success-part-{shard:05d}-of-{total:05d}.jsonl"),
        {
            "dataset": cfg.hf_dataset_id,
            "version": cfg.revision,
            "links": files,
            **({"source_xet_fingerprint": source_xet_fingerprint} if source_xet_fingerprint is not None else {}),
        },
    )


def finish_download(plan: DownloadPlan) -> None:
    """Persist source provenance after all file transfers have completed."""
    write_provenance_json(plan.output_path, metadata=plan.provenance)
    logger.info("Completed download and wrote provenance JSON; check %s.", plan.output_path)


def download_hf(cfg: DownloadConfig) -> None:
    """Download selected files with a Zephyr worker pool.

    Reruns reuse destination files whose sizes match the source listing. Use a
    pinned source revision when reusing an output path across runs.

    Distributed Fray actors inherit HF_TOKEN from the parent job's secrets map.
    Hugging Face clients discover the token through HF_TOKEN_PATH or HF_TOKEN.
    """
    plan = plan_download(cfg)
    pipeline = Dataset.from_list(list(plan.tasks)).map(stream_file_to_fsspec).write_jsonl(plan.metrics_path)
    ctx_kwargs: dict = {"name": "download-hf", "max_workers": cfg.zephyr_max_parallelism}
    if cfg.worker_resources is not None:
        ctx_kwargs["resources"] = cfg.worker_resources
    with ZephyrContext(**ctx_kwargs) as context:
        context.execute(pipeline)
    finish_download(plan)


def download_hf_step(
    name: str,
    *,
    hf_dataset_id: str,
    revision: str,
    hf_urls_glob: list[str] | None = None,
    append_sha_to_path: bool = False,
    zephyr_max_parallelism: int = 8,
    deps: list[StepSpec] | None = None,
    override_output_path: str | None = None,
    worker_resources: ResourceConfig | None = None,
    hf_repo_type_prefix: str = HF_DATASET_REPO_TYPE_PREFIX,
    expected_source_xet_fingerprint: str | None = None,
) -> StepSpec:
    """Create a StepSpec that downloads a HuggingFace dataset.

    The raw download is preserved as-is in its original format and directory structure.

    Args:
        name: Step name (e.g. "raw/fineweb").
        hf_dataset_id: HuggingFace dataset identifier (e.g. "HuggingFaceFW/fineweb").
        revision: Commit hash from the HF dataset repo.
        hf_urls_glob: Glob patterns to select specific files. Empty means all files.
        append_sha_to_path: If True, write outputs under ``output_path/<revision>``.
        zephyr_max_parallelism: Maximum download parallelism.
        deps: Optional upstream dependencies.
        override_output_path: Override the computed output path entirely.
        hf_repo_type_prefix: Hugging Face source namespace. Use an empty string
            when ``hf_dataset_id`` is a ``buckets/...`` path.
        expected_source_xet_fingerprint: Expected fingerprint of the selected
            files' relative paths, sizes, and Xet hashes.

    Returns:
        A StepSpec whose output_path contains the raw downloaded files.
    """
    resolved_glob = hf_urls_glob or []

    def _run(output_path: str) -> None:
        download_hf(
            DownloadConfig(
                hf_dataset_id=hf_dataset_id,
                revision=revision,
                hf_urls_glob=resolved_glob,
                gcs_output_path=output_path,
                append_sha_to_path=append_sha_to_path,
                zephyr_max_parallelism=zephyr_max_parallelism,
                worker_resources=worker_resources,
                hf_repo_type_prefix=hf_repo_type_prefix,
                expected_source_xet_fingerprint=expected_source_xet_fingerprint,
            )
        )

    hash_attrs = {
        "hf_dataset_id": hf_dataset_id,
        "revision": revision,
        "hf_urls_glob": resolved_glob,
        "append_sha_to_path": append_sha_to_path,
    }
    if hf_repo_type_prefix != HF_DATASET_REPO_TYPE_PREFIX:
        hash_attrs["hf_repo_type_prefix"] = hf_repo_type_prefix
    if expected_source_xet_fingerprint is not None:
        hash_attrs["expected_source_xet_fingerprint"] = expected_source_xet_fingerprint

    return StepSpec(
        name=name,
        fn=_run,
        deps=deps or [],
        hash_attrs=hash_attrs,
        override_output_path=override_output_path,
    )
