# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""JAX compilation cache and node-local GPU autotune cache setup."""

import enum
import logging
import os
from itertools import pairwise

from finestore.fileset import (
    FileSetFetchDeadlineError,
    FileSetFetchLimitError,
    FileSetFetchLimits,
    FineStoreDirectory,
    fetch_file_set,
)
from rigging.filesystem.cluster_config import marin_prefix, marin_temp_bucket
from rigging.filesystem.storage_path import prefix_join
from rigging.provenance import LAUNCH_PROVENANCE_ENV
from rigging.timing import Duration, Timestamp

from iris.cluster.client.job_info import get_job_info
from iris.cluster.runtime.env import SCRATCH_CACHE_PATH
from iris.env_resources import TaskResources
from iris.jax.multigpu import IRIS_MULTIGPU_PROCESS_COUNT_ENV, IRIS_MULTIGPU_PROCESS_INDEX_ENV

logger = logging.getLogger(__name__)

_COMPILATION_CACHE_SUBDIR = "compilation-cache"
_XLA_AUTOTUNE_CACHE_SUBDIR = "xla/per-fusion-autotune"
_XLA_AUTOTUNE_CACHE_DIR_FLAG = "--xla_gpu_per_fusion_autotune_cache_dir"
_XLA_AUTOTUNE_LEVEL_FLAG = "--xla_gpu_autotune_level"
_XLA_FLAGS_ENV = "XLA_FLAGS"
# Object-store home for daily FineStore file sets shared across builds. XLA's
# per-fusion filename hashes its device/HLO/version key.
_XLA_AUTOTUNE_REMOTE_PREFIX = "xla-per-fusion-autotune"
_XLA_AUTOTUNE_CACHE_TTL_DAYS = 14
_XLA_AUTOTUNE_FETCH_LIMITS = FileSetFetchLimits(max_files=500_000, max_bytes=2 * 1024**3, timeout=300)
_XLA_AUTOTUNE_DAY_ROLLOVER_GRACE = Duration.from_minutes(15)


class _AutotuneCacheRole(enum.StrEnum):
    UPLOADER = "uploader"
    FETCHER = "fetcher"
    NONE = "none"


def _autotune_cache_day(now: Timestamp) -> str:
    return now.add_ms(-_XLA_AUTOTUNE_DAY_ROLLOVER_GRACE.to_ms()).as_formatted_date()[:10]


def _xla_flag_value(flags: str, name: str) -> str | None:
    """Return the last value, or ``None`` if absent; a bare flag has an empty value."""
    normalized = _normalize_xla_flags(flags)
    value = None
    for start, end in _xla_flag_words(normalized):
        token = normalized[start:end]
        if token.startswith(f"{name}="):
            value = token.partition("=")[2]
        elif token == name:
            value = ""
    return value


def _xla_flag_words(flags: str) -> list[tuple[int, int]]:
    """Locate whitespace-delimited XLA flags without splitting quoted values."""
    words = []
    start = None
    quote = None
    index = 0
    while index < len(flags):
        char = flags[index]
        if start is None:
            if char.isspace():
                index += 1
                continue
            start = index
        if char == "\\" and quote is not None and index + 1 < len(flags):
            index += 2
            continue
        if char in "\"'":
            if quote == char:
                quote = None
            elif quote is None:
                quote = char
        elif char.isspace() and quote is None:
            words.append((start, index))
            start = None
        index += 1
    if start is not None:
        words.append((start, len(flags)))
    return words


def _normalize_xla_flags(flags: str) -> str:
    """Normalize only Iris's autotune flags, leaving other XLA flag text intact."""
    words = _xla_flag_words(flags)
    replacements = []
    for (start, end), (next_start, next_end) in pairwise(words):
        token = flags[start:end]
        next_token = flags[next_start:next_end]
        if (
            token in (_XLA_AUTOTUNE_CACHE_DIR_FLAG, _XLA_AUTOTUNE_LEVEL_FLAG)
            and not next_token.startswith("--")
            and '"' not in next_token
            and "'" not in next_token
        ):
            replacements.append((end, next_start))
    if not replacements:
        return flags
    result = []
    position = 0
    for end, next_start in replacements:
        result.extend((flags[position:end], "="))
        position = next_start
    result.append(flags[position:])
    return "".join(result)


def configure_jax_compilation_cache() -> None:
    """Place JAX's compilation cache on object storage and XLA's autotune cache on the node.

    The JAX cache defaults to a subdirectory of the active Marin prefix, unless
    ``JAX_COMPILATION_CACHE_DIR`` or ``jax.config`` already names one. It has to
    be somewhere every process can read: JAX writes it only from process 0, so a
    node-local copy would leave every other node cold.

    A remote JAX cache additionally disables JAX's XLA sub-cache derivation,
    which would otherwise hand XLA's C++ filesystem layer a URL it cannot open,
    and redirects XLA's per-fusion autotune cache to node-local disk instead.
    """
    if raw_xla_flags := os.environ.get(_XLA_FLAGS_ENV):
        os.environ[_XLA_FLAGS_ENV] = _normalize_xla_flags(raw_xla_flags)

    import jax  # noqa: PLC0415  # optional dep: jax (iris does not depend on jax)

    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR") or jax.config.jax_compilation_cache_dir
    if not cache_dir:
        cache_dir = prefix_join(marin_prefix(), _COMPILATION_CACHE_SUBDIR)
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache_dir
        jax.config.update("jax_compilation_cache_dir", cache_dir)
    logger.info("JAX compilation cache: %s", cache_dir)

    if "://" not in cache_dir:
        return

    if "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES" not in os.environ:
        jax.config.update("jax_persistent_cache_enable_xla_caches", "none")
    _enable_xla_autotune_cache()


def _enable_xla_autotune_cache() -> None:
    """Point XLA's per-fusion autotune cache at the node-local mount and mirror it remotely.

    Goes through ``XLA_FLAGS`` because JAX derives this path from the compilation
    cache dir, which is remote. The flag is on ``xla_flags_to_exclude_from_cache_key``,
    so it stays out of the compilation cache key. XLA opens the directory from C++
    through ``tsl::Env``, which cannot read an object store, so the live directory
    is always node-local and FineStore publishes its files as transaction batches.

    GPU only: a TPU or CPU jaxlib aborts on an unknown ``--xla_gpu`` flag.

    The mount arrives with the worker, and VM-cluster workers restart on their own
    daily schedule. For up to a day after a rollout a task can land on a worker
    whose mount is absent or unwritable; skip the cache there.
    """
    if TaskResources.from_environment().gpu_count == 0:
        return

    if not os.path.isdir(SCRATCH_CACHE_PATH):
        logger.info("XLA autotune cache disabled: %s is not mounted", SCRATCH_CACHE_PATH)
        return

    xla_flags = os.environ.get(_XLA_FLAGS_ENV, "")
    if _xla_flag_value(xla_flags, _XLA_AUTOTUNE_CACHE_DIR_FLAG) is not None:
        return

    # A multigpu task runs one Python process per GPU on the same node-local mount. XLA moves
    # temporary entries into the cache as it autotunes, so concurrent writers in one directory can
    # race and leave another process with NOT_FOUND for its temporary file. Isolate the writers;
    # repeating autotuning per process is cheaper than losing the distributed job.
    autotune_dir = f"{SCRATCH_CACHE_PATH}/{_XLA_AUTOTUNE_CACHE_SUBDIR}"
    launched = bool(os.environ.get(LAUNCH_PROVENANCE_ENV))
    cache_day = _autotune_cache_day(Timestamp.now()) if launched else None
    if cache_day:
        # Each day is one top-level node cache entry, reclaimable after it
        # becomes inactive; unlike a build hash, it does not duplicate entries
        # for each build sharing the same XLA cache keys.
        autotune_dir = f"{SCRATCH_CACHE_PATH}/{_XLA_AUTOTUNE_REMOTE_PREFIX}-{cache_day}"
    process_index = os.environ.get(IRIS_MULTIGPU_PROCESS_INDEX_ENV)
    if process_index is not None:
        autotune_dir = f"{autotune_dir}/process-{process_index}"
    try:
        os.makedirs(autotune_dir, exist_ok=True)
    except OSError as exc:
        logger.info("XLA autotune cache disabled: cannot create %s: %s", autotune_dir, exc)
        return

    os.environ[_XLA_FLAGS_ENV] = f"{xla_flags} {_XLA_AUTOTUNE_CACHE_DIR_FLAG}={autotune_dir}".strip()
    logger.info("XLA per-fusion autotune cache: %s", autotune_dir)

    # One process per task populates its node-local mount before distributed init's
    # barrier; only global process 0 uploads additions shared by all equivalent ranks.
    # Off a real launch the published provenance is absent and the cache stays local.
    if launched:
        role = _autotune_cache_role()
        autotune_level = _xla_flag_value(xla_flags, _XLA_AUTOTUNE_LEVEL_FLAG)
        # XLA looks up cached configs before choosing a fallback when tuning is disabled.
        try:
            if role is _AutotuneCacheRole.UPLOADER and autotune_level != "0":
                sync_file_set_cache(_XLA_AUTOTUNE_REMOTE_PREFIX, autotune_dir, cache_day)
            elif role is not _AutotuneCacheRole.NONE:
                fetch_file_set_cache(_XLA_AUTOTUNE_REMOTE_PREFIX, autotune_dir, cache_day)
        except (FileSetFetchLimitError, FileSetFetchDeadlineError) as exc:
            logger.warning("XLA autotune snapshot skipped after reaching its fetch budget: %s", exc)


def _file_set_cache_root(prefix: str, cache_day: str | None) -> str | None:
    if not cache_day:
        return None
    return prefix_join(marin_temp_bucket(_XLA_AUTOTUNE_CACHE_TTL_DAYS, prefix), cache_day)


def sync_file_set_cache(prefix: str, local: str, cache_day: str | None) -> FineStoreDirectory | None:
    """Start a file-set synchronizer when a worker cache day is available."""
    root = _file_set_cache_root(prefix, cache_day)
    if root is None:
        return None
    return FineStoreDirectory(root, local, fetch_limits=_XLA_AUTOTUNE_FETCH_LIMITS)


def fetch_file_set_cache(prefix: str, local: str, cache_day: str | None) -> None:
    """Fetch the worker day's committed file set without starting an uploader."""
    root = _file_set_cache_root(prefix, cache_day)
    if root is not None:
        fetch_file_set(root, local, limits=_XLA_AUTOTUNE_FETCH_LIMITS)


def _autotune_cache_role() -> _AutotuneCacheRole:
    """Select one cache fetcher per task and one uploader for the whole job."""
    job_info = get_job_info()
    raw_process_index = os.environ.get(IRIS_MULTIGPU_PROCESS_INDEX_ENV)
    if raw_process_index is None:
        if job_info is None or job_info.task_index == 0:
            return _AutotuneCacheRole.UPLOADER
        return _AutotuneCacheRole.FETCHER

    process_index = int(raw_process_index)
    if process_index == 0:
        return _AutotuneCacheRole.UPLOADER

    process_count = int(os.environ[IRIS_MULTIGPU_PROCESS_COUNT_ENV])
    num_tasks = job_info.num_tasks if job_info is not None else 1
    processes_per_task = process_count // num_tasks
    if process_index % processes_per_task == 0:
        return _AutotuneCacheRole.FETCHER
    return _AutotuneCacheRole.NONE
