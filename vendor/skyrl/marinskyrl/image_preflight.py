"""Local-backend image preflight: warm every rollout node's image cache before rollout dispatch.

The selection's local-backend tasks pin registry images (potentially multi-GiB, private). Without a
preflight, the first local task on each node pays the full pull inside its 600s start budget, and
the resulting timeout/retry storm is both a task-pool burn and a node-memory hazard (see #12489).

Design (one owner per node, barrier, fail-closed):

1. At plan time, ``launch_config`` derives the distinct registry images the selection's
   local-backend requirements pin and records them on the launch document.
2. At worker start, each rollout worker attempts a nonblocking exclusive ``flock`` on the
   digest-keyed cache lock. Exactly one winner per node becomes the pull owner. The owner pulls
   each image once with the same ``ImageCache`` the task path uses (digest-keyed on-disk
   publication, manifest verification, the wired registry authfile), under the lock.
3. Non-owners wait on the same lock (the owner holds it until the image is on disk or has failed:
   a failed owner releases the lock immediately and the next waiter takes over and retries the
   pull). Every waiter then verifies the image actually landed: a lock release without a verified
   image on disk is a job-failing error, not a fast path.
4. A pull that fails, or that makes no byte progress for ``stall_seconds``, fails the whole job
   immediately with the image and the owning node named in the error. Transient network errors
   are retried a bounded number of times; a slow link is never a failure, only a stalled one.
5. No rollout dispatch or rollout timer (startup/attempt/stall) starts before every node's
   workers pass this barrier: the pool's ``startup()`` awaits every worker actor's
   ``startup()``, which awaits the preflight, before the trainer begins batching.

Engine init overlaps the pull: the preflight runs inside rollout-worker ``startup()`` while the
trainer's inference engines stream their weights concurrently.
"""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from omegaconf import OmegaConf
from shellbox.backends.local.images import IMAGE_CACHE_HOME_SUBDIR, UNPACK_CACHE_SUBDIR, unpack_cached_rootfs
from shellbox.image import ImageCache, RegistryImage, image_source_key

PREFLIGHT_SETTINGS_KEY = "image_preflight"
PROGRESS_POLL_SECONDS = 5.0
DEFAULT_UMOCI = "umoci"
_PINNED_REFERENCE = re.compile(r".+@(sha256:[0-9a-f]{64})")


def preflight_cache_root() -> Path:
    """The local backend's image-cache root: the OS temp filesystem, where clones reflink.

    The default ``$HOME`` location sits on a pod's container writable layer,
    while clone targets land under ``TMPDIR``: a cache-to-clone copy crosses
    filesystems and ``cp --reflink=auto`` silently pays a full multi-GiB copy
    per machine start (#12489). Rooting the cache on the temp filesystem puts
    the digest trees and the clone bundles on one filesystem. This must agree
    with ``marinskyrl.task_machine_factories.local_image_cache_root``: the
    preflight warms exactly the cache the task factory clones from.
    """
    return Path(tempfile.gettempdir()) / IMAGE_CACHE_HOME_SUBDIR


@dataclass(frozen=True)
class PreflightSettings:
    """Tunable preflight behavior; defaults favor fail-closed over hang."""

    max_pull_attempts: int = 3
    stall_seconds: float = 300.0

    @classmethod
    def from_task_sessions(cls, task_sessions) -> "PreflightSettings | None":
        local = task_sessions.get("local")
        if local is None:
            return None
        document = local.get(PREFLIGHT_SETTINGS_KEY)
        if document is None:
            return None
        return cls(
            max_pull_attempts=int(document.get("max_pull_attempts", 3)),
            stall_seconds=float(document.get("stall_seconds", 300.0)),
        )


def resolve_umoci() -> Path:
    """The umoci executable local machines unpack with, or raise when absent.

    The preflight and the factories must agree on the same tool; the task path
    uses the factory default (``umoci`` on ``PATH``), so the preflight resolves
    the same way and fails at the barrier when it is missing.
    """
    found = shutil.which(DEFAULT_UMOCI)
    if found is None:
        raise RuntimeError(
            f"The local image preflight requires {DEFAULT_UMOCI} on PATH; install it on every rollout node"
        )
    return Path(found)


def present_image(source: str) -> str:
    """A loggable image name without the digest, for errors that name the image."""
    return source.split("@", 1)[0]


def node_id() -> str:
    """This process's Ray node id, or the hostname when Ray is absent or uninitialized."""
    try:
        import ray

        return ray.get_runtime_context().get_node_id()
    except (ImportError, RuntimeError):
        # Ray is not installed, or installed but not initialized in this process.
        return os.uname().nodename


def pinned_digest(source: str) -> str:
    """The ``sha256:...`` digest of a pinned reference, or raise for an unpinned one."""
    match = _PINNED_REFERENCE.fullmatch(source)
    if match is None:
        raise ValueError(
            f"The preflight only pulls digest-pinned images; {source!r} is not digest-pinned"
        )
    return match[1]


def cache_lock_path(cache_directory: Path, source: str) -> Path:
    """The cross-process pull lock for one image, named by a hash of its cache key."""
    key = image_source_key(RegistryImage(reference=source))
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return cache_directory / f"preflight-{digest}.lock"


def image_cache(cache_directory: Path, authfile: Path | None) -> ImageCache:
    """The same digest-keyed, on-disk cache task starts use, without the in-process memo."""
    return ImageCache(cache_directory, authfile=authfile)


def bytes_on_disk(directory: Path) -> int:
    """Total file bytes under ``directory``, for pull progress; unreadable entries count zero."""
    total = 0
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
            elif entry.is_dir(follow_symlinks=False):
                total += bytes_on_disk(Path(entry.path))
        except OSError:
            continue
    return total


def _open_lock(lock_path: Path):
    return open(lock_path, "a+b")


def _try_lock(handle) -> bool:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as error:
        if error.errno != errno.EWOULDBLOCK:
            raise
        return False


def _await_lock(handle) -> None:
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


async def pull_image_with_liveness(
    source: str,
    cache: ImageCache,
    stall_seconds: float,
    max_attempts: int,
):
    """Pull once with progress-based liveness, returning the prepared image; fail closed on stalls.

    The pull is the blocking ``ImageCache.prepare`` (skopeo under the digest-keyed on-disk
    cache), run off-thread. Liveness watches the cache directory's byte growth: a slow link is
    never a failure while a link making no byte progress for ``stall_seconds`` is. The poll loop
    never cancels a healthy pull — it stops only on completion or a detected stall.
    """
    reference = RegistryImage(reference=source)
    for attempt in range(1, max_attempts + 1):
        pull_task = asyncio.create_task(asyncio.to_thread(cache.prepare, reference))
        last_bytes = bytes_on_disk(cache.directory)
        last_change = asyncio.get_running_loop().time()
        while True:
            done, _ = await asyncio.wait({pull_task}, timeout=PROGRESS_POLL_SECONDS)
            if done:
                break
            current = bytes_on_disk(cache.directory)
            now = asyncio.get_running_loop().time()
            if current > last_bytes:
                last_bytes, last_change = current, now
            elif now - last_change >= stall_seconds:
                pull_task.cancel()  # The thread keeps running, but the job is failing now.
                raise RuntimeError(
                    f"image pull made no byte progress for {stall_seconds:g}s "
                    f"(stalled at {last_bytes} bytes)"
                )
        try:
            return await pull_task
        except Exception as error:
            if attempt == max_attempts:
                raise RuntimeError(
                    f"preflight pull failed for {source} after {max_attempts} attempts: {error}"
                ) from error
            logger.warning(
                "preflight pull attempt {}/{} for {} failed: {}",
                attempt,
                max_attempts,
                present_image(source),
                error,
            )


async def preflight_images(
    images: list[str],
    cache_directory: Path,
    authfile: Path | None,
    settings: PreflightSettings,
) -> None:
    """Warm the node cache for ``images``, one owner per node, fail-closed.

    Exactly one caller per node acquires the exclusive lock and pulls; every other caller
    blocks on the same lock. ``ImageCache.prepare`` fast-paths a digest-pinned cached image
    (manifest verification only, no network), so a waiter that acquires the lock after a
    successful owner verifies and returns immediately, while a waiter that acquires it after a
    failed owner performs the pull itself. An owner failure therefore surfaces in every
    waiter on that node as its own pull failure. Raises on the first failed or stalled pull:
    the job must fail before any rollout timer starts, not after.

    All blocking file lock operations run off-thread: an owner-in-waiting must not block its
    worker's event loop for the (possibly tens of minutes) duration of another process's pull.
    """
    if not images:
        return
    node = node_id()
    logger.info(
        "image preflight: {} image(s) to warm on node {} into {}",
        len(images),
        node,
        cache_directory,
    )
    cache = image_cache(cache_directory, authfile)
    umoci = resolve_umoci()
    for source in images:
        pinned_digest(source)  # Fail at the barrier, not mid-pull, on an unpinned reference.
        lock_path = cache_lock_path(cache_directory, source)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = await asyncio.to_thread(_open_lock, lock_path)
        try:
            if not await asyncio.to_thread(_try_lock, handle):
                logger.info(
                    "image preflight: node {} waiting on the owner of {}",
                    node,
                    present_image(source),
                )
                await asyncio.to_thread(_await_lock, handle)
            logger.info(
                "image preflight: node {} pulling or verifying {}",
                node,
                present_image(source),
            )
            started = asyncio.get_running_loop().time()
            prepared = await pull_image_with_liveness(
                source, cache, settings.stall_seconds, settings.max_pull_attempts
            )
            logger.info(
                "image preflight: warmed {} on node {} in {:.1f}s",
                present_image(source),
                node,
                asyncio.get_running_loop().time() - started,
            )
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
        unpacked = await asyncio.to_thread(unpack_cached_rootfs, prepared, cache_directory / UNPACK_CACHE_SUBDIR, umoci)
        logger.info(
            "image preflight: unpacked {} on node {} at {}",
            present_image(source),
            node,
            unpacked.root,
        )


def preflight_authfile(task_sessions) -> Path | None:
    """The registry authfile the local factory would use, or None when no credential is set."""
    local = task_sessions.get("local")
    if local is None:
        return None
    token_env = local.get("registry_pull_token_env")
    if token_env is None:
        return None
    token = os.environ.get(str(token_env))
    if not token:
        raise ValueError(f"Missing credential environment variable: {token_env}")
    from marinskyrl.task_machine_factories import registry_authfile

    return registry_authfile(token)


def registry_images(config) -> list[str]:
    """The plan-derived local-backend image set recorded on a launch or worker config."""
    local = OmegaConf.select(config, "environment.task_sessions.local")
    if local is None:
        return []
    raw = OmegaConf.select(local, "registry_images", default=None)
    if raw is None:
        return []
    return [str(image) for image in raw]


async def preflight_from_config_async(task_sessions, images: list[str]) -> None:
    """Run the preflight for a worker's task sessions; a no-op with no images or local backend.

    ``task_sessions`` is the worker's resolved config; ``images`` is the plan-derived image set.
    """
    settings = PreflightSettings.from_task_sessions(task_sessions)
    if settings is None or not images:
        return
    await preflight_images(
        images,
        preflight_cache_root(),
        preflight_authfile(task_sessions),
        settings,
    )
