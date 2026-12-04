# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare private writable OCI root filesystems before local guest execution.

An image's unpacked rootfs is node-level shared state: ``unpack_cached_rootfs``
writes one tree per distinct manifest digest into a cache directory, with a
per-digest file lock so exactly one process unpacks and the rest verify. The
cached tree is read-only by contract; a machine's writable view of it comes
from an overlay or a clone owned by that machine.
"""

import errno
import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from shellbox.image import OCI_TAG, PreparedImage, prepared_image_config

IMAGE_CACHE_HOME_SUBDIR = ".cache/shellbox/images"
UNPACK_CACHE_SUBDIR = "rootfs-cache"
BUNDLE_PARENT_SUBDIR = "bundles"
"""Image-machine clone roots, kept beside the cached rootfs trees so clones reflink.

A clone that starts on another filesystem cannot reflink and silently becomes a
full copy of the multi-GiB rootfs. The directory is used when a same-direction
probe passes; otherwise the OS temp root keeps the legacy location and a
reflink-requiring factory fails closed on that host.
"""
UNPACK_LOCK_PREFIX = "unpack-"
"""Digest-keyed unpack lock files, one per distinct image, beside the cached rootfs trees."""
UNPACK_TREE_PREFIX = "rootfs-"
"""Cached unpacked rootfs trees, one directory per distinct manifest digest."""


@dataclass(frozen=True)
class PreparedLocalImage:
    """One image's unpacked rootfs and its OCI process defaults."""

    root: Path
    environment: dict[str, str]
    workdir: str
    entrypoint: tuple[str, ...]
    arguments: tuple[str, ...]
    user: str | None
    root_marker: str | None = None
    """A guest path that exists in ``root``; bwrap mount-identity checks read it."""


def image_process_defaults(image: PreparedImage) -> PreparedLocalImage:
    """Read a prepared image's verified OCI process defaults without unpacking it.

    Raises the same errors as unpacking for an unusable image, so a bad image
    fails before any tree is written.
    """
    config = prepared_image_config(image)
    if config["os"] != "linux" or config["architecture"] != "amd64":
        raise ValueError("Only Linux amd64 images are supported")
    process = config.get("config") or {}
    environment = {}
    for entry in process.get("Env") or ():
        name, separator, value = entry.partition("=")
        if not separator or not name or "\0" in entry:
            raise ValueError("OCI environment entries must be NAME=value strings")
        environment[name] = value
    workdir = process.get("WorkingDir") or "/"
    if not PurePosixPath(workdir).is_absolute() or "\0" in workdir:
        raise ValueError("OCI working directory must be absolute")
    return PreparedLocalImage(
        root=Path(),
        environment=environment,
        workdir=workdir,
        entrypoint=tuple(process.get("Entrypoint") or ()),
        arguments=tuple(process.get("Cmd") or ()),
        user=process.get("User") or None,
    )


def _verified_unpacked_root(directory: Path, manifest_digest: str) -> Path:
    """The directory's unpacked root, or an error naming what is wrong with it."""
    metadata = directory / "umoci.json"
    if not metadata.is_file():
        raise FileNotFoundError(f"The cached unpack has no umoci.json: {directory}")
    unpacked_digest = json.loads(metadata.read_text())["from_descriptor_path"]["descriptor_walk"][-1]["digest"]
    if unpacked_digest != manifest_digest:
        raise ValueError(f"The cached unpack holds {unpacked_digest}, not {manifest_digest}")
    root = directory / "rootfs"
    if not root.is_dir():
        raise FileNotFoundError(f"The cached unpack has no rootfs: {directory}")
    return root


def _unpack(image: PreparedImage, directory: Path, umoci: Path) -> Path:
    """Unpack a pinned image into a new ``directory`` with rootless umoci and verify it."""
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    try:
        subprocess.run(
            [str(umoci), "unpack", "--rootless", "--image", f"{image.layout}:{OCI_TAG}", str(directory)],
            check=True,
            capture_output=True,
        )
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"OCI image preparation requires umoci ({umoci}); install it on the host "
            "or pass LocalMachineFactory(umoci=Path(...))"
        ) from error
    return _verified_unpacked_root(directory, image.manifest_digest)


def _root_marker(root: Path) -> str:
    """A guest path that exists in an unpacked rootfs, for mount-identity checks.

    Every usable OCI rootfs has ``/etc`` or ``/bin``; the first present one is
    a stable marker that the guest root is this image's tree (or its overlay),
    not the host root an unpivoted bwrap would still show.
    """
    for candidate in ("etc", "bin"):
        if (root / candidate).exists():
            return candidate
    raise ValueError(f"The unpacked image has no /etc or /bin: {root}")


def _try_lock(descriptor: int) -> bool:
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as error:
        if error.errno != errno.EWOULDBLOCK:
            raise
        return False


def unpack_cached_rootfs(image: PreparedImage, cache: Path, umoci: Path) -> PreparedLocalImage:
    """Return the node's unpacked rootfs for ``image``, unpacking once per digest.

    The cache directory holds one rootfs tree per manifest digest under
    ``rootfs-<digest>``, plus a per-digest lock file. Exactly one caller per
    node holds the lock while unpacking; every other caller blocks on it and
    then reuses the tree that landed. A released lock whose tree is missing —
    a failed owner removed its partial unpack — makes the new holder unpack
    itself, so one waiter retries the work rather than every start failing.
    A tree that exists but does not verify — a SIGKILLed owner left a partial
    unpack behind — is wiped and unpacked again by the lock holder that finds
    it. The lock is released before returning, so the cached tree is read-only
    shared state: callers must never write into it. A failed owner removes
    its partial tree before releasing the lock, so a waiter never verifies a
    half-written unpack.
    """
    cache.mkdir(parents=True, exist_ok=True)
    defaults = image_process_defaults(image)
    digest = image.manifest_digest.replace(":", "-")
    lock_path = cache / f"{UNPACK_LOCK_PREFIX}{digest}.lock"
    tree = cache / f"{UNPACK_TREE_PREFIX}{digest}"
    # The handle outlives this open: it holds the digest's flock until the
    # unpack is done, so it cannot be a with-block. Opened without O_CREAT
    # races: os.open with O_CREAT|O_APPEND is atomic and works for every caller.
    descriptor = os.open(lock_path, os.O_CREAT | os.O_APPEND | os.O_RDWR)
    try:
        if not _try_lock(descriptor):
            # Another process owns this digest's unpack. Wait for it to finish,
            # then reuse or rebuild what landed.
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        if tree.exists():
            try:
                root = _verified_unpacked_root(tree, image.manifest_digest)
            except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError):
                # A killed owner can leave a partial tree it never verified: the
                # lock holder that finds it wipes it and unpacks again, so one
                # hard death never poisons the digest for every later start.
                shutil.rmtree(tree, ignore_errors=True)
            else:
                return replace(defaults, root=root, root_marker=_root_marker(root))
        try:
            root = _unpack(image, tree, umoci)
        except BaseException:
            shutil.rmtree(tree, ignore_errors=True)
            raise
        return replace(defaults, root=root, root_marker=_root_marker(root))
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def image_bundle_parent(cache: Path) -> Path:
    """The parent directory image-machine clone roots are created under.

    A clone reflinks exactly when it shares the cached rootfs's filesystem and
    that filesystem supports reflinks; ``cp --reflink=auto`` otherwise silently
    pays a full multi-GiB copy per start. The cache's own tree is therefore the
    placement whenever the probe passes in that direction; the OS temp root
    keeps the legacy full-copy location when it cannot, and a factory that
    requires reflinks fails closed on that host instead.
    """
    if reflink_supported(cache, cache / BUNDLE_PARENT_SUBDIR):
        return cache / BUNDLE_PARENT_SUBDIR
    return Path(tempfile.gettempdir())


def reflink_supported(source: Path, target: Path) -> bool:
    """Whether a copy from the ``source`` directory to the ``target`` directory can reflink.

    The probe copies a single file with ``cp --reflink=always`` in the real
    source-to-target direction, because ``cp --reflink=auto`` silently falls
    back to a full copy when the two directories sit on filesystems that cannot
    share extents. Both directories are created when missing. The filenames are
    per-call unique: workers on one node probe concurrently, and a fixed name
    would have one worker's cleanup unlink another's probe mid-copy, failing
    the shared node for everyone.
    """
    source.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{uuid.uuid4().hex}"
    probe_source = source / f"reflink-probe-{token}"
    probe_target = target / f"reflink-probe-copy-{token}"
    probe_source.write_text("reflink probe")
    try:
        result = subprocess.run(
            ["cp", "--reflink=always", str(probe_source), str(probe_target)],
            capture_output=True,
            text=True,
        )
        return result.returncode == 0
    finally:
        probe_source.unlink(missing_ok=True)
        probe_target.unlink(missing_ok=True)


def require_rootfs_reflink(source: Path, target: Path) -> None:
    """Fail closed when a rootfs clone from the ``source`` tree to the ``target`` directory cannot reflink.

    ``cp -a --reflink=auto`` silently falls back to a full copy when the two ends
    sit on filesystems that cannot share extents, which turns every machine
    start into a multi-GiB write storm and defeats unpack-once. Production
    callers probe the real cache-to-target direction before rollout dispatch
    and reject the layout instead of paying it per start.
    """
    if not reflink_supported(source, target):
        raise RuntimeError(
            "The local image cache and its machine clone targets must share a filesystem that"
            f" supports reflinks: cloning {source} to {target} would be a full copy"
        )


def clone_rootfs(source: Path, target: Path) -> Path:
    """Clone a cached rootfs tree into a private writable ``target`` directory.

    Uses reflinks when the source and target share a filesystem that supports
    them. Otherwise it copies the tree.
    The caller owns and removes ``target``.
    """
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    subprocess.run(
        ["cp", "-a", "--reflink=auto", str(source), str(target)],
        check=True,
        capture_output=True,
        text=True,
    )
    return target
