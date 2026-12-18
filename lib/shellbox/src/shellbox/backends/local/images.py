# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare private writable OCI root filesystems before local guest execution.

An image's unpacked rootfs is node-level shared state: ``unpack_cached_rootfs``
writes one tree per distinct manifest digest into a cache directory, with a
per-digest file lock so exactly one process unpacks and the rest verify. The
cached tree is read-only by contract; a machine's writable view of it comes
from an overlay or a clone owned by that machine.
"""

import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path, PurePosixPath

from shellbox.image import OCI_TAG, PreparedImage, prepared_image_config, validate_image_platform
from shellbox.machine import MachineStartupRefused, UnsupportedMachineSpec

ROOT_IMAGE_USERS = ("0", "0:0", "root", "root:root")

IMAGE_CACHE_HOME_SUBDIR = ".cache/shellbox/images"
UNPACK_CACHE_SUBDIR = "rootfs-cache"
BUNDLE_PARENT_SUBDIR = "bundles"
"""Image-machine clone roots, kept beside the cached rootfs trees so clones reflink.

A clone that starts on another filesystem cannot reflink and silently becomes a
full copy of the multi-GiB rootfs. The directory is used when a same-direction
probe passes; otherwise the OS temp root keeps the legacy location and a
reflink-requiring factory fails closed on that host.
"""
REFLINK_ALWAYS = "--reflink=always"
"""A copy that fails rather than falling back, for the capability probe and a required clone."""
REFLINK_AUTO = "--reflink=auto"
"""A copy that reflinks when it can and falls back to a full copy otherwise."""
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
    root_marker: str | None = None
    """A guest path that exists in ``root``; bwrap mount-identity checks read it."""


def image_process_defaults(image: PreparedImage) -> PreparedLocalImage:
    """Read a prepared image's verified OCI process defaults without unpacking it.

    Validates the image's platform, user, environment and working directory, so an
    image this backend cannot run fails before any tree is written.
    """
    config = prepared_image_config(image)
    validate_image_platform(config)
    process = config.get("config") or {}
    if process.get("User") not in (None, "", *ROOT_IMAGE_USERS):
        raise UnsupportedMachineSpec("Prepared local images currently support only root USER")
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
    )


def _verified_unpacked_root(directory: Path, manifest_digest: str) -> tuple[Path, str | None]:
    """The directory's unpacked root and its mount marker, or an error naming what is wrong with it."""
    metadata = directory / "umoci.json"
    if not metadata.is_file():
        raise FileNotFoundError(f"The cached unpack has no umoci.json: {directory}")
    unpacked_digest = json.loads(metadata.read_text())["from_descriptor_path"]["descriptor_walk"][-1]["digest"]
    if unpacked_digest != manifest_digest:
        raise ValueError(f"The cached unpack holds {unpacked_digest}, not {manifest_digest}")
    root = directory / "rootfs"
    if not root.is_dir():
        raise FileNotFoundError(f"The cached unpack has no rootfs: {directory}")
    return root, _root_marker(root)


def _unpack(image: PreparedImage, directory: Path, umoci: Path) -> tuple[Path, str | None]:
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
        raise MachineStartupRefused(
            f"OCI image preparation requires umoci ({umoci}); install it on the host "
            "or pass LocalMachineFactory(umoci=Path(...))"
        ) from error
    return _verified_unpacked_root(directory, image.manifest_digest)


def _root_marker(root: Path) -> str | None:
    """A guest directory that identifies this root's mount, or None when the image has neither.

    ``/etc`` or ``/bin``, whichever is present; only an overlay machine needs it.
    """
    for candidate in ("etc", "bin"):
        if (root / candidate).exists():
            return candidate
    return None


def unpack_cached_rootfs(image: PreparedImage, cache: Path, umoci: Path) -> PreparedLocalImage:
    """Return the node's unpacked rootfs for ``image``, unpacking once per digest.

    Concurrent callers for one digest share a single unpack and get the same
    read-only tree, which callers must never write into. A tree whose metadata
    does not verify as this image is wiped and unpacked again by whichever caller
    holds the digest's lock next, so a killed owner's partial unpack never poisons
    the digest for every later start.
    """
    cache.mkdir(parents=True, exist_ok=True)
    defaults = image_process_defaults(image)
    digest = image.manifest_digest.replace(":", "-")
    lock_path = cache / f"{UNPACK_LOCK_PREFIX}{digest}.lock"
    tree = cache / f"{UNPACK_TREE_PREFIX}{digest}"
    # O_CREAT with O_APPEND is atomic, so concurrent first callers cannot race
    # on creating the lock file.
    descriptor = os.open(lock_path, os.O_CREAT | os.O_APPEND | os.O_RDWR)
    try:
        # One process unpacks this digest; concurrent callers wait here for it and
        # then reuse or rebuild what landed.
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if tree.exists():
            try:
                root, marker = _verified_unpacked_root(tree, image.manifest_digest)
            except (FileNotFoundError, ValueError, KeyError, IndexError, json.JSONDecodeError):
                # A killed owner can leave a partial tree it never verified: the
                # lock holder that finds it wipes it and unpacks again, so one
                # hard death never poisons the digest for every later start. A
                # failed removal propagates here, where the tree is the subject.
                shutil.rmtree(tree)
            else:
                return replace(defaults, root=root, root_marker=marker)
        try:
            root, marker = _unpack(image, tree, umoci)
        except BaseException:
            # Removing the failed unpack must not mask its error. A removal that
            # fails leaves a tree the next lock holder's verification wipes.
            shutil.rmtree(tree, ignore_errors=True)
            raise
        return replace(defaults, root=root, root_marker=marker)
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def image_bundle_parent(cache: Path) -> Path:
    """The parent directory image-machine clone roots are created under.

    Beside the cache when a cache-to-target copy can reflink, so a clone stays a
    metadata-only copy; the OS temp root otherwise.
    """
    if reflink_supported(cache, cache / BUNDLE_PARENT_SUBDIR):
        return cache / BUNDLE_PARENT_SUBDIR
    return Path(tempfile.gettempdir())


def reflink_supported(source: Path, target: Path) -> bool:
    """Whether a copy from the ``source`` directory to the ``target`` directory can reflink."""
    source.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{uuid.uuid4().hex}"
    probe_source = source / f"reflink-probe-{token}"
    probe_target = target / f"reflink-probe-copy-{token}"
    probe_source.write_text("reflink probe")
    try:
        result = subprocess.run(
            ["cp", REFLINK_ALWAYS, str(probe_source), str(probe_target)],
            capture_output=True,
            text=True,
        )
        return result.returncode == 0
    finally:
        probe_source.unlink(missing_ok=True)
        probe_target.unlink(missing_ok=True)


@cache
def _cp_reflinks() -> bool:
    """Whether this host's ``cp`` accepts ``--reflink``, which BSD ``cp`` does not."""
    with tempfile.TemporaryDirectory(prefix="shellbox-cp-probe-") as directory:
        source = Path(directory) / "source"
        target = Path(directory) / "target"
        source.write_text("reflink probe")
        result = subprocess.run(["cp", REFLINK_ALWAYS, str(source), str(target)], capture_output=True)
        return result.returncode == 0


def clone_rootfs(source: Path, target: Path, *, require_reflink: bool = False) -> Path:
    """Clone a cached rootfs tree into a private writable ``target`` directory.

    ``require_reflink`` copies with ``--reflink=always``, so a host that passed the
    probe but cannot reflink this tree fails instead of paying a full copy. A host
    whose ``cp`` has no reflink support, as on macOS, gets a full copy instead. The
    caller owns and removes ``target``.
    """
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if not require_reflink and not _cp_reflinks():
        shutil.copytree(source, target, symlinks=True)
        return target
    reflink = REFLINK_ALWAYS if require_reflink else REFLINK_AUTO
    subprocess.run(
        ["cp", "-a", reflink, str(source), str(target)],
        check=True,
        capture_output=True,
        text=True,
    )
    return target
