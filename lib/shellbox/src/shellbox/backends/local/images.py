# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare private writable OCI root filesystems before local guest execution.

An image's unpacked rootfs is node-level shared state: ``unpack_cached_rootfs``
writes one tree per distinct manifest digest into a cache directory, with a
per-digest file lock so exactly one process unpacks and the rest verify. The
cached tree is read-only by contract; a machine's writable view of it is a copy
owned by that machine.
"""

import fcntl
import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from shellbox.image import OCI_TAG, PreparedImage, prepared_image_config, validate_image_platform
from shellbox.machine import MachineStartupRefused, UnsupportedMachineSpec

logger = logging.getLogger(__name__)

ROOT_IMAGE_USERS = ("0", "0:0", "root", "root:root")

IMAGE_CACHE_HOME_SUBDIR = ".cache/shellbox/images"
UNPACK_CACHE_SUBDIR = "rootfs-cache"
UNPACK_LOCK_PREFIX = "unpack-"
"""Digest-keyed unpack lock files, one per distinct image, beside the cached rootfs trees."""
UNPACK_TREE_PREFIX = "rootfs-"
"""Cached unpacked rootfs trees, one directory per distinct manifest digest."""


@dataclass(frozen=True)
class OCIImageDefaults:
    """A prepared image's verified OCI process defaults, which need no unpacked tree."""

    environment: dict[str, str]
    workdir: str
    entrypoint: tuple[str, ...]
    arguments: tuple[str, ...]


@dataclass(frozen=True)
class PreparedLocalImage:
    """One image's unpacked rootfs and its OCI process defaults."""

    root: Path
    environment: dict[str, str]
    workdir: str
    entrypoint: tuple[str, ...]
    arguments: tuple[str, ...]


def image_process_defaults(image: PreparedImage) -> OCIImageDefaults:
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
    return OCIImageDefaults(
        environment=environment,
        workdir=workdir,
        entrypoint=tuple(process.get("Entrypoint") or ()),
        arguments=tuple(process.get("Cmd") or ()),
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
        raise MachineStartupRefused(
            f"OCI image preparation requires umoci ({umoci}); install it on the host "
            "or pass LocalMachineFactory(umoci=Path(...))"
        ) from error
    return _verified_unpacked_root(directory, image.manifest_digest)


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
        root = None
        if tree.exists():
            try:
                root = _verified_unpacked_root(tree, image.manifest_digest)
            except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError):
                # A killed owner can leave a partial tree it never verified: the
                # lock holder that finds it wipes it and unpacks again, so one
                # hard death never poisons the digest for every later start. A
                # failed removal propagates here, where the tree is the subject.
                shutil.rmtree(tree)
        if root is None:
            try:
                root = _unpack(image, tree, umoci)
            except BaseException:
                # Removing the failed unpack must not mask its error. A removal that
                # fails leaves a tree the next lock holder's verification wipes.
                try:
                    shutil.rmtree(tree)
                except OSError as cleanup_error:
                    logger.warning("Could not remove the failed unpack at %s: %s", tree, cleanup_error)
                raise
        return PreparedLocalImage(
            root=root,
            environment=defaults.environment,
            workdir=defaults.workdir,
            entrypoint=defaults.entrypoint,
            arguments=defaults.arguments,
        )
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def copy_rootfs(source: Path, target: Path) -> Path:
    """Copy a cached read-only rootfs into a private writable ``target`` the caller owns.

    ``shutil.copytree`` writes each hard-linked path as its own file, so a guest write
    through one name would not appear through the other, and it cannot create the FIFOs
    an image may carry. GNU ``cp -a`` reproduces hard-link groups, permissions, ownership
    and special files.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", "--", str(source), str(target)], check=True, capture_output=True, text=True)
    return target
