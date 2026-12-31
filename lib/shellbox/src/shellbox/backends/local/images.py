# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare private writable OCI root filesystems before local guest execution."""

import fcntl
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from shellbox.image import OCI_TAG, PreparedImage, prepared_image_config, validate_image_platform
from shellbox.machine import MachineStartupRefused, UnsupportedMachineSpec

ROOT_IMAGE_USERS = ("0", "0:0", "root", "root:root")
CACHE_METADATA_FILE = "defaults.json"


@dataclass(frozen=True)
class PreparedLocalImage:
    """One caller-owned unpacked image and its OCI process defaults."""

    root: Path
    environment: dict[str, str]
    workdir: str
    entrypoint: tuple[str, ...]
    arguments: tuple[str, ...]


def prepare_local_image(image: PreparedImage, directory: Path, *, umoci: Path) -> PreparedLocalImage:
    """Unpack a pinned image into a new private bundle using rootless umoci.

    The caller owns the entire bundle directory, including cleanup after failure.
    Image resolution and builds belong to trusted host preparation, before this
    step; no container daemon or image fetching runs in the guest.
    """
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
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
    metadata = json.loads((directory / "umoci.json").read_text())
    unpacked_digest = metadata["from_descriptor_path"]["descriptor_walk"][-1]["digest"]
    if unpacked_digest != image.manifest_digest:
        raise ValueError("Unpacked image differs from its pinned manifest")
    return PreparedLocalImage(
        root=directory / "rootfs",
        environment=environment,
        workdir=workdir,
        entrypoint=tuple(process.get("Entrypoint") or ()),
        arguments=tuple(process.get("Cmd") or ()),
    )


@dataclass(frozen=True)
class LocalImageDefaults:
    """The OCI process defaults of one cached read-only image."""

    environment: dict[str, str]
    workdir: str
    entrypoint: list[str]
    arguments: list[str]


def cached_local_image(image: PreparedImage, cache: Path, *, umoci: Path) -> PreparedLocalImage:
    """Return one shared read-only unpacked lower for a pinned image, unpacking on a miss.

    A quota-mode guest overlays this directory read-only, so concurrent sandboxes
    reuse one unpack and each charges only its own copy-up and writes.
    """
    cache.mkdir(parents=True, exist_ok=True)
    name = image.manifest_digest.replace(":", "-")
    directory = cache / name
    with (cache / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not directory.exists():
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                prepared = prepare_local_image(image, Path(staging) / "bundle", umoci=umoci)
                defaults = LocalImageDefaults(
                    environment=prepared.environment,
                    workdir=prepared.workdir,
                    entrypoint=list(prepared.entrypoint),
                    arguments=list(prepared.arguments),
                )
                (Path(staging) / CACHE_METADATA_FILE).write_text(json.dumps(asdict(defaults)))
                # Move the complete unpack atomically; guests never bind this
                # path writable and never receive a host descriptor to it.
                os.rename(staging, directory)
        defaults = LocalImageDefaults(**json.loads((directory / CACHE_METADATA_FILE).read_text()))
    return PreparedLocalImage(
        root=directory / "bundle/rootfs",
        environment=defaults.environment,
        workdir=defaults.workdir,
        entrypoint=tuple(defaults.entrypoint),
        arguments=tuple(defaults.arguments),
    )
