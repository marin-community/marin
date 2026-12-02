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

from shellbox.image import (
    OCI_TAG,
    ImageArchitecture,
    PreparedImage,
    check_image_architecture,
    prepared_image_config,
    source_description,
)
from shellbox.machine import UnsupportedMachineSpec

CACHE_METADATA_FILE = "defaults.json"


@dataclass(frozen=True)
class PreparedLocalImage:
    """One caller-owned unpacked image and its OCI process defaults."""

    root: Path
    environment: dict[str, str]
    workdir: str
    entrypoint: tuple[str, ...]
    arguments: tuple[str, ...]
    user: str | None


@dataclass(frozen=True)
class LocalImageMetadata:
    environment: dict[str, str]
    workdir: str
    entrypoint: list[str]
    arguments: list[str]
    user: str | None


def prepare_local_image(
    image: PreparedImage, directory: Path, *, umoci: Path, architecture: ImageArchitecture
) -> PreparedLocalImage:
    """Unpack a pinned image into a new private bundle using rootless umoci.

    The caller owns the entire bundle directory, including cleanup after failure.
    Image resolution and builds belong to trusted host preparation, before this
    step; no container daemon or image fetching runs in the guest.

    Bubblewrap runs the image's programs natively, so ``architecture`` must be the host's;
    an image of any other architecture raises ``ImageArchitectureMismatch`` before unpacking.
    """
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    config = prepared_image_config(image)
    check_image_architecture(config, architecture, source_description(image.source))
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
        user=process.get("User") or None,
    )


def require_native_image_cache(cache: Path) -> None:
    """Reject an image cache on OverlayFS before any guest can mount its lowers."""
    filesystem = subprocess.check_output(
        ["findmnt", "--noheadings", "--output", "FSTYPE", "--target", str(cache)], text=True
    ).strip()
    if filesystem == "overlay":
        # A nested OverlayFS lower can retain the quota loop after guest exit,
        # even when all visible namespaces and descriptors have been released.
        raise UnsupportedMachineSpec(
            "LOCAL disk quotas require an image_cache outside OverlayFS; use a native worker filesystem"
        )


def cached_local_image(
    image: PreparedImage, cache: Path, *, umoci: Path, architecture: ImageArchitecture
) -> PreparedLocalImage:
    """Return the cached lower layer, unpacking a pinned image on a cache miss."""
    cache.mkdir(parents=True, exist_ok=True)
    require_native_image_cache(cache)
    name = image.manifest_digest.replace(":", "-")
    directory = cache / name
    with (cache / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not directory.exists():
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                prepared = prepare_local_image(
                    image, Path(staging) / "bundle", umoci=umoci, architecture=architecture
                )
                metadata = LocalImageMetadata(
                    environment=prepared.environment,
                    workdir=prepared.workdir,
                    entrypoint=list(prepared.entrypoint),
                    arguments=list(prepared.arguments),
                    user=prepared.user,
                )
                (Path(staging) / CACHE_METADATA_FILE).write_text(json.dumps(asdict(metadata)))
                # Move the complete unpack atomically; guests never bind this
                # path writable and never receive a host descriptor to it.
                os.rename(staging, directory)
        metadata = LocalImageMetadata(**json.loads((directory / CACHE_METADATA_FILE).read_text()))
    return PreparedLocalImage(
        root=directory / "bundle/rootfs",
        environment=metadata.environment,
        workdir=metadata.workdir,
        entrypoint=tuple(metadata.entrypoint),
        arguments=tuple(metadata.arguments),
        user=metadata.user,
    )
