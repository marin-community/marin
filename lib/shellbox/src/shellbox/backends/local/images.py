# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare private writable OCI root filesystems before local guest execution."""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from shellbox.image import OCI_TAG, PreparedImage, prepared_image_config, validate_image_platform
from shellbox.machine import MachineStartupRefused, UnsupportedMachineSpec

ROOT_IMAGE_USERS = ("0", "0:0", "root", "root:root")


@dataclass(frozen=True)
class PreparedLocalImage:
    """One caller-owned unpacked image and its OCI process defaults."""

    root: Path
    environment: dict[str, str]
    workdir: str
    entrypoint: tuple[str, ...]
    arguments: tuple[str, ...]
    account: tuple[int, int] | None = None
    """The image's own ``uid``/``gid``, or ``None`` when the image runs as root."""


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
    root = directory / "rootfs"
    account, home = resolve_image_account(process.get("User"), root)
    if home is not None:
        environment.setdefault("HOME", home)
    return PreparedLocalImage(
        root=root,
        environment=environment,
        workdir=workdir,
        entrypoint=tuple(process.get("Entrypoint") or ()),
        arguments=tuple(process.get("Cmd") or ()),
        account=account,
    )


def resolve_image_account(user: str | None, root: Path) -> tuple[tuple[int, int] | None, str | None]:
    """The image's ``uid``/``gid`` and home directory, resolved against its own ``/etc/passwd``.

    Returns ``(None, None)`` for an image that runs as root or names no user. A user or group the image
    does not define raises ``UnsupportedMachineSpec``, because the guest cannot become it.
    """
    if user is None or user.strip() in ("", *ROOT_IMAGE_USERS):
        return None, None
    name, _, group = user.strip().partition(":")
    accounts = _image_passwd(root)
    if name.isdigit():
        entry = accounts.get(int(name))
        uid, gid, home = (int(name), int(name), None) if entry is None else (entry.uid, entry.gid, entry.home)
    else:
        entry = next((value for value in accounts.values() if value.name == name), None)
        if entry is None:
            raise UnsupportedMachineSpec(
                f"Prepared local image names USER {name!r}, which its /etc/passwd does not define"
            )
        uid, gid, home = entry.uid, entry.gid, entry.home
    if group:
        gid = _image_group(root, group)
    return (uid, gid), home


class _Account(NamedTuple):
    """One ``/etc/passwd`` record: numeric ids, home directory and login name."""

    uid: int
    gid: int
    home: str | None
    name: str


def _image_passwd(root: Path) -> dict[int, _Account]:
    """The image's accounts by uid. A malformed record is a broken image, not a missing user."""
    accounts: dict[int, _Account] = {}
    path = root / "etc/passwd"
    if not path.exists():
        return accounts
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split(":")
        if len(fields) < 6:
            continue
        accounts[int(fields[2])] = _Account(int(fields[2]), int(fields[3]), fields[5] or None, fields[0])
    return accounts


def _image_group(root: Path, name: str) -> int:
    if name.isdigit():
        return int(name)
    path = root / "etc/group"
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            fields = line.split(":")
            if len(fields) >= 3 and fields[0] == name:
                try:
                    return int(fields[2])
                except ValueError:
                    break
    raise UnsupportedMachineSpec(f"Prepared local image names GROUP {name!r}, which its /etc/group does not define")
