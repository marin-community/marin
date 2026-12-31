# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install a pinned Pi into a task image that does not provide one.

Harbor's installed agents fetch their own agent in setup, and so does this module: a task image
carries the task's environment, not Pi. A ``PiInstall`` pins a Node distribution and an npm package
by version and hash; the runner builds one bundle per pinned pair on the host and uploads it into the
task machine, where the bundle's ``bin`` provides Node and Pi, and its ``node_modules`` is the layout
the MCP extension path names.
"""

import asyncio
import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from rolloutengine.agents.environment import MachineEnvironment

INSTALLED_PI_DIR = "/opt/harbor-pi"
"""Where an installed Pi lives, with the ``bin`` and ``node_modules`` layout its configuration expects."""
BUNDLE_FILENAME = "pi-bundle.tar.gz"
BUNDLE_DIR = "bundle"
BUILD_TIMEOUT_SECONDS = 600
_NODE_EXTRACT_DIR = "node"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_bundles: dict[str, Path] = {}
_bundle_lock = threading.Lock()


@dataclass(frozen=True)
class PiInstall:
    """A pinned Node distribution and npm package that provides a specific Pi version."""

    node_url: str
    node_sha256: str
    package: str
    version: str

    def __post_init__(self) -> None:
        if not self.node_url.startswith(("https://", "http://")):
            raise ValueError("Pi's Node distribution requires an http(s) URL")
        if not _SHA256.fullmatch(self.node_sha256):
            raise ValueError("Pi's Node distribution requires a pinned sha256")
        if not self.package:
            raise ValueError("Pi's install requires an npm package")
        if not self.version:
            raise ValueError("Pi's install requires the version it provides")

    @property
    def bin_directory(self) -> str:
        """The directory in the task machine that holds the bundle's Node and Pi."""
        return f"{INSTALLED_PI_DIR}/bin"

    @property
    def key(self) -> str:
        """The identity of the bundle this install builds, across runners."""
        return hashlib.sha256(
            "\0".join((self.node_url, self.node_sha256, self.package, self.version)).encode()
        ).hexdigest()[:24]


def register_pi_bundle(install: PiInstall, path: Path, sha256: str) -> None:
    """Use a verified prebuilt bundle for this pin in the current process."""
    if not _SHA256.fullmatch(sha256):
        raise ValueError("A prebuilt Pi bundle requires a SHA-256 digest")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Prebuilt Pi bundle SHA-256 does not match its pin")
    with _bundle_lock:
        _bundles[install.key] = path


def bundle_tarball(install: PiInstall) -> Path:
    """The cached tarball of ``install``, built on this host on first use.

    The tarball holds one top-level ``bundle`` directory whose ``bin`` holds Node, npm and Pi, so the
    task machine needs no Node of its own.
    """
    with _bundle_lock:
        if (cached := _bundles.get(install.key)) is not None and cached.is_file():
            return cached
        path = _build(install)
        _bundles[install.key] = path
        return path


def _build(install: PiInstall) -> Path:
    root = Path(tempfile.mkdtemp(prefix=f"marin-pi-{install.key}-"))
    node_archive = root / "node.tar.xz"
    _download(install.node_url, install.node_sha256, node_archive)
    extracted = root / _NODE_EXTRACT_DIR
    with tarfile.open(node_archive, "r:xz") as archive:
        if any(member.name.startswith("/") or ".." in Path(member.name).parts for member in archive.getmembers()):
            raise ValueError("Pi's Node distribution escapes its extraction directory")
        archive.extractall(extracted, filter="data")
    # The distribution wraps its tree in one directory named after the release.
    (node,) = [path for path in extracted.iterdir() if path.is_dir()]
    prefix = root / BUNDLE_DIR
    prefix.mkdir()
    environment = {**os.environ, "PATH": f"{node / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"}
    subprocess.run(
        [str(node / "bin" / "npm"), "install", "--global", "--prefix", str(prefix), install.package],
        check=True,
        env=environment,
        timeout=BUILD_TIMEOUT_SECONDS,
    )
    # Pi's launcher is a Node script, so the bundle carries the Node runtime npm just installed for.
    shutil.copy2(node / "bin" / "node", prefix / "bin" / "node")
    (prefix / "node_modules").symlink_to("lib/node_modules")
    tarball = root / BUNDLE_FILENAME
    with tarfile.open(tarball, "w:gz") as archive:
        archive.add(prefix, arcname=BUNDLE_DIR)
    return tarball


def _download(url: str, sha256: str, destination: Path) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=BUILD_TIMEOUT_SECONDS) as response, destination.open("wb") as target:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            target.write(chunk)
    if digest.hexdigest() != sha256:
        destination.unlink(missing_ok=True)
        raise ValueError(f"Pi's Node distribution hash differs: {digest.hexdigest()}")


async def install_pi_bundle(install: PiInstall, environment: MachineEnvironment) -> str:
    """Upload and extract ``install`` into the task machine, and return the directory with its binaries."""
    tarball = await asyncio.to_thread(bundle_tarball, install)
    remote = f"/tmp/{BUNDLE_FILENAME}"
    await environment.upload_file(tarball, remote)
    await environment.exec(
        f"mkdir -p {INSTALLED_PI_DIR} && "
        f"tar -xzf {remote} -C {INSTALLED_PI_DIR} --strip-components=1 && "
        f"rm -f {remote} && chmod -R a+rX {INSTALLED_PI_DIR}",
        user="root",
    )
    return install.bin_directory
