# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a pinned Node distribution and npm package into one bundle for a task machine.

Harbor's installed agents fetch their own runtime inside the task machine, which needs the image's shell,
package manager and network. A seed-task image instead carries the task's own environment, and many carry no
Node at all. This module builds one tarball per pinned pair on the runner and uploads it: the bundle's ``bin``
holds Node and the package's own command, and its ``node_modules`` is the layout an npm prefix uses, so the
machine needs neither Node nor a package manager nor network for the agent.

The bundle is built for the runner's platform, which every ClusterTask machine shares: Linux x86_64 with
glibc. A task image with only musl cannot run it.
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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rolloutengine.agents.environment import MachineEnvironment

BUNDLE_FILENAME = "agent-bundle.tar.gz"
REMOTE_FILENAME = "/tmp/agent-bundle.tar.gz"
BUNDLE_DIRNAME = "bundle"
BUILD_TIMEOUT_SECONDS = 600
_NODE_DIRNAME = "node"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_bundles: dict[str, Path] = {}
_bundle_loaders: dict[str, Callable[[], Path]] = {}
_bundle_lock = threading.Lock()


@dataclass(frozen=True)
class NodeBundle:
    """A pinned Node distribution and npm package that provides one version of an agent command."""

    node_url: str
    node_sha256: str
    package: str
    version: str

    def __post_init__(self) -> None:
        if not self.node_url.startswith(("https://", "http://")):
            raise ValueError("The bundle's Node distribution requires an http(s) URL")
        if not _SHA256.fullmatch(self.node_sha256):
            raise ValueError("The bundle's Node distribution requires a pinned sha256")
        if not self.package:
            raise ValueError("The bundle requires an npm package")
        if not self.version:
            raise ValueError("The bundle requires the version it provides")

    @property
    def key(self) -> str:
        """The identity of the bundle this pin builds, across runners."""
        return hashlib.sha256(
            "\0".join((self.node_url, self.node_sha256, self.package, self.version)).encode()
        ).hexdigest()[:24]


def bin_directory(directory: str) -> str:
    """The directory of an installed bundle that holds its Node and its agent command."""
    return f"{directory}/bin"


def register_bundle_loader(bundle: NodeBundle, loader: Callable[[], Path]) -> None:
    """Register a loader for a prebuilt bundle on a runner without public package access."""
    with _bundle_lock:
        _bundle_loaders[bundle.key] = loader


def bundle_tarball(bundle: NodeBundle) -> Path:
    """The cached tarball of ``bundle``, built on this host on first use.

    The tarball holds one top-level ``bundle`` directory whose ``bin`` holds Node, npm and the package's
    command, so the task machine needs no Node of its own.
    """
    with _bundle_lock:
        if (cached := _bundles.get(bundle.key)) is not None and cached.is_file():
            return cached
        loader = _bundle_loaders.get(bundle.key)
        path = loader() if loader is not None else _build(bundle)
        _bundles[bundle.key] = path
        return path


def _build(bundle: NodeBundle) -> Path:
    root = Path(tempfile.mkdtemp(prefix=f"marin-agent-{bundle.key}-"))
    node_archive = root / "node.tar.xz"
    _download(bundle.node_url, bundle.node_sha256, node_archive)
    extracted = root / _NODE_DIRNAME
    with tarfile.open(node_archive, "r:xz") as archive:
        if any(member.name.startswith("/") or ".." in Path(member.name).parts for member in archive.getmembers()):
            raise ValueError("The bundle's Node distribution escapes its extraction directory")
        archive.extractall(extracted, filter="data")
    # The distribution wraps its tree in one directory named after the release.
    (node,) = [path for path in extracted.iterdir() if path.is_dir()]
    prefix = root / BUNDLE_DIRNAME
    prefix.mkdir()
    environment = {**os.environ, "PATH": f"{node / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"}
    subprocess.run(
        [str(node / "bin" / "npm"), "install", "--global", "--prefix", str(prefix), bundle.package],
        check=True,
        env=environment,
        timeout=BUILD_TIMEOUT_SECONDS,
    )
    # A launcher that is a Node script needs the runtime npm just installed against, and an npm prefix keeps
    # its modules under ``lib``, so expose the layout an agent's module path names.
    shutil.copy2(node / "bin" / "node", prefix / "bin" / "node")
    (prefix / "node_modules").symlink_to("lib/node_modules")
    tarball = root / BUNDLE_FILENAME
    with tarfile.open(tarball, "w:gz") as archive:
        archive.add(prefix, arcname=BUNDLE_DIRNAME)
    return tarball


def _download(url: str, sha256: str, destination: Path) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=BUILD_TIMEOUT_SECONDS) as response, destination.open("wb") as target:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            target.write(chunk)
    if digest.hexdigest() != sha256:
        destination.unlink(missing_ok=True)
        raise ValueError(f"The bundle's Node distribution hash differs: {digest.hexdigest()}")


async def install_bundle(bundle: NodeBundle, environment: MachineEnvironment, directory: str) -> str:
    """Upload and extract ``bundle`` into ``directory``, and return the directory with its commands."""
    tarball = await asyncio.to_thread(bundle_tarball, bundle)
    await environment.upload_file(tarball, REMOTE_FILENAME)
    await environment.exec(
        f"mkdir -p {directory} && "
        f"tar -xzf {REMOTE_FILENAME} -C {directory} --strip-components=1 && "
        f"rm -f {REMOTE_FILENAME} && chmod -R a+rX {directory}",
        user="root",
    )
    return bin_directory(directory)
