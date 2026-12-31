# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Take the pinned toolchain out of the grader image ``datasets/lean/lean.Dockerfile`` builds.

``lean.Dockerfile`` installs elan, Mathlib at the commit the image pins, and the
checker, then records the ``lean`` binary and ``LEAN_PATH`` a compile needs. An
audit that compiles frozen references needs those two values and nothing else, so
it copies the image's toolchain out of its layers: the Mathlib cache hosts the
source install downloads from are not reachable from CoreWeave, and the image is.
"""

import json
import shutil
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

GRADER_IMAGE = (
    "ghcr.io/marin-community/rollout-images@sha256:f6a9282ebf0b853e36a2509cc338126a6a8f843e8101eab28c4169033ff9badb"
)
"""The Lean grader image the ``#155`` ProofNet rows run in, which carries ``/opt/lean`` and ``/opt/elan``."""

REGISTRY = "https://ghcr.io"
TOOLCHAIN_PATHS = ("opt/lean/", "opt/elan/")
"""What to keep from the image: the toolchain tree and the elan toolchains ``LEAN_PATH`` names."""
ACCEPT = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)
MATHLIB_COMMIT = "d13f23b723b8a846827a245b89c10fc7d3f11612"
"""The Mathlib revision ``lean.Dockerfile`` pins, recorded beside an audit's verdict."""

CANARY = "import Mathlib\ntheorem canary (n : Nat) : n + 0 = n := by simp\n"
CANARY_SECONDS = 600.0
"""A Mathlib import and a trivial proof: the smallest compile that proves the toolchain is whole."""


@dataclass(frozen=True)
class Toolchain:
    """The ``lean`` binary and ``LEAN_PATH`` a compile of a Mathlib file needs."""

    lean: Path
    lean_path: str

    def environment(self) -> dict[str, str]:
        return {"LEAN_PATH": self.lean_path, "PATH": f"{self.lean.parent}:/usr/bin:/bin"}

    def version(self) -> str:
        result = subprocess.run([str(self.lean), "--version"], capture_output=True, text=True, check=True)
        return result.stdout.strip()


def fetch(root: Path, image: str = GRADER_IMAGE) -> Toolchain:
    """Copy the toolchain out of ``image`` into ``root`` and prove it compiles Mathlib."""
    root.mkdir(parents=True, exist_ok=True)
    registry, _, digest = image.partition("@")
    repository = registry.split("/", 1)[1]
    token = _token(repository)
    manifest = _manifest(repository, digest, token)
    for layer in manifest["layers"]:
        _extract_layer(repository, layer["digest"], token, root)
    toolchain = _relocated(root, image)
    _canary(toolchain, root / "canary")
    return toolchain


def ensure(root: Path, image: str = GRADER_IMAGE) -> Toolchain:
    """The toolchain below ``root``, fetching it from the image first when it is not there yet."""
    toolchain = fetch(root, image) if not (root / "lean-bin").is_file() else require(root)
    record(root, toolchain)
    return toolchain


def require(root: Path) -> Toolchain:
    """The toolchain already fetched into ``root``."""
    if not (root / "lean-bin").is_file():
        raise ValueError(f"no toolchain below {root}")
    return Toolchain(Path((root / "lean-bin").read_text().strip()), (root / "lean-path").read_text().strip())


def record(root: Path, toolchain: Toolchain) -> None:
    """Write the two values a later step reads, as the grader image does."""
    (root / "lean-bin").write_text(f"{toolchain.lean}\n")
    (root / "lean-path").write_text(f"{toolchain.lean_path}\n")


def _relocated(root: Path, image: str) -> Toolchain:
    """The image's recorded paths, rewritten to the tree extracted below ``root``."""
    extracted = root / "opt"
    bin_file, path_file = extracted / "lean/lean-bin", extracted / "lean/lean-path"
    for source in (bin_file, path_file):
        if not source.is_file():
            raise ValueError(f"{image} carries no {source.relative_to(root)}")
    lean = Path(_rebase(bin_file.read_text().strip(), extracted))
    if not lean.is_file():
        raise ValueError(f"{image} names no lean binary at {lean}")
    return Toolchain(lean, _rebase(path_file.read_text().strip(), extracted))


def _rebase(paths: str, extracted: Path) -> str:
    """``paths`` with every ``/opt/`` root moved below ``extracted``: a path list or one path."""
    return paths.replace("/opt/", f"{extracted}/")


def _token(repository: str) -> str:
    """An anonymous pull token for ``repository``, as the registry's token endpoint grants one."""
    url = f"{REGISTRY}/token?{urllib.parse.urlencode({'scope': f'repository:{repository}:pull'})}"
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read())["token"]


def _manifest(repository: str, digest: str, token: str) -> dict:
    """The image manifest ``digest`` names, resolving a multi-platform index to its linux/amd64 image."""
    document = _get(f"{REGISTRY}/v2/{repository}/manifests/{digest}", token)
    if "manifests" in document:
        entry = next(
            manifest for manifest in document["manifests"] if manifest.get("platform", {}).get("architecture") == "amd64"
        )
        document = _get(f"{REGISTRY}/v2/{repository}/manifests/{entry['digest']}", token)
    if "layers" not in document:
        raise ValueError(f"the registry returned no layers for {repository}@{digest}")
    return document


def _get(url: str, token: str) -> dict:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def _extract_layer(repository: str, digest: str, token: str, root: Path) -> None:
    """Extract the toolchain members of one layer, leaving the rest of the image on the registry."""
    url = f"{REGISTRY}/v2/{repository}/blobs/{digest}"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with tempfile.NamedTemporaryFile(dir=root, suffix=".layer") as scratch:
        with urllib.request.urlopen(request, timeout=3600) as response:
            shutil.copyfileobj(response, scratch, length=1 << 24)
        scratch.flush()
        with tarfile.open(scratch.name) as layer:
            members = [member for member in layer.getmembers() if member.name.startswith(TOOLCHAIN_PATHS)]
            layer.extractall(root, members=members, filter="data")


def _canary(toolchain: Toolchain, directory: Path) -> None:
    """Fail the audit as a toolchain problem, not as a row defect, when a trivial Mathlib proof fails."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "Canary.lean").write_text(CANARY)
    result = subprocess.run(
        [str(toolchain.lean), "--threads=4", "-o", "Canary.olean", "Canary.lean"],
        cwd=directory,
        capture_output=True,
        text=True,
        env=toolchain.environment(),
        timeout=CANARY_SECONDS,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(f"the canary proof does not compile: {(result.stdout + result.stderr)[-2000:]}")
