# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harbor task packages staged as one archive per package, and read back as one row each.

A package archive holds the package's files at its root, as Harbor Hub archives do, so packages
from a Hugging Face repository, a repository archive and a Hub release share one reader.
"""

import hashlib
import logging
import os
import shutil
import subprocess
import tarfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, NamedTuple

from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import snapshot_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.inputs import ConversionContext

from experiments.post_training.task_curation.calibforge_fixtures import write_tar_gz
from experiments.post_training.task_curation.task_tars import open_task_tar

logger = logging.getLogger(__name__)

PACKAGE_ARCHIVES = "tasks/*.tar.gz"
TASK_CONFIG = "task.toml"
ARCHIVE_SUFFIX = ".tar.gz"
PACKAGE_ARCHIVE_REVISION = "1"
"""The format revision of ``package_archive``; bump it when the archive bytes for a package change."""
READ_BYTES = 1024 * 1024
GIT_FETCH_TIMEOUT = 1800.0
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def package_archive(directory: Path) -> bytes:
    """A reproducible gzipped tar of ``directory``: sorted entries with no owners, times or group bits.

    Package stores keep only the executable bit, so file modes become 0755 or 0644. Symlinks are
    rejected, as the importer rejects them.
    """

    def fill(archive: tarfile.TarFile) -> None:
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Harbor package {directory.name} has a symlink: {path.relative_to(directory)}")
            if not path.is_file():
                continue
            info = tarfile.TarInfo(path.relative_to(directory).as_posix())
            info.size = path.stat().st_size
            info.mode = 0o755 if path.stat().st_mode & 0o100 else 0o644
            with path.open("rb") as content:
                archive.addfile(info, content)

    return write_tar_gz(fill)


def git_checkout_repository(repo: str, revision: str, directory: Path) -> bool:
    """Fetch one pinned commit of a dataset repository with git, without any LFS content.

    Hugging Face serves an arbitrary commit to a shallow fetch, so a repository of thousands of small
    files arrives in one pack instead of one resolve request per file, which a resolver rate limit can
    refuse. Small files are ordinary git blobs; an LFS-tracked file stays a pointer, so the caller
    validates the tree before it archives packages from it.
    """
    steps = (
        ("git", "init", "-q", str(directory)),
        ("git", "-C", str(directory), "remote", "add", "origin", f"https://huggingface.co/datasets/{repo}"),
        ("git", "-C", str(directory), "fetch", "--depth", "1", "origin", revision),
        ("git", "-C", str(directory), "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"),
    )
    for step in steps:
        try:
            completed = subprocess.run(
                step,
                capture_output=True,
                timeout=GIT_FETCH_TIMEOUT,
                env={
                    "GIT_TERMINAL_PROMPT": "0",
                    "HOME": os.environ.get("HOME", "/tmp"),
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                },
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            logger.warning("git %s of %s@%s failed: %s", " ".join(step), repo, revision, error)
            return False
        if completed.returncode != 0:
            logger.warning(
                "git %s of %s@%s exited %s: %s",
                " ".join(step),
                repo,
                revision,
                completed.returncode,
                completed.stderr.decode("utf-8", errors="replace").strip()[-500:],
            )
            return False
    return True


def _lfs_pointers(package_root: Path) -> list[Path]:
    """The small files under ``package_root`` that a checkout left as LFS pointers."""
    if not package_root.is_dir():
        return []
    return [
        path
        for path in package_root.rglob("*")
        if path.is_file() and path.stat().st_size < len(LFS_POINTER) * 8 and path.read_bytes().startswith(LFS_POINTER)
    ]


def _stage_snapshot(repo: str, revision: str, directory: Path) -> Path:
    return Path(snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=str(directory)))


def _materialize_lfs_pointers(repo: str, revision: str, checkout: Path, pointers: list[Path]) -> bool:
    """Download only the files git left as LFS pointers and replace them in ``checkout``."""
    import httpx
    import time

    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_HUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    def fetch(path: Path) -> bool:
        relative = path.relative_to(checkout).as_posix()
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{relative}?download=true"
        for attempt in range(1, 6):
            try:
                response = httpx.get(url, headers=headers, follow_redirects=True, timeout=300.0)
                if response.status_code == 429:
                    wait = min(60.0, 5.0 * attempt * attempt)
                    time.sleep(wait)
                    continue
                response.raise_for_status()
                path.write_bytes(response.content)
                return not path.read_bytes().startswith(LFS_POINTER)
            except Exception as error:  # noqa: BLE001
                if attempt == 5:
                    logger.warning("LFS download of %s failed: %s", relative, error)
                    return False
                time.sleep(2.0 * attempt)
        return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        return all(pool.map(fetch, pointers))


def _repository_snapshot(repo: str, revision: str, directory: Path, root: str) -> Path:
    """A git checkout of the pin, or the Hub snapshot when git cannot serve a usable tree."""
    checkout = directory / "repository"
    if git_checkout_repository(repo, revision, checkout):
        package_root = (checkout / root).resolve()
        pointers = _lfs_pointers(package_root) if package_root.is_relative_to(checkout.resolve()) else []
        if not pointers:
            return checkout
        if _materialize_lfs_pointers(repo, revision, checkout, pointers):
            return checkout
        logger.warning(
            "%s@%s leaves %d package file(s) as LFS pointers (e.g. %s); downloading the Hub snapshot",
            repo,
            revision,
            len(pointers),
            pointers[0],
        )
    return _stage_snapshot(repo, revision, directory / "snapshot")


def stage_repository_packages(repo: str, revision: str, output: StoragePath, *, root: str = "") -> None:
    """Archive packages directly under ``root`` of a pinned Hugging Face repository.

    A directory is a package when it holds ``task.toml``. The repository is fetched with git when the
    server serves its pin, so thousands of small files cost one pack; a checkout that leaves an
    LFS pointer under ``root`` or a failed fetch falls back to the Hub snapshot download.
    """
    with TemporaryDirectory(prefix="harbor-repository-") as directory:
        snapshot = _repository_snapshot(repo, revision, Path(directory), root)
        package_root = (snapshot / root).resolve()
        if not package_root.is_relative_to(snapshot.resolve()):
            raise ValueError(f"Package root escapes the repository: {root!r}")
        packages = sorted(path.parent for path in package_root.glob(f"*/{TASK_CONFIG}"))
        if not packages:
            raise ValueError(f"{repo}@{revision} has no Harbor packages")
        write_package_archives(packages, output)


class DigestReader:
    """A readable stream that computes the SHA-256 of the bytes read through it."""

    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def stage_archive_packages(
    archive: BinaryIO, sha256: str, root: str, output: StoragePath, selected: frozenset[str] | None
) -> None:
    """Archive every package directly under ``root`` of a gzipped repository tarball, or the ``selected`` ones.

    The tarball holds the repository under one top-level directory, as a GitHub commit archive does;
    ``root=""`` is the repository's top level. A directory is a package when it holds ``task.toml``.
    The tarball is read as a stream and only ``root`` is kept, because a repository archive can be far
    larger than the packages, and nothing is written unless the tarball's SHA-256 is ``sha256``.
    """
    prefix = f"{root}/" if root else ""
    reader = DigestReader(archive)
    with TemporaryDirectory(prefix="harbor-archive-packages-") as directory:
        extracted = Path(directory)
        with tarfile.open(fileobj=reader, mode="r|gz") as repository:
            for member in repository:
                _, _, path = member.name.partition("/")
                if path.startswith(prefix) and path != prefix:
                    repository.extract(member.replace(name=path.removeprefix(prefix)), extracted, filter="data")
        # The tar reader stops at the end-of-archive marker; the digest covers every byte.
        while reader.read(READ_BYTES):
            pass
        if reader.digest.hexdigest() != sha256:
            raise ValueError(f"The repository archive has SHA-256 {reader.digest.hexdigest()}; expected {sha256}")
        packages = sorted(path.parent for path in extracted.glob(f"*/{TASK_CONFIG}"))
        if not packages:
            raise ValueError(f"The repository archive has no Harbor packages under {root!r}")
        if selected is not None:
            missing = selected - {package.name for package in packages}
            if missing:
                raise ValueError(f"The repository archive has no Harbor packages {sorted(missing)} under {root!r}")
            packages = [package for package in packages if package.name in selected]
        write_package_archives(packages, output)


def write_package_archives(packages: list[Path], output: StoragePath) -> None:
    for package in packages:
        (output / "tasks" / f"{package.name}{ARCHIVE_SUFFIX}").write_bytes(package_archive(package), auto_mkdir=True)


def package_rows(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """One row per package archive: its name and archive bytes."""
    yield {"name": path.name.removesuffix(ARCHIVE_SUFFIX), "archive": path.read_bytes()}


def package_archive_row(directory: Path) -> dict[str, Any] | None:
    """The row ``package_rows`` yields for a staged package directory, or None when it holds no ``task.toml``."""
    if not (directory / TASK_CONFIG).is_file():
        return None
    return {"name": directory.name, "archive": package_archive(directory)}


class PackageLink(NamedTuple):
    """An archived link member's staged path, target, and whether it is symbolic."""

    path: str
    target: str
    symbolic: bool


def _materialize_package_links(
    scratch: Path,
    package: str,
    links: list[PackageLink],
) -> None:
    """Copy archived links that stay inside ``package`` from their targets; escaping or missing targets are dropped."""
    package_root = (scratch / package).resolve()
    for link in links:
        link_path = scratch / link.path
        if link.symbolic:
            if link.target.startswith("/"):
                continue
            target = (link_path.parent / link.target).resolve()
            if not target.is_relative_to(package_root) or not target.exists():
                continue
            if target == link_path or target.is_relative_to(link_path):
                continue
        else:
            target = (scratch / link.target).resolve()
            if not target.is_relative_to(package_root) or not target.exists():
                continue
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if target.is_dir():
            if target == link_path.parent or target.is_relative_to(link_path):
                continue
            shutil.copytree(target, link_path, symlinks=False, dirs_exist_ok=True)
        elif target.is_file():
            shutil.copyfile(target, link_path)
            link_path.chmod(target.stat().st_mode & 0o777)


def _package_member_path(name: str) -> PurePosixPath:
    """A tar member's path, rejecting absolute or parent-traversing names before staging writes."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name!r} escapes the package staging root")
    return path


def staged_package_dirs(
    path: StoragePath,
    scratch: Path,
    *,
    depth: int = 1,
    materialize_links: bool = False,
) -> Iterator[Path]:
    """Each package directory of one tar, written under ``scratch`` and yielded once complete.

    A sharded release keeps its packages under a top-level directory (``depth=1``), or directly at the
    tar root (``depth=0``). With ``materialize_links``, symlinks and hardlinks inside a package become
    regular files. The tar is read as a stream, so one package's files are written at a time.
    """
    if depth not in (0, 1):
        raise ValueError(f"Unsupported package depth: {depth}")
    staged: str | None = None
    seen: set[str] = set()
    links: list[PackageLink] = []
    with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|*") as repository:
        for member in repository:
            relative = _package_member_path(member.name).as_posix()
            if depth:
                _, _, relative = relative.partition("/")
            name, _, rest = relative.partition("/")
            if not name or not rest:
                continue
            if name != staged:
                if name in seen:
                    raise ValueError(f"{path} splits package {name!r} across non-adjacent members")
                if staged is not None:
                    _materialize_package_links(scratch, staged, links)
                    links = []
                    yield scratch / staged
                staged = name
                seen.add(name)
            if member.isdir():
                (scratch / name / rest).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                repository.extract(member.replace(name=f"{name}/{rest}"), scratch, filter="data")
            elif materialize_links and (member.issym() or member.islnk()):
                links.append(PackageLink(relative, member.linkname, member.issym()))
        if staged is not None:
            _materialize_package_links(scratch, staged, links)
            yield scratch / staged


def staged_tar_package_rows(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """One row per package directory inside one tar, in the shape ``package_rows`` yields."""
    with TemporaryDirectory(prefix="harbor-tar-packages-") as root:
        scratch = Path(root)
        for directory in staged_package_dirs(path, scratch):
            row = package_archive_row(directory)
            shutil.rmtree(directory)
            if row is not None:
                yield row


def extract_package(archive: bytes, destination: Path) -> None:
    """Unpack a gzipped or plain package archive without allowing files or links outside ``destination``."""
    with open_task_tar(archive) as package:
        package.extractall(destination, filter="data")
