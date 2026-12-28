# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Capture a terminal workspace in a Shellbox guest."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
from pathlib import Path
from typing import Literal, TypedDict

RUNTIME = frozenset({"/dev", "/proc", "/sys", "/run", "/var/run", "/etc/hosts", "/etc/hostname", "/etc/resolv.conf"})
ARCHIVE = "workspace.tar"
MANIFEST = "manifest.json"
WRITABLE_TASK_MOUNTS = frozenset({"/", "/app", "/workspace", "/tmp", "/var/tmp"})


class ArchiveContent(TypedDict, total=False):
    sha256: str
    target: str


class ArchiveEntry(ArchiveContent):
    path: str
    kind: Literal["file", "directory", "symlink"]
    mode: int
    uid: int
    gid: int
    size: int
    mtime: int


class Unsupported(ValueError):
    """The guest state cannot be represented faithfully by an archive."""


def skipped(path: Path, mounts: set[str]) -> bool:
    text = str(path)
    private = any(part in {".aws", ".ssh", ".cloudflared"} for part in path.parts)
    private |= "/.config/marin/credentials" in text
    return private or text in mounts or text.startswith("/tmp/.shellbox")


def excluded_paths() -> set[str]:
    mountinfo = Path("/proc/self/mountinfo")
    mounted = {line.split()[4].replace(r"\040", " ") for line in mountinfo.read_text().splitlines()}
    return set(RUNTIME) | (mounted - WRITABLE_TASK_MOUNTS)


def inventory(root: Path = Path("/")) -> dict[str, list[int]]:
    excluded = excluded_paths()
    entries = {}
    for directory, dirs, files in os.walk(root, onerror=fail):
        dirs[:] = [name for name in dirs if not skipped(Path(directory, name), excluded)]
        for name in (*dirs, *files):
            path = Path(directory, name)
            if skipped(path, excluded):
                continue
            info = path.lstat()
            entries[str(path)] = [
                info.st_mode,
                info.st_uid,
                info.st_gid,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            ]
    return entries


def fail(error: OSError) -> None:
    raise Unsupported("A guest filesystem path could not be inventoried") from error


def process_start_ticks() -> dict[int, int]:
    """Map live guest PIDs to their start ticks, excluding this command and its ancestors."""
    entries = {}
    parents = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        pid = int(path.parent.name)
        parents[pid] = int(fields[1])
        entries[pid] = int(fields[19])
    pid = os.getpid()
    while pid in parents:
        entries.pop(pid)
        pid = parents[pid]
    return entries


def selected(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == root or path.startswith(root + "/") for root in roots)


def root_paths(roots: tuple[str, ...]) -> tuple[str, ...]:
    excluded = excluded_paths()
    for root in roots:
        path = Path(root)
        if (
            not path.is_absolute()
            or str(path) != root
            or root in {"/", "/tmp"}
            or ".." in path.parts
            or any(skipped(parent, excluded) for parent in (path, *path.parents))
        ):
            raise Unsupported("A declared workspace root overlaps runtime paths")
    return tuple(root for root in sorted(set(roots)) if not any(root.startswith(other + "/") for other in roots))


def capture(directory: Path, roots: tuple[str, ...], limit: int) -> None:
    baseline = json.loads((directory / "baseline.json").read_text())
    before = baseline["paths"]
    if any(baseline["processes"].get(str(pid)) != started for pid, started in process_start_ticks().items()):
        raise Unsupported("An agent process is still running outside the replayable workspace")
    after = inventory()
    paths = sorted(
        path for path, after_entry in after.items() if selected(path, roots) or after_entry != before.get(path)
    )
    removed = sorted(set(before) - set(after), key=lambda path: (-path.count("/"), path))
    with tarfile.open(directory / ARCHIVE, "w", dereference=False) as archive:
        manifest = []
        total_bytes = 0
        for name in paths:
            path = Path(name)
            mode, uid, gid, size, mtime, _ = after[name]
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISLNK(mode)):
                raise Unsupported("Workspace has a special file that cannot be replayed")
            row: ArchiveEntry = {
                "path": name,
                "kind": "file" if stat.S_ISREG(mode) else "directory" if stat.S_ISDIR(mode) else "symlink",
                "mode": stat.S_IMODE(mode),
                "uid": uid,
                "gid": gid,
                "size": size,
                "mtime": mtime,
            }
            if row["kind"] == "file":
                if path.lstat().st_nlink != 1:
                    raise Unsupported("Workspace includes a hard link")
                total_bytes += size
                if total_bytes > limit:
                    raise Unsupported("Workspace archive exceeds the configured size budget")
                with path.open("rb") as stream:
                    row["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            if row["kind"] == "symlink":
                row["target"] = os.readlink(path)
            archive.add(path, arcname=name.removeprefix("/"), recursive=False)
            manifest.append(row)
    if (directory / ARCHIVE).stat().st_size > limit:
        raise Unsupported("Workspace archive exceeds the configured size budget")
    (directory / MANIFEST).write_text(
        json.dumps({"files": manifest, "removed": removed, "roots": roots}, sort_keys=True)
    )


def restore_path(name: str, excluded: set[str]) -> Path:
    path = Path(name)
    if (
        not path.is_absolute()
        or str(path) != name
        or name == "/"
        or ".." in path.parts
        or any(skipped(p, excluded) for p in (path, *path.parents))
        or any(parent.is_symlink() for parent in path.parents)
    ):
        raise Unsupported("An archive path escapes the replayable workspace")
    return path


def remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def restore(directory: Path, roots: tuple[str, ...]) -> None:
    document = json.loads((directory / MANIFEST).read_text())
    if tuple(document["roots"]) != roots:
        raise Unsupported("Workspace archive roots do not match the task")
    excluded = excluded_paths()
    entries: dict[str, ArchiveEntry] = {row["path"]: row for row in document["files"]}
    directories = []
    with tarfile.open(directory / ARCHIVE, "r:") as archive:
        members = archive.getmembers()
        if len(entries) != len(members) or {"/" + member.name for member in members} != set(entries):
            raise Unsupported("Workspace archive inventory does not match its manifest")
        for name in (*document["removed"], *roots):
            remove(restore_path(name, excluded))
        for member in members:
            name = "/" + member.name
            row = entries[name]
            path = restore_path(name, excluded)
            if member.isdir() and row["kind"] == "directory":
                if path.is_symlink() or not path.is_dir():
                    remove(path)
                    path.mkdir(parents=True)
                directories.append((path, row))
                continue
            remove(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if member.issym() and row["kind"] == "symlink" and member.linkname == row["target"]:
                path.symlink_to(member.linkname)
            elif member.isfile() and row["kind"] == "file" and member.size == row["size"]:
                source = archive.extractfile(member)
                assert source is not None
                with source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)
                with path.open("rb") as saved:
                    if hashlib.file_digest(saved, "sha256").hexdigest() != row["sha256"]:
                        raise Unsupported("Workspace file did not match its recorded checksum")
            else:
                raise Unsupported("Workspace archive entry does not match its manifest")
            restore_stat(path, row)
    for path, row in reversed(directories):
        restore_stat(path, row)


def restore_stat(path: Path, row: ArchiveEntry) -> None:
    info = path.lstat()
    if (info.st_uid, info.st_gid) != (row["uid"], row["gid"]):
        os.chown(path, row["uid"], row["gid"], follow_symlinks=False)
    if not path.is_symlink():
        path.chmod(row["mode"])
    os.utime(path, ns=(info.st_atime_ns, row["mtime"]), follow_symlinks=False)


def main() -> None:
    phase, folder, *args = sys.argv[1:]
    directory = Path(folder)
    try:
        if phase == "baseline":
            paths = inventory()
            (directory / "baseline.json").write_text(json.dumps({"paths": paths, "processes": process_start_ticks()}))
        elif phase == "capture":
            limit, *roots = args
            capture(directory, root_paths(tuple(roots)), int(limit))
        elif phase == "restore":
            restore(directory, root_paths(tuple(args)))
        else:
            raise ValueError(f"Unknown workspace action {phase}")
    except Unsupported as error:
        (directory / "unsupported").write_text(str(error))


if __name__ == "__main__":
    main()
