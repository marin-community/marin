# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Taskforge workspace evidence staged by RolloutEngine's machine hooks."""

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from rigging.filesystem.storage_path import StoragePath
from rolloutengine.engine import WorkspaceHooks
from shellbox.machine import Command, Machine

from taskforge.resources.workspace_guest import ARCHIVE, MANIFEST

GUEST_HELPER = Path(__file__).with_name("workspace_guest.py")
GUEST_PREFIX = "/tmp/.shellbox-workspace-"


@dataclass(frozen=True, slots=True)
class WorkspaceReceipt:
    archive: str
    archive_sha256: str
    manifest: str
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class WorkspaceEvidence:
    task_spec_sha256: str
    harness: str
    rollout_id: str
    image: str | None
    setup_sha256: str
    verifier_placement: str
    verifier_image: str | None
    harness_version: str | None = None
    judge_spec_sha256: str | None = None
    judge_model: str | None = None
    archive: WorkspaceReceipt | None = None
    unsupported: str | None = None


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@asynccontextmanager
async def guest_stage(machine: Machine) -> AsyncIterator[str]:
    result = await machine.run(Command(("mktemp", "-d", GUEST_PREFIX + "XXXXXXXX"), cwd="/"))
    if result.exit_code != 0:
        raise RuntimeError("Cannot create a workspace archive staging directory")
    remote = result.stdout.decode().strip()
    if not remote.startswith(GUEST_PREFIX) or Path(remote).parent != Path("/tmp"):
        raise ValueError("Invalid workspace archive staging path")
    try:
        await machine.upload(GUEST_HELPER, remote + "/workspace_guest.py")
        yield remote
    finally:
        await machine.run(Command(("rm", "-rf", "--", remote), cwd="/"))


async def workspace_failure(machine: Machine, phase: str, directory: str, *arguments: str) -> str | None:
    """Run the guest phase and return its unsupported-state or failure reason, if any."""
    command = (
        "sh",
        "-c",
        'folder=$1; phase=$2; shift 2; python3 "$folder/workspace_guest.py" "$phase" "$folder" "$@" '
        '&& if test -f "$folder/unsupported"; then cat "$folder/unsupported"; fi',
        "workspace",
        directory,
        phase,
        *arguments,
    )
    result = await machine.run(Command(command, cwd="/"))
    if result.exit_code != 0:
        return f"The guest workspace {phase} helper failed"
    return result.stdout.decode() or None


async def working_directory(machine: Machine) -> str:
    result = await machine.run(Command(("pwd", "-P")))
    if result.exit_code != 0:
        raise RuntimeError("Cannot resolve the workspace directory")
    return result.stdout.decode().strip()


class CaptureWorkspace:
    """Own one post-setup baseline and publish the final archive before the sandbox returns to the pool."""

    def __init__(self, local: Path, destination: StoragePath, outputs: tuple[str, ...], limit: int) -> None:
        self.local = local
        self.destination = destination
        self.outputs = outputs
        self.roots: tuple[str, ...] = ()
        self.limit = limit
        self.reason: str | None = None
        self.receipt: WorkspaceReceipt | None = None

    @property
    def hooks(self) -> WorkspaceHooks:
        return WorkspaceHooks(self.prepared, self.finished)

    async def prepared(self, machine: Machine) -> None:
        self.roots = (await working_directory(machine), *self.outputs)
        async with guest_stage(machine) as remote:
            self.reason = await workspace_failure(machine, "baseline", remote)
            if self.reason is None:
                await machine.download_file(remote + "/baseline.json", self.local / "baseline.json")

    async def finished(self, machine: Machine) -> None:
        if self.reason is not None:
            return
        tar = self.local / ARCHIVE
        manifest = self.local / MANIFEST
        async with guest_stage(machine) as remote:
            await machine.upload(self.local / "baseline.json", remote + "/baseline.json")
            self.reason = await workspace_failure(machine, "capture", remote, str(self.limit), *self.roots)
            if self.reason is not None:
                return
            await machine.download_file(f"{remote}/{ARCHIVE}", tar)
            await machine.download_file(f"{remote}/{MANIFEST}", manifest)
        self.receipt = await asyncio.to_thread(self.publish, tar, manifest)

    def publish(self, tar: Path, manifest: Path) -> WorkspaceReceipt:
        archive_hash, manifest_hash = sha256(tar), sha256(manifest)
        archive = self.destination / f"{archive_hash}.tar"
        entries = self.destination / f"{manifest_hash}.json"
        if not archive.exists():
            archive.upload_from(str(tar))
        if not entries.exists():
            entries.upload_from(str(manifest))
        return WorkspaceReceipt(str(archive), archive_hash, str(entries), manifest_hash)


class RestoreWorkspace:
    """Install a verified archive on a newly prepared guest before candidate replay."""

    def __init__(self, receipt: WorkspaceReceipt, outputs: tuple[str, ...]) -> None:
        self.receipt = receipt
        self.outputs = outputs

    def download(self, folder: Path) -> tuple[Path, Path]:
        archive, manifest = folder / ARCHIVE, folder / MANIFEST
        for path, url, expected in (
            (archive, self.receipt.archive, self.receipt.archive_sha256),
            (manifest, self.receipt.manifest, self.receipt.manifest_sha256),
        ):
            StoragePath(url).download_to(str(path))
            if sha256(path) != expected:
                raise ValueError("Workspace evidence checksum changed")
        return archive, manifest

    async def prepared(self, machine: Machine) -> None:
        with TemporaryDirectory() as directory:
            archive, manifest = await asyncio.to_thread(self.download, Path(directory))
            async with guest_stage(machine) as remote:
                await machine.upload(archive, f"{remote}/{ARCHIVE}")
                await machine.upload(manifest, f"{remote}/{MANIFEST}")
                if reason := await workspace_failure(
                    machine, "restore", remote, await working_directory(machine), *self.outputs
                ):
                    raise ValueError(reason)

    async def finished(self, _machine: Machine) -> None:
        pass
