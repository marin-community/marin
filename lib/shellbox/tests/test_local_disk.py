# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""LOCAL storage admission and the filesystem-wide XFS project-ID registry.

The registry tests stand in for the XFS quota commands, so they need neither
root nor an XFS volume; the enforcement suite is ``test_local_disk_manual.py``.
"""

from pathlib import Path, PurePosixPath
from typing import Any, cast

import pytest
from shellbox.backends.local import disk_lifecycle
from shellbox.backends.local.disk import LocalDisk
from shellbox.backends.local.machine import (
    CAP_NET_ADMIN,
    CAP_SETPCAP,
    CAP_SYS_ADMIN,
    CAP_SYS_CHROOT,
    _image_sandbox_argv,
    _machine_directories,
    _sandbox_argv,
    check_local_spec,
    matches_local_environment,
)
from shellbox.machine import HostImage, MachineSpec, NetworkPolicy, UnsupportedMachineSpec


@pytest.fixture
def project_records(monkeypatch) -> set[int]:
    """The project quota records the filesystem holds, standing in for xfs_quota."""
    records: set[int] = set()
    monkeypatch.setattr(disk_lifecycle, "recorded_project_ids", lambda mount: set(records))
    monkeypatch.setattr(disk_lifecycle, "set_project_limit", lambda mount, project, *, storage_mb: records.add(project))
    monkeypatch.setattr(disk_lifecycle, "clear_project_limit", lambda mount, project: records.discard(project))
    return records


def _registry(directory: Path) -> disk_lifecycle.ProjectRegistry:
    """One pool's view of the filesystem's registry, at the same mount directory."""
    directory.mkdir(parents=True, exist_ok=True)
    return disk_lifecycle.ProjectRegistry(mount=directory, directory=directory)


def _claim(directory: Path, allocation: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / disk_lifecycle.ALLOCATION_FILE).write_text(str(allocation))


def test_two_pools_on_one_filesystem_claim_different_projects(tmp_path, project_records):
    first = _registry(tmp_path / "mount")
    second = _registry(tmp_path / "mount")
    left, right = tmp_path / "left", tmp_path / "right"
    first_project = disk_lifecycle.claim_project(first, left)
    second_project = disk_lifecycle.claim_project(second, right)
    assert first_project != second_project
    assert disk_lifecycle.claimed_allocations(second) == {first_project: left, second_project: right}


def test_releasing_one_pools_project_keeps_the_other_claim_and_limit(tmp_path, project_records):
    first = _registry(tmp_path / "mount")
    second = _registry(tmp_path / "mount")
    left, right = tmp_path / "left", tmp_path / "right"
    first_project = disk_lifecycle.claim_project(first, left)
    second_project = disk_lifecycle.claim_project(second, right)
    project_records.update({first_project, second_project})

    disk_lifecycle.release_project(first, first_project)

    assert disk_lifecycle.claimed_allocations(second) == {second_project: right}
    assert project_records == {second_project}


def test_a_claim_skips_projects_the_filesystem_already_records(tmp_path, project_records):
    registry = _registry(tmp_path / "mount")
    recorded = disk_lifecycle.PROJECT_ID_MIN
    claimed_elsewhere = recorded + 1
    project_records.add(recorded)
    _claim(registry.directory / str(claimed_elsewhere), tmp_path / "elsewhere")

    assert disk_lifecycle.claim_project(registry, tmp_path / "mine") == recorded + 2


def test_a_released_project_is_available_again(tmp_path, project_records):
    registry = _registry(tmp_path / "mount")
    project = disk_lifecycle.claim_project(registry, tmp_path / "left")
    disk_lifecycle.release_project(registry, project)
    assert not registry.claim_path(project).exists()
    assert disk_lifecycle.claim_project(registry, tmp_path / "right") == project


def test_the_project_registry_must_be_private(tmp_path):
    mount = tmp_path / "mount"
    shared = mount / disk_lifecycle.PROJECT_REGISTRY_DIRECTORY
    shared.mkdir(parents=True)
    shared.chmod(0o755)
    with pytest.raises(UnsupportedMachineSpec):
        disk_lifecycle.open_project_registry(mount)


def test_storage_requires_an_explicit_disk_root():
    spec = MachineSpec(HostImage(), storage_mb=64)
    with pytest.raises(UnsupportedMachineSpec):
        check_local_spec(spec)
    assert isinstance(check_local_spec(spec, Path("/disks")), HostImage)
    assert not matches_local_environment(spec)
    assert matches_local_environment(spec, Path("/disks"))


def _quota_disk(directory: Path) -> LocalDisk:
    """A quota allocation whose directory this unit test owns."""
    (directory / disk_lifecycle.DATA_DIRECTORY).mkdir(parents=True)
    return LocalDisk(directory=directory, pool=cast(Any, None), lease=cast(Any, None), project=1)


def test_charged_shared_memory_replaces_the_guest_tmpfs(tmp_path):
    disk = _quota_disk(tmp_path / "disk")
    shared = str(disk.data / disk_lifecycle.SHARED_MEMORY_DIRECTORY)
    charged = _sandbox_argv(Path("bwrap"), root=tmp_path, layers=None, mounts=(), network=NetworkPolicy.DENY, disk=disk)
    uncharged = _sandbox_argv(Path("bwrap"), root=tmp_path, layers=None, mounts=(), network=NetworkPolicy.DENY)
    assert "--tmpfs" not in charged
    assert "--tmpfs" in uncharged
    # The guest's shared memory is a directory in the allocation, and the rest
    # of /dev stays read-only so a write cannot escape the quota.
    remount = charged.index("--remount-ro")
    assert charged[remount - 3 : remount + 2] == [
        "--bind",
        shared,
        "/dev/shm",
        "--remount-ro",
        "/dev",
    ]
    capabilities = CAP_SYS_ADMIN | CAP_SYS_CHROOT | CAP_SETPCAP | CAP_NET_ADMIN
    image = _image_sandbox_argv(
        Path("bwrap"),
        root=tmp_path,
        network=NetworkPolicy.DENY,
        uid=0,
        euid=0,
        gid=0,
        egid=0,
        effective_capabilities=capabilities,
        disk=disk,
    )
    image_remount = image.index("--remount-ro")
    assert image[image_remount - 3 : image_remount + 2] == [
        "--bind",
        shared,
        "/dev/shm",
        "--remount-ro",
        "/dev",
    ]
    assert "--tmpfs" not in image


def test_a_quota_machines_root_and_layers_live_in_its_allocation(tmp_path):
    disk = _quota_disk(tmp_path / "disk")
    root, layers = _machine_directories(PurePosixPath("/app"), copy_on_write=True, disk=disk)
    assert root == disk.data / "root"
    assert layers == disk.data / "layers"
    assert (root / "app").is_dir()
    assert (root / "tmp").stat().st_mode & 0o1777 == 0o1777
    assert layers.is_dir()
