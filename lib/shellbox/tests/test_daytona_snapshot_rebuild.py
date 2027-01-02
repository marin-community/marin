# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A failed snapshot build keeps its state until the snapshot is recreated."""

import pytest

pytest.importorskip("daytona")

from daytona import Resources
from daytona.common.errors import DaytonaNotFoundError
from daytona_api_client_async import SnapshotState
from shellbox.backends.daytona.snapshot import (
    SNAPSHOT_BUILD_RETRIES,
    SnapshotRequest,
    daytona_image,
    ensure_snapshot,
    snapshot_name,
    snapshot_resources,
)
from shellbox.image import RegistryImage

RESOURCES = Resources(cpu=1, memory=1, disk=1)


def test_digest_pinned_reference_drops_a_redundant_tag_for_daytona() -> None:
    digest = "sha256:" + "a" * 64
    tagged = RegistryImage(f"fixture:tag@{digest}")
    plain = RegistryImage(f"fixture@{digest}")
    resources = snapshot_resources(cpus=1, memory_mb=1024, storage_mb=1024, gpus=0)

    assert daytona_image(tagged) == f"docker.io/library/fixture@{digest}"
    assert daytona_image(plain) == f"docker.io/library/fixture@{digest}"
    assert snapshot_name(tagged, resources) == snapshot_name(plain, resources)


class _StubSnapshot:
    def __init__(self, state: SnapshotState, error_reason: str | None = None):
        self.name = "snap"
        self.state = state
        self.error_reason = error_reason


class _StubSnapshots:
    """A snapshot API that 404s after a delete until the snapshot is created again."""

    def __init__(self, states: list[SnapshotState]):
        self.states = list(states)
        self.exists = True
        self.created = 0
        self.deleted: list[_StubSnapshot] = []

    async def get(self, name: str) -> _StubSnapshot:
        if not self.exists:
            raise DaytonaNotFoundError("gone")
        state = self.states.pop(0) if self.states else SnapshotState.ACTIVE
        return _StubSnapshot(state, "boom" if state in (SnapshotState.ERROR, SnapshotState.BUILD_FAILED) else None)

    async def create(self, params) -> None:
        self.created += 1
        self.exists = True

    async def delete(self, snapshot: _StubSnapshot) -> None:
        self.deleted.append(snapshot)
        self.exists = False


class _StubClient:
    def __init__(self, snapshots: _StubSnapshots):
        self.snapshot = snapshots


@pytest.mark.asyncio
async def test_a_failed_build_is_deleted_and_rebuilt():
    snapshots = _StubSnapshots([SnapshotState.ERROR, SnapshotState.PENDING, SnapshotState.ACTIVE])
    client = _StubClient(snapshots)
    request = SnapshotRequest(source=RegistryImage("ubuntu:24.04"), resources=RESOURCES)
    name = await ensure_snapshot(client, request)
    assert name == request.name
    assert snapshots.created == 1
    assert len(snapshots.deleted) == 1


@pytest.mark.asyncio
async def test_a_snapshot_that_keeps_failing_is_reported():
    snapshots = _StubSnapshots([SnapshotState.ERROR] * (2 * SNAPSHOT_BUILD_RETRIES + 1))
    client = _StubClient(snapshots)
    request = SnapshotRequest(source=RegistryImage("ubuntu:24.04"), resources=RESOURCES)
    with pytest.raises(RuntimeError):
        await ensure_snapshot(client, request)
    assert snapshots.created == SNAPSHOT_BUILD_RETRIES
    assert len(snapshots.deleted) == SNAPSHOT_BUILD_RETRIES
