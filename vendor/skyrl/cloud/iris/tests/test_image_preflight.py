"""Image preflight: plan-derived image sets, one owner per node, fail-closed liveness.

The preflight exists because #105's local-backend rows pin a private 5.8 GiB image: without a
warm-up, every rollout node's first task pays the pull inside its 600s start budget and the
retry storm that follows overcommits node memory. These tests drive the pure pieces — image-set
derivation, lock ownership, stall detection, and the fail-closed barrier — with fakes, not the
network.
"""

import asyncio
import json
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from marinskyrl import image_preflight as preflight_module
from marinskyrl.image_preflight import (
    PreflightSettings,
    bytes_on_disk,
    cache_lock_path,
    pinned_digest,
    preflight_cache_root,
    preflight_images,
    present_image,
    resolve_umoci,
)
from omegaconf import OmegaConf
from rigging.task_errors import RetrySettings
from shellbox.image import RegistryImage

PINNED = "ghcr.io/marin-community/rl-data-nemo-skills-sandbox@sha256:" + "a" * 64
UNPINNED = "ghcr.io/marin-community/rl-data-nemo-skills-sandbox:latest"


def test_present_image_strips_the_digest():
    assert present_image(PINNED) == "ghcr.io/marin-community/rl-data-nemo-skills-sandbox"


def test_preflight_cache_root_sits_on_the_temp_filesystem():
    """The preflight warms the temp-filesystem cache the task factory clones from.

    The $HOME default crosses filesystems in rollout pods (writable layer to
    /tmp emptyDir), so clones full-copy; the temp root keeps digest trees and
    clone bundles on one device. It must stay in agreement with
    marinskyrl.task_machine_factories.local_image_cache_root.
    """
    from marinskyrl.task_machine_factories import local_image_cache_root

    assert preflight_cache_root() == Path(tempfile.gettempdir()) / ".cache/shellbox/images"
    assert local_image_cache_root() == preflight_cache_root()


def test_pinned_digest_extracts_the_sha():
    assert pinned_digest(PINNED) == "sha256:" + "a" * 64


def test_pinned_digest_rejects_unpinned_references():
    with pytest.raises(ValueError, match="digest-pinned"):
        pinned_digest(UNPINNED)


def test_cache_lock_path_is_a_plain_filename():
    path = cache_lock_path(Path("/cache"), PINNED)
    assert path.parent == Path("/cache")
    assert path.name.startswith("preflight-")
    assert path.name.endswith(".lock")


def test_settings_from_task_sessions():
    sessions = {"local": {"image_preflight": {"max_pull_attempts": 5, "stall_seconds": 12.5}}}
    settings = PreflightSettings.from_task_sessions(sessions)
    assert settings == PreflightSettings(max_pull_attempts=5, stall_seconds=12.5)


def test_settings_absent_without_a_local_session():
    assert PreflightSettings.from_task_sessions({"local": None}) is None
    assert PreflightSettings.from_task_sessions({}) is None
    assert PreflightSettings.from_task_sessions({"local": {}}) is None


def test_bytes_on_disk_counts_nested_files(tmp_path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "file").write_bytes(b"12345")
    (tmp_path / "nested" / "inner").write_bytes(b"1234567890")
    assert bytes_on_disk(tmp_path) == 15
    assert bytes_on_disk(tmp_path / "missing") == 0


def _settings(**overrides) -> PreflightSettings:
    return PreflightSettings(**{"max_pull_attempts": 1, "stall_seconds": 0.2, **overrides})


class FakeCache:
    """A pull double that publishes into the cache directory at a controlled rate.

    ``prepare`` is synchronous, matching the blocking ``ImageCache.prepare`` the real preflight
    runs off-thread.
    """

    def __init__(self, directory: Path, chunks: int = 3, delay: float = 0.01, fail: bool = False):
        self.directory = directory
        self.chunks = chunks
        self.delay = delay
        self.fail = fail

    def prepare(self, reference: RegistryImage):
        time.sleep(self.delay)
        (self.directory / "pull-progress").mkdir(parents=True, exist_ok=True)
        for index in range(self.chunks):
            time.sleep(self.delay)
            (self.directory / "pull-progress" / f"chunk-{index}").write_bytes(b"x" * 100)
        if self.fail:
            raise RuntimeError("registry unreachable")
        return FakePrepared(reference)


class FakePrepared:
    """The layout a pull double returns; the unpack stage writes its tree under the cache."""

    def __init__(self, reference: RegistryImage):
        self.source = reference
        self.layout = reference.reference and Path("/nonexistent")
        self.manifest_digest = pinned_digest(reference.reference)


class FakeUnpack:
    """An unpack double recording the cached rootfs each prepared layout unpacks into."""

    def __init__(self):
        self.calls: list[tuple[str, Path]] = []

    def __call__(self, prepared, cache: Path, umoci: Path):
        tree = cache / f"rootfs-{prepared.manifest_digest.replace(':', '-')}"
        (tree / "rootfs").mkdir(parents=True, exist_ok=True)
        (tree / "umoci.json").write_text("{}")
        self.calls.append((prepared.manifest_digest, tree))
        return SimpleNamespace(root=tree / "rootfs")


@pytest.fixture
def fake_unpack(monkeypatch):
    """Patch the preflight's unpack stage and the umoci resolution it needs."""
    double = FakeUnpack()
    monkeypatch.setattr(preflight_module, "unpack_cached_rootfs", double)
    monkeypatch.setattr(preflight_module, "resolve_umoci", lambda: Path("/fake/umoci"))
    return double


@pytest.mark.asyncio
async def test_preflight_pulls_and_warms_the_cache(tmp_path, fake_unpack):
    """A single worker owning the lock pulls once, then unpacks the cached rootfs."""
    cache = FakeCache(tmp_path)

    async def run():
        original = preflight_module.image_cache
        preflight_module.image_cache = lambda directory, authfile: cache
        try:
            await preflight_images([PINNED], tmp_path, None, _settings())
        finally:
            preflight_module.image_cache = original

    await run()
    assert (tmp_path / "pull-progress" / "chunk-2").is_file()
    # The pull's prepared layout is unpacked once into the node's rootfs cache.
    assert len(fake_unpack.calls) == 1
    digest, tree = fake_unpack.calls[0]
    assert digest == pinned_digest(PINNED)
    assert tree.parent == tmp_path / "rootfs-cache"


@pytest.mark.asyncio
async def test_preflight_fails_closed_when_the_pull_fails(tmp_path, fake_unpack):
    """A failed pull raises, naming the image: the job fails before any rollout timer starts."""
    cache = FakeCache(tmp_path, fail=True)

    async def run():
        original = preflight_module.image_cache
        preflight_module.image_cache = lambda directory, authfile: cache
        try:
            await preflight_images([PINNED], tmp_path, None, _settings())
        finally:
            preflight_module.image_cache = original

    with pytest.raises(RuntimeError, match="preflight pull failed"):
        await run()
    assert fake_unpack.calls == [], "a failed pull must not unpack anything"


@pytest.mark.asyncio
async def test_preflight_fails_closed_when_the_pull_stalls(tmp_path, fake_unpack):
    """No byte progress for the stall window fails the pull even though the process is alive."""
    release = threading.Event()

    class StalledCache(FakeCache):
        def prepare(self, reference):
            (self.directory / "pull-progress").mkdir(parents=True, exist_ok=True)
            (self.directory / "pull-progress" / "one").write_bytes(b"x" * 100)
            release.wait(timeout=30)  # Stalled: bytes on disk, no progress, process alive.

    cache = StalledCache(tmp_path)

    async def run():
        original = preflight_module.image_cache
        preflight_module.image_cache = lambda directory, authfile: cache
        try:
            await preflight_images([PINNED], tmp_path, None, _settings())
        finally:
            preflight_module.image_cache = original

    try:
        with pytest.raises(RuntimeError, match="no byte progress"):
            await run()
    finally:
        release.set()  # Release the stalled pull thread before the process exits.


@pytest.mark.asyncio
async def test_preflight_retries_transient_errors(tmp_path, fake_unpack):
    """A pull that fails once then succeeds does not fail the job."""
    class FlakyCache(FakeCache):
        def __init__(self, directory):
            super().__init__(directory)
            self.attempts = 0

        def prepare(self, reference):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("transient network error")
            return super().prepare(reference)

    cache = FlakyCache(tmp_path)

    async def run():
        original = preflight_module.image_cache
        preflight_module.image_cache = lambda directory, authfile: cache
        try:
            await preflight_images([PINNED], tmp_path, None, _settings(max_pull_attempts=2))
        finally:
            preflight_module.image_cache = original

    await run()
    assert cache.attempts == 2


@pytest.mark.asyncio
async def test_two_workers_one_owner(tmp_path, fake_unpack):
    """Concurrent workers on one node: exactly one pulls, the other fast-paths after waiting."""
    cache = FakeCache(tmp_path, chunks=5, delay=0.02)
    original = preflight_module.image_cache
    preflight_module.image_cache = lambda directory, authfile: cache

    async def both():
        await asyncio.gather(
            preflight_images([PINNED], tmp_path, None, _settings()),
            preflight_images([PINNED], tmp_path, None, _settings()),
        )

    try:
        await asyncio.wait_for(both(), timeout=10)
    finally:
        preflight_module.image_cache = original
    # One pull wrote the progress directory; the waiter fast-pathed on the cache hit.
    assert (tmp_path / "pull-progress" / "chunk-4").is_file()


@pytest.mark.asyncio
async def test_preflight_fails_closed_when_the_unpack_fails(tmp_path, monkeypatch):
    """A failed unpack fails the job at the barrier; no rollout timer starts on a broken node."""
    cache = FakeCache(tmp_path)

    def broken_unpack(prepared, cache_directory, umoci):
        raise RuntimeError("umoci unpack failed")

    monkeypatch.setattr(preflight_module, "unpack_cached_rootfs", broken_unpack)
    monkeypatch.setattr(preflight_module, "resolve_umoci", lambda: Path("/fake/umoci"))
    original = preflight_module.image_cache
    preflight_module.image_cache = lambda directory, authfile: cache
    try:
        with pytest.raises(RuntimeError, match="umoci unpack failed"):
            await preflight_images([PINNED], tmp_path, None, _settings())
    finally:
        preflight_module.image_cache = original


@pytest.mark.asyncio
async def test_worker_startup_awaits_the_preflight_before_returning():
    """The barrier: a worker's startup does not finish until its preflight does."""
    from skyrl_train.rollouts.task_worker import TaskRolloutWorker

    started = asyncio.Event()
    finished = asyncio.Event()

    async def slow_preflight():
        started.set()
        await asyncio.sleep(0.05)
        finished.set()

    from skyrl_train.rollouts.task_projections import WholeTaskProjection
    from cloud.iris.tests.task_worker_fixtures import WorkerTokenizer

    config = {"backend": "vllm", "sampling_params": {}}
    worker = TaskRolloutWorker(
        config,
        WholeTaskProjection(OmegaConf.create(config), WorkerTokenizer()),
        ScriptedModelClient(),
        {"shellsim": SimpleFactory()},
        retry=RetrySettings(max_retries=0),
        retry_wait=asyncio.sleep,
        shutdown_timeout=1,
        preflight=slow_preflight(),
    )
    task = asyncio.create_task(worker.startup())
    await asyncio.wait_for(started.wait(), timeout=2)
    assert not task.done(), "startup must not return before the preflight completes"
    await asyncio.wait_for(task, timeout=2)
    assert finished.is_set()


class ScriptedModelClient:
    pass


class SimpleFactory:
    pass
