# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import zipfile
from pathlib import Path

import pytest
from marin.inference.config import vllm_serving_compile_identity
from rigging.filesystem import vllm_cache
from rigging.filesystem.vllm_cache import (
    ARCHIVE_FILENAME,
    GENERATIONS_DIR,
    LATEST_FILENAME,
    MANIFEST_FILENAME,
    VllmCompilationCache,
    VllmCompilationCacheMode,
    VllmCompilationCacheReference,
)

_CACHE_DIR_ENVIRONMENT_VARIABLES = (
    "JAX_COMPILATION_CACHE_DIR",
    "VLLM_XLA_CACHE_PATH",
    "VLLM_CACHE_ROOT",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "CUDA_CACHE_PATH",
)
_REMOTE_CACHE_PREFIX = Path("tmp") / "vllm-compilation-cache"


@pytest.fixture
def local_marin_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    prefix = tmp_path / "marin"
    monkeypatch.setenv("MARIN_PREFIX", str(prefix))
    # Parallel test workers would otherwise share one workspace and lock per cache key.
    monkeypatch.setattr(vllm_cache, "_LOCAL_CACHE_ROOT", tmp_path / "local")
    return prefix


def _prepare_cache(
    *,
    launcher_identity: str = "workspace",
    model: str = "test/model",
    extra_cli_args: tuple[str, ...] = (),
    environment: dict[str, str] | None = None,
    mode: VllmCompilationCacheMode = VllmCompilationCacheMode.MANAGED,
) -> VllmCompilationCache:
    return VllmCompilationCache.prepare(
        launcher_identity=launcher_identity,
        compile_identity=vllm_serving_compile_identity(
            model_name_or_path=model,
            extra_cli_args=extra_cli_args,
        ),
        environment=environment or {},
        mode=mode,
    )


def _local_cache_dir(cache: VllmCompilationCache) -> Path:
    return Path(cache.environment()["JAX_COMPILATION_CACHE_DIR"]).parent


def _only_remote_cache_dir(local_marin_prefix: Path) -> Path:
    cache_dirs = list((local_marin_prefix / _REMOTE_CACHE_PREFIX).glob("v*/*"))
    assert len(cache_dirs) == 1
    return cache_dirs[0]


def _write_compiler_cache_entries(cache: VllmCompilationCache) -> dict[str, bytes]:
    expected: dict[str, bytes] = {}
    environment = cache.environment()
    for variable in _CACHE_DIR_ENVIRONMENT_VARIABLES:
        payload = f"compiled by {variable}".encode()
        entry = Path(environment[variable]) / f"{variable.lower()}.bin"
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(payload)
        expected[variable] = payload
    Path(environment["TRITON_CACHE_DIR"], "triton_cache_dir.bin").chmod(0o755)
    return expected


def _assert_compiler_cache_entries(cache: VllmCompilationCache, expected: dict[str, bytes]) -> None:
    environment = cache.environment()
    for variable, payload in expected.items():
        entry = Path(environment[variable]) / f"{variable.lower()}.bin"
        assert entry.read_bytes() == payload


def test_caller_managed_cache_preserves_environment(local_marin_prefix: Path) -> None:
    existing = {
        "JAX_COMPILATION_CACHE_DIR": "/caller/xla",
        "VLLM_CACHE_ROOT": "/caller/vllm",
    }

    cache = _prepare_cache(environment=existing, mode=VllmCompilationCacheMode.CALLER_MANAGED)
    assert cache.environment() == existing
    cache.publish()
    cache.close()

    assert not (local_marin_prefix / _REMOTE_CACHE_PREFIX).exists()


def test_cache_round_trip_restores_every_compiler_cache(local_marin_prefix: Path) -> None:
    first = _prepare_cache(
        environment={
            "JAX_COMPILATION_CACHE_DIR": "/caller/xla",
            "VLLM_CACHE_ROOT": "/caller/vllm",
            "TRITON_CACHE_DIR": "/caller/triton",
        }
    )
    expected = _write_compiler_cache_entries(first)
    first_local_dir = _local_cache_dir(first)
    first.publish()
    remote_cache_dir = _only_remote_cache_dir(local_marin_prefix)
    first.close()
    assert not first_local_dir.exists()

    generations = remote_cache_dir / GENERATIONS_DIR
    assert len(list(generations.iterdir())) == 1

    second = _prepare_cache()
    _assert_compiler_cache_entries(second, expected)
    restored_triton = Path(second.environment()["TRITON_CACHE_DIR"], "triton_cache_dir.bin")
    assert os.stat(restored_triton).st_mode & 0o777 == 0o755

    second.publish()
    second.close()
    assert len(list(generations.iterdir())) == 1


def test_fresh_compile_replaces_a_generation_without_restoring_it(local_marin_prefix: Path) -> None:
    first = _prepare_cache()
    first_entry = Path(first.environment()["VLLM_CACHE_ROOT"]) / "boot-failure.py"
    first_entry.parent.mkdir()
    first_entry.write_text("unusable artifact")
    first.publish()
    first.close()

    rebuild = _prepare_cache(mode=VllmCompilationCacheMode.REBUILD)
    cache_dir = Path(rebuild.environment()["VLLM_CACHE_ROOT"])
    assert not (cache_dir / first_entry.name).exists()
    cache_dir.mkdir()
    (cache_dir / "compiled.py").write_text("new artifact")
    rebuild.publish()
    rebuild.close()

    restored = _prepare_cache()
    try:
        cache_dir = Path(restored.environment()["VLLM_CACHE_ROOT"])
        assert (cache_dir / "compiled.py").read_text() == "new artifact"
        assert not (cache_dir / first_entry.name).exists()
    finally:
        restored.close()


def test_corrupt_generation_is_a_cache_miss(local_marin_prefix: Path) -> None:
    first = _prepare_cache()
    entry = Path(first.environment()["JAX_COMPILATION_CACHE_DIR"]) / "entry.bin"
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"compiled")
    first.publish()
    remote_cache_dir = _only_remote_cache_dir(local_marin_prefix)
    first.close()

    latest = json.loads((remote_cache_dir / LATEST_FILENAME).read_text())
    manifest_path = remote_cache_dir / GENERATIONS_DIR / latest["generation_id"] / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text())
    manifest["archive_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))

    second = _prepare_cache()
    try:
        assert not (Path(second.environment()["JAX_COMPILATION_CACHE_DIR"]) / "entry.bin").exists()
    finally:
        second.close()


def test_unsafe_archive_is_a_cache_miss(
    local_marin_prefix: Path,
    tmp_path: Path,
) -> None:
    first = _prepare_cache()
    seed_entry = Path(first.environment()["JAX_COMPILATION_CACHE_DIR"]) / "entry.bin"
    seed_entry.parent.mkdir(parents=True)
    seed_entry.write_bytes(b"seed")
    first.publish()
    remote_cache_dir = _only_remote_cache_dir(local_marin_prefix)
    first.close()

    archive_path = tmp_path / ARCHIVE_FILENAME
    payload = b"outside"
    with zipfile.ZipFile(archive_path, mode="w") as archive:
        archive.writestr("../escaped", payload)

    archive_digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    generation_id = archive_digest
    old_latest = json.loads((remote_cache_dir / LATEST_FILENAME).read_text())
    old_manifest_path = remote_cache_dir / GENERATIONS_DIR / old_latest["generation_id"] / MANIFEST_FILENAME
    manifest = json.loads(old_manifest_path.read_text())
    manifest.update(
        {
            "generation_id": generation_id,
            "archive_sha256": archive_digest,
            "archive_size_bytes": archive_path.stat().st_size,
            "source_size_bytes": len(payload),
            "entry_count": 1,
        }
    )
    generation = remote_cache_dir / GENERATIONS_DIR / generation_id
    generation.mkdir(parents=True)
    remote_archive = generation / ARCHIVE_FILENAME
    remote_archive.write_bytes(archive_path.read_bytes())
    (generation / MANIFEST_FILENAME).write_text(json.dumps(manifest))
    (remote_cache_dir / LATEST_FILENAME).write_text(json.dumps({"generation_id": generation_id}))

    second = _prepare_cache()
    try:
        assert not (tmp_path / "escaped").exists()
        assert not any(_local_cache_dir(second).rglob("*"))
    finally:
        second.close()


def test_cache_isolated_by_launcher_and_compile_identity(local_marin_prefix: Path) -> None:
    first = _prepare_cache()
    marker = Path(first.environment()["VLLM_CACHE_ROOT"]) / "marker"
    marker.parent.mkdir(parents=True)
    marker.write_text("compiled")
    first.publish()
    first.close()

    same = _prepare_cache()
    assert (Path(same.environment()["VLLM_CACHE_ROOT"]) / "marker").read_text() == "compiled"
    same.close()

    other_launcher = _prepare_cache(launcher_identity="cuda-vllm==0.25.1")
    assert not (Path(other_launcher.environment()["VLLM_CACHE_ROOT"]) / "marker").exists()
    other_launcher.close()

    other_args = _prepare_cache(extra_cli_args=("--dtype", "float16"))
    assert not (Path(other_args.environment()["VLLM_CACHE_ROOT"]) / "marker").exists()
    other_args.close()


def test_distributed_cache_restores_each_rank_after_the_leader_address_changes(local_marin_prefix: Path) -> None:
    def prepare(rank: int, address_args: tuple[str, ...]) -> VllmCompilationCache:
        return _prepare_cache(
            extra_cli_args=(*address_args, "--node-rank", str(rank), "--pipeline-parallel-size", "2"),
        )

    entry_name = "graph.bin"
    for rank in range(2):
        cache = prepare(rank, ("--master-addr", "10.0.0.1", "--data-parallel-address=10.0.0.1"))
        try:
            graph = Path(cache.environment()["VLLM_CACHE_ROOT"]) / entry_name
            graph.parent.mkdir(parents=True, exist_ok=True)
            graph.write_text(f"stage {rank}")
            cache.publish()
        finally:
            cache.close()

    for rank in range(2):
        cache = prepare(rank, ("--master_addr", "10.0.0.2", "-dpa=10.0.0.2"))
        try:
            graph = Path(cache.environment()["VLLM_CACHE_ROOT"]) / entry_name
            assert graph.read_text() == f"stage {rank}"
        finally:
            cache.close()


def test_chat_template_cache_identity_uses_content(
    local_marin_prefix: Path,
    tmp_path: Path,
) -> None:
    first_template = tmp_path / "first-template.jinja"
    second_template = tmp_path / "second-template.jinja"
    changed_template = tmp_path / "changed-template.jinja"
    first_template.write_text("{{ messages }}")
    second_template.write_text("{{ messages }}")
    changed_template.write_text("{{ messages[-1] }}")

    def prepare(template: Path) -> VllmCompilationCache:
        return VllmCompilationCache.prepare(
            launcher_identity="workspace",
            compile_identity=vllm_serving_compile_identity(
                model_name_or_path="test/model",
                extra_cli_args=("--chat-template", str(template)),
            ),
            environment={},
        )

    first = prepare(first_template)
    marker = Path(first.environment()["VLLM_CACHE_ROOT"]) / "marker"
    marker.parent.mkdir(parents=True)
    marker.write_text("compiled")
    first.publish()
    first.close()

    same_content = prepare(second_template)
    assert (Path(same_content.environment()["VLLM_CACHE_ROOT"]) / "marker").read_text() == "compiled"
    same_content.close()

    changed_content = prepare(changed_template)
    assert not (Path(changed_content.environment()["VLLM_CACHE_ROOT"]) / "marker").exists()
    changed_content.close()


def test_invalid_cache_entry_skips_publication(
    local_marin_prefix: Path,
) -> None:
    cache = _prepare_cache()
    outside = local_marin_prefix / "outside"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_bytes(b"not cache content")
    (_local_cache_dir(cache) / "unsafe-link").symlink_to(outside)

    cache.publish()
    cache.close()

    assert not list((local_marin_prefix / _REMOTE_CACHE_PREFIX).rglob(LATEST_FILENAME))


def test_cache_reference_round_trips_and_is_none_when_caller_managed(local_marin_prefix: Path) -> None:
    caller_managed = _prepare_cache(mode=VllmCompilationCacheMode.CALLER_MANAGED)
    assert caller_managed.reference() is None
    caller_managed.close()

    cache = _prepare_cache()
    try:
        reference = cache.reference()
        assert reference is not None
        assert reference.local_cache_dir == str(_local_cache_dir(cache))
        assert VllmCompilationCacheReference.model_validate_json(reference.model_dump_json()) == reference
    finally:
        cache.close()


def test_follower_restores_reference_without_publishing(local_marin_prefix: Path) -> None:
    leader = _prepare_cache()
    expected = _write_compiler_cache_entries(leader)
    leader.publish()
    reference = leader.reference()
    assert reference is not None
    remote_cache_dir = _only_remote_cache_dir(local_marin_prefix)
    # Leader and follower are different hosts; free this host's lock for the follower.
    leader.close()

    follower = VllmCompilationCache.restore_reference(reference)
    assert follower is not None
    assert follower.restored
    follower_dir = _local_cache_dir(follower)
    assert str(follower_dir) == reference.local_cache_dir
    _assert_compiler_cache_entries(follower, expected)

    (follower_dir / "xla" / "follower-only.bin").write_bytes(b"new follower entry")
    follower.publish()
    assert len(list((remote_cache_dir / GENERATIONS_DIR).iterdir())) == 1
    follower.close()
    assert not follower_dir.exists()


def test_follower_restore_keeps_files_workers_wrote_after_leader_timeout(
    local_marin_prefix: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    leader = _prepare_cache()
    _write_compiler_cache_entries(leader)
    leader.publish()
    reference = leader.reference()
    assert reference is not None
    leader.close()

    worker_file = Path(reference.local_cache_dir) / "xla" / "worker-entry.bin"
    real_extract = vllm_cache._extract_archive

    def extract_while_workers_write(archive_path, destination):
        # The leader timed out and launched vLLM; its Ray workers write here mid-restore.
        worker_file.parent.mkdir(parents=True)
        worker_file.write_bytes(b"worker entry")
        return real_extract(archive_path, destination)

    monkeypatch.setattr(vllm_cache, "_extract_archive", extract_while_workers_write)
    follower = VllmCompilationCache.restore_reference(reference)
    assert follower is not None
    try:
        assert not follower.restored
        assert worker_file.read_bytes() == b"worker entry"
        assert sorted(p.name for p in Path(reference.local_cache_dir).rglob("*")) == ["worker-entry.bin", "xla"]
    finally:
        follower.close()


def test_follower_restore_skips_a_workspace_workers_already_created(local_marin_prefix: Path) -> None:
    leader = _prepare_cache()
    _write_compiler_cache_entries(leader)
    leader.publish()
    reference = leader.reference()
    assert reference is not None
    leader.close()

    # The leader timed out and launched vLLM before this follower started restoring.
    worker_file = Path(reference.local_cache_dir) / "xla" / "worker-entry.bin"
    worker_file.parent.mkdir(parents=True)
    worker_file.write_bytes(b"worker entry")

    assert VllmCompilationCache.restore_reference(reference) is None
    assert worker_file.read_bytes() == b"worker entry"
    assert sorted(p.name for p in Path(reference.local_cache_dir).rglob("*")) == ["worker-entry.bin", "xla"]


def test_follower_reference_rejects_mismatched_key_and_path(local_marin_prefix: Path) -> None:
    leader = _prepare_cache()
    reference = leader.reference()
    assert reference is not None
    leader.close()

    with pytest.raises(ValueError, match="key does not match"):
        VllmCompilationCache.restore_reference(reference.model_copy(update={"cache_key": "0" * 64}))
    assert (
        VllmCompilationCache.restore_reference(reference.model_copy(update={"local_cache_dir": "/elsewhere/cache"}))
        is None
    )
