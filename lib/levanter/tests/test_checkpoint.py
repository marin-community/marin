# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import datetime
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections import OrderedDict
from contextlib import contextmanager
from datetime import timedelta

import equinox
import equinox as eqx
import fsspec
import haliax as hax
import jax
import jax.experimental.array_serialization.serialization as array_ser
import jax.tree_util as jtu
import levanter.checkpoint as checkpoint_module
import levanter.mpmd_checkpoint as mpmd_checkpoint
import levanter.tensorstore_serialization as tensorstore_serialization
import numpy as np
import optax
import pytest
from chex import assert_trees_all_close, assert_trees_all_equal
from fsspec.implementations.memory import MemoryFileSystem
from haliax import Axis
from jax import ShapeDtypeStruct
from jax import numpy as jnp
from rigging import telemetry
from rigging.filesystem.storage_path import StoragePath
from rigging.testing import RecordingTelemetryTransport, use_telemetry_transport
from levanter.testing.devices import use_test_devices
from levanter.testing.helpers import MLP, arrays_only, assert_trees_not_close, use_test_mesh

from levanter.callbacks import StepInfo
from levanter.checkpoint import (
    CheckpointCandidate,
    CheckpointDebugConfig,
    CheckpointRetention,
    Checkpointer,
    CheckpointerConfig,
    CheckpointInterval,
    load_checkpoint_metadata,
    discover_checkpoint_candidates,
    discover_latest_checkpoint,
    is_checkpoint_path,
    latest_checkpoint_path,
    load_checkpoint,
    load_checkpoint_or_initialize,
    resolve_checkpoint,
    save_checkpoint,
)
from levanter.trainer import TrainerConfig
from levanter.trainer_state import TrainerState
from levanter.utils import tree_utils


def _dummy_step_info(step):
    return StepInfo(
        state=TrainerState(
            # + 1 b/c step here is next step
            step=step + 1,
            model=None,
            optimizer=None,  # type: ignore
            opt_state=None,
            training_key=jax.random.PRNGKey(0),
            is_trainable=True,
            mp=None,
            model_averaging=None,
        ),
        loss=0.0,
        step_duration=0.0,
    )


def _on_step(checkpointer: Checkpointer, step: int, *, force: bool = False):
    info = _dummy_step_info(step)
    checkpointer.on_step(tree=info.state.saveable_state, step=info.step, force=force)


def _get_checkpoint_steps(checkpoint_dir):
    paths = list(pathlib.Path(checkpoint_dir).iterdir())
    return sorted([load_checkpoint_metadata(f)["step"] for f in paths])


def _write_checkpoint_metadata(path: pathlib.Path, *, step: int, timestamp: str, is_temporary: bool = False) -> None:
    path.mkdir(parents=True)
    with (path / "metadata.json").open("w") as f:
        json.dump({"step": step, "timestamp": timestamp, "is_temporary": is_temporary}, f)


class _DeleteDeniedMemoryFileSystem(MemoryFileSystem):
    protocol = "delete-denied"
    store: dict[str, bytes] = {}
    pseudo_dirs = [""]

    def rm(self, path, recursive=False, maxdepth=None):
        raise PermissionError("deletion denied")


def test_checkpoint_metadata_remote_commit_does_not_require_delete():
    fsspec.register_implementation("delete-denied", _DeleteDeniedMemoryFileSystem, clobber=True)
    _DeleteDeniedMemoryFileSystem.clear_instance_cache()
    checkpoint_path = "delete-denied://bucket/checkpoints/step-7"

    checkpoint_module._save_metadata(checkpoint_path, 7, False, {"model": "hero"})

    metadata = json.loads((StoragePath(checkpoint_path) / "metadata.json").read_text())
    assert metadata["step"] == 7
    assert metadata["is_temporary"] is False
    assert metadata["model"] == "hero"


def test_checkpoint_metadata_failed_publication_is_not_discoverable(monkeypatch):
    fsspec.register_implementation("delete-denied", _DeleteDeniedMemoryFileSystem, clobber=True)
    _DeleteDeniedMemoryFileSystem.clear_instance_cache()
    checkpoint_path = "delete-denied://bucket/failed-publication/step-8"
    StoragePath(checkpoint_path).mkdirs()

    @contextmanager
    def fail_on_close(self, mode="rb", **kwargs):
        # Buffer the object like a remote upload, then fail before publication at close.
        with io.StringIO() as buffer:
            yield buffer
            raise OSError("object publication failed")

    monkeypatch.setattr(StoragePath, "open", fail_on_close)

    with pytest.raises(OSError, match="object publication failed"):
        checkpoint_module._save_metadata(checkpoint_path, 8, False)

    assert not (StoragePath(checkpoint_path) / "metadata.json").exists()
    assert discover_latest_checkpoint("delete-denied://bucket/failed-publication") is None


def test_checkpointer_changing_policy():
    with tempfile.TemporaryDirectory(prefix="checkpoints") as tmpdir:
        checkpointer = Checkpointer(
            tmpdir,
            None,
            [
                CheckpointInterval(every=2, until=10),
                CheckpointInterval(every=5, until=20),
                CheckpointInterval(every=10, until=None),
            ],
        )

        for step in range(1, 50):
            _on_step(checkpointer, step)

        checkpointer.wait_until_finished()

        # ensure we saved the right checkpoints
        assert _get_checkpoint_steps(tmpdir) == [2, 4, 6, 8, 10, 15, 20, 30, 40]


def test_checkpointer_temporal_policy():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)

    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with tempfile.TemporaryDirectory(prefix="checkpoints") as tmpdir:
        checkpointer = Checkpointer(tmpdir, timedelta(seconds=tick), [], dt_now_injection=lambda: fake_now)

        _on_step(checkpointer, 0)
        advance_time(tick)
        _on_step(checkpointer, 1)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [1]

        advance_time(tick - 1)
        _on_step(checkpointer, 2)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [1]
        advance_time(1)
        _on_step(checkpointer, 3)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [3]


def test_checkpointer_mixed_policy():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)

    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with tempfile.TemporaryDirectory(prefix="checkpoints") as tmpdir:
        checkpointer = Checkpointer(
            tmpdir,
            timedelta(seconds=tick),
            [
                CheckpointInterval(every=2, until=10),
                CheckpointInterval(every=5, until=20),
                CheckpointInterval(every=10, until=None),
            ],
            dt_now_injection=lambda: fake_now,
        )

        _on_step(checkpointer, 0)
        advance_time(tick)
        _on_step(checkpointer, 1)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [1]

        advance_time(tick - 1)
        # time hasn't advanced enough, so we wouldn't save a checkpoint, but we do because of the interval
        _on_step(checkpointer, 2)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [2]

        advance_time(1)
        # time has advanced enough now from last temporal save, but we don't save a checkpoint because we just saved one
        _on_step(checkpointer, 3)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [2]

        for step in range(4, 11):
            advance_time(tick)
            _on_step(checkpointer, step)
            # we need this to stop a race condition

        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [2, 4, 6, 8, 10]

        advance_time(tick - 1)
        _on_step(checkpointer, 11)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [2, 4, 6, 8, 10]

        for step in range(12, 50):
            _on_step(checkpointer, step)
            advance_time(tick)

        # ensure we saved the right checkpoints
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [2, 4, 6, 8, 10, 15, 20, 30, 40, 49]  # 49 is last temporary checkpoint


def _make_state(step, key, depth=3):
    model = MLP(in_size=2, out_size=1, width_size=2, depth=depth, key=key)
    optim = optax.adam(1e-4)
    opt_state = optim.init(arrays_only(model))

    return TrainerState(step, model, optim, opt_state, key, is_trainable=True, mp=None, model_averaging=None)


def _save_non_ocdbt(state, checkpoint_path):
    """Save a state to disk without OCDBT (one tensorstore tree per array leaf)."""
    manager = array_ser.GlobalAsyncCheckpointManager()

    leaf_key_paths = tree_utils.leaf_key_paths(state, is_leaf=lambda x: x is None)
    paths = [f"{checkpoint_path}/{key_path.replace('.', '/')}" for key_path in jax.tree.leaves(leaf_key_paths)]

    arrays = [
        leaf.array if hasattr(leaf, "array") else leaf
        for leaf in jax.tree.leaves(state)
        if hasattr(leaf, "array") or jax.Array in type(leaf).__mro__
    ]

    filtered = [(a, p) for a, p in zip(arrays, paths) if equinox.is_array_like(a)]
    manager.serialize_with_paths([a for a, _ in filtered], [p for _, p in filtered])
    manager.wait_until_finished()

    metadata = {"step": int(state.step), "timestamp": datetime.datetime.now().isoformat(), "is_temporary": False}
    StoragePath(f"{checkpoint_path}/metadata.json").write_text(json.dumps(metadata))


def test_checkpoint_simple():
    key0 = jax.random.PRNGKey(0)
    key1 = jax.random.PRNGKey(1)

    initial_state = _make_state(10, key0)
    rep_state = _make_state(2, key1)

    assert_trees_not_close(initial_state.model, rep_state.model)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_checkpoint(
            initial_state,
            step=initial_state.step,
            checkpoint_path=tmpdir,
        )
        restored_state = load_checkpoint(
            rep_state,
            checkpoint_path=tmpdir,
        )

        assert_trees_all_equal(
            jax.tree_util.tree_leaves(arrays_only(restored_state.model)),
            jax.tree_util.tree_leaves(arrays_only(initial_state.model)),
        )
        assert all(np.isclose(restored_state.training_key, initial_state.training_key))
        assert restored_state.step == initial_state.step


def test_checkpoint_steps():
    key0 = jax.random.PRNGKey(0)
    key1 = jax.random.PRNGKey(1)

    optim = optax.adam(1e-4)

    initial_state = _make_state(10, key0)
    data = jax.random.uniform(key0, (2, 2))

    @eqx.filter_grad
    def loss_fn(model, data):
        m = jax.vmap(model)
        return jnp.mean(jnp.square(m(data)))

    state = initial_state
    for i in range(3):
        grad = loss_fn(state.model, data)
        updates, new_state = optim.update(grad, state.opt_state)
        model = eqx.apply_updates(state.model, updates)
        state = dataclasses.replace(state, step=state.step + 1, model=model, opt_state=new_state)

    assert_trees_not_close(state, initial_state)

    rep_state = _make_state(42, key1)
    assert_trees_not_close(state, rep_state)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_checkpoint(state, step=3, checkpoint_path=tmpdir)
        restored_state = load_checkpoint(rep_state, checkpoint_path=tmpdir)

        assert_trees_all_equal(
            jax.tree_util.tree_leaves(arrays_only(restored_state)),
            jax.tree_util.tree_leaves(arrays_only(state)),
        )


def test_checkpoint_discovery():
    with tempfile.TemporaryDirectory() as tempdir:
        save_checkpoint(dict(model=1, training_state=2), step=10, checkpoint_path=f"{tempdir}/step-10")
        save_checkpoint(dict(model=3, training_state=4), step=20, checkpoint_path=f"{tempdir}/step-20")
        save_checkpoint(dict(model=5, training_state=6), step=30, checkpoint_path=f"{tempdir}/step-30")

        latest = discover_latest_checkpoint(tempdir)
        assert latest == f"{tempdir}/step-30"

        assert discover_latest_checkpoint("file:///tmp/does-not-exist") is None


def test_checkpoint_discovery_across_multiple_paths():
    with tempfile.TemporaryDirectory() as permanent_dir, tempfile.TemporaryDirectory() as temp_dir:
        save_checkpoint(dict(model=1), step=10, checkpoint_path=f"{permanent_dir}/step-10", is_temporary=False)
        save_checkpoint(dict(model=2), step=15, checkpoint_path=f"{temp_dir}/step-15", is_temporary=True)

        # Without additional paths, only permanent_dir is searched
        latest_single = discover_latest_checkpoint(permanent_dir)
        assert latest_single == f"{permanent_dir}/step-10"

        # With additional paths, the newer checkpoint in temp_dir wins
        latest_both = discover_latest_checkpoint(permanent_dir, temp_dir)
        assert latest_both == f"{temp_dir}/step-15"


def test_checkpoint_candidate_discovery_sorts_by_numeric_step_before_timestamp():
    with tempfile.TemporaryDirectory() as tempdir:
        root = pathlib.Path(tempdir)
        _write_checkpoint_metadata(root / "step-9", step=9, timestamp="2021-01-03T00:00:00")
        _write_checkpoint_metadata(root / "step-10", step=10, timestamp="2021-01-01T00:00:00")
        _write_checkpoint_metadata(root / "incomplete", step=11, timestamp="2021-01-04T00:00:00")
        (root / "incomplete" / "metadata.json").unlink()

        candidates = discover_checkpoint_candidates(tempdir)

        assert candidates == [
            CheckpointCandidate(
                path=f"{tempdir}/step-9",
                step=9,
                timestamp=datetime.datetime(2021, 1, 3, 0, 0, 0),
                metadata={"step": 9, "timestamp": "2021-01-03T00:00:00", "is_temporary": False},
            ),
            CheckpointCandidate(
                path=f"{tempdir}/step-10",
                step=10,
                timestamp=datetime.datetime(2021, 1, 1, 0, 0, 0),
                metadata={"step": 10, "timestamp": "2021-01-01T00:00:00", "is_temporary": False},
            ),
        ]
        assert latest_checkpoint_path(tempdir) == f"{tempdir}/step-10"


def test_checkpoint_candidate_discovery_can_exclude_rejected_lineage_and_max_step():
    with tempfile.TemporaryDirectory() as good_dir, tempfile.TemporaryDirectory() as rejected_dir:
        _write_checkpoint_metadata(pathlib.Path(good_dir) / "step-100", step=100, timestamp="2021-01-01T00:00:00")
        _write_checkpoint_metadata(pathlib.Path(good_dir) / "step-120", step=120, timestamp="2021-01-02T00:00:00")
        _write_checkpoint_metadata(pathlib.Path(rejected_dir) / "step-130", step=130, timestamp="2021-01-03T00:00:00")

        candidates = discover_checkpoint_candidates(good_dir, rejected_dir, exclude_paths=[rejected_dir], max_step=110)

        assert [candidate.path for candidate in candidates] == [f"{good_dir}/step-100"]
        assert latest_checkpoint_path(good_dir, rejected_dir, exclude_paths=[rejected_dir], max_step=110) == (
            f"{good_dir}/step-100"
        )


def test_is_checkpoint_path_accepts_roots_and_leaves_but_not_incomplete_dirs():
    with tempfile.TemporaryDirectory() as tempdir:
        root = pathlib.Path(tempdir)
        _write_checkpoint_metadata(root / "run" / "step-10", step=10, timestamp="2021-01-01T00:00:00")
        (root / "run" / "step-10" / "model").mkdir()
        (root / "run" / "step-10" / "model" / "chunk.0").write_text("x")
        (root / "not-a-run" / "leftovers").mkdir(parents=True)

        assert is_checkpoint_path(f"{tempdir}/run")
        assert is_checkpoint_path(f"{tempdir}/run/step-10")
        assert not is_checkpoint_path(f"{tempdir}/not-a-run")
        assert not is_checkpoint_path(f"{tempdir}/never-written")


def test_checkpointer_temporary_base_path_routes_temp_checkpoints():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)
    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with tempfile.TemporaryDirectory() as permanent_dir, tempfile.TemporaryDirectory() as temp_dir:
        checkpointer = Checkpointer(
            permanent_dir,
            timedelta(seconds=tick),
            [CheckpointInterval(every=5, until=None)],
            temporary_base_path=temp_dir,
            dt_now_injection=lambda: fake_now,
        )

        # Step 0 doesn't save
        _on_step(checkpointer, 0)

        # Time-based save goes to temp_dir
        advance_time(tick)
        _on_step(checkpointer, 1)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(temp_dir) == [1]
        assert _get_checkpoint_steps(permanent_dir) == []

        # Step-based save goes to permanent_dir
        advance_time(tick)
        _on_step(checkpointer, 5)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(permanent_dir) == [5]
        # Old temp checkpoint should be deleted
        assert _get_checkpoint_steps(temp_dir) == []

        # Another time-based save goes to temp_dir
        advance_time(tick)
        _on_step(checkpointer, 6)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(temp_dir) == [6]
        assert _get_checkpoint_steps(permanent_dir) == [5]


def test_checkpointer_config_temporary_base_path():
    config = dataclasses.replace(
        CheckpointerConfig(),
        base_path="/tmp/test-perm",
        temporary_base_path="/tmp/test-temp",
        append_run_id_to_base_path=False,
    )
    assert config.expanded_path("run1") == "/tmp/test-perm"
    assert config.expanded_temporary_path("run1") == "/tmp/test-temp"

    config_with_run_id = dataclasses.replace(
        CheckpointerConfig(),
        base_path="/tmp/test-perm",
        temporary_base_path="/tmp/test-temp",
        append_run_id_to_base_path=True,
    )
    assert config_with_run_id.expanded_path("run1") == "/tmp/test-perm/run1"
    assert config_with_run_id.expanded_temporary_path("run1") == "/tmp/test-temp/run1"


def test_checkpointer_config_no_temporary_base_path():
    config = CheckpointerConfig()
    assert config.temporary_base_path is None
    assert config.expanded_temporary_path("run1") is None


def test_checkpointer_config_keep_none_means_no_step_policies(tmp_path):
    config = CheckpointerConfig(base_path=str(tmp_path / "checkpoints"), keep=None)
    checkpointer = config.create("run1")
    assert checkpointer.step_policies == []


def test_trainer_config_checkpoint_search_paths():
    config = dataclasses.replace(
        TrainerConfig(),
        checkpointer=CheckpointerConfig(
            base_path="/tmp/test-perm",
            temporary_base_path="/tmp/test-temp",
            append_run_id_to_base_path=True,
        ),
    )
    assert config.checkpoint_search_paths("run1") == ["/tmp/test-perm/run1", "/tmp/test-temp/run1"]

    multi_config = dataclasses.replace(
        config,
        load_checkpoint_path=["/tmp/test-perm/run1", "/tmp/test-temp/run1", "/tmp/test-old-temp"],
    )
    assert multi_config.checkpoint_search_paths("run1") == [
        "/tmp/test-perm/run1",
        "/tmp/test-temp/run1",
        "/tmp/test-old-temp",
    ]

    pinned_config = dataclasses.replace(config, load_checkpoint_path="/tmp/test-perm/run1/step-100")
    assert pinned_config.checkpoint_search_paths("run1") == ["/tmp/test-perm/run1/step-100"]


def test_checkpointer_config_propagates_debug_settings():
    config = CheckpointerConfig(
        base_path="/tmp/checkpoints",
        keep_last_temporary_checkpoints=3,
        debug=CheckpointDebugConfig(
            enabled=True,
            log_interval=12.5,
            dump_stacks_after=45.0,
            tracemalloc_frames=17,
            top_allocations=5,
            force_gc_before_serialize=False,
            flush_logs=False,
        ),
    )

    checkpointer = config.create("run-1")

    assert checkpointer.keep_last_temporary_checkpoints == 3
    assert checkpointer.debug.enabled is True
    assert checkpointer.debug.log_interval == 12.5
    assert checkpointer.debug.dump_stacks_after == 45.0
    assert checkpointer.debug.tracemalloc_frames == 17
    assert checkpointer.debug.top_allocations == 5
    assert checkpointer.debug.force_gc_before_serialize is False
    assert checkpointer.debug.flush_logs is False


def test_debug_checkpoint_exports_phase_and_staging_telemetry(tmp_path, monkeypatch):
    telemetry.shutdown(0)
    transport = RecordingTelemetryTransport()
    use_telemetry_transport(monkeypatch, transport)
    monkeypatch.setattr(
        tensorstore_serialization,
        "flush_debug_output",
        lambda logger: pytest.fail("flush_logs=False forced TensorStore log output"),
    )
    telemetry.configure(endpoint="http://finelog/v1/telemetry", service="levanter", attributes={"run_id": "run-42"})

    try:
        save_checkpoint(
            {"weight": np.arange(8, dtype=np.float32)},
            step=7,
            checkpoint_path=tmp_path / "checkpoint",
            debug=CheckpointDebugConfig(
                enabled=True,
                tracemalloc_frames=None,
                force_gc_before_serialize=False,
                top_allocations=0,
                flush_logs=False,
            ),
        )
        telemetry.shutdown()
    finally:
        telemetry.shutdown(0)

    checkpoint_records = [record for record in transport.records if record["name"].startswith("checkpoint_")]
    values_by_name = {record["name"]: record["value"] for record in checkpoint_records}
    assert values_by_name["checkpoint_staged_host_bytes"] == 32

    phase_records = [record for record in checkpoint_records if record["name"] == "checkpoint_phase_duration_seconds"]
    assert {record["attributes"]["phase"] for record in phase_records} == {
        "starting",
        "filesystem_ready",
        "tensorstore_serialize",
        "async_commit_in_flight",
        "metadata_write",
    }
    total_record = next(
        record for record in checkpoint_records if record["name"] == "checkpoint_total_duration_seconds"
    )
    assert total_record["attributes"]["status"] == "completed"
    assert total_record["value"] >= max(record["value"] for record in phase_records)
    assert all(record["attributes"]["checkpoint_step"] == "7" for record in checkpoint_records)
    assert all(record["attributes"]["source_temporality"] == "current_snapshot" for record in checkpoint_records)


def test_debug_checkpoint_nonprimary_process_finishes_local_telemetry(tmp_path, monkeypatch):
    telemetry.shutdown(0)
    transport = RecordingTelemetryTransport()
    use_telemetry_transport(monkeypatch, transport)
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    telemetry.configure(endpoint="http://finelog/v1/telemetry", service="levanter", attributes={"run_id": "run-42"})

    try:
        save_checkpoint(
            {"weight": np.arange(8, dtype=np.float32)},
            step=7,
            checkpoint_path=tmp_path / "checkpoint",
            debug=CheckpointDebugConfig(
                enabled=True,
                tracemalloc_frames=None,
                force_gc_before_serialize=False,
                top_allocations=0,
                flush_logs=False,
            ),
        )
        telemetry.shutdown()
    finally:
        telemetry.shutdown(0)

    checkpoint_records = [record for record in transport.records if record["name"].startswith("checkpoint_")]
    assert "async_commit_in_flight" in {
        record["attributes"]["phase"]
        for record in checkpoint_records
        if record["name"] == "checkpoint_phase_duration_seconds"
    }
    assert not any(record["name"] == "checkpoint_total_duration_seconds" for record in checkpoint_records)


def test_debug_checkpoint_nonprimary_serialization_failure_omits_total_telemetry(tmp_path, monkeypatch):
    telemetry.shutdown(0)
    transport = RecordingTelemetryTransport()
    use_telemetry_transport(monkeypatch, transport)
    monkeypatch.setattr(jax, "process_index", lambda: 1)

    def fail_serialization(*args, **kwargs):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(checkpoint_module, "tree_serialize_leaves_tensorstore", fail_serialization)
    telemetry.configure(endpoint="http://finelog/v1/telemetry", service="levanter", attributes={"run_id": "run-42"})

    try:
        with pytest.raises(RuntimeError, match="serialization failed"):
            save_checkpoint(
                {"weight": np.arange(8, dtype=np.float32)},
                step=7,
                checkpoint_path=tmp_path / "checkpoint",
                debug=CheckpointDebugConfig(
                    enabled=True,
                    tracemalloc_frames=None,
                    force_gc_before_serialize=False,
                    top_allocations=0,
                    flush_logs=False,
                ),
            )
        telemetry.shutdown()
    finally:
        telemetry.shutdown(0)

    checkpoint_records = [record for record in transport.records if record["name"].startswith("checkpoint_")]
    assert not any(record["name"] == "checkpoint_total_duration_seconds" for record in checkpoint_records)


def test_checkpointer_config_rejects_invalid_debug_tracemalloc_settings():
    with pytest.raises(AssertionError, match="checkpoint debug tracemalloc_frames must be positive"):
        CheckpointerConfig(debug=CheckpointDebugConfig(tracemalloc_frames=0))


def test_checkpointer_deletes_previous_checkpoints():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)

    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpointer = Checkpointer(
            tmpdir,
            timedelta(seconds=tick),
            [
                CheckpointInterval(every=5, until=20),
                CheckpointInterval(every=10, until=None),
            ],
            dt_now_injection=lambda: fake_now,
        )

        _on_step(checkpointer, 0)
        advance_time(tick)
        for i in range(1, 6):
            _on_step(checkpointer, i)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [5]
        advance_time(tick)
        _on_step(checkpointer, 6)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [5, 6]

        # now make a new one and ensure it deletes the old one
        checkpointer = Checkpointer(
            tmpdir,
            timedelta(seconds=tick),
            [
                CheckpointInterval(every=5, until=20),
                CheckpointInterval(every=10, until=None),
            ],
            dt_now_injection=lambda: fake_now,
        )

        _on_step(checkpointer, 7)
        advance_time(tick)
        _on_step(checkpointer, 8)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [5, 8]

        # now make sure if we don't enable deleting old checkpoints, it doesn't delete them
        checkpointer = Checkpointer(
            tmpdir,
            timedelta(seconds=tick),
            [
                CheckpointInterval(every=20, until=None),
            ],
            dt_now_injection=lambda: fake_now,
            delete_old_temp_checkpoints=False,
        )

        _on_step(checkpointer, 9)
        advance_time(tick)
        _on_step(checkpointer, 10)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [5, 8, 10]


def test_checkpointer_deletes_previous_checkpoints_under_relative_base_paths():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)

    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with tempfile.TemporaryDirectory(dir=".") as tmpdir:
        # remove ./ if present because tensorstore doesn't like it
        tmpdir = os.path.normpath(tmpdir)
        print(f"tmpdir is {tmpdir}")
        checkpointer = Checkpointer(
            tmpdir,
            timedelta(seconds=tick),
            [],
            dt_now_injection=lambda: fake_now,
        )

        # step 0 doesn't save a checkpoint
        _on_step(checkpointer, 0)

        advance_time(tick)
        _on_step(checkpointer, 1)
        checkpointer.wait_until_finished()
        # step 1 should save a checkpoint
        assert _get_checkpoint_steps(tmpdir) == [1]

        advance_time(tick)
        _on_step(checkpointer, 2)
        checkpointer.wait_until_finished()
        # step 2 should delete step 1 if we're handling relative paths properly
        assert _get_checkpoint_steps(tmpdir) == [2]


def test_checkpointer_keeps_configured_temporary_checkpoints_after_save():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)
    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with tempfile.TemporaryDirectory(prefix="checkpoints") as tmpdir:
        checkpointer = Checkpointer(
            tmpdir,
            timedelta(seconds=tick),
            [],
            dt_now_injection=lambda: fake_now,
            keep_last_temporary_checkpoints=2,
        )

        _on_step(checkpointer, 0)

        advance_time(tick)
        _on_step(checkpointer, 1)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [1]

        advance_time(tick)
        _on_step(checkpointer, 2)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [1, 2]

        advance_time(tick)
        _on_step(checkpointer, 3)
        checkpointer.wait_until_finished()
        assert _get_checkpoint_steps(tmpdir) == [2, 3]


def test_checkpointer_keep_zero_deletes_temporary_checkpoint_after_commit():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)
    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with tempfile.TemporaryDirectory(prefix="checkpoints") as tmpdir:
        checkpointer = Checkpointer(
            tmpdir,
            timedelta(seconds=tick),
            [],
            dt_now_injection=lambda: fake_now,
            keep_last_temporary_checkpoints=0,
        )

        _on_step(checkpointer, 0)

        advance_time(tick)
        _on_step(checkpointer, 1)
        checkpointer.wait_until_finished()

        assert _get_checkpoint_steps(tmpdir) == []


def test_checkpointer_discovers_temporary_checkpoints_across_base_paths_for_retention():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)
    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with tempfile.TemporaryDirectory() as permanent_dir, tempfile.TemporaryDirectory() as temp_dir:
        save_checkpoint(dict(model=1), step=2, checkpoint_path=f"{permanent_dir}/step-2", is_temporary=True)
        save_checkpoint(dict(model=2), step=8, checkpoint_path=f"{permanent_dir}/step-8", is_temporary=True)
        save_checkpoint(dict(model=3), step=9, checkpoint_path=f"{permanent_dir}/step-9", is_temporary=False)
        save_checkpoint(dict(model=4), step=7, checkpoint_path=f"{temp_dir}/step-7", is_temporary=True)

        checkpointer = Checkpointer(
            permanent_dir,
            timedelta(seconds=tick),
            [],
            temporary_base_path=temp_dir,
            dt_now_injection=lambda: fake_now,
            keep_last_temporary_checkpoints=2,
        )

        _on_step(checkpointer, 0)
        advance_time(tick)
        _on_step(checkpointer, 10)
        checkpointer.wait_until_finished()

        assert _get_checkpoint_steps(permanent_dir) == [8, 9]
        assert _get_checkpoint_steps(temp_dir) == [10]


def test_checkpointer_rejects_negative_keep_last_temporary_checkpoints(tmp_path):
    with pytest.raises(ValueError, match="keep_last_temporary_checkpoints must be non-negative"):
        Checkpointer(tmp_path / "checkpoints", None, [], keep_last_temporary_checkpoints=-1)

    with pytest.raises(ValueError, match="keep_last_temporary_checkpoints must be non-negative"):
        CheckpointerConfig(keep_last_temporary_checkpoints=-1)


def test_checkpointer_force_save_uses_permanent_path_even_when_time_policy_elapsed():
    fake_now = datetime.datetime(2021, 1, 1, 0, 0, 0)
    tick = 10

    def advance_time(delta_seconds):
        nonlocal fake_now
        fake_now += timedelta(seconds=delta_seconds)

    with (
        tempfile.TemporaryDirectory(prefix="checkpoints") as permanent_dir,
        tempfile.TemporaryDirectory(prefix="temp_checkpoints") as temporary_dir,
    ):
        checkpointer = Checkpointer(
            permanent_dir,
            timedelta(seconds=tick),
            [],
            temporary_base_path=temporary_dir,
            dt_now_injection=lambda: fake_now,
        )

        _on_step(checkpointer, 0)

        advance_time(tick)
        _on_step(checkpointer, 1, force=True)
        checkpointer.wait_until_finished()

        assert _get_checkpoint_steps(permanent_dir) == [1]
        assert list(pathlib.Path(temporary_dir).iterdir()) == []


def test_checkpointer_commits_application_metadata_with_every_save(tmp_path):
    config = CheckpointerConfig(
        base_path=str(tmp_path / "checkpoints"),
        temporary_base_path=str(tmp_path / "temporary"),
        save_interval=None,
        keep=None,
        keep_last_temporary_checkpoints=1,
    )
    checkpointer = config.create("run1", metadata={"placement": {"fingerprint": "abc"}})
    state = {"model": jnp.asarray([1.0, 2.0])}

    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    checkpointer.on_step(tree=state, step=1)
    checkpointer.wait_until_finished()
    temporary = load_checkpoint_metadata(str(tmp_path / "temporary" / "run1" / "step-1"))
    assert (temporary["placement"], temporary["is_temporary"]) == ({"fingerprint": "abc"}, True)

    checkpointer.save_final_checkpoint(tree=state, step=2)
    permanent = load_checkpoint_metadata(str(tmp_path / "checkpoints" / "run1" / "step-2"))
    assert (permanent["placement"], permanent["step"]) == ({"fingerprint": "abc"}, 2)


def test_preemption_checkpoint_preserves_milestones_and_reuses_committed_recovery(tmp_path):
    permanent = tmp_path / "checkpoints"
    rolling = tmp_path / "rolling"
    policies = [CheckpointInterval(every=2, until=2)]
    checkpointer = Checkpointer(permanent, None, policies, temporary_base_path=rolling)
    checkpointer.save_final_checkpoint(tree={"model": jnp.asarray(1)}, step=1)

    milestone = {"model": jnp.asarray(2)}
    checkpointer.save_preemption_checkpoint(tree=milestone, step=2)
    assert latest_checkpoint_path(permanent, rolling) == str(permanent / "step-1")
    checkpointer.on_step(tree=milestone, step=2)
    checkpointer.wait_until_finished()
    assert latest_checkpoint_path(permanent, rolling) == str(permanent / "step-2")

    state = {"model": jnp.asarray(3)}
    checkpointer.save_preemption_checkpoint(tree=state, step=3)
    recovered = latest_checkpoint_path(permanent, rolling)
    assert recovered == str(rolling / "step-3")
    assert load_checkpoint_metadata(recovered)["is_temporary"]
    assert not (permanent / "step-3").exists()

    restarted = Checkpointer(permanent, None, policies, temporary_base_path=rolling)
    template = {"model": jnp.asarray(0)}
    restarted.save_preemption_checkpoint(tree={"model": jnp.asarray(99)}, step=3)
    assert_trees_all_equal(load_checkpoint(template, recovered), state)

    restarted.save_final_checkpoint(tree=state, step=3)
    restarted.wait_until_finished()
    final = latest_checkpoint_path(permanent, rolling)
    assert final == str(permanent / "step-3")
    assert not load_checkpoint_metadata(final)["is_temporary"]
    assert_trees_all_equal(load_checkpoint(template, final), state)


def test_final_checkpoint_waits_for_pending_temporary_save_and_restores_completed_state(tmp_path):
    permanent_path = tmp_path / "checkpoints"
    temporary_path = tmp_path / "temporary"
    checkpointer = Checkpointer(permanent_path, None, [], temporary_base_path=temporary_path)
    state = {
        "step": jnp.asarray(3),
        "data_position": jnp.asarray(48),
        "model": jnp.asarray([1.0, 2.0]),
        "optimizer": jnp.asarray([0.1, 0.2]),
    }

    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    checkpointer.on_step(tree=state, step=3)
    checkpointer.save_final_checkpoint(tree=state, step=3)

    path = latest_checkpoint_path(permanent_path)
    assert path == str(permanent_path / "step-3")
    restored = load_checkpoint(jax.tree.map(jnp.zeros_like, state), path)
    assert_trees_all_equal(restored, state)
    assert load_checkpoint_metadata(path)["is_temporary"] is False


def test_checkpoint_promotion_preserves_model_metadata(tmp_path):
    class Model:
        def checkpoint_metadata(self):
            return {"outputs": 2}

    checkpointer = Checkpointer(tmp_path, None, [], metadata={"format": "test"})
    state = {"model": jnp.asarray([1.0, 2.0])}
    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    checkpointer.on_step(tree=state, step=1, metadata_provider=Model())
    checkpointer.wait_until_finished()

    temporary = resolve_checkpoint(tmp_path)
    assert temporary.path == str(tmp_path / "step-1")
    assert temporary.metadata["is_temporary"] is True
    assert temporary.metadata["outputs"] == 2

    checkpointer.save_final_checkpoint(tree=state, step=1)
    permanent = resolve_checkpoint(temporary.path)
    assert permanent.metadata["is_temporary"] is False
    assert permanent.metadata["outputs"] == 2
    assert permanent.metadata["format"] == "test"


_FORCED_SAVE_CRASH_SCRIPT = """
import builtins
import os
import sys

import jax.numpy as jnp

from levanter.checkpoint import Checkpointer, CheckpointRetention

checkpoint_dir, restart = sys.argv[1], sys.argv[2] == "restart"
state = {"model": jnp.arange(4.0)}
checkpointer = Checkpointer(checkpoint_dir, None, [])
if not restart:
    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    checkpointer.on_step(tree=state, step=1)
    checkpointer.wait_until_finished()

original_open = builtins.open

def crash_on_manifest_open(file, mode="r", *args, **kwargs):
    handle = original_open(file, mode, *args, **kwargs)
    path = os.fspath(file)
    if "w" in mode and os.path.basename(os.path.dirname(path)) == "step-1":
        if os.path.basename(path).startswith("manifest.json"):
            os._exit(137)
    return handle

builtins.open = crash_on_manifest_open
checkpointer.on_step(tree=state, step=1, force=True)
checkpointer.wait_until_finished()
"""


@pytest.mark.parametrize("restart", [False, True])
def test_forced_checkpoint_save_preserves_latest_checkpoint(tmp_path, restart):
    checkpoint_dir = tmp_path / "checkpoints"
    state = {"model": jnp.arange(4.0)}
    if restart:
        checkpointer = Checkpointer(checkpoint_dir, None, [])
        checkpointer.on_step(tree=state, step=1, force=True)
        checkpointer.wait_until_finished()

    result = subprocess.run(
        [sys.executable, "-c", _FORCED_SAVE_CRASH_SCRIPT, str(checkpoint_dir), "restart" if restart else "default"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == (137 if restart else 0), result.stderr
    path = latest_checkpoint_path(checkpoint_dir)
    assert path == str(checkpoint_dir / "step-1")
    restored = load_checkpoint(jax.tree.map(jnp.zeros_like, state), path)
    assert_trees_all_equal(restored, state)
    if not restart:
        assert load_checkpoint_metadata(path)["is_temporary"] is False


def test_fresh_checkpointer_force_saves_step_zero(tmp_path):
    state = {"model": jnp.arange(4.0)}
    checkpointer = Checkpointer(tmp_path, None, [])
    checkpointer.on_step(tree=state, step=0, force=True)
    checkpointer.wait_until_finished()

    path = latest_checkpoint_path(tmp_path)
    assert path == str(tmp_path / "step-0")
    restored = load_checkpoint(jax.tree.map(jnp.zeros_like, state), path)
    assert_trees_all_equal(restored, state)


def test_checkpointer_coalesces_requests_into_one_temporary_checkpoint(tmp_path):
    permanent_path = tmp_path / "checkpoints"
    temporary_path = tmp_path / "temporary"
    checkpointer = Checkpointer(
        permanent_path,
        None,
        [],
        temporary_base_path=temporary_path,
    )

    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    _on_step(checkpointer, 1)
    _on_step(checkpointer, 2)
    checkpointer.wait_until_finished()

    assert _get_checkpoint_steps(temporary_path) == [1]
    assert not permanent_path.exists()


def test_requested_checkpoint_does_not_downgrade_scheduled_permanent_checkpoint(tmp_path):
    permanent_path = tmp_path / "checkpoints"
    temporary_path = tmp_path / "temporary"
    checkpointer = Checkpointer(
        permanent_path,
        None,
        [CheckpointInterval(every=1)],
        temporary_base_path=temporary_path,
    )

    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    _on_step(checkpointer, 1)
    checkpointer.wait_until_finished()

    assert _get_checkpoint_steps(permanent_path) == [1]
    assert not temporary_path.exists()


def test_permanent_request_saves_permanent_checkpoint_and_prunes_temporaries(tmp_path):
    permanent_path = tmp_path / "checkpoints"
    temporary_path = tmp_path / "temporary"
    checkpointer = Checkpointer(
        permanent_path,
        None,
        [],
        temporary_base_path=temporary_path,
    )

    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    _on_step(checkpointer, 1)
    checkpointer.wait_until_finished()
    assert _get_checkpoint_steps(temporary_path) == [1]

    # A temporary request made in the same step does not downgrade the permanent one.
    checkpointer.request_checkpoint(CheckpointRetention.PERMANENT)
    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    _on_step(checkpointer, 2)
    checkpointer.wait_until_finished()

    assert _get_checkpoint_steps(permanent_path) == [2]
    metadata = json.loads((permanent_path / "step-2" / "metadata.json").read_text())
    assert metadata["is_temporary"] is False
    assert _get_checkpoint_steps(temporary_path) == []


@pytest.mark.multidevice
@pytest.mark.parametrize("restore", [False, True])
def test_checkpoint_initialization_uses_callers_axis_mapping(tmp_path, restore):
    hidden = Axis("hidden", 8)

    def init_fn():
        return {"weight": hax.zeros(hidden), "moment": hax.zeros(hidden)}

    initialize = load_checkpoint_or_initialize(
        init_fn, [tmp_path], is_checkpointed={"weight": True, "moment": False}, do_load=restore, discover_latest=False
    )
    with use_test_devices(2) as devices:
        mesh = jax.sharding.Mesh(np.array(devices), ("data",))
        with hax.partitioning.set_mesh(mesh):
            if restore:
                save_checkpoint({"weight": hax.ones(hidden)}, step=0, checkpoint_path=tmp_path)
            with hax.axis_mapping({"hidden": "data"}):
                state = initialize()
            np.testing.assert_array_equal(state["weight"].array, np.full(8, float(restore)))
            np.testing.assert_array_equal(state["moment"].array, np.zeros(8))
            for leaf in state.values():
                assert leaf.array.sharding.spec == jax.sharding.PartitionSpec("data")


def test_checkpoint_preserves_ordered_mapping_keys(tmp_path):
    state = OrderedDict(z=jnp.array(1), a=jnp.array(2))
    save_checkpoint(state, step=0, checkpoint_path=tmp_path)
    restored = load_checkpoint({"a": jnp.array(0), "z": jnp.array(0)}, tmp_path)
    assert restored["a"] == 2
    assert restored["z"] == 1


def test_checkpoint_round_trips_registered_dataclass_with_optional_array(tmp_path):
    @jtu.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class Layer:
        weight: jax.Array
        bias: jax.Array | None = None

    save_checkpoint({"layer": Layer(jnp.arange(4))}, step=0, checkpoint_path=tmp_path)
    restored = load_checkpoint({"layer": Layer(jnp.zeros(4, dtype=jnp.int32))}, tmp_path)
    np.testing.assert_array_equal(restored["layer"].weight, np.arange(4))
    assert restored["layer"].bias is None


def test_load_checkpoint_rejects_mismatched_named_axis_size(tmp_path):
    with use_test_mesh():
        save_checkpoint({"weight": hax.arange(Axis("hidden", 4))}, step=0, checkpoint_path=tmp_path)
        with pytest.raises(ValueError):
            load_checkpoint({"weight": hax.arange(Axis("hidden", 8))}, tmp_path, allow_partial=True)


def test_load_filtered_named_arrays_from_subpath(tmp_path):
    hidden = Axis("hidden", 4)
    model = {"weight": hax.arange(hidden), "bias": hax.ones(hidden)}
    with use_test_mesh():
        save_checkpoint({"model": model}, step=0, checkpoint_path=tmp_path)
        template = eqx.filter(jax.eval_shape(lambda: model), {"weight": True, "bias": False})
        restored = load_checkpoint(template, tmp_path, subpath="model")
    np.testing.assert_array_equal(restored["weight"].array, np.arange(4))
    assert restored["weight"].axes == (hidden,)
    assert restored["bias"].array is None


def test_load_from_checkpoint_or_initialize():
    In = Axis("in", 2)
    Out = Axis("out", 1)

    def init_fn(key):
        return hax.nn.MLP.init(In, Out, 2, 1, key=key, use_bias=False, use_final_bias=False)

    with use_test_mesh(), tempfile.TemporaryDirectory() as tmpdir:
        k0 = jax.random.PRNGKey(0)
        k1 = jax.random.PRNGKey(1)
        model0 = eqx.filter_jit(init_fn)(k0)
        model1 = eqx.filter_jit(init_fn)(k1)

        is_checkpointed = hax.tree_util.tree_map(lambda _: False, model0)
        is_checkpointed = eqx.tree_at(lambda t: t.layers[-1], is_checkpointed, replace=True)
        is_checkpointed1 = hax.tree_util.tree_map(lambda _: False, model1)
        is_checkpointed1 = eqx.tree_at(lambda t: t.layers[-1], is_checkpointed1, replace=True)

        filtered = eqx.filter(model0, is_checkpointed)
        save_checkpoint(filtered, step=0, checkpoint_path=tmpdir)

        loaded = load_checkpoint_or_initialize(init_fn, [tmpdir], is_checkpointed=is_checkpointed, donate_args=False)(
            k1
        )
        assert not any(jax.tree_util.tree_leaves(eqx.filter(loaded, lambda x: isinstance(x, ShapeDtypeStruct))))

        latest_checkpoint = discover_latest_checkpoint(tmpdir)
        assert latest_checkpoint is not None
        loaded2 = load_checkpoint(eqx.filter(model1, is_checkpointed), latest_checkpoint)
        loaded2 = eqx.combine(loaded2, model1)

        assert_trees_all_equal(
            jax.tree_util.tree_leaves(arrays_only(loaded)),
            jax.tree_util.tree_leaves(arrays_only(loaded2)),
        )

        assert_trees_all_equal(
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(loaded, is_checkpointed))),
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(model0, is_checkpointed))),
        )

        assert_trees_not_close(
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(loaded, is_checkpointed, inverse=True))),
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(model0, is_checkpointed, inverse=True))),
        )

        assert_trees_not_close(
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(loaded, is_checkpointed))),
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(model1, is_checkpointed))),
        )

        assert_trees_all_equal(
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(loaded, is_checkpointed, inverse=True))),
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(model1, is_checkpointed1, inverse=True))),
        )


def test_load_from_checkpoint_or_initialize_searches_additional_paths():
    In = Axis("in", 2)
    Out = Axis("out", 1)

    def init_fn(key):
        return hax.nn.MLP.init(In, Out, 2, 1, key=key, use_bias=False, use_final_bias=False)

    with use_test_mesh(), tempfile.TemporaryDirectory() as permanent_dir, tempfile.TemporaryDirectory() as temp_dir:
        k0 = jax.random.PRNGKey(0)
        k1 = jax.random.PRNGKey(1)
        model0 = eqx.filter_jit(init_fn)(k0)
        model1 = eqx.filter_jit(init_fn)(k1)

        is_checkpointed = hax.tree_util.tree_map(lambda _: False, model0)
        is_checkpointed = eqx.tree_at(lambda t: t.layers[-1], is_checkpointed, replace=True)

        filtered = eqx.filter(model0, is_checkpointed)
        save_checkpoint(filtered, step=0, checkpoint_path=temp_dir)

        loaded = load_checkpoint_or_initialize(
            init_fn,
            [permanent_dir, temp_dir],
            is_checkpointed=is_checkpointed,
            donate_args=False,
        )(k1)

        assert_trees_all_equal(
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(loaded, is_checkpointed))),
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(model0, is_checkpointed))),
        )
        assert_trees_all_equal(
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(loaded, is_checkpointed, inverse=True))),
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(model1, is_checkpointed, inverse=True))),
        )


def test_load_from_checkpoint_or_initialize_works_if_file_not_found():
    In = Axis("in", 2)
    Out = Axis("out", 1)

    def init_fn(key):
        return hax.nn.MLP.init(In, Out, 2, 3, key=key)

    with use_test_mesh():
        k0 = jax.random.PRNGKey(0)
        k1 = jax.random.PRNGKey(1)
        model0 = init_fn(k0)
        model1 = init_fn(k1)

        is_checkpointed = jtu.tree_map(lambda _: False, model0)
        is_checkpointed = eqx.tree_at(lambda t: t.layers[-1], is_checkpointed, replace=True)

        loaded = load_checkpoint_or_initialize(
            init_fn, ["kanmfklafnmjlkanfjklanfjkh"], is_checkpointed=is_checkpointed
        )(k1)

        assert not any(jax.tree_util.tree_leaves(eqx.filter(loaded, lambda x: isinstance(x, ShapeDtypeStruct))))
        # should be the same as model1
        # on TPU, there's a very slight difference for some reason
        assert_trees_all_close(
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(loaded, is_checkpointed))),
            jax.tree_util.tree_leaves(arrays_only(eqx.filter(model1, is_checkpointed))),
        )


def test_load_from_checkpoint_allows_partial_checkpoints():
    In = Axis("in", 2)
    Out = Axis("out", 1)

    class MyModule(eqx.Module):
        a: hax.NamedArray
        b: hax.NamedArray | None

    def init_fn(key, use_b):
        k_a, k_b = jax.random.split(key)
        return MyModule(a=hax.random.normal(k_a, (In, Out)), b=hax.random.normal(k_b, (In, Out)) if use_b else None)

    is_checkpointed = True

    with use_test_mesh(), tempfile.TemporaryDirectory() as tmpdir:
        k0 = jax.random.PRNGKey(0)
        k1 = jax.random.PRNGKey(1)
        model0 = init_fn(k0, False)
        model1 = init_fn(k1, True)

        save_checkpoint(eqx.filter(model0, is_checkpointed), step=0, checkpoint_path=tmpdir)

        loaded = load_checkpoint_or_initialize(
            init_fn,
            [tmpdir],
            is_checkpointed=is_checkpointed,
            allow_partial=True,
        )(k1, True)

        assert not any(jax.tree_util.tree_leaves(eqx.filter(loaded, lambda x: isinstance(x, ShapeDtypeStruct))))
        assert hax.all(hax.equal(loaded.a, model0.a))
        assert loaded.b is not None
        assert hax.all(hax.equal(loaded.b, model1.b))


def test_ocdbt_merges_files():
    """OCDBT should coalesce per-array files into a manifest plus a handful of data blobs.

    The absolute number of OCDBT ``d/`` data blobs is decided by tensorstore's internal
    chunking and varies run to run, so we assert on what the test actually cares about: a
    ``manifest.ocdbt`` exists and OCDBT produces materially fewer files than a non-OCDBT
    save of the same state.
    """

    for depth in [1, 5, 20]:
        key0 = jax.random.PRNGKey(0)
        state = _make_state(10, key0, depth=depth)

        with tempfile.TemporaryDirectory() as ocdbt_dir, tempfile.TemporaryDirectory() as plain_dir:
            save_checkpoint(state, step=state.step, checkpoint_path=ocdbt_dir)
            _save_non_ocdbt(state, plain_dir)

            ocdbt_count = sum(1 for path in pathlib.Path(ocdbt_dir).rglob("*") if path.is_file())
            plain_count = sum(1 for path in pathlib.Path(plain_dir).rglob("*") if path.is_file())

            manifests = list(pathlib.Path(ocdbt_dir).rglob("manifest.ocdbt"))
            assert manifests, "OCDBT manifest.ocdbt file should exist in checkpoint"
            assert ocdbt_count < plain_count, (
                f"OCDBT should coalesce files (depth={depth}): "
                f"ocdbt={ocdbt_count} not fewer than non-ocdbt={plain_count}"
            )


def test_backward_compatibility_with_ocdbt():
    """Test that we can load old non-OCDBT checkpoints with new OCDBT-enabled code."""
    key0 = jax.random.PRNGKey(0)
    key1 = jax.random.PRNGKey(1)

    initial_state = _make_state(10, key0)
    rep_state = _make_state(2, key1)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Save with old format by directly using serialize_with_paths (non-OCDBT)
        _save_non_ocdbt(initial_state, tmpdir)

        # Now try to load it with the new OCDBT-enabled code
        restored_state = load_checkpoint(
            rep_state,
            checkpoint_path=tmpdir,
        )

        # Verify the data was loaded correctly
        assert_trees_all_equal(
            jax.tree_util.tree_leaves(arrays_only(restored_state.model)),
            jax.tree_util.tree_leaves(arrays_only(initial_state.model)),
        )
        assert all(np.isclose(restored_state.training_key, initial_state.training_key))
        assert restored_state.step == initial_state.step


@pytest.mark.tpu
def test_mpmd_checkpoint_uses_standard_format_across_destination_shardings(tmp_path):
    devices = np.array(jax.devices())
    mesh = jax.sharding.Mesh(devices, ("data",))
    source_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    target_mesh = jax.sharding.Mesh(devices[:1], ("stage",))
    target_sharding = jax.sharding.NamedSharding(target_mesh, jax.sharding.PartitionSpec())
    weights = np.arange(8 * len(devices), dtype=np.float32)
    state = {
        "weights": jax.device_put(weights, source_sharding),
        "progress": {"step": jax.device_put(np.array(7, dtype=np.int32), target_sharding)},
        "unused": None,
    }
    path = str(tmp_path / "step-7")
    save_checkpoint(mpmd_checkpoint.checkpoint_arrays(state), 7, path)
    assert discover_latest_checkpoint(tmp_path) == path

    templates = {
        "weights": jax.ShapeDtypeStruct(weights.shape, weights.dtype, sharding=target_sharding),
        "progress": {"step": jax.ShapeDtypeStruct((), np.int32, sharding=target_sharding)},
        "unused": None,
    }
    restored = mpmd_checkpoint.restore_checkpoint(
        templates, path, jax.tree.map(lambda value: value.sharding, templates)
    )
    np.testing.assert_array_equal(restored["weights"], weights)
    assert restored["weights"].sharding == target_sharding
    # A canonical scalar can feed every destination stage, even when its
    # exemplar initially resides on only one stage's devices.
    assert restored["progress"]["step"].sharding.device_set == set(jax.devices())
    for shard in restored["progress"]["step"].addressable_shards:
        np.testing.assert_array_equal(shard.data, 7)
    assert restored["unused"] is None

    # Save the stage-local result and read it with the ordinary loader on the
    # original data mesh: the checkpoint format carries no source-topology gate.
    reverse_path = str(tmp_path / "step-8")
    save_checkpoint(mpmd_checkpoint.checkpoint_arrays(restored), 8, reverse_path)
    source_templates = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), state)
    loaded = load_checkpoint(source_templates, reverse_path)
    np.testing.assert_array_equal(loaded["weights"], weights)
    assert loaded["weights"].sharding == source_sharding
    np.testing.assert_array_equal(loaded["progress"]["step"], 7)
    assert loaded["unused"] is None


def _run_temp_prune_with_fs_wrapper(tmp_path, monkeypatch, wrapper_factory):
    permanent_path = tmp_path / "checkpoints"
    temporary_path = tmp_path / "temporary"
    checkpointer = Checkpointer(
        permanent_path,
        None,
        [],
        temporary_base_path=temporary_path,
        keep_last_temporary_checkpoints=1,
    )

    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    _on_step(checkpointer, 1)
    checkpointer.wait_until_finished()
    step1_dir = temporary_path / "step-1"
    before_files = sorted(str(p.relative_to(step1_dir)) for p in step1_dir.rglob("*") if p.is_file())
    assert "metadata.json" in before_files

    real_get_fs = checkpoint_module._get_fs_and_plain_path

    def wrapped_get_fs(path, fs=None):
        inner, plain = real_get_fs(path, fs=fs)
        if str(path) == str(step1_dir):
            return wrapper_factory(inner, step1_dir, temporary_path), plain
        return inner, plain

    monkeypatch.setattr(checkpoint_module, "_get_fs_and_plain_path", wrapped_get_fs)

    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)
    _on_step(checkpointer, 2)
    checkpointer.wait_until_finished()
    return step1_dir, temporary_path, before_files


def test_prune_removes_metadata_before_payload_so_interrupted_delete_is_skipped(tmp_path, monkeypatch):
    observed_candidates_at_payload_rm: list[list[int]] = []

    class InterruptedPayloadRmFs:
        def __init__(self, inner, step1_dir, temporary_path):
            self._inner = inner
            self._step1_dir = step1_dir
            self._temporary_path = temporary_path

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def rm(self, path, recursive=False):
            if recursive:
                assert not (self._step1_dir / "metadata.json").exists()
                observed_candidates_at_payload_rm.append(
                    [c.step for c in discover_checkpoint_candidates(self._temporary_path)]
                )
                raise OSError("simulated mid-delete failure")
            return self._inner.rm(path, recursive=False)

    step1_dir, temporary_path, _ = _run_temp_prune_with_fs_wrapper(tmp_path, monkeypatch, InterruptedPayloadRmFs)

    assert observed_candidates_at_payload_rm == [[2]]
    assert step1_dir.exists()
    assert not (step1_dir / "metadata.json").exists()
    assert [c.step for c in discover_checkpoint_candidates(temporary_path)] == [2]


@pytest.mark.parametrize("failure_mode", ["raise", "silent_noop"])
def test_prune_aborts_payload_removal_when_metadata_delete_fails(tmp_path, monkeypatch, failure_mode):
    recursive_rm_called = False

    class FailingMetadataRmFs:
        def __init__(self, inner, _step1_dir, _temporary_path):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def rm(self, path, recursive=False):
            nonlocal recursive_rm_called
            if recursive:
                recursive_rm_called = True
                return self._inner.rm(path, recursive=True)
            if failure_mode == "raise":
                raise PermissionError("metadata delete denied")
            return None

    step1_dir, temporary_path, before_files = _run_temp_prune_with_fs_wrapper(
        tmp_path, monkeypatch, FailingMetadataRmFs
    )

    assert not recursive_rm_called
    after_files = sorted(str(p.relative_to(step1_dir)) for p in step1_dir.rglob("*") if p.is_file())
    assert after_files == before_files
    assert _get_checkpoint_steps(temporary_path) == [1, 2]


@pytest.mark.parametrize(
    "cp_url,plain_path",
    [
        ("s3://bucket/run/step-1", "bucket/run/step-1"),
        ("gs://bucket/run/step-1", "bucket/run/step-1"),
    ],
)
def test_prune_uses_delete_prefix_after_removing_object_store_metadata(tmp_path, monkeypatch, cp_url, plain_path):
    events: list[tuple[str, str]] = []
    metadata_path = os.path.join(plain_path, checkpoint_module.CHECKPOINT_METADATA_FILENAME)

    class FakeObjectStoreFs:
        def __init__(self):
            self.metadata_present = True

        def exists(self, path):
            if path == metadata_path:
                return self.metadata_present
            return True

        def rm(self, path, recursive=False):
            assert not recursive, "object-store payload removal should delegate to delete_prefix"
            events.append(("rm", path))
            if path == metadata_path:
                self.metadata_present = False

        def invalidate_cache(self, path=None):
            events.append(("invalidate_cache", path))

    checkpointer = Checkpointer(tmp_path, None, [])
    fake_fs = FakeObjectStoreFs()
    monkeypatch.setattr(checkpoint_module, "_get_fs_and_plain_path", lambda path, fs=None: (fake_fs, plain_path))

    def fake_delete_prefix(url):
        assert not fake_fs.metadata_present, "metadata.json must be removed before delete_prefix runs"
        events.append(("delete_prefix", url))

    monkeypatch.setattr(checkpoint_module, "delete_prefix", fake_delete_prefix)

    checkpointer._do_rm_checkpoint(cp_url)

    assert events == [
        ("rm", metadata_path),
        ("delete_prefix", cp_url),
        ("invalidate_cache", plain_path),
    ]


@pytest.mark.parametrize("failure_mode", ["raise", "silent_noop"])
def test_prune_skips_delete_prefix_when_object_store_metadata_delete_fails(tmp_path, monkeypatch, failure_mode):
    cp_url = "s3://bucket/run/step-1"
    plain_path = "bucket/run/step-1"
    metadata_path = os.path.join(plain_path, checkpoint_module.CHECKPOINT_METADATA_FILENAME)
    delete_prefix_called = False

    class FailingObjectStoreFs:
        def exists(self, path):
            return path in (metadata_path, plain_path)

        def rm(self, path, recursive=False):
            assert not recursive
            if failure_mode == "raise":
                raise PermissionError("metadata delete denied")

        def invalidate_cache(self, path=None):
            pass

    checkpointer = Checkpointer(tmp_path, None, [])
    monkeypatch.setattr(
        checkpoint_module, "_get_fs_and_plain_path", lambda path, fs=None: (FailingObjectStoreFs(), plain_path)
    )

    def fake_delete_prefix(_url):
        nonlocal delete_prefix_called
        delete_prefix_called = True

    monkeypatch.setattr(checkpoint_module, "delete_prefix", fake_delete_prefix)

    checkpointer._do_rm_checkpoint(cp_url)

    assert not delete_prefix_called
