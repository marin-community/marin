# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from jax.tree_util import register_dataclass
from levanter.checkpoint import Checkpointer, CheckpointInterval, latest_checkpoint_path, save_checkpoint

from experiments.grug.checkpointing import (
    init_weights_only_from_checkpoint,
    restore_grug_state_and_source,
    restore_grug_state_from_checkpoint,
)


@register_dataclass
@dataclass(frozen=True)
class _TestGrugState:
    step: jax.Array
    params: jax.Array
    opt_state: jax.Array
    ema_params: jax.Array | None
    pending_qb_betas: jax.Array


def _write_checkpoint_metadata(checkpoint_dir: Path, *, step: int, timestamp: str) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"step": step, "timestamp": timestamp, "is_temporary": True}
    (checkpoint_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def _save_checkpoint(checkpoint_root: Path, state: _TestGrugState) -> str:
    checkpointer = Checkpointer(
        base_path=str(checkpoint_root),
        save_interval=timedelta(seconds=1),
        step_policies=[CheckpointInterval(every=1)],
    )
    checkpointer.on_step(tree=state, step=int(state.step), force=True)
    checkpointer.wait_until_finished()
    return latest_checkpoint_path(str(checkpoint_root))


@pytest.mark.parametrize(
    ("additional_weight_fields", "loads_router_state"),
    [
        ((), False),
        (("pending_qb_betas",), True),
    ],
    ids=["base", "moe"],
)
def test_initialize_from_loads_only_phase_weight_state(
    tmp_path: Path,
    additional_weight_fields: tuple[str, ...],
    loads_router_state: bool,
):
    source_state = _TestGrugState(
        step=jnp.array(100),
        params=jnp.array([10, 20]),
        opt_state=jnp.array([30, 40]),
        ema_params=jnp.array([50, 60]),
        pending_qb_betas=jnp.array([70, 80]),
    )
    source_root = tmp_path / "source"
    _save_checkpoint(source_root, source_state)
    fresh_state = _TestGrugState(
        step=jnp.array(0),
        params=jnp.array([1, 2]),
        opt_state=jnp.array([3, 4]),
        ema_params=jnp.array([5, 6]),
        pending_qb_betas=jnp.array([7, 8]),
    )

    initialized = init_weights_only_from_checkpoint(
        fresh_state,
        str(source_root),
        mesh=None,
        allow_partial=False,
        additional_weight_fields=additional_weight_fields,
    )

    assert int(initialized.step) == 0
    assert jnp.array_equal(initialized.params, source_state.params)
    assert jnp.array_equal(initialized.opt_state, fresh_state.opt_state)
    assert jnp.array_equal(initialized.ema_params, source_state.params)
    expected_router_state = source_state.pending_qb_betas if loads_router_state else fresh_state.pending_qb_betas
    assert jnp.array_equal(initialized.pending_qb_betas, expected_router_state)


def test_initialize_from_preserves_own_run_resume_precedence(tmp_path: Path):
    source_state = _TestGrugState(
        step=jnp.array(100),
        params=jnp.array([10, 20]),
        opt_state=jnp.array([30, 40]),
        ema_params=None,
        pending_qb_betas=jnp.array([50, 60]),
    )
    source_checkpoint = _save_checkpoint(tmp_path / "source", source_state)
    own_state = _TestGrugState(
        step=jnp.array(5),
        params=jnp.array([11, 21]),
        opt_state=jnp.array([31, 41]),
        ema_params=None,
        pending_qb_betas=jnp.array([51, 61]),
    )
    own_checkpoint_root = tmp_path / "own"
    _save_checkpoint(own_checkpoint_root, own_state)
    fresh_state = _TestGrugState(
        step=jnp.array(0),
        params=jnp.array([1, 2]),
        opt_state=jnp.array([3, 4]),
        ema_params=None,
        pending_qb_betas=jnp.array([5, 6]),
    )

    resumed = restore_grug_state_from_checkpoint(
        fresh_state,
        checkpoint_search_paths=[str(own_checkpoint_root)],
        load_checkpoint_setting=None,
        mesh=None,
        allow_partial=False,
    )
    initialized = init_weights_only_from_checkpoint(
        resumed,
        source_checkpoint,
        mesh=None,
        allow_partial=False,
        additional_weight_fields=("pending_qb_betas",),
    )

    assert int(initialized.step) == 5
    assert jnp.array_equal(initialized.params, own_state.params)
    assert jnp.array_equal(initialized.opt_state, own_state.opt_state)
    assert jnp.array_equal(initialized.pending_qb_betas, own_state.pending_qb_betas)


def test_restore_prefers_highest_step_over_latest_timestamp(tmp_path: Path):
    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint_metadata(checkpoint_root / "step-100", step=100, timestamp="2026-03-17T00:00:00")
    _write_checkpoint_metadata(checkpoint_root / "step-20", step=20, timestamp="2026-03-17T12:00:00")

    attempted: list[str] = []

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        attempted.append(path)
        return {"loaded_from": path}

    loaded = restore_grug_state_from_checkpoint(
        {"state": "init"},
        checkpoint_search_paths=[str(checkpoint_root)],
        load_checkpoint_setting=True,
        mesh=None,
        allow_partial=False,
        _load_fn=fake_load,
    )

    assert attempted == [str(checkpoint_root / "step-100")]
    assert loaded == {"loaded_from": str(checkpoint_root / "step-100")}


def test_restore_skips_checkpoints_pending_deletion(tmp_path: Path):
    root = tmp_path / "checkpoints"
    state = {"step": jnp.asarray(1), "params": jnp.asarray([1, 2])}
    save_checkpoint(state, step=1, checkpoint_path=root / "step-1", is_temporary=False)
    save_checkpoint({**state, "step": jnp.asarray(2)}, step=2, checkpoint_path=root / "step-2")
    (root / ".pending-delete.step-2").touch()

    template = jax.tree.map(jnp.zeros_like, state)
    restored, source = restore_grug_state_and_source(
        template, checkpoint_search_paths=[str(root)], load_checkpoint_setting=True, mesh=None, allow_partial=False
    )
    assert source == str(root / "step-1")
    assert int(restored["step"]) == 1
    assert jnp.array_equal(restored["params"], state["params"])

    with pytest.raises(FileNotFoundError):
        restore_grug_state_and_source(
            template,
            checkpoint_search_paths=[str(root / "step-2")],
            load_checkpoint_setting=True,
            mesh=None,
            allow_partial=False,
        )


def test_restore_falls_back_to_older_checkpoint_when_latest_fails(tmp_path: Path):
    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint_metadata(checkpoint_root / "step-100", step=100, timestamp="2026-03-17T10:00:00")
    _write_checkpoint_metadata(checkpoint_root / "step-90", step=90, timestamp="2026-03-17T09:00:00")

    attempted: list[str] = []

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        attempted.append(path)
        if path.endswith("step-100"):
            raise FileNotFoundError(path)
        return {"loaded_from": path}

    loaded = restore_grug_state_from_checkpoint(
        {"state": "init"},
        checkpoint_search_paths=[str(checkpoint_root)],
        load_checkpoint_setting=None,
        mesh=None,
        allow_partial=False,
        _load_fn=fake_load,
    )

    assert attempted == [
        str(checkpoint_root / "step-100"),
        str(checkpoint_root / "step-100"),
        str(checkpoint_root / "step-90"),
    ]
    assert loaded == {"loaded_from": str(checkpoint_root / "step-90")}


def test_restore_names_the_checkpoint_it_loaded_after_falling_back(tmp_path: Path):
    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint_metadata(checkpoint_root / "step-100", step=100, timestamp="2026-03-17T10:00:00")
    _write_checkpoint_metadata(checkpoint_root / "step-90", step=90, timestamp="2026-03-17T09:00:00")

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        if path.endswith("step-100") or not Path(path).exists():
            raise FileNotFoundError(path)
        return {"loaded_from": path}

    def restore(search_paths):
        return restore_grug_state_and_source(
            {"state": "init"},
            checkpoint_search_paths=search_paths,
            load_checkpoint_setting=None,
            mesh=None,
            allow_partial=False,
            _load_fn=fake_load,
        )

    step_90 = str(checkpoint_root / "step-90")
    assert restore([str(checkpoint_root)]) == ({"loaded_from": step_90}, step_90)
    assert restore([str(tmp_path / "empty")]) == ({"state": "init"}, None)


def test_restore_raises_when_required_and_no_checkpoint_loads(tmp_path: Path):
    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint_metadata(checkpoint_root / "step-100", step=100, timestamp="2026-03-17T10:00:00")

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        raise FileNotFoundError(path)

    with pytest.raises(FileNotFoundError, match="Could not load a checkpoint"):
        restore_grug_state_from_checkpoint(
            {"state": "init"},
            checkpoint_search_paths=[str(checkpoint_root)],
            load_checkpoint_setting=True,
            mesh=None,
            allow_partial=False,
            _load_fn=fake_load,
        )


def test_restore_raises_when_only_unreadable_checkpoints_present(tmp_path: Path):
    """When checkpoints are present but all fail to load, raise instead of silently starting from step 0."""
    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint_metadata(checkpoint_root / "step-100", step=100, timestamp="2026-03-17T10:00:00")

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        raise FileNotFoundError(path)

    with pytest.raises(FileNotFoundError, match="none could be loaded"):
        restore_grug_state_from_checkpoint(
            {"state": "init"},
            checkpoint_search_paths=[str(checkpoint_root)],
            load_checkpoint_setting=None,
            mesh=None,
            allow_partial=False,
            _load_fn=fake_load,
        )


def test_launch_with_no_checkpoints(tmp_path: Path):
    """Launching with load_checkpoint_setting=None and no existing checkpoints starts training from scratch"""

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        raise FileNotFoundError(path)

    restored = restore_grug_state_from_checkpoint(
        {"state": "init"},
        checkpoint_search_paths=[str(tmp_path / "checkpoints")],
        load_checkpoint_setting=None,
        mesh=None,
        allow_partial=False,
        _load_fn=fake_load,
    )

    assert restored == {"state": "init"}


def test_restore_discovers_candidates_across_search_paths(tmp_path: Path):
    permanent_root = tmp_path / "checkpoints"
    temp_root = tmp_path / "checkpoints-temp"

    _write_checkpoint_metadata(permanent_root / "step-100", step=100, timestamp="2026-03-17T00:00:00")
    _write_checkpoint_metadata(temp_root / "step-150", step=150, timestamp="2026-03-17T06:00:00")

    attempted: list[str] = []

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        attempted.append(path)
        return {"loaded_from": path}

    loaded = restore_grug_state_from_checkpoint(
        {"state": "init"},
        checkpoint_search_paths=[str(permanent_root), str(temp_root)],
        load_checkpoint_setting=True,
        mesh=None,
        allow_partial=False,
        _load_fn=fake_load,
    )

    # step-150 from temp root should be preferred (highest step).
    assert attempted == [str(temp_root / "step-150")]
    assert loaded == {"loaded_from": str(temp_root / "step-150")}


def test_restore_respects_explicit_checkpoint_path_as_single_search_path(tmp_path: Path):
    permanent_root = tmp_path / "checkpoints"
    temp_root = tmp_path / "checkpoints-temp"
    explicit_checkpoint = permanent_root / "step-100"

    _write_checkpoint_metadata(explicit_checkpoint, step=100, timestamp="2026-03-17T00:00:00")
    _write_checkpoint_metadata(temp_root / "step-150", step=150, timestamp="2026-03-17T06:00:00")

    attempted: list[str] = []

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        attempted.append(path)
        return {"loaded_from": path}

    loaded = restore_grug_state_from_checkpoint(
        {"state": "init"},
        checkpoint_search_paths=[str(explicit_checkpoint)],
        load_checkpoint_setting=True,
        mesh=None,
        allow_partial=False,
        _load_fn=fake_load,
    )

    assert attempted == [str(explicit_checkpoint)]
    assert loaded == {"loaded_from": str(explicit_checkpoint)}


def test_restore_falls_back_from_temp_to_permanent(tmp_path: Path):
    permanent_root = tmp_path / "checkpoints"
    temp_root = tmp_path / "checkpoints-temp"

    _write_checkpoint_metadata(permanent_root / "step-100", step=100, timestamp="2026-03-17T00:00:00")
    _write_checkpoint_metadata(temp_root / "step-150", step=150, timestamp="2026-03-17T06:00:00")

    attempted: list[str] = []

    def fake_load(state, path, *, axis_mapping, mesh, allow_partial):
        attempted.append(path)
        if "step-150" in path:
            raise FileNotFoundError(path)
        return {"loaded_from": path}

    loaded = restore_grug_state_from_checkpoint(
        {"state": "init"},
        checkpoint_search_paths=[str(permanent_root), str(temp_root)],
        load_checkpoint_setting=None,
        mesh=None,
        allow_partial=False,
        _load_fn=fake_load,
    )

    # Should fall back to step-100 from permanent root
    assert loaded == {"loaded_from": str(permanent_root / "step-100")}


def test_restore_supports_legacy_wrapped_and_current_checkpoint_formats(tmp_path: Path):
    checkpoint_root = tmp_path / "checkpoints"

    checkpointer = Checkpointer(
        base_path=str(checkpoint_root),
        save_interval=timedelta(seconds=1),
        step_policies=[CheckpointInterval(every=1)],
    )

    template_state = {"step": jnp.array(0, dtype=jnp.int32), "value": jnp.array([0, 0], dtype=jnp.int32)}
    legacy_state = {"step": jnp.array(7, dtype=jnp.int32), "value": jnp.array([7, 7], dtype=jnp.int32)}
    current_state = {"step": jnp.array(8, dtype=jnp.int32), "value": jnp.array([8, 8], dtype=jnp.int32)}

    checkpointer.on_step(tree={"train_state": legacy_state}, step=7, force=True)
    checkpointer.wait_until_finished()

    loaded_legacy = restore_grug_state_from_checkpoint(
        template_state,
        checkpoint_search_paths=[str(checkpoint_root)],
        load_checkpoint_setting=True,
        mesh=None,
        allow_partial=False,
    )
    assert int(loaded_legacy["step"]) == 7
    assert jnp.array_equal(loaded_legacy["value"], legacy_state["value"])

    checkpointer.on_step(tree=current_state, step=8, force=True)
    checkpointer.wait_until_finished()

    loaded_current = restore_grug_state_from_checkpoint(
        template_state,
        checkpoint_search_paths=[str(checkpoint_root)],
        load_checkpoint_setting=True,
        mesh=None,
        allow_partial=False,
    )
    assert int(loaded_current["step"]) == 8
    assert jnp.array_equal(loaded_current["value"], current_state["value"])


def test_a_refused_candidate_aborts_the_restore_instead_of_falling_back(tmp_path: Path):
    """A template hook's refusal must not quietly skip to an older checkpoint.

    Falling back would resume from stale state while the newest checkpoint sits unread, which is
    exactly the silent outcome the hook exists to prevent.
    """
    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint_metadata(checkpoint_root / "step-100", step=100, timestamp="2026-03-17T10:00:00")
    _write_checkpoint_metadata(checkpoint_root / "step-90", step=90, timestamp="2026-03-17T09:00:00")

    def refuse_newest(candidate: str):
        if candidate.endswith("step-100"):
            raise ValueError("wrong layout")
        return {"state": "init"}

    with pytest.raises(ValueError, match="wrong layout"):
        restore_grug_state_from_checkpoint(
            {"state": "init"},
            checkpoint_search_paths=[str(checkpoint_root)],
            load_checkpoint_setting=None,
            mesh=None,
            allow_partial=False,
            template_for_candidate=refuse_newest,
            _load_fn=lambda state, path, **kwargs: {"loaded_from": path},
        )


def test_an_unverifiable_candidate_is_skipped_like_an_unreadable_one(tmp_path: Path):
    """A template hook's ``FileNotFoundError`` (e.g. no manifest) falls through to an older candidate."""
    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint_metadata(checkpoint_root / "step-100", step=100, timestamp="2026-03-17T10:00:00")
    _write_checkpoint_metadata(checkpoint_root / "step-90", step=90, timestamp="2026-03-17T09:00:00")

    def unverifiable_newest(candidate: str):
        if candidate.endswith("step-100"):
            raise FileNotFoundError("no manifest")
        return {"state": "init"}

    loaded = restore_grug_state_from_checkpoint(
        {"state": "init"},
        checkpoint_search_paths=[str(checkpoint_root)],
        load_checkpoint_setting=None,
        mesh=None,
        allow_partial=False,
        template_for_candidate=unverifiable_newest,
        _load_fn=lambda state, path, **kwargs: {"loaded_from": path},
    )

    assert loaded["loaded_from"].endswith("step-90")
