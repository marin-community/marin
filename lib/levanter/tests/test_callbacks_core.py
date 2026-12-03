# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import optax
import pytest
from chex import assert_trees_all_equal

import haliax as hax

from levanter.callbacks import JitCallback, LambdaCallback
from levanter.checkpoint import CheckpointerConfig, latest_checkpoint_path, load_checkpoint
from rigging.filesystem.storage_path import StoragePath
from levanter.tracker import NoopConfig
from levanter.trainer import Trainer, TrainerConfig


def test_trainer_protects_existing_checkpoints_during_recovery(tmp_path):
    batch = hax.Axis("batch", jax.device_count())
    checkpoint_root = tmp_path / "original"
    config = TrainerConfig(
        id="rollback",
        tracker=NoopConfig(),
        train_batch_size=batch.size,
        per_device_parallelism=1,
        num_train_steps=5,
        require_accelerator=False,
        checkpointer=CheckpointerConfig(
            base_path=str(checkpoint_root), save_interval=None, keep=[{"every": 2}], append_run_id_to_base_path=False
        ),
    )
    key = jax.random.PRNGKey(0)
    optimizer = optax.sgd(0.25, momentum=0.9)

    def loss_fn(model, examples, *, key):
        return jnp.mean((model - examples.array) ** 2)

    def make_trainer(config):
        return Trainer(config, optimizer, loss_fn)

    with make_trainer(config) as trainer:
        state = trainer.initial_state(key, model=jnp.array(0.0))
        original = trainer.train(state, [hax.ones(batch)] * 5).state

    source = str(checkpoint_root / "step-2")
    with (
        pytest.raises(ValueError, match="newer checkpoint"),
        make_trainer(replace(config, load_checkpoint_path=source)) as trainer,
    ):
        trainer.initial_state(key, model=jnp.array(0.0))

    missing_source = str(tmp_path / "missing")
    with (
        pytest.raises(FileNotFoundError, match="checkpoint output contains"),
        make_trainer(replace(config, load_checkpoint_path=missing_source)) as trainer,
    ):
        trainer.initial_state(key, model=jnp.array(0.0))

    fresh_config = replace(
        config,
        checkpointer=replace(config.checkpointer, base_path=str(tmp_path / "recovery")),
    )
    with make_trainer(replace(fresh_config, load_checkpoint_path=missing_source)) as trainer:
        assert int(trainer.initial_state(key, model=jnp.array(0.0)).step) == 0

    recovery = replace(fresh_config, initialize_from=source)
    with make_trainer(recovery) as trainer:
        state = trainer.initial_state(key, model=jnp.array(0.0))
        assert int(state.step) == 3
        retrained = trainer.train(state, [hax.zeros(batch)] * 5).state

    with make_trainer(recovery) as trainer:
        restored = trainer.initial_state(key, model=jnp.array(0.0))
        assert_trees_all_equal(restored.saveable_state, retrained.saveable_state)
    with make_trainer(config) as trainer:
        restored = trainer.initial_state(key, model=jnp.array(0.0))
        assert_trees_all_equal(restored.saveable_state, original.saveable_state)


def test_lambda_callback_passes_force_when_supported():
    calls: list[bool] = []

    def fn(_info: Any, *, force: bool = False):
        calls.append(force)

    cb = LambdaCallback(fn)
    cb.on_step(None, force=True)

    assert calls == [True]


def test_lambda_callback_does_not_pass_force_when_not_supported():
    calls: list[Any] = []

    def fn(info: Any):
        calls.append(info)

    cb = LambdaCallback(fn)
    marker = object()
    cb.on_step(marker, force=True)

    assert calls == [marker]


def test_lambda_callback_passes_force_via_kwargs():
    calls: list[bool] = []

    def fn(_info: Any, **kwargs: Any):
        calls.append(bool(kwargs["force"]))

    cb = LambdaCallback(fn)
    cb.on_step(None, force=True)

    assert calls == [True]


@pytest.mark.parametrize("every", [1, 2])
def test_trainer_hooks_follow_completed_updates(tmp_path, every):
    steps = []
    gradients = []

    class GradientCallback(JitCallback):
        def inside_step(self, state, inside_info):
            return inside_info.grads

        def on_step(self, info, gradient):
            gradients.append((info.next_step, float(gradient)))

    def loss_fn(model, batch, *, key):
        return jnp.mean((model - batch.array) ** 2)

    Batch = hax.Axis("batch", jax.device_count())
    config = TrainerConfig(
        id="hook-cadence",
        tracker=NoopConfig(),
        train_batch_size=Batch.size,
        per_device_parallelism=1,
        num_train_steps=4,
        load_checkpoint=False,
        require_accelerator=False,
        checkpointer=CheckpointerConfig(base_path=str(tmp_path)),
    )
    trainer = Trainer(config, optax.sgd(0.25), loss_fn, add_default_hooks=False)

    @trainer.add_hook(every=every)
    def record_step(info):
        steps.append(info.next_step)

    trainer.add_hook(GradientCallback(), every=every)
    with trainer:
        state = trainer.initial_state(jax.random.PRNGKey(0), model=jnp.array(0.0))
        trainer.train(state, [hax.ones(Batch)] * 4)

    if every == 1:
        assert steps == [1, 2, 3, 4, 4]
        assert gradients == [(1, -2.0), (2, -1.0), (3, -0.5), (4, -0.25)]
    else:
        assert steps == [2, 4, 4]
        assert gradients == [(2, -1.0), (4, -0.25)]


def test_trainer_final_hook_keeps_completed_permanent_checkpoint_without_rewriting(tmp_path, monkeypatch):
    batch = hax.Axis("batch", jax.device_count())
    config = TrainerConfig(
        id="final-checkpoint",
        tracker=NoopConfig(),
        train_batch_size=batch.size,
        per_device_parallelism=1,
        num_train_steps=2,
        load_checkpoint=False,
        require_accelerator=False,
        checkpointer=CheckpointerConfig(
            base_path=str(tmp_path), save_interval=None, keep=[{"every": 1}], append_run_id_to_base_path=False
        ),
    )

    def loss_fn(model, examples, *, key):
        return jnp.mean((model - examples.array) ** 2)

    trainer = Trainer(config, optax.sgd(0.25), loss_fn)
    write_text = StoragePath.write_text

    def reject_manifest_write(path, data, **kwargs):
        if str(path).endswith("/manifest.json"):
            raise OSError("completed checkpoint cannot be rewritten")
        return write_text(path, data, **kwargs)

    @trainer.add_hook()
    def reject_checkpoint_rewrite(info, *, force=False):
        if not force and info.step == 1:
            monkeypatch.setattr(StoragePath, "write_text", reject_manifest_write)

    with trainer:
        state = trainer.initial_state(jax.random.PRNGKey(0), model=jnp.array(0.0))
        info = trainer.train(state, [hax.ones(batch)] * 2)

    checkpoint_path = latest_checkpoint_path(str(tmp_path))
    restored = load_checkpoint(info.state.saveable_state, checkpoint_path)
    assert_trees_all_equal(restored, info.state.saveable_state)
