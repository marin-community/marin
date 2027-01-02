# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Native Llama core in a Levanter environment without marin-haliax."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import equinox as eqx
import jax
import numpy as np
from jax.sharding import NamedSharding

from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.examples import LmExample
from levanter.grad_accum import microbatched_arrays
from levanter.models.llama_native import NativeLlamaConfig, NativeLlamaSharding
from levanter.optim.config import AdamConfig
from levanter.tracker import NoopConfig
from levanter.trainer import Trainer, TrainerConfig
from levanter.utils.mesh import MeshConfig
from levanter.utils.types import LossAux


TOLERANCE = 1e-5


def main():
    assert find_spec("haliax") is None, "Run this check with marin-haliax omitted"
    with TemporaryDirectory() as directory:
        train_and_restore(Path(directory))


def train_and_restore(directory: Path):
    training = TrainerConfig(
        id="native-llama",
        tracker=NoopConfig(),
        require_accelerator=False,
        train_batch_size=2,
        per_device_parallelism=1,
        num_train_steps=1,
        watch=WatchConfig(interval=1),
        mesh=MeshConfig(axes={"model": 2}, compute_mapping={"batch": "data"}),
        checkpointer=CheckpointerConfig(base_path=str(directory), save_interval=None, keep=None),
        log_dir=directory,
        log_jaxprs=False,
        log_xla_hlo=False,
    )
    training.initialize()
    placement = training.array_layout
    optimizer = AdamConfig(learning_rate=1e-3, warmup=0, weight_decay=0.1).build(num_train_steps=10)
    layout = NativeLlamaSharding(batch_axes=("data",), fsdp_axis="data", model_axis="model")
    config = NativeLlamaConfig(
        vocab_size=128, hidden_dim=64, intermediate_dim=128, num_layers=2, num_heads=4, num_kv_heads=2
    )

    with Trainer(training, optimizer, compute_loss, layout=placement) as trainer:
        model = config.build(key=jax.random.key(42), sharding=layout)
        sequences = np.array([[3, 87, 3, 121], [2, 7, 90, 7]], dtype=np.int32)
        dataset = ListAsyncDataset(list(sequences)).map(LmExample.causal)
        loader = trainer.data_loader(dataset)
        (batch,) = loader
        tokens = batch.tokens
        np.testing.assert_array_equal(tokens, sequences)
        assert tokens.sharding.is_equivalent_to(NamedSharding(trainer.device_mesh, layout.tokens), tokens.ndim)

        loss = check_gradients(model, batch)
        initial = trainer.initial_state(jax.random.PRNGKey(0), model=model)
        trainer.add_eval_hook(dataset)
        info = trainer.train(initial, loader)
        np.testing.assert_allclose(info.loss, loss, rtol=TOLERANCE, atol=TOLERANCE)
        updated = info.state
        assert int(updated.step) == 1

    with Trainer(
        replace(training, load_checkpoint=True), optimizer, compute_loss, layout=placement, add_default_hooks=False
    ) as trainer:
        restored = trainer.initial_state(
            jax.random.PRNGKey(99), model_init=lambda: config.build(key=jax.random.key(98), sharding=layout)
        )
        for actual, saved in zip(jax.tree.leaves(restored), jax.tree.leaves(updated), strict=True):
            np.testing.assert_array_equal(actual, saved)
            assert actual.sharding.is_equivalent_to(saved.sharding, actual.ndim)
        restored_loss = eqx.filter_jit(compute_loss)(restored.eval_model, batch)
        assert restored_loss < loss
        resumed = trainer.train_step(restored, batch)
        np.testing.assert_allclose(resumed.loss, restored_loss, rtol=TOLERANCE, atol=TOLERANCE)
        assert int(resumed.state.step) == 2


def compute_loss(model, batch, *, key=None):
    return model.next_token_loss(batch.tokens, batch.loss_weight, mask=batch.attn_mask)


def check_gradients(model, batch) -> jax.Array:
    """Check microbatch gradients and return the full-batch loss."""
    next_token_loss = eqx.filter_jit(eqx.filter_value_and_grad(compute_loss))
    loss, grads = next_token_loss(model, batch)
    logits = eqx.filter_jit(model)(batch.tokens, batch.attn_mask)
    log_probs = np.asarray(jax.nn.log_softmax(logits, axis=-1))
    targets = np.asarray(batch.tokens)[:, 1:, None]
    expected = -np.take_along_axis(log_probs[:, :-1], targets, axis=-1).mean()
    np.testing.assert_allclose(loss, expected, rtol=TOLERANCE, atol=TOLERANCE)
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(grads))
    assert np.any(np.asarray(grads.get_lm_head()))

    def evaluate(microbatch):
        value, gradient = next_token_loss(model, microbatch)
        return (value, LossAux({}, microbatch.loss_weight.sum())), gradient

    (mean, _), accumulated = microbatched_arrays(evaluate, microbatch_size=1)(batch)
    np.testing.assert_allclose(mean, loss, rtol=TOLERANCE, atol=TOLERANCE)
    for actual, full in zip(jax.tree.leaves(accumulated), jax.tree.leaves(grads), strict=True):
        np.testing.assert_allclose(actual, full, rtol=TOLERANCE, atol=TOLERANCE, equal_nan=False)

    return loss


if __name__ == "__main__":
    main()
