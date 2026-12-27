# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Native Llama core in a Levanter environment without marin-haliax."""

from importlib.util import find_spec
from tempfile import TemporaryDirectory

import equinox as eqx
import jax
import numpy as np
from jax.sharding import AxisType, NamedSharding, PartitionSpec

from levanter.checkpoint import load_checkpoint_or_initialize, save_checkpoint
from levanter.data.array_loader import ArrayDataLoader
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.examples import GrugLmExample
from levanter.grad_accum import microbatched_arrays
from levanter.models.llama_native import NativeLlamaConfig, NativeLlamaSharding
from levanter.optim.config import AdamConfig
from levanter.trainer_state import TrainerState
from levanter.utils.types import LossAux


def main():
    assert find_spec("haliax") is None, "Run this check with marin-haliax omitted"
    mesh = jax.make_mesh((1, 2), ("data", "model"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    layout = NativeLlamaSharding(batch_axes=("data",), fsdp_axis="data", model_axis="model")
    config = NativeLlamaConfig(
        vocab_size=128, hidden_dim=64, intermediate_dim=128, num_layers=2, num_heads=4, num_kv_heads=2
    )
    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
        model = config.build(key=jax.random.key(42), sharding=layout)
        sequences = np.array([[3, 87, 3, 121], [2, 7, 90, 7]], dtype=np.int32)
        dataset = ListAsyncDataset(list(sequences)).map(GrugLmExample.causal)
        loader = ArrayDataLoader(dataset, 2, batch_sharding=NamedSharding(mesh, PartitionSpec(layout.batch)))
        (batch,) = loader
        tokens = batch.tokens
        np.testing.assert_array_equal(tokens, sequences)
        assert tokens.sharding.is_equivalent_to(NamedSharding(mesh, layout.tokens), tokens.ndim)

        @eqx.filter_jit
        @eqx.filter_value_and_grad
        def next_token_loss(model, batch):
            return model.next_token_loss(batch.tokens, batch.loss_weight, mask=batch.attn_mask)

        loss, grads = next_token_loss(model, batch)
        logits = eqx.filter_jit(model)(tokens, batch.attn_mask)
        log_probs = np.asarray(jax.nn.log_softmax(logits, axis=-1))
        targets = np.asarray(tokens)[:, 1:, None]
        expected = -np.take_along_axis(log_probs[:, :-1], targets, axis=-1).mean()
        np.testing.assert_allclose(loss, expected, rtol=1e-5, atol=1e-5)
        assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(grads))
        assert np.any(np.asarray(grads.get_lm_head()))

        def evaluate(microbatch):
            value, gradient = next_token_loss(model, microbatch)
            return (value, LossAux({}, microbatch.loss_weight.sum())), gradient

        (mean, _), accumulated = microbatched_arrays(evaluate, microbatch_size=1)(batch)
        np.testing.assert_allclose(mean, loss, rtol=1e-5, atol=1e-5)
        for actual, full in zip(jax.tree.leaves(accumulated), jax.tree.leaves(grads), strict=True):
            np.testing.assert_allclose(actual, full, rtol=1e-5, atol=1e-5, equal_nan=False)

        optimizer = AdamConfig(learning_rate=1e-3, warmup=0, weight_decay=0.1).build(num_train_steps=10)
        initial = TrainerState.init(optimizer, model, key=jax.random.PRNGKey(0))
        updated, _ = eqx.filter_jit(TrainerState.take_step)(initial, accumulated, key=jax.random.PRNGKey(1))
        with TemporaryDirectory() as directory:
            save_checkpoint(updated.saveable_state, step=1, checkpoint_path=directory, is_temporary=False)
            restored = load_checkpoint_or_initialize(
                lambda: initial, [directory], discover_latest=False, mesh=mesh, donate_args=False, do_load=True
            )()

        for actual, saved in zip(jax.tree.leaves(restored), jax.tree.leaves(updated), strict=True):
            np.testing.assert_array_equal(actual, saved)
            assert actual.sharding.is_equivalent_to(saved.sharding, actual.ndim)
        assert next_token_loss(restored.eval_model, batch)[0] < loss


if __name__ == "__main__":
    main()
