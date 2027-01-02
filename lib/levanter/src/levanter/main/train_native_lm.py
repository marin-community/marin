# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Native Llama training with explicit JAX sharding and native checkpoints."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from levanter.callbacks.tensorstore_callbacks import install_tensorstore_metrics_hook_if_enabled
from levanter.checkpoint import load_checkpoint, resolve_checkpoint
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import LmExample
from levanter.main.lm_training import add_lm_hooks, train_from_step
from levanter.models.llama_native import NativeLlamaConfig, NativeLlamaModel, NativeLlamaSharding
from levanter.optim.config import OptimizerConfig
from levanter.trainer import Trainer, TrainerConfig, initialize
from levanter.training_control import TrainingDashboard
from levanter.utils.flop_utils import lm_flops_per_token


@dataclass
class TrainNativeLmConfig:
    data: LmDataConfig
    trainer: TrainerConfig
    model: NativeLlamaConfig
    optimizer: OptimizerConfig
    train_seq_len: int
    z_loss_weight: float | None
    initialize_from_checkpoint_path: str | None = None


class NativeLm(eqx.Module):
    """Keep the model.native parameter paths used by NativeLlamaLmHeadModel."""

    native: NativeLlamaModel

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        return self.native.config.checkpoint_metadata()

    def compute_next_token_loss(self, example: LmExample, *, reduction: None) -> jax.Array:
        return self.native.next_token_loss(
            example.tokens, example.loss_weight, mask=example.attn_mask, reduction="none"
        )


def train_native_lm(config: TrainNativeLmConfig) -> None:
    """Train or resume a Native Llama run using the standard LM data pipeline."""
    model = config.model
    length = config.train_seq_len
    if len(config.data.the_tokenizer) > model.vocab_size:
        raise ValueError("Tokenizer vocabulary exceeds the configured Native Llama vocabulary")
    initialize(config)
    optimizer = config.optimizer.build(config.trainer.num_train_steps)

    def loss_function(lm: NativeLm, example: LmExample, *, key=None):
        return lm.native.next_token_loss(
            example.tokens, example.loss_weight, mask=example.attn_mask, key=key, logsumexp_weight=config.z_loss_weight
        )

    with (
        Trainer(config.trainer, optimizer, loss_function) as trainer,
        TrainingDashboard(config, trainer.request_checkpoint, config.trainer.id or "unknown"),
    ):
        mesh = trainer.device_mesh
        sharding = NativeLlamaSharding.from_mesh(mesh)
        model.validate_sharding(sharding, mesh)
        checkpoint = trainer.checkpoint_to_load
        source = None
        if checkpoint is None and config.initialize_from_checkpoint_path is not None:
            source = resolve_checkpoint(config.initialize_from_checkpoint_path)
        restore = checkpoint or source
        if restore is not None:
            stored_vocab = model.checkpoint_vocab_size(restore.metadata)
            if stored_vocab is not None and stored_vocab != model.vocab_size:
                raise ValueError("Native checkpoint vocabulary does not match the configured model")

        data_key, _, model_key, training_key = jax.random.split(jax.random.PRNGKey(config.trainer.seed), 4)
        dataset = config.data.train_mixture(length, config.trainer.batch_schedule, key=data_key)
        install_tensorstore_metrics_hook_if_enabled(trainer)
        state = trainer.initial_state(
            training_key, model_init=lambda: NativeLm(model.build(key=model_key, sharding=sharding))
        )
        if source is not None:
            state = replace(load_checkpoint(state, source.path, mesh=mesh), step=jnp.array(0))
        flops = lm_flops_per_token(
            hidden_dim=model.hidden_dim,
            intermediate_dim=model.intermediate_dim,
            num_layers=model.num_layers,
            num_kv_heads=model.num_kv_heads,
            num_heads=model.num_heads,
            head_dim=model.actual_head_dim,
            seq_len=length,
            vocab_size=model.vocab_size,
            glu=True,
        )
        add_lm_hooks(trainer, state, dataset, config.data, length, flops_per_token=flops)
        train_from_step(trainer, state, dataset)
    trainer.tracker.finish()
