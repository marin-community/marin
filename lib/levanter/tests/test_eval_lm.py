# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile

import jax

import haliax

import levanter.main.eval_lm as eval_lm
from levanter.testing import tiny_corpus
from levanter.checkpoint import save_checkpoint
from levanter.distributed import DistributedConfig
from levanter.models.llama import LlamaConfig, LlamaLMHeadModel
from levanter.tracker import NoopConfig
from levanter.trainer_state import TrainerState
from levanter.testing.helpers import skip_if_no_torch


def test_eval_lm(local_gpt2_tokenizer_path):
    # just testing if eval_lm has a pulse
    # save a checkpoint
    model_config = LlamaConfig(
        num_layers=2,
        num_heads=2,
        num_kv_heads=2,
        max_seq_len=64,
        hidden_dim=32,
    )

    with tempfile.TemporaryDirectory() as f:
        try:
            data_config, _ = tiny_corpus.construct_small_data_cache(f, tokenizer=local_gpt2_tokenizer_path)
            tok = data_config.the_tokenizer
            Vocab = haliax.Axis("vocab", len(tok))
            model = LlamaLMHeadModel.init(Vocab, model_config, key=jax.random.PRNGKey(0))

            state = TrainerState(0, model, model, jax.random.PRNGKey(0), None, True, None, None)

            save_checkpoint(state, 0, f"{f}/ckpt")

            config = eval_lm.EvalLmConfig(
                data=data_config,
                model=model_config,
                max_eval_length=model_config.max_seq_len,
                log_top2_gap=True,
                trainer=eval_lm.TrainerConfig(
                    per_device_eval_parallelism=len(jax.devices()),
                    max_eval_batches=1,
                    tracker=NoopConfig(),
                    require_accelerator=False,
                    distributed=DistributedConfig(initialize_jax_distributed=False),
                ),
                checkpoint_path=f"{f}/ckpt",
            )
            eval_lm.main(config)
        finally:
            try:
                os.unlink("wandb")
            except Exception:
                pass


@skip_if_no_torch
def test_eval_lm_from_hf(local_gpt2_tokenizer_path):
    # just testing if eval_lm has a pulse
    # save a checkpoint
    model_config = LlamaConfig(
        num_layers=2,
        num_heads=2,
        num_kv_heads=2,
        max_seq_len=1024,
        hidden_dim=32,
    )

    with tempfile.TemporaryDirectory() as f:
        try:
            # Local tokenizer keeps the data config off the Hub (the cache holds
            # random ids, so the tokenizer is only used for vocab sizing).
            data_config, _ = tiny_corpus.construct_small_data_cache(f, tokenizer=local_gpt2_tokenizer_path)
            tok = data_config.the_tokenizer
            Vocab = haliax.Axis("vocab", len(tok))
            model = LlamaLMHeadModel.init(Vocab, model_config, key=jax.random.PRNGKey(0))

            state = TrainerState(0, model, model, jax.random.PRNGKey(0), None, True, None, None)

            save_checkpoint(state, 0, f"{f}/ckpt")

            config = eval_lm.EvalLmConfig(
                data=data_config,
                model=model_config,
                trainer=eval_lm.TrainerConfig(
                    per_device_eval_parallelism=len(jax.devices()),
                    max_eval_batches=1,
                    tracker=NoopConfig(),
                    require_accelerator=False,
                    distributed=DistributedConfig(initialize_jax_distributed=False),
                ),
                checkpoint_path=f"{f}/ckpt",
            )
            eval_lm.main(config)
        finally:
            try:
                os.unlink("wandb")
            except Exception:
                pass
