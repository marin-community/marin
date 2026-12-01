# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from haliax import Axis
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from levanter.compat.hf_checkpoints import HFCheckpointConverter
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.hero import GlobalQueryLogScaling, HeroConfig
from levanter.models.hero_model import HeroLMHeadModel
from levanter.models.hero_serialization import hero_from_state_dict_layerwise
from levanter.models.snowball import SnowballConfig
from levanter.testing.devices import use_test_devices


@pytest.mark.parametrize("rope_fused", [False, True])
def test_hero_hf_config_preserves_architecture(rope_fused):
    cfg = dataclasses.replace(HeroConfig(), rope_fused=rope_fused)
    assert HeroConfig.from_hf_config(cfg.to_hf_config(cfg.vocab_size)) == cfg


def test_hero_and_snowball_reject_each_others_checkpoint_recipe():
    hero = HeroConfig().to_hf_config(128)
    snowball = SnowballConfig().to_hf_config(128)
    assert HeroConfig.matches_hf_config(hero) and not HeroConfig.matches_hf_config(snowball)
    assert SnowballConfig.matches_hf_config(snowball) and not SnowballConfig.matches_hf_config(hero)
    with pytest.raises(ValueError):
        HeroConfig.from_hf_config(snowball)
    with pytest.raises(ValueError):
        SnowballConfig.from_hf_config(hero)


def test_hero_discovers_and_round_trips_global_query_log_scaling(tmp_path):
    config = HeroConfig(max_seq_len=262144, global_query_log_scaling=GlobalQueryLogScaling(65536, 0.1, 2.0))
    config.to_hf_config(4).save_pretrained(tmp_path)
    _save_tiny_tokenizer(tmp_path)
    converter = HFCheckpointConverter.from_hf(str(tmp_path))

    restored = converter.default_config
    assert restored == dataclasses.replace(config, vocab_size=4)
    assert restored.to_hf_config(4).grugmoe_artifact_schema_version == 3


@pytest.mark.parametrize(
    "config, schema",
    [(SnowballConfig(), "1"), (HeroConfig(), 2), (HeroConfig(), 3)],
)
def test_hf_checkpoint_discovery_distinguishes_grug_recipes(tmp_path, config, schema):
    config.to_hf_config(4, {"grugmoe_artifact_schema_version": schema}).save_pretrained(tmp_path)
    _save_tiny_tokenizer(tmp_path)
    converter = HFCheckpointConverter.from_hf(str(tmp_path))
    assert converter.LevConfigClass is type(config)
    restored = converter.LevConfigClass.from_hf_config(converter.default_hf_config)
    assert restored == dataclasses.replace(config, vocab_size=4)


def _save_tiny_tokenizer(tmp_path):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "a": 2, "b": 3}, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<eos>",
    )
    tokenizer.save_pretrained(tmp_path)


@pytest.mark.multidevice
@pytest.mark.parametrize("layerwise", [False, True], ids=["packed", "per-expert-ep2-tp2"])
def test_hero_checkpoint_load_preserves_logits(tmp_path, layerwise):
    cfg = HeroConfig(
        vocab_size=32,
        hidden_dim=16,
        intermediate_dim=12,
        shared_expert_intermediate_dim=12,
        num_shared_experts=2,
        num_experts=4,
        num_experts_per_token=2,
        latent_dim=8,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=1,
        head_dim=8,
        max_seq_len=16,
        sliding_window=3,
        global_every=2,
        initializer_std=0.15,
        sconv_kernel=3,
        attention_implementation="reference",
        moe_implementation="ring",
    )
    cfg.to_hf_config(cfg.vocab_size).save_pretrained(tmp_path)
    _save_tiny_tokenizer(tmp_path)
    axis_size = 2 if layerwise else 1
    with (
        use_test_devices(axis_size**2),
        jax.set_mesh(compact_grug_mesh(replica_axis_size=1, expert_axis_size=axis_size, model_axis_size=axis_size)),
    ):
        model = HeroLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(21))
        state = {}
        for name, value in model.to_state_dict().items():
            bank = np.asarray(value)
            if layerwise and ".mlp.experts." in name:
                stem, projection = name.split(".mlp.experts.")
                for expert, weight in enumerate(bank):
                    state[f"{stem}.mlp.experts.{expert}.{projection}"] = np.ascontiguousarray(weight)
            else:
                state[name] = bank
        save_file(state, tmp_path / "model.safetensors")
        converter = HFCheckpointConverter.from_hf(str(tmp_path))
        if layerwise:
            template = eqx.filter_eval_shape(HeroLMHeadModel.init, model.Vocab, cfg, key=jax.random.key(0))
            transformer = hero_from_state_dict_layerwise(template.transformer, converter.load_state_dict())
            loaded = dataclasses.replace(template, transformer=transformer)
            loaded_experts = transformer.stacked_blocks.stacked.mlp.expert_mlp
            original_experts = model.transformer.stacked_blocks.stacked.mlp.expert_mlp
            for actual, expected in zip(
                jax.tree.leaves(loaded_experts), jax.tree.leaves(original_experts), strict=True
            ):
                assert actual.sharding == expected.sharding
                np.testing.assert_array_equal(actual, expected)
        else:
            loaded = converter.load_pretrained(HeroLMHeadModel, config=cfg, dtype=jnp.float32)
        tokens = hax.named(
            jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), (jax.device_count(), 5)),
            (Axis("batch", jax.device_count()), Axis("position", 5)),
        )
        logits = hax.named_jit(lambda m, t: m(t))
        np.testing.assert_array_equal(
            np.asarray(logits(model, tokens).array), np.asarray(logits(loaded, tokens).array)
        )
