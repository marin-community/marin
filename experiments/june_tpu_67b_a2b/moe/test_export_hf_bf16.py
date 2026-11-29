# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Round-trip unit test for standalone June/MI355X -> HuggingFace BF16 export."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import safetensors
from haliax.partitioning import set_mesh
from levanter.checkpoint import save_checkpoint
from levanter.grug.sharding import compact_grug_mesh

from experiments.june_tpu_67b_a2b.moe.export_hf_bf16 import (
    build_parser,
    export_checkpoint_to_hf_bf16,
    resolve_vendored_config,
)
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig as VendoredGrugModelConfig
from experiments.june_tpu_67b_a2b.moe.model import Transformer as VendoredTransformer


def _tiny_vendored_config() -> VendoredGrugModelConfig:
    return VendoredGrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=64,
        shared_expert_intermediate_dim=32,
        num_experts=4,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        max_seq_len=32,
        sliding_window=16,
        use_array_stacked_blocks=True,
        disable_pko=True,
        disable_long_rope=True,
    )


def test_export_june_checkpoint_without_executor_info_applies_qb_betas_and_bf16(tmp_path):
    cfg = _tiny_vendored_config()
    ckpt_dir = tmp_path / "step-10"
    export_dir = tmp_path / "hf-export"
    pending_qb_betas = jnp.array([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 2.0, 4.0]], dtype=jnp.float32)

    mesh = compact_grug_mesh(expert_axis_size=1)
    with set_mesh(mesh):
        model = VendoredTransformer.init(cfg, key=jax.random.PRNGKey(0))
        save_checkpoint(
            {"params": model, "pending_qb_betas": pending_qb_betas},
            step=10,
            checkpoint_path=str(ckpt_dir),
            is_temporary=False,
        )

    assert not (ckpt_dir / ".executor_info").exists()

    out = export_checkpoint_to_hf_bf16(
        checkpoint_path=str(ckpt_dir),
        output_dir=str(export_dir),
        vendored_config=cfg,
        save_tokenizer=False,
        max_shard_size=4096,
        mesh=mesh,
    )

    exported_config = json.loads((out / "config.json").read_text())
    assert exported_config["architectures"] == ["GrugMoeForCausalLM"]
    assert exported_config["dtype"] == "bfloat16"

    tensors: dict[str, np.ndarray] = {}
    for shard_path in sorted(out.glob("model*.safetensors")):
        with safetensors.safe_open(shard_path, framework="numpy") as reader:
            for name in reader.keys():
                assert reader.get_slice(name).get_dtype() == "BF16"
                tensors[name] = reader.get_tensor(name)

    expected_bias = -pending_qb_betas
    expected_bias = expected_bias - jnp.mean(expected_bias, axis=-1, keepdims=True)
    for layer_idx in range(cfg.num_layers):
        bias_key = f"model.layers.{layer_idx}.mlp.router.bias"
        np.testing.assert_allclose(
            tensors[bias_key].astype(np.float32),
            np.asarray(expected_bias[layer_idx].astype(jnp.bfloat16), dtype=np.float32),
            rtol=0,
            atol=0,
        )


def test_resolve_vendored_config_from_standalone_json(tmp_path):
    cfg = _tiny_vendored_config()
    cfg_path = tmp_path / "model_config.json"
    cfg_path.write_text(json.dumps({"vocab_size": cfg.vocab_size, "hidden_dim": cfg.hidden_dim, "num_layers": 2}))

    args = build_parser().parse_args(
        [
            "--checkpoint-path",
            str(tmp_path / "ckpt"),
            "--output-dir",
            str(tmp_path / "out"),
            "--model-config-json",
            str(cfg_path),
        ]
    )
    resolved, _ = resolve_vendored_config(args)
    assert resolved.vocab_size == 64
    assert resolved.hidden_dim == 32
    assert resolved.num_layers == 2
