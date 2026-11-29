# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export a June-family Grug MoE checkpoint (TPU or MI355X Slurm) to HuggingFace BF16 safetensors.

Works with or without an Iris ``.executor_info`` sidecar: callers can supply ``--executor-info``,
``--model-config-json``, or ``--hidden-dim`` (reconstructed from the May MuonH heuristic for
Snowball ladder and 67B-A2B runs).
"""

import argparse
import dataclasses
import importlib
import json
import logging
from pathlib import Path
from typing import Any, cast

import draccus
import equinox as eqx
import jax
import jax.numpy as jnp
import safetensors
from haliax.partitioning import set_mesh
from levanter.checkpoint import load_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import validate_single_name_config
from levanter.tokenizers import load_tokenizer
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.grug.moe.model import GrugModelConfig, Transformer
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig as VendoredGrugModelConfig
from experiments.june_tpu_67b_a2b.moe.model import Transformer as VendoredTransformer
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

_HEURISTIC_MODULE = "experiments.june_tpu_67b_a2b.moe.heuristic_muonh"
_DEFAULT_MIN_LR_RATIO = 0.05


def decode_main_model_config(model_config: dict[str, Any]) -> GrugModelConfig:
    """Decode the subset of fields shared with ``experiments.grug.moe.model.GrugModelConfig``."""
    main_fields = {field.name for field in dataclasses.fields(GrugModelConfig)}
    return draccus.decode(
        GrugModelConfig,
        {name: value for name, value in model_config.items() if name in main_fields},
    )


def apply_pending_qb_betas(model: VendoredTransformer, pending_qb_betas: jax.Array) -> VendoredTransformer:
    """Fold pending quantile-balanced router betas into centered ``router_bias``."""
    if model.stacked_blocks is None:
        raise ValueError("June checkpoint export requires use_array_stacked_blocks=True")
    router_bias = -pending_qb_betas
    router_bias -= jnp.mean(router_bias, axis=-1, keepdims=True)
    return eqx.tree_at(lambda tree: tree.stacked_blocks.stacked.mlp.router_bias, model, router_bias)


def to_main_model(params: VendoredTransformer, config: GrugModelConfig) -> Transformer:
    """Unstack a vendored June ``Transformer`` into ``experiments.grug.moe.model.Transformer`` for HF export."""
    if params.stacked_blocks is None:
        raise ValueError("June checkpoint export requires use_array_stacked_blocks=True")
    source = cast(Any, params)
    return Transformer(
        token_embed=source.token_embed,
        embed_norm=source.embed_norm,
        embed_gated_norm=source.embed_gated_norm,
        output_proj=source.output_proj,
        blocks=tuple(source.stacked_blocks.unstacked()),
        final_norm=source.final_norm,
        final_gated_norm=source.final_gated_norm,
        config=config,
    )


def validate_exported_bf16(export_dir: Path, config: GrugModelConfig) -> None:
    """Verify exported ``config.json`` schema and confirm every safetensors leaf is BF16."""
    exported_config = json.loads((export_dir / "config.json").read_text())
    if exported_config.get("architectures") != ["GrugMoeForCausalLM"]:
        raise ValueError(f"Unexpected architectures in config.json: {exported_config.get('architectures')!r}")
    if exported_config.get("model_type") != "grug_moe":
        raise ValueError(f"Unexpected model_type in config.json: {exported_config.get('model_type')!r}")
    if exported_config.get("dtype") != "bfloat16":
        raise ValueError(f"Unexpected dtype in config.json: {exported_config.get('dtype')!r}")
    validate_single_name_config(exported_config, config)

    shard_paths = sorted(export_dir.glob("model*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No model safetensors shards found under {export_dir}")
    tensor_dtypes: set[str] = set()
    for shard_path in shard_paths:
        with safetensors.safe_open(shard_path, framework="numpy") as tensors:
            tensor_dtypes.update(tensors.get_slice(name).get_dtype() for name in tensors.keys())
    if tensor_dtypes != {"BF16"}:
        raise ValueError(f"Expected only BF16 tensors in export, found {sorted(tensor_dtypes)!r}")


def export_checkpoint_to_hf_bf16(
    *,
    checkpoint_path: str,
    output_dir: str,
    vendored_config: VendoredGrugModelConfig,
    tokenizer: Any = None,
    save_tokenizer: bool = True,
    max_shard_size: int | None = None,
    mesh: jax.sharding.Mesh | None = None,
) -> Path:
    """Load a June Levanter checkpoint, apply pending router betas, and save validated HF BF16 weights."""
    main_config = decode_main_model_config(draccus.encode(vendored_config))
    export_mesh = mesh if mesh is not None else compact_grug_mesh()

    with set_mesh(export_mesh):
        template = eqx.filter_eval_shape(VendoredTransformer.init, vendored_config, key=jax.random.PRNGKey(0))
        checkpoint_state = load_checkpoint(
            {
                "params": template,
                "pending_qb_betas": jax.ShapeDtypeStruct(
                    (vendored_config.num_layers, vendored_config.num_experts), jnp.float32
                ),
            },
            checkpoint_path,
            mesh=export_mesh,
        )
        jax.block_until_ready(checkpoint_state)
        params = apply_pending_qb_betas(checkpoint_state["params"], checkpoint_state["pending_qb_betas"])
        del checkpoint_state

        params = jax.tree.map(
            lambda value: value.astype(jnp.bfloat16) if eqx.is_inexact_array(value) else value,
            params,
        )
        jax.block_until_ready(params)

        converter = main_config.hf_checkpoint_converter().with_config_overrides({"dtype": "bfloat16"})
        if tokenizer is not None:
            converter = converter.replaced(tokenizer=tokenizer)
        export_model = to_main_model(params, main_config)

        save_kwargs: dict[str, Any] = {
            "dtype": jnp.bfloat16,
            "save_tokenizer": save_tokenizer,
        }
        if max_shard_size is not None:
            save_kwargs["max_shard_size"] = max_shard_size
        converter.save_pretrained(export_model, output_dir, **save_kwargs)

    export_path = Path(output_dir)
    validate_exported_bf16(export_path, main_config)
    logger.info("Exported validated BF16 HF checkpoint from %s to %s", checkpoint_path, export_path)
    return export_path


def resolve_vendored_config(args: argparse.Namespace) -> tuple[VendoredGrugModelConfig, str]:
    """Resolve ``VendoredGrugModelConfig`` and tokenizer name from CLI flags."""
    if args.executor_info is not None:
        info = json.loads(StoragePath(args.executor_info).read_text())
        cfg = draccus.decode(VendoredGrugModelConfig, info["config"]["model"])
        tokenizer_name = args.tokenizer or info["config"]["data"]["tokenizer"]
        return cfg, tokenizer_name
    if args.model_config_json is not None:
        raw = json.loads(StoragePath(args.model_config_json).read_text())
        cfg = draccus.decode(VendoredGrugModelConfig, raw)
        return cfg, args.tokenizer or marin_tokenizer
    if args.hidden_dim is not None:
        heuristic_module = importlib.import_module(_HEURISTIC_MODULE)
        heuristic = heuristic_module.MoeMuonHHeuristic(min_lr_ratio=_DEFAULT_MIN_LR_RATIO)
        base = heuristic.build_model_config(args.hidden_dim, seq_len=args.seq_len)
        cfg = dataclasses.replace(
            base,
            disable_pko=True,
            disable_long_rope=True,
            sliding_window=args.sliding_window,
            use_array_stacked_blocks=True,
        )
        return cfg, args.tokenizer or marin_tokenizer
    raise ValueError("Specify one of --executor-info, --model-config-json, or --hidden-dim")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-path", required=True, help="Levanter checkpoint directory (local, s3://, gs://).")
    parser.add_argument("--output-dir", required=True, help="Local destination directory for HF BF16 export.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--executor-info", default=None, help="Path to Iris .executor_info JSON.")
    source.add_argument("--model-config-json", default=None, help="Path to standalone GrugModelConfig JSON.")
    source.add_argument("--hidden-dim", type=int, default=None, help="Reconstruct Snowball config via MuonH heuristic.")
    parser.add_argument("--seq-len", type=int, default=8192, help="Sequence length used with --hidden-dim.")
    parser.add_argument("--sliding-window", type=int, default=2048, help="Sliding window used with --hidden-dim.")
    parser.add_argument("--tokenizer", default=None, help="HuggingFace tokenizer name or local path.")
    parser.add_argument("--skip-tokenizer", action="store_true", help="Do not load or save tokenizer files.")
    return parser


def main() -> None:
    configure_logging(logging.INFO)
    args = build_parser().parse_args()
    vendored_config, tokenizer_name = resolve_vendored_config(args)
    tokenizer = None if args.skip_tokenizer else load_tokenizer(tokenizer_name)
    export_checkpoint_to_hf_bf16(
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        vendored_config=vendored_config,
        tokenizer=tokenizer,
        save_tokenizer=not args.skip_tokenizer,
    )


if __name__ == "__main__":
    main()
