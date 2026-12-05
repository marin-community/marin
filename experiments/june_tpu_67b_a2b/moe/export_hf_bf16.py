# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export a June-family Grug MoE checkpoint (TPU or MI355X Slurm) to HuggingFace BF16 safetensors.

Works with or without an Iris ``.executor_info`` sidecar: callers supply either ``--executor-info``
or a standalone ``--model-config-json`` matching the checkpoint's ``GrugModelConfig``.
"""

import argparse
import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import draccus
import equinox as eqx
import jax
import jax.numpy as jnp
import safetensors
from haliax.partitioning import set_mesh
from levanter.checkpoint import load_checkpoint
from levanter.compat.hf_checkpoints import DEFAULT_MAX_SHARD_SIZE
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import validate_single_name_config
from levanter.tokenizers import MarinTokenizer, load_tokenizer
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.grug.moe.model import GrugModelConfig, Transformer
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig as VendoredGrugModelConfig
from experiments.june_tpu_67b_a2b.moe.model import Transformer as VendoredTransformer
from experiments.june_tpu_67b_a2b.moe.train import _apply_qb_betas

logger = logging.getLogger(__name__)

EXPORT_DTYPE = "bfloat16"


def decode_main_model_config(model_config: dict[str, Any]) -> GrugModelConfig:
    """Decode the subset of fields shared with ``experiments.grug.moe.model.GrugModelConfig``."""
    main_fields = {field.name for field in dataclasses.fields(GrugModelConfig)}
    return draccus.decode(
        GrugModelConfig,
        {name: value for name, value in model_config.items() if name in main_fields},
    )


def check_hf_preserves_attention(config: VendoredGrugModelConfig) -> None:
    """Reject long-layer attention settings that the HF ``grug_moe`` config cannot express.

    ``GrugModelConfig.to_hf_config`` writes neither ``disable_long_rope`` nor ``qk_mult_long_scale``, and HF
    consumers assume ``disable_long_rope=True`` and a unit long-layer scale, so any other value would export a
    model that runs differently from the checkpoint.
    """
    if not config.disable_long_rope:
        raise ValueError("HF export requires disable_long_rope=True; the HF config cannot express long-layer RoPE")
    if config.qk_mult_long_scale != 1.0:
        raise ValueError(
            f"HF export requires qk_mult_long_scale=1.0, got {config.qk_mult_long_scale}; "
            "the HF config cannot express a long-layer QK scale"
        )


def load_june_checkpoint(
    config: VendoredGrugModelConfig,
    checkpoint_path: str,
    mesh: jax.sharding.Mesh,
) -> tuple[VendoredTransformer, jax.Array]:
    """Load stacked June ``params`` and ``pending_qb_betas`` from a Levanter checkpoint."""
    template = eqx.filter_eval_shape(VendoredTransformer.init, config, key=jax.random.PRNGKey(0))
    checkpoint_state = load_checkpoint(
        {
            "params": template,
            "pending_qb_betas": jax.ShapeDtypeStruct((config.num_layers, config.num_experts), jnp.float32),
        },
        checkpoint_path,
        mesh=mesh,
    )
    jax.block_until_ready(checkpoint_state)
    return checkpoint_state["params"], checkpoint_state["pending_qb_betas"]


def to_main_model(params: VendoredTransformer, config: GrugModelConfig) -> Transformer:
    """Unstack a vendored June ``Transformer`` into ``experiments.grug.moe.model.Transformer`` for HF export."""
    if params.stacked_blocks is None:
        raise ValueError("June checkpoint export requires use_array_stacked_blocks=True")
    return Transformer(
        token_embed=params.token_embed,
        embed_norm=params.embed_norm,
        embed_gated_norm=params.embed_gated_norm,
        output_proj=params.output_proj,
        blocks=tuple(params.stacked_blocks.unstacked()),
        final_norm=params.final_norm,
        final_gated_norm=params.final_gated_norm,
        config=config,
    )


def validate_exported_bf16(export_dir: Path, config: GrugModelConfig) -> None:
    """Check ``config.json`` architecture, model type, dtype and field names, and that every tensor is BF16."""
    exported_config = json.loads((export_dir / "config.json").read_text())
    if exported_config.get("architectures") != ["GrugMoeForCausalLM"]:
        raise ValueError(f"Unexpected architectures in config.json: {exported_config.get('architectures')!r}")
    if exported_config.get("model_type") != "grug_moe":
        raise ValueError(f"Unexpected model_type in config.json: {exported_config.get('model_type')!r}")
    if exported_config.get("dtype") != EXPORT_DTYPE:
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
    tokenizer: MarinTokenizer | None = None,
    save_tokenizer: bool = True,
    max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
    mesh: jax.sharding.Mesh | None = None,
) -> Path:
    """Load a June Levanter checkpoint, apply pending router betas, and save validated HF BF16 weights."""
    check_hf_preserves_attention(vendored_config)
    main_config = decode_main_model_config(draccus.encode(vendored_config))
    export_mesh = mesh if mesh is not None else compact_grug_mesh()

    with set_mesh(export_mesh):
        params, pending_qb_betas = load_june_checkpoint(vendored_config, checkpoint_path, export_mesh)
        params = _apply_qb_betas(params, pending_qb_betas)
        del pending_qb_betas

        # Avoid keeping the full FP32 checkpoint alongside temporary BF16 export buffers in device memory.
        params = jax.tree.map(
            lambda value: value.astype(jnp.bfloat16) if eqx.is_inexact_array(value) else value,
            params,
        )
        jax.block_until_ready(params)

        converter = main_config.hf_checkpoint_converter().with_config_overrides({"dtype": EXPORT_DTYPE})
        if tokenizer is not None:
            converter = converter.replaced(tokenizer=tokenizer)
        export_model = to_main_model(params, main_config)

        converter.save_pretrained(
            export_model,
            output_dir,
            dtype=jnp.bfloat16,
            save_tokenizer=save_tokenizer,
            max_shard_size=max_shard_size,
        )

    export_path = Path(output_dir)
    # save_pretrained writes only on process 0, so other hosts have nothing local to validate.
    if jax.process_index() == 0:
        validate_exported_bf16(export_path, main_config)
    logger.info("Exported validated BF16 HF checkpoint from %s to %s", checkpoint_path, export_path)
    return export_path


def decode_vendored_config(executor_info: dict[str, Any]) -> VendoredGrugModelConfig:
    """Decode the June model config from a parsed Iris ``.executor_info``."""
    return draccus.decode(VendoredGrugModelConfig, executor_info["config"]["model"])


def resolve_config_and_tokenizer(args: argparse.Namespace) -> tuple[VendoredGrugModelConfig, str | None]:
    """Resolve ``VendoredGrugModelConfig`` and tokenizer name (None with ``--skip-tokenizer``) from CLI flags."""
    if args.executor_info is not None:
        info = json.loads(StoragePath(args.executor_info).read_text())
        cfg = decode_vendored_config(info)
        tokenizer_name = None if args.skip_tokenizer else args.tokenizer or info["config"]["data"]["tokenizer"]
        return cfg, tokenizer_name
    if args.model_config_json is not None:
        # Defaults for fields such as qk_mult or rope.theta reach config.json without changing parameter shapes,
        # so a partial JSON would export a model that runs differently from the checkpoint.
        raw = json.loads(StoragePath(args.model_config_json).read_text())
        missing = sorted({field.name for field in dataclasses.fields(VendoredGrugModelConfig)} - raw.keys())
        if missing:
            raise ValueError(f"--model-config-json is missing GrugModelConfig fields: {missing}")
        if args.tokenizer is None and not args.skip_tokenizer:
            raise ValueError("--model-config-json requires --tokenizer or --skip-tokenizer")
        return draccus.decode(VendoredGrugModelConfig, raw), None if args.skip_tokenizer else args.tokenizer
    raise ValueError("Specify one of --executor-info or --model-config-json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-path", required=True, help="Levanter checkpoint directory (local, s3://, gs://).")
    parser.add_argument("--output-dir", required=True, help="Local destination directory for HF BF16 export.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--executor-info", default=None, help="Path to Iris .executor_info JSON.")
    source.add_argument("--model-config-json", default=None, help="Path to standalone GrugModelConfig JSON.")
    parser.add_argument("--tokenizer", default=None, help="HuggingFace tokenizer name or local path.")
    parser.add_argument("--skip-tokenizer", action="store_true", help="Do not load or save tokenizer files.")
    return parser


def main() -> None:
    configure_logging(logging.INFO)
    args = build_parser().parse_args()
    vendored_config, tokenizer_name = resolve_config_and_tokenizer(args)
    tokenizer = None if tokenizer_name is None else load_tokenizer(tokenizer_name)
    export_checkpoint_to_hf_bf16(
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        vendored_config=vendored_config,
        tokenizer=tokenizer,
        save_tokenizer=not args.skip_tokenizer,
    )


if __name__ == "__main__":
    main()
