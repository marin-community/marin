# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import logging
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

import equinox as eqx
import haliax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType

from haliax import Axis

import levanter
import levanter.config
import levanter.utils.logging as logging_utils
from levanter.checkpoint import latest_checkpoint_path, load_checkpoint
from levanter.compat.hf_checkpoints import (
    DEFAULT_EXPORT_HOST_BUDGET_BYTES,
    DEFAULT_MAX_SHARD_SIZE,
    MAX_CONCURRENT_HF_SHARDS,
    build_generation_config,
)
from levanter.compat.hf_config import RepoRef
from levanter.compat.hf_hub import load_tokenizer
from levanter.models.llama import LlamaConfig
from levanter.models.lm_model import LmConfig, LmHeadModel
from levanter.trainer import TrainerConfig
from levanter.gradients import is_inexact_arrayish
from levanter.utils.mesh import local_cpu_mesh

logger = logging.getLogger(__name__)


@runtime_checkable
class _HFCheckpointConvertible(Protocol):
    def hf_checkpoint_converter(self) -> Any: ...


@dataclass
class ConvertLmConfig:
    trainer: TrainerConfig
    checkpoint_path: str
    output_dir: str
    upload_to_hf: Optional[RepoRef] = None  # if specified, attempt to upload this checkpoint to the hf hub
    checkpoint_subpath: str = "model"
    max_shard_size: int = DEFAULT_MAX_SHARD_SIZE
    export_host_budget_bytes: int = DEFAULT_EXPORT_HOST_BUDGET_BYTES
    max_concurrent_shards: int = MAX_CONCURRENT_HF_SHARDS
    export_dtype: str | None = None

    model: LmConfig = LlamaConfig()
    save_tokenizer: bool = True  # if True, save the tokenizer to the output directory
    tokenizer: str | None = None  # if specified, use this tokenizer instead of the one from the model config
    override_vocab_size: Optional[int] = None  # if specified, override the vocab size in the config
    config_overrides: Optional[dict] = None  # if specified, override the config with these values
    hf_generation_eos_token_ids: list[int] | None = None
    hf_generation_config_defaults: dict[str, Any] | None = None

    use_cpu: bool = False


def main(config: ConvertLmConfig):
    logging_utils.init_logging("logs", "export")
    if not isinstance(config.model, _HFCheckpointConvertible):
        raise TypeError("model must provide hf_checkpoint_converter()")
    converter = config.model.hf_checkpoint_converter()
    tokenizer_spec = config.tokenizer
    if tokenizer_spec is None:
        tokenizer = converter.tokenizer
    else:
        tokenizer_ref = RepoRef.from_string(tokenizer_spec)
        tokenizer = load_tokenizer(tokenizer_ref.model_name_or_path, revision=tokenizer_ref.revision)

    if tokenizer is None:
        if config.hf_generation_eos_token_ids is not None:
            raise ValueError("hf_generation_eos_token_ids requires a tokenizer")
        vocab_size = config.override_vocab_size or getattr(config.model, "vocab_size", None)
        if vocab_size is None:
            raise ValueError("override_vocab_size is required when exporting without a tokenizer")
    else:
        vocab_size = config.override_vocab_size or len(tokenizer)
    Vocab = Axis("vocab", vocab_size)

    key = jax.random.PRNGKey(0)

    exit_stack = ExitStack()
    if config.use_cpu:
        mesh_axis_type = AxisType.Explicit if config.model.requires_explicit_mesh_axes else AxisType.Auto
        exit_stack.enter_context(local_cpu_mesh(mesh_axis_type))
    else:
        # exit_stack.enter_context(Mesh(jax.local_devices(), "dev"))
        exit_stack.enter_context(config.trainer.device_mesh)
        exit_stack.enter_context(haliax.axis_mapping(config.trainer.parameter_axis_mapping))

    with exit_stack:
        model: LmHeadModel = eqx.filter_eval_shape(config.model.build, Vocab, key=key)
        trainable, non_trainable = eqx.partition(model, is_inexact_arrayish)
        # TODO: don't load the entire checkpoint into CPU memory when we only need our share of the model
        checkpoint_path = latest_checkpoint_path(config.checkpoint_path)
        logger.info(f"Loading checkpoint from {checkpoint_path}...")
        trainable = load_checkpoint(trainable, checkpoint_path, subpath=config.checkpoint_subpath)

        assert trainable is not None
        model = eqx.combine(trainable, non_trainable)

        if config.override_vocab_size:
            model = model.resize_vocab(config.override_vocab_size)

        if config.tokenizer:
            converter = converter.replaced(tokenizer=tokenizer)
        if config.config_overrides:
            converter = converter.with_config_overrides(config.config_overrides)
        if config.save_tokenizer and tokenizer is None:
            raise ValueError("save_tokenizer=True requires a tokenizer")

        logger.info(f"Converting {config.checkpoint_path}...")

        converter.save_pretrained(
            model,
            config.output_dir,
            upload_to_hf=config.upload_to_hf or False,
            save_tokenizer=config.save_tokenizer,
            max_shard_size=config.max_shard_size,
            export_host_budget_bytes=config.export_host_budget_bytes,
            max_concurrent_shards=config.max_concurrent_shards,
            dtype=jnp.dtype(config.export_dtype) if config.export_dtype is not None else None,
            generation_config=build_generation_config(tokenizer, config.hf_generation_eos_token_ids),
            generation_config_defaults=config.hf_generation_config_defaults,
            field_dtype_overrides=config.trainer.field_dtype_overrides,
        )


if __name__ == "__main__":
    levanter.config.main(main)()
