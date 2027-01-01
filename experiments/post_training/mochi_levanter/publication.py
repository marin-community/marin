# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize Hero or Snowball inference weights one sharded projection at a time."""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec, reshard
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel
from levanter.utils.tree_utils import leaf_key_paths

from experiments.grug.moe_hero_ep.model import (
    GrugModelConfig,
    InferenceWeightLayout,
    InferenceWeightSpec,
    Transformer,
    grugmoe_base_weight_specs,
    grugmoe_inference_weight_specs,
)

MAX_WIRE_BYTES = 64 << 20
# One 72 MiB Mochi attention matrix fits in two wires. Each additional
# sender slice costs a separate broadcast across every vLLM worker.
_MAX_REPLICATED_PROJECTION_BYTES = 2 * MAX_WIRE_BYTES
_VOCABULARY = ("model.embed_tokens.weight", "lm_head.weight")


PublicationModel = Transformer | SnowballLMHeadModel


def _native_weights(model: PublicationModel) -> dict[str, jax.Array]:
    native = model.transformer if isinstance(model, SnowballLMHeadModel) else model
    paths = jax.tree.leaves(leaf_key_paths(native))
    return {path.replace(".", "/"): value for path, value in zip(paths, jax.tree.leaves(native), strict=True)}


@dataclass(frozen=True)
class Projection:
    """One global JAX operation. The first axis is partitioned unless a single owner is named."""

    name: str
    specs: tuple[InferenceWeightSpec, ...]
    shape: tuple[int, ...]
    owner: int | None
    dtype: str
    expert_layer: int | None = None

    @property
    def expert(self) -> bool:
        return self.expert_layer is not None

    def local_rows(self, rank: int, size: int) -> range:
        if self.owner is not None:
            return range(self.shape[0]) if rank == self.owner else range(0)
        rows = self.shape[0] // size
        return range(rank * rows, (rank + 1) * rows)


def _snowball_specs(config: SnowballConfig) -> tuple[InferenceWeightSpec, ...]:
    # Snowball has one shared expert per block. Each block is its own pytree,
    # so these paths select a layer without indexing a stacked parameter.
    specs, block_weights = grugmoe_base_weight_specs()
    for part in ("gate", "up", "down"):
        block_weights.append((f"shared_expert.{part}_proj.weight", f"shared/w_{part}", InferenceWeightLayout.LINEAR))
    for layer in range(config.num_layers):
        specs.extend(
            InferenceWeightSpec(f"model.layers.{layer}.{name}", f"blocks/{layer}/{path}", layout)
            for name, path, layout in block_weights
        )
    return tuple(specs)


def expert_hidden_size(config: GrugModelConfig | SnowballConfig) -> int:
    """Return the routed expert input width used by both inventory and projection."""
    if isinstance(config, GrugModelConfig) and config.latent_dim is not None:
        return config.latent_dim
    return config.hidden_dim


def publication_plan(model: PublicationModel, mesh: Mesh) -> tuple[Projection, ...]:
    """Order native transforms like SkyRL's expert-block schedule, including lexical layer order."""
    cfg = model.config
    if cfg.num_experts % mesh.size:
        raise ValueError("Publication needs a whole number of experts per sender")
    native = _native_weights(model)
    if isinstance(cfg, SnowballConfig):
        weights = _snowball_specs(cfg)
        fp32_suffixes = (".mlp.router.bias", ".mlp.router.weight")
    else:
        weights = grugmoe_inference_weight_specs(cfg)
        fp32_suffixes = (".mlp.router.bias",)
    expert_width = expert_hidden_size(cfg)
    specs = {spec.name: spec for spec in weights}
    experts = []
    for layer in range(cfg.num_layers):
        prefix = f"model.layers.{layer}.mlp.experts"
        gate, up, down = (specs.pop(f"{prefix}.{part}_proj.weight") for part in ("gate", "up", "down"))
        gate_shape = (cfg.num_experts, cfg.intermediate_dim, expert_width)
        down_shape = (cfg.num_experts, expert_width, cfg.intermediate_dim)
        for spec, expected in ((gate, gate_shape), (up, gate_shape), (down, down_shape)):
            if spec.output_shape(native[spec.path].shape) != expected:
                raise ValueError(f"Unexpected expert shape for {spec.name}")
        experts.append(
            Projection(
                f"{prefix}.fc1",
                (gate, up),
                (cfg.num_experts, 2 * cfg.intermediate_dim, expert_width),
                None,
                "bfloat16",
                layer,
            )
        )
        experts.append(Projection(f"{prefix}.fc2", (down,), down_shape, None, "bfloat16", layer))

    dense = []
    for index, (name, spec) in enumerate(sorted(specs.items())):
        shape = spec.output_shape(native[spec.path].shape)
        # Split vocabulary and large projections by row. A single owner can still
        # send multiple bounded slices without broadcasting one per learner rank.
        dtype = "float32" if name.endswith(fp32_suffixes) else "bfloat16"
        split = shape[0] % mesh.size == 0 and (
            name in _VOCABULARY or math.prod(shape) * jnp.dtype(dtype).itemsize > _MAX_REPLICATED_PROJECTION_BYTES
        )
        dense.append(Projection(name, (spec,), shape, None if split else index % mesh.size, dtype))
    return (*sorted(experts, key=lambda stage: stage.name), *dense)


@partial(jax.jit, static_argnames=("layout", "dtype", "sharding"))
def _project(
    sources: tuple[jax.Array, ...],
    layer: int | None,
    *,
    layout: InferenceWeightLayout,
    dtype: str,
    sharding: NamedSharding,
) -> jax.Array:
    def convert(value):
        if layer is not None:
            value = jax.lax.dynamic_index_in_dim(value, layer, keepdims=False)
        if layout == InferenceWeightLayout.LINEAR:
            value = jnp.swapaxes(value, -1, -2)
        return reshard(value.astype(dtype), sharding)

    parts = tuple(map(convert, sources))
    return jnp.concatenate(parts, axis=1) if len(parts) == 2 else parts[0]


def publication_arrays(
    model: PublicationModel, mesh: Mesh, plan: tuple[Projection, ...]
) -> Iterator[tuple[Projection, jax.Array]]:
    """Run every reshard on every process. Each sender reads only its addressable shard."""
    native = _native_weights(model)
    partitioned = NamedSharding(mesh, PartitionSpec(mesh.axis_names))
    replicated = NamedSharding(mesh, PartitionSpec())
    with jax.set_mesh(mesh):
        for stage in plan:
            spec = stage.specs[0]
            value = _project(
                tuple(native[item.path] for item in stage.specs),
                spec.layer_index,
                layout=spec.layout,
                dtype=stage.dtype,
                sharding=partitioned if stage.owner is None else replicated,
            )
            if value.shape != stage.shape:
                raise ValueError(f"Projection {stage.name} changed shape since inventory")
            yield stage, value
