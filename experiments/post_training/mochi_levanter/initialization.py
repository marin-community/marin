# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Restore the Mochi SFT 400407 policy on a compact Hero learner mesh."""

import json
from dataclasses import replace
from functools import partial

import draccus
import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike
from levanter.cutlass_kernel_cache import cutlass_kernel_cache
from levanter.cutlass_kernel_cache import install as install_cutlass_kernel_cache
from levanter.distributed import DistributedConfig
from levanter.grug.grug_moe import ShadowExperts
from levanter.grug.sharding import compact_grug_mesh
from levanter.trainer import DEFAULT_JAX_CONFIG
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.hero_recipe import (
    HERO_PROCESSES_PER_TASK,
    validate_model_split,
)
from experiments.grug.moe_hero_ep.launch_hero_sft import sft_model_config
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, verify_ragged_pjrt
from experiments.grug.moe_hero_ep.weights import restore_weights
from experiments.post_training.mochi_assets import MOCHI_EXPORT_ID, MOCHI_STEP_400407_EXPORT
from experiments.post_training.mochi_levanter.replay_online import TRAINING_CONTEXT_SIZE
from experiments.post_training.mochi_sft import V2_CAPACITY_FACTOR

MOCHI_METADATA_DIGEST = "e53a16bc4ed9a85c9bb636e5580cb659838ea964e8afd0df407f358422b81f36"
_SFT_MODEL = sft_model_config(capacity_factor=V2_CAPACITY_FACTOR, shadow_experts=None)
# Keep the SFT export contract intact. RL recovery also requires a fixed order
# of gradient accumulation across the SM100 attention tiles.
# The SFT transport clips overloaded receiver chunks at 1.625 times mean load.
# Replay needs every selected expert. Derive capacity from the active mesh.
MOCHI_MODEL = replace(
    _SFT_MODEL,
    attention_implementation="gpu_fa4_cute_sm100_deterministic",
    capacity_factor=None,
    pooled_transport_capacity_factor=None,
)
_PUBLICATION_GPUS = 16
TRAINING_GPUS = (48, 64)


def configure_hero_runtime() -> None:
    """Set the SFT transport and offload flags before Fray snapshots its worker environment."""
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False,
        processes_per_task=HERO_PROCESSES_PER_TASK,
        moe_implementation=MOCHI_MODEL.moe_implementation,
        remat_mode=MOCHI_MODEL.remat_mode,
    )


def initialize_mesh(gpus: int) -> Mesh:
    """Start standalone Iris ranks or use the JAX subgroup already initialized by the RL worker."""
    if gpus not in (*TRAINING_GPUS, _PUBLICATION_GPUS):
        raise ValueError(f"Unsupported Mochi learner allocation of {gpus} GPUs")
    context = TRAINING_CONTEXT_SIZE if gpus in TRAINING_GPUS else 1
    return initialize_gpu_mesh(MOCHI_MODEL, gpus=gpus, context=context)


def initialize_gpu_mesh(model: GrugModelConfig, *, gpus: int, context: int) -> Mesh:
    """Use the Hero GPU runtime for full-model training and single-node diagnostics."""
    if gpus <= 0 or context <= 0 or gpus % context:
        raise ValueError("Context parallelism must tile the requested GPUs")
    expert = gpus // context
    validate_model_split(model, context_axis_size=context, expert_axis_size=expert)
    verify_ragged_pjrt()
    for key, value in DEFAULT_JAX_CONFIG.items():
        jax.config.update(key, value)
    if gpus in TRAINING_GPUS:
        # CP16 gradient accumulation triggers XLA's OffloadInstruction assertion
        # at hlo_rematerialization.cc:2118. Keep Hero's explicit remat and offloads.
        jax.config.update("jax_compiler_enable_remat_pass", False)
    if not jax.distributed.is_initialized():
        DistributedConfig().initialize()
    configure_coreweave_s3()
    # Importing cutlass.jax may initialize the backend. Follow TrainerConfig's order.
    install_cutlass_kernel_cache(cutlass_kernel_cache())
    if jax.device_count() != gpus or jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected {gpus} GPU devices, got {jax.device_count()} on {jax.default_backend()}")
    return compact_grug_mesh(expert_axis_size=expert, context_axis_size=context, replica_axis_size=1)


def verify_expert_transport(mesh: Mesh) -> None:
    """Exercise the learner's device-initiated NCCL communicator before loading the checkpoint."""
    peers = mesh.shape["expert"]

    @jax.jit
    @partial(jax.shard_map, mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False)
    def exchange(seed):
        rank = jax.lax.axis_index("expert")
        offsets = jnp.arange(peers, dtype=jnp.int32)
        sizes = jnp.ones_like(offsets)
        rows = jnp.broadcast_to((seed + 2 * rank + offsets)[:, None], (peers, 128)).astype(jnp.bfloat16)
        received = jax.lax.ragged_all_to_all(
            rows, jnp.zeros_like(rows), offsets, sizes, jnp.full_like(offsets, rank), sizes, axis_name="expert"
        )
        expected = seed + 2 * offsets + rank
        correct = jnp.all(received == expected[:, None])
        return jax.lax.psum(correct.astype(jnp.int32), mesh.axis_names) == mesh.size

    good = exchange(jnp.array(1, jnp.int32))
    if not bool(good):
        raise RuntimeError("Incorrect payload from the native learner expert exchange")


def _export_checkpoint() -> str:
    request = json.loads((StoragePath(MOCHI_STEP_400407_EXPORT) / "export-request.json").read_text())
    source = request["config"]
    if (
        digest(request) != MOCHI_EXPORT_ID
        or source["metadata_digest"] != MOCHI_METADATA_DIGEST
        or draccus.decode(GrugModelConfig, source["model"]) != _SFT_MODEL
    ):
        raise ValueError("Mochi initializer differs from the pinned step-400407 vLLM export")
    return source["checkpoint"]


@partial(jax.jit, donate_argnums=(0,))
def _master_weights(model: Transformer) -> Transformer:
    # SFT exported *every* weight in BF16. A new RL master must begin at that rounded value.
    return jax.tree.map(lambda x: x.astype(jnp.bfloat16).astype(jnp.float32), model)


def _restore_policy(
    checkpoint: str, metadata_digest: str, config: GrugModelConfig, mesh: Mesh, *, dtype: DTypeLike
) -> Transformer:
    # The checkpoint already uses the export's expert order. restore_weights loads the
    # authoritative masters and applies pending QB thresholds before rounding.
    model = restore_weights(checkpoint, metadata_digest, config, mesh)
    if dtype == jnp.float32:
        return jax.block_until_ready(_master_weights(model))

    # Sixteen senders cannot hold the FP32 source and BF16 copy at once. Release each
    # source leaf before casting the next, shrinking the smaller allocations first.
    leaves, tree = jax.tree.flatten(model)
    del model
    for index in sorted(range(len(leaves)), key=lambda i: leaves[i].size):
        leaves[index] = leaves[index].astype(jnp.bfloat16).block_until_ready()
    policy = jax.tree.unflatten(tree, leaves)
    return eqx.tree_at(
        lambda m: (m.stacked_blocks.stacked.mlp.router, m.stacked_blocks.stacked.mlp.router_bias),
        policy,
        replace_fn=lambda weights: jax.tree.map(lambda x: x.astype(jnp.float32), weights),
    )


def load_mochi(
    mesh: Mesh,
    *,
    shadow_experts: ShadowExperts | None = None,
    pooled_transport_capacity_factor: float | None = MOCHI_MODEL.pooled_transport_capacity_factor,
) -> Transformer:
    """Load FP32 learner masters or the weight-only BF16 publication model."""
    checkpoint = _export_checkpoint()
    dtype = jnp.float32 if mesh.size in TRAINING_GPUS else jnp.bfloat16
    with jax.set_mesh(mesh):
        model = replace(
            MOCHI_MODEL,
            shadow_experts=shadow_experts,
            pooled_transport_capacity_factor=pooled_transport_capacity_factor,
        )
        return _restore_policy(checkpoint, MOCHI_METADATA_DIGEST, model, mesh, dtype=dtype)
