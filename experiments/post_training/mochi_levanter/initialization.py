# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Restore the Mochi SFT 400407 policy on a compact Hero learner mesh."""

import json
from dataclasses import replace
from functools import partial

import draccus
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from levanter.cutlass_kernel_cache import cutlass_kernel_cache
from levanter.cutlass_kernel_cache import install as install_cutlass_kernel_cache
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
from experiments.post_training.mochi_levanter.learner_process import TRAINING_GPUS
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


def configure_hero_runtime() -> None:
    """Set the SFT transport and offload flags before Fray snapshots its worker environment."""
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False,
        processes_per_task=HERO_PROCESSES_PER_TASK,
        moe_implementation=MOCHI_MODEL.moe_implementation,
        remat_mode=MOCHI_MODEL.remat_mode,
    )


def initialize_mesh(gpus: int) -> Mesh:
    """Build the CP16 mesh inside SkyRL's initialized JAX subgroup."""
    if gpus not in TRAINING_GPUS:
        raise ValueError(f"Unsupported Mochi learner allocation of {gpus} GPUs")
    model = MOCHI_MODEL
    context = TRAINING_CONTEXT_SIZE
    expert = gpus // context
    validate_model_split(model, context_axis_size=context, expert_axis_size=expert)
    verify_ragged_pjrt()
    for key, value in DEFAULT_JAX_CONFIG.items():
        jax.config.update(key, value)
    # CP16 gradient accumulation triggers an XLA OffloadInstruction assertion.
    # Hero already uses explicit rematerialization and offloading.
    jax.config.update("jax_compiler_enable_remat_pass", False)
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


def _restore_policy(checkpoint: str, metadata_digest: str, config: GrugModelConfig, mesh: Mesh) -> Transformer:
    # The checkpoint already uses the export's expert order. restore_weights loads the
    # authoritative masters and applies pending QB thresholds before rounding.
    model = restore_weights(checkpoint, metadata_digest, config, mesh)
    return jax.block_until_ready(_master_weights(model))


def load_mochi(mesh: Mesh) -> Transformer:
    """Restore the learner's FP32 weights from the pinned Mochi SFT export."""
    return _restore_policy(_export_checkpoint(), MOCHI_METADATA_DIGEST, MOCHI_MODEL, mesh)
