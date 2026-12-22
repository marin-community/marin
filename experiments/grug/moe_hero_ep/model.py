# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Expert-parallel hero MoE grug variant model.

Architecture: QB-routed MoE with GatedNorm, XSA, sigmoid combine weights.
No load-balancing loss; router z-loss only. All layers are MoE (no dense layers).
"""

import dataclasses
import itertools
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from einops import rearrange
from haliax import Axis
from haliax.jax_utils import named_call, tree_checkpoint_name
from jax import core, random
from jax.sharding import NamedSharding, get_abstract_mesh, reshard
from jax.sharding import PartitionSpec as P
from levanter.layers.stacked import ArrayStacked

try:
    from jax.shard_map import shard_map
except ModuleNotFoundError:
    from jax.experimental.shard_map import shard_map
from jaxtyping import Array, Bool, Float, Int, Integer, PRNGKeyArray
from levanter.compat.hf_checkpoints import HfLmCheckpointConverter
from levanter.grug._moe.common import (
    _TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS,
    _zero_dropped_assignments,
    padding_skipped_assignments,
)
from levanter.grug._moe.topk import top_k_indices
from levanter.grug.attention import (
    DEFAULT_CONTEXT_ATTENTION_LAYOUT,
    AttentionMask,
    ContextAttentionLayout,
    GrugAttentionImplementation,
    RotaryConfig,
    align_kv_heads,
    apply_rotary_embedding,
    attention,
    fa4_cute_segment_bounds,
    reshard_sequence_axis,
    token_validity_from_attention_mask,
)
from levanter.grug.grug_moe import (
    MOE_DROPPED_ASSIGNMENTS_METRIC,
    MOE_RECEIVER_DROPPED_ASSIGNMENTS_METRIC,
    MOE_REMAT_SAVE_NAMES,
    MOE_SENDER_DROPPED_ASSIGNMENTS_METRIC,
    MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC,
    MOE_VALID_ASSIGNMENTS_METRIC,
    MoeActivation,
    MoEExpertMlp,
    MoEExpertMlpPspecs,
    MoeImplementation,
    OverflowRounds,
    ShadowExperts,
    moe_routing_stats_local,
    qb_beta_topk_shard,
    qb_topk_physical_count,
    reduce_moe_routing_stats,
    validate_moe_implementation,
    validate_ragged_transport_options,
)
from levanter.grug.loss import BlockSizes, fused_linear_softmax_cross_entropy_loss
from levanter.grug.mxfp8 import ExpertMxfp8
from levanter.grug.sharding import unshard
from levanter.kernels.triton.short_conv import short_conv
from levanter.tracker.histogram import Histogram, SummaryStats
from levanter.utils.activation import ActivationFunctionEnum
from levanter.utils.jax_utils import leaf_key_paths
from transformers import PretrainedConfig as HfConfig

_GATED_NORM_RANK = 128
_ROUTING_RENORM_SUM = 2.5
_REPLAY_VALIDATION_ROWS = 65_536
# Large-vocab CE via the plain-XLA path (no shared-memory tiling, so v_block can be large).
# v=4096 is the dominant MFU lever for the 128k vocab; the SMEM-tiled batched_xla kernel caps the
# h*v weight tile at ~99KB and cannot take v=4096.
#
# b_block_size is the CE forward's batch tile. The 1024 default splits the per-rank
# B=65,536 CE shard into 64 batch blocks, and with 32 vocab blocks that is 2,048
# forward iterations of ~11 kernels each. Measured single-GPU at the hero shape on
# GB200 (lib/levanter/scripts/bench/bench_ce_hero_shape.py), those kernels average
# 15.6 us with the compute stream 98.8% busy: they are back-to-back but far too
# small to fill the SMs. Setting the tile to the whole shard turns the forward into
# one GEMM per vocab block. Measured: forward 171.3 ms -> 81.9 ms, peak HBM +0.04 GiB.
_CE_TOKENS_PER_RANK = 65_536
_CE_BLOCK_SIZES = BlockSizes(b_block_size=_CE_TOKENS_PER_RANK, v_block_size=4096)
# The embedding is fully replicated for a local lookup. The language-model head
# is sharded across the data, expert, context, and model axes.
_EMBED_PARTITION_SPEC = P(None, None)
# Shard parameters and their master/optimizer state across context to keep EP16 x CP4
# within memory limits. Replicating that state needs about 1072 GB per node.
_FSDP_AXES: tuple[str, ...] = ("data", "expert", "context")
# The expert bank is stored across expert and context, then gathered over context
# for each layer's expert-parallel computation.
_EXPERT_WEIGHT_AXES: tuple[str, ...] = ("expert", "context")
_LM_HEAD_PARTITION_SPEC = P(_FSDP_AXES, "model")
GRUG_MOE_MODEL_TYPE = "grug_moe"
GRUG_MOE_ARCHITECTURE = "GrugMoeForCausalLM"
GRUG_MOE_ARTIFACT_SCHEMA_VERSION_KEY = "grugmoe_artifact_schema_version"
GRUG_MOE_ARTIFACT_SCHEMA_VERSION = 3


_BATCH_AXES: tuple[str, ...] = ("replica_dcn", "data", "expert")
_SEQ_AXIS_NAME: str = "context"


def _mesh_axis_size(mesh: jax.sharding.AbstractMesh | None, axis_name: str) -> int:
    if mesh is None or mesh.empty:
        raise ValueError("grug/moe_hero_ep requires a non-empty abstract mesh")
    if axis_name not in mesh.shape:
        # compact_grug_mesh standardizes on (replica_dcn, data, expert, context, model) with length-1
        # axes kept, so any missing axis is a caller bug rather than a "size 1" shortcut.
        raise ValueError(f"grug/moe_hero_ep requires an abstract mesh with axis '{axis_name}'")
    return int(mesh.shape[axis_name])


RematMode = Literal["recompute_all", "save_moe", "offload_carry"]
OFFLOAD_CARRY_REMAT_MODE: RematMode = "offload_carry"

# The per-layer residual-stream input. Plain remat holds it as the checkpoint argument, which
# pins about 39 GiB of HBM across the hero's 48 layers.
LAYER_CARRY_REMAT_NAME = "grug_layer_carry"
# The routed experts' combined output, before the latent up projection. At the hero shapes it is
# 402 MB per layer, 18 GiB of HBM across 48 layers. With the QuACK expert MLP, the ragged backend
# takes the routing-weight gradient on the expert side, so its backward reads neither the expert
# down projection nor the return transport, and saving this value leaves the recompute only the
# dispatch and the gate/up projection. The routing weights are positive renormalized sigmoids and
# the cotangents bf16, so that gradient loses precision only where an output cotangent element is
# below 2^-126 / w.
MOE_OUTPUT_REMAT_NAME = "grug_moe_routed_output"


def _batch_spec() -> P:
    return P(_BATCH_AXES)


def _batch_reshard(x: jax.Array) -> jax.Array:
    return reshard(x, _batch_spec())


def _seq_axis(mesh: jax.sharding.AbstractMesh | None) -> str | None:
    """Return the context axis only when it partitions the sequence."""
    if mesh is None or mesh.empty:
        return None
    return _SEQ_AXIS_NAME if int(mesh.shape.get(_SEQ_AXIS_NAME, 1)) > 1 else None


def _token_axes(mesh: jax.sharding.AbstractMesh | None) -> tuple[str, ...]:
    """Return the mesh axes partitioning tokens, with batch axes before context."""
    seq = _seq_axis(mesh)
    return (*_BATCH_AXES, seq) if seq is not None else _BATCH_AXES


def _token_spec() -> P:
    """PartitionSpec for a flattened `[T = B*S, ...]` tensor, on the ambient mesh."""
    return P(_token_axes(get_abstract_mesh()))


def _activation_spec(x: Float[Array, "B S D"]) -> P:
    """Preserve the input residual layout after an MLP flattens and restores tokens."""
    return _partition_spec_of(x) or _batch_spec()


def _flatten_tokens(x: jax.Array) -> jax.Array:
    """Merge ``[B, S, ...]`` into the token axis without moving data between devices.

    Each device flattens its own block of rows and sequence shard. With a context-sharded sequence the
    token order is therefore shard-major rather than the global ``(b s)`` order; with an unsharded
    sequence the two orders agree. Per-token computations do not depend on the order, and
    `_unflatten_tokens` inverts it.
    """
    mesh = get_abstract_mesh()
    trailing = (None,) * (x.ndim - 2)
    residual_spec = P(_BATCH_AXES, _seq_axis(mesh), *trailing)
    return shard_map(
        lambda local: rearrange(local, "b s ... -> (b s) ..."),
        mesh=mesh,
        in_specs=residual_spec,
        out_specs=P(_token_axes(mesh), *trailing),
    )(reshard(x, residual_spec))


def _unflatten_tokens(x_flat: jax.Array, like: Float[Array, "B S D"]) -> jax.Array:
    """Invert `_flatten_tokens` and restore ``like``'s residual layout."""
    mesh = get_abstract_mesh()
    trailing = (None,) * (x_flat.ndim - 1)
    token_spec = P(_token_axes(mesh), *trailing)
    local_rows = like.shape[0] // math.prod(mesh.shape[axis] for axis in _BATCH_AXES)
    restored = shard_map(
        lambda local: rearrange(local, "(b s) ... -> b s ...", b=local_rows),
        mesh=mesh,
        in_specs=token_spec,
        out_specs=P(_BATCH_AXES, _seq_axis(mesh), *trailing),
    )(reshard(x_flat, token_spec))
    return reshard(restored, _activation_spec(like))


def _router_top_k(logits: Float[Array, "T E"], k: int) -> Int[Array, "T K"]:
    """Per-token top-k expert indices, in ``jax.lax.top_k``'s order, from a fused GPU kernel.

    XLA sorts every row of a few hundred logits in full; the kernel selects in registers.
    """
    token_spec = _token_spec()
    return shard_map(
        lambda local: top_k_indices(local, k),
        mesh=get_abstract_mesh(),
        in_specs=P(*token_spec, None),
        out_specs=P(*token_spec, None),
    )(reshard(logits, P(*token_spec, None)))


def _embedding_gather(token_embed: jax.Array, token_ids: Int[Array, "B S"]) -> Float[Array, "B S D"]:
    """Look up tokens locally and establish the context-sharded residual layout."""

    def _local(table: jax.Array, ids: jax.Array) -> jax.Array:
        return table[ids]

    seq_axis = _seq_axis(get_abstract_mesh())
    token_ids = reshard(token_ids, P(_BATCH_AXES, seq_axis))
    return shard_map(
        _local,
        mesh=get_abstract_mesh(),
        in_specs=(P(None, None), P(_BATCH_AXES, seq_axis)),
        out_specs=P(_BATCH_AXES, seq_axis, None),
    )(token_embed, token_ids)


def _partition_spec_of(x: jax.Array) -> P | None:
    sharding = jax.typeof(x).sharding if isinstance(x, core.Tracer) else x.sharding
    if isinstance(sharding, NamedSharding):
        return sharding.spec
    return None


def _sequence_axis_of(x: jax.Array) -> str | None:
    spec = _partition_spec_of(x)
    return spec[1] if spec is not None and len(spec) > 1 else None


def log_scaling_factor(visible_keys: Int[Array, "B S"], n_floor: int, alpha: float, power: float) -> Float[Array, "B S"]:
    """Return the fixed Q multiplier ``(1 + alpha * ln(max(n / n_floor, 1))) ** power``.

    This is Inkling's log scaling, except that ``n`` counts the keys in the query's own document, not its
    absolute position, because a packed row holds several documents. The floor keeps every query within
    ``n_floor`` keys at the temperature the model trained with up to that context.
    """
    factor = 1.0 + alpha * jnp.log(jnp.maximum(visible_keys.astype(jnp.float32) / n_floor, 1.0))
    # Skip the pow at 1 so the program, and with it every float, stays as it was without a power.
    return factor if power == 1.0 else factor**power


def _visible_full_causal_keys(lower_bounds: Int[Array, "B S"], valid: Bool[Array, "B S"]) -> Int[Array, "B S"]:
    """Count the keys each query sees from its FA4 full-causal bounds, itself included; 1 on padding.

    Padding carries a neighbor's bound or a sentinel, not a key range of its own.
    """
    positions = reshard(jnp.arange(lower_bounds.shape[1], dtype=jnp.int32)[None, :], P(None, _sequence_axis_of(valid)))
    return jnp.where(valid, positions - lower_bounds + 1, 1)


def _global_query_scale(
    cfg: "GrugModelConfig", long_lower_bounds: Int[Array, "B S"], valid: Bool[Array, "B S"]
) -> Float[Array, "B S"] | None:
    """Return the per-query scale for the global layers, or None with log scaling off."""
    if cfg.log_scaling_n_floor is None:
        return None
    assert cfg.log_scaling_alpha is not None and cfg.log_scaling_power is not None
    visible_keys = _visible_full_causal_keys(long_lower_bounds, valid)
    return log_scaling_factor(visible_keys, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.log_scaling_power)


class GrugMoeHfConfig(HfConfig):
    model_type = GRUG_MOE_MODEL_TYPE


def _hf_config_attr(config: HfConfig, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if hasattr(config, name):
            return getattr(config, name)
    return default


class Fp8Recipe(StrEnum):
    """Which projections run with MXFP8 (e4m3, one power-of-two scale per 32 elements) operands on QuACK's
    block-scaled SM100 GEMMs. The router, attention gate, GatedNorms and LM head always stay in high precision."""

    NONE = "none"
    MXFP8_EXPERTS = "mxfp8_experts"
    """Routed experts only (activation-path GEMMs; the expert weight gradients stay bf16 unless
    ``mxfp8_expert_wgrad``)."""
    MXFP8_DENSE = "mxfp8_dense"
    """Dense projections only: attention q/k/v/o, shared experts, and the LatentMoE down/up projections."""
    MXFP8 = "mxfp8"
    """Both."""


_EXPERT_FP8 = (Fp8Recipe.MXFP8_EXPERTS, Fp8Recipe.MXFP8)
_DENSE_FP8 = (Fp8Recipe.MXFP8_DENSE, Fp8Recipe.MXFP8)


def _expert_mxfp8(cfg: "GrugModelConfig") -> ExpertMxfp8:
    if cfg.fp8_recipe not in _EXPERT_FP8:
        return ExpertMxfp8.NONE
    return ExpertMxfp8.ALL if cfg.mxfp8_expert_wgrad else ExpertMxfp8.ACTIVATIONS


class QbEstimator(StrEnum):
    """How the QB router estimates each expert's threshold beta (the (1-K/E) upper quantile of the
    logit margins ``score - alpha``).

    ``TOPK`` takes a per-device ``top_k`` of the margins and ``pmean``s the result -- one small
    collective per layer. ``HIST`` bins the margins into ``qb_hist_bins`` over the live global
    ``[min, max]`` (a ``pmin``/``pmax`` this step) and reads the quantile from the summed histogram --
    a smoother estimate at the cost of a per-expert count reduction.
    """

    TOPK = "topk"
    HIST = "hist"


@dataclass(frozen=True)
class GrugModelConfig:
    """Hyperparameters for the grug MoE transformer.

    GatedNorm and QB routing are structural. All layers are MoE.
    """

    vocab_size: int
    hidden_dim: int = 512
    intermediate_dim: int = 256
    shared_expert_intermediate_dim: int = 512
    num_shared_experts: int = 1
    num_experts: int = 256
    num_experts_per_token: int = 4
    # LatentMoE (arXiv 2601.18089); latent RMSNorm per issue #6822.
    latent_dim: int | None = None
    qb_estimator: QbEstimator = QbEstimator.TOPK
    qb_hist_bins: int = 1000  # bins for the QB histogram estimator; ignored by the top-k estimator
    num_layers: int = 6
    num_heads: int = 4
    num_kv_heads: int = 1
    local_kv_heads: int | None = None
    global_kv_heads: int | None = None
    head_dim: int | None = None
    max_seq_len: int = 8192
    sliding_window: int = 2048
    global_every: int = 4
    capacity_factor: float | None = 1.0
    """For ragged all-to-all, None pools all local experts with dropless capacity from the mesh."""
    layer_norm_eps: float = 1e-5
    initializer_std: float = 0.02
    qk_mult: float = 1.3
    qk_mult_long_scale: float = 1.0
    """Extra Q multiplier on the global (full-causal) layers; local layers use ``qk_mult`` alone."""
    log_scaling_n_floor: int | None = None
    """Fixed log scaling of queries on the global layers, on top of ``qk_mult`` and ``qk_mult_long_scale``.
    A query that sees ``n`` keys in its document is multiplied by ``log_scaling_factor``, which is 1 up to
    this many keys. None disables it."""
    log_scaling_alpha: float | None = None
    """Slope of ``log_scaling_factor``, required exactly when ``log_scaling_n_floor`` is set."""
    log_scaling_power: float | None = None
    """Exponent of ``log_scaling_factor``, required exactly when ``log_scaling_n_floor`` is set."""
    sconv: bool = False
    sconv_kernel: int = 4
    sconv_sites: tuple[str, ...] = ("k", "attn", "mlp")
    attention_implementation: GrugAttentionImplementation | None = None
    attention_context_layout: ContextAttentionLayout = DEFAULT_CONTEXT_ATTENTION_LAYOUT
    """Query-row layout for FA4 under context parallelism. "zigzag" balances causal work across
    context shards at the cost of a query swap and a second kernel launch per call; it pays off at 262K
    but costs 0.7% at 65K, where the hero should use "contiguous". See README "Context-length switches"."""
    moe_implementation: MoeImplementation | None = None
    expert_chunks: int = 1
    pooled_transport_capacity_factor: float | None = None
    num_expert_waves: int = 1
    shadow_experts: ShadowExperts | None = None
    """Compute each expert-parallel group's most-loaded experts outside the ragged transport (`ShadowExperts`)."""
    overflow_rounds: OverflowRounds | None = dataclasses.field(default=None, metadata={"fingerprint_omit_value": None})
    """Carry assignments above ragged receiver capacity in additional rounds."""
    report_capacity_overflow: bool = False
    remat_mode: RematMode = "recompute_all"
    """Per-block gradient checkpointing. "recompute_all" reruns the whole block in
    backward (lowest memory); "save_moe" keeps the tagged MoE dispatch tensors so
    backward skips re-running expert dispatch and its EP collectives; "offload_carry"
    recomputes everything but stages the layer-input residual on pinned host, which
    releases its HBM between forward and backward."""
    rope: RotaryConfig = dataclasses.field(default_factory=RotaryConfig)
    rope_fused: bool = False
    fp8_recipe: Fp8Recipe = Fp8Recipe.NONE
    mxfp8_expert_wgrad: bool = False
    """Also run the routed-expert weight gradients block-scaled (operands quantized along the token axis per
    expert). Needs an ``fp8_recipe`` with MXFP8 routed experts."""
    mxfp8_fused_grad_quant: bool = False
    """MXFP8 dense projections quantize their output gradient along rows and columns in one pass: the same
    quantized operands, faster, with both copies live at once. Needs an ``fp8_recipe`` with MXFP8 dense projections."""
    ce_grad_in_forward_token_block_size: int | None = None
    """Rows per scan step of a reduced training loss whose forward also computes its gradients:
    3 GEMMs instead of the "xla_fast_bwd" kernel's 4, holding the [B, D] and [D, V] gradients
    from the forward to the backward. None keeps "xla_fast_bwd"."""

    def __post_init__(self) -> None:
        _ = self.inferred_head_dim
        if self.mxfp8_expert_wgrad and self.fp8_recipe not in _EXPERT_FP8:
            raise ValueError(f"mxfp8_expert_wgrad needs MXFP8 routed experts, got fp8_recipe={self.fp8_recipe}")
        if self.mxfp8_fused_grad_quant and self.fp8_recipe not in _DENSE_FP8:
            raise ValueError(f"mxfp8_fused_grad_quant needs MXFP8 dense projections, got fp8_recipe={self.fp8_recipe}")
        if self.num_heads % self.stored_kv_heads != 0:
            raise ValueError("num_heads must be divisible by the stored KV-head count")
        if (self.local_kv_heads is None) != (self.global_kv_heads is None):
            raise ValueError("local_kv_heads and global_kv_heads must be set together")
        if self.local_kv_heads is not None and self.global_kv_heads is not None:
            if self.local_kv_heads <= 0 or self.global_kv_heads <= 0:
                raise ValueError("local_kv_heads and global_kv_heads must be positive")
            if self.num_heads % self.local_kv_heads != 0 or self.num_heads % self.global_kv_heads != 0:
                raise ValueError("num_heads must be divisible by both local and global KV-head counts")
            if self.num_kv_heads != max(self.local_kv_heads, self.global_kv_heads):
                raise ValueError("num_kv_heads must equal the stored maximum of local/global KV heads")
        if self.global_every <= 0:
            raise ValueError("global_every must be positive")
        if self.log_scaling_n_floor is not None and self.log_scaling_n_floor <= 0:
            raise ValueError("log_scaling_n_floor must be positive")
        log_scaling_fields = (self.log_scaling_n_floor, self.log_scaling_alpha, self.log_scaling_power)
        if len({field is None for field in log_scaling_fields}) != 1:
            raise ValueError("log_scaling_n_floor, log_scaling_alpha and log_scaling_power must be set together")
        if self.log_scaling_alpha is not None and self.log_scaling_alpha <= 0:
            raise ValueError("log_scaling_alpha must be positive")
        if self.log_scaling_power is not None and self.log_scaling_power <= 0:
            raise ValueError("log_scaling_power must be positive")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if self.num_experts_per_token <= 0:
            raise ValueError("num_experts_per_token must be positive")
        if self.num_experts_per_token >= self.num_experts:
            # QB routing takes top-(k+1) and keeps the last entry as the threshold alpha, so a
            # full-bank top-k asks `jax.lax.top_k` for more entries than the router has experts.
            raise ValueError("num_experts_per_token must be < num_experts, because QB routing selects top-(k+1)")
        if self.latent_dim is not None and not 0 < self.latent_dim <= self.hidden_dim:
            raise ValueError(
                f"latent_dim must be in (0, hidden_dim={self.hidden_dim}], got {self.latent_dim}; "
                "it only reduces communication when it is smaller than the hidden dimension"
            )
        if self.shared_expert_intermediate_dim < 0:
            raise ValueError("shared_expert_intermediate_dim must be non-negative")
        if self.capacity_factor is not None and self.capacity_factor <= 0:
            raise ValueError("capacity_factor must be positive")
        if self.expert_chunks <= 0:
            raise ValueError("expert_chunks must be positive")
        validate_ragged_transport_options(
            self.moe_implementation, shadow_experts=self.shadow_experts, overflow_rounds=self.overflow_rounds
        )
        if self.pooled_transport_capacity_factor is not None and self.pooled_transport_capacity_factor <= 0:
            raise ValueError("pooled_transport_capacity_factor must be positive")
        if (
            self.moe_implementation in _TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS
            and self.pooled_transport_capacity_factor is None
        ):
            raise ValueError(f"{self.moe_implementation} requires pooled_transport_capacity_factor")
        if self.num_expert_waves <= 0:
            raise ValueError("num_expert_waves must be positive")
        if self.num_shared_experts <= 0:
            raise ValueError("num_shared_experts must be positive")
        validate_moe_implementation(self.moe_implementation)

    @property
    def Embed(self) -> Axis:
        return Axis("embed", self.hidden_dim)

    @property
    def model_type(self) -> type["Transformer"]:
        return Transformer

    @property
    def inferred_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} is not divisible by num_heads={self.num_heads}; set head_dim explicitly"
            )
        return self.hidden_dim // self.num_heads

    @property
    def stored_kv_heads(self) -> int:
        if self.local_kv_heads is None or self.global_kv_heads is None:
            return self.num_kv_heads
        return max(self.local_kv_heads, self.global_kv_heads)

    def build(self, Vocab: Axis, *, key: PRNGKeyArray) -> "Transformer":
        cfg = self if Vocab.size == self.vocab_size else dataclasses.replace(self, vocab_size=Vocab.size)
        return Transformer.init(cfg, key=key)

    def hf_checkpoint_converter(
        self,
        ref_checkpoint: str | None = None,
    ) -> HfLmCheckpointConverter["GrugModelConfig"]:  # type: ignore[type-var]
        return HfLmCheckpointConverter(
            self.__class__,
            reference_checkpoint=ref_checkpoint,
            HfConfigClass=GrugMoeHfConfig,
            tokenizer=ref_checkpoint,
        )

    @classmethod
    def from_hf_config(cls, hf_config: HfConfig) -> "GrugModelConfig":
        rope = RotaryConfig(theta=float(_hf_config_attr(hf_config, ("rope_theta",), 10000.0)))
        latent_dim = _hf_config_attr(hf_config, ("latent_dim",))
        return cls(
            vocab_size=int(_hf_config_attr(hf_config, ("vocab_size",))),
            hidden_dim=int(_hf_config_attr(hf_config, ("hidden_dim", "hidden_size"), 2048)),
            intermediate_dim=int(
                _hf_config_attr(hf_config, ("intermediate_dim", "moe_intermediate_size", "intermediate_size"), 5632)
            ),
            shared_expert_intermediate_dim=int(
                _hf_config_attr(
                    hf_config,
                    ("shared_expert_intermediate_dim", "shared_expert_intermediate_size"),
                    5632,
                )
            ),
            num_shared_experts=int(_hf_config_attr(hf_config, ("num_shared_experts",), 1)),
            num_experts=int(_hf_config_attr(hf_config, ("num_experts", "num_local_experts"), 8)),
            num_experts_per_token=int(_hf_config_attr(hf_config, ("num_experts_per_token", "num_experts_per_tok"), 2)),
            latent_dim=None if latent_dim is None else int(latent_dim),
            num_layers=int(_hf_config_attr(hf_config, ("num_layers", "num_hidden_layers"), 24)),
            num_heads=int(_hf_config_attr(hf_config, ("num_heads", "num_attention_heads"), 16)),
            num_kv_heads=int(_hf_config_attr(hf_config, ("num_kv_heads", "num_key_value_heads"), 16)),
            local_kv_heads=_hf_config_attr(hf_config, ("local_kv_heads",)),
            global_kv_heads=_hf_config_attr(hf_config, ("global_kv_heads",)),
            head_dim=_hf_config_attr(hf_config, ("head_dim", "attention_head_dim")),
            max_seq_len=int(_hf_config_attr(hf_config, ("max_seq_len", "max_position_embeddings"), 4096)),
            sliding_window=int(_hf_config_attr(hf_config, ("sliding_window",), 4096)),
            global_every=int(_hf_config_attr(hf_config, ("global_every",), 4)),
            layer_norm_eps=float(_hf_config_attr(hf_config, ("layer_norm_eps", "rms_norm_eps"), 1e-5)),
            initializer_std=float(_hf_config_attr(hf_config, ("initializer_std", "initializer_range"), 0.02)),
            qk_mult=float(_hf_config_attr(hf_config, ("qk_mult",), 1.0)),
            qk_mult_long_scale=float(_hf_config_attr(hf_config, ("qk_mult_long_scale",), 1.0)),
            rope=rope,
            rope_fused=bool(_hf_config_attr(hf_config, ("rope_fused",), False)),
            sconv=bool(_hf_config_attr(hf_config, ("sconv",), False)),
            sconv_kernel=int(_hf_config_attr(hf_config, ("sconv_kernel",), 4)),
            sconv_sites=tuple(_hf_config_attr(hf_config, ("sconv_sites",), ("k", "attn", "mlp"))),
            log_scaling_n_floor=_hf_config_attr(hf_config, ("log_scaling_n_floor",)),
            log_scaling_alpha=_hf_config_attr(hf_config, ("log_scaling_alpha",)),
            log_scaling_power=_hf_config_attr(hf_config, ("log_scaling_power",)),
        )

    def to_hf_config(self, vocab_size: int, config_overrides: dict[str, Any] | None = None) -> GrugMoeHfConfig:
        # One name per field: core fields take the universal transformers spelling, MoE fields the
        # most common public spelling, and grug-specific extras keep their bare names. from_hf_config
        # stays tolerant of the older spellings so existing artifacts keep loading.
        config = {
            "architectures": [GRUG_MOE_ARCHITECTURE],
            "vocab_size": vocab_size,
            # core — universal transformers names
            "hidden_size": self.hidden_dim,
            "num_hidden_layers": self.num_layers,
            "num_attention_heads": self.num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "head_dim": self.inferred_head_dim,
            "max_position_embeddings": self.max_seq_len,
            "sliding_window": self.sliding_window,
            "rms_norm_eps": self.layer_norm_eps,
            "initializer_range": self.initializer_std,
            "rope_theta": self.rope.theta,
            "tie_word_embeddings": False,
            # MoE — most common public spelling per field
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_token,
            "moe_intermediate_size": self.intermediate_dim,
            "shared_expert_intermediate_size": self.shared_expert_intermediate_dim,
            "num_shared_experts": self.num_shared_experts,
            # grug-specific (no public equivalent)
            "latent_dim": self.latent_dim,
            "qk_mult": self.qk_mult,
            "qk_mult_long_scale": self.qk_mult_long_scale,
            "local_kv_heads": self.local_kv_heads,
            "global_kv_heads": self.global_kv_heads,
            "global_every": self.global_every,
            "rope_fused": self.rope_fused,
            "sconv": self.sconv,
            "sconv_kernel": self.sconv_kernel,
            "sconv_sites": list(self.sconv_sites),
            "log_scaling_n_floor": self.log_scaling_n_floor,
            "log_scaling_alpha": self.log_scaling_alpha,
            "log_scaling_power": self.log_scaling_power,
            "grugmoe_attention_mode": "production",
            GRUG_MOE_ARTIFACT_SCHEMA_VERSION_KEY: GRUG_MOE_ARTIFACT_SCHEMA_VERSION,
        }
        if config_overrides is not None:
            config.update(config_overrides)
        return GrugMoeHfConfig(**config)


def rms_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Non-parametric RMS norm over the last dimension."""
    variance = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
    return (x * jax.lax.rsqrt(variance + eps)).astype(x.dtype)


def _proj(cfg: GrugModelConfig, x: jax.Array, w: jax.Array, out_sharding: P | None = None) -> jax.Array:
    """``x[..., k] @ w[k, n]`` under ``cfg.fp8_recipe``."""
    if cfg.fp8_recipe in _DENSE_FP8:
        # QuACK and CUTLASS DSL are installed only with the CUDA 13 GPU extra.
        from levanter.grug._moe.quack_mxfp8 import mx_linear  # noqa: PLC0415

        return mx_linear(x, w, out_sharding, cfg.mxfp8_fused_grad_quant)
    return jnp.einsum("...k,kn->...n", x, w, out_sharding=out_sharding)


def _proj_parts(cfg: GrugModelConfig, x: jax.Array, weights: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    """``_proj(cfg, x, w)`` for every ``w`` of ``weights``, as one projection onto their concatenation."""
    fused = _proj(cfg, x, jnp.concatenate(weights, axis=1))
    return tuple(jnp.split(fused, list(itertools.accumulate(w.shape[1] for w in weights[:-1])), axis=-1))


def _apply_rotary_embedding_fused(
    q: Float[Array, "B S H D"],
    k: Float[Array, "B S H D"],
    *,
    seq_len: int,
    head_dim: int,
    rotary_dim: int,
    rope: RotaryConfig,
    disable_rope: jax.Array | bool,
) -> tuple[Float[Array, "B S H D"], Float[Array, "B S H D"]]:
    # Rotates adjacent (interleaved) dimension pairs (i, i+1) within the rotary half -- a valid RoPE
    # convention, but NOT bit-equivalent to the non-fused ``apply_rotary_embedding`` path, which pairs
    # split halves (i, i + rotary_dim/2). The hero always uses this fused path; the two are not
    # interchangeable mid-training (a from-scratch run learns whichever convention it starts with).
    half = rotary_dim // 2
    inv_freq = 1.0 / (rope.theta ** (jnp.arange(0, half, dtype=jnp.float32) / half))
    angles = jnp.arange(seq_len, dtype=jnp.float32)[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles)
    sin = jnp.sin(angles)
    first_factor = jnp.repeat(cos, 2, axis=-1)
    second_factor = jnp.reshape(jnp.stack([-sin, sin], axis=-1), (seq_len, rotary_dim))
    if rotary_dim < head_dim:
        padding = head_dim - rotary_dim
        first_factor = jnp.concatenate(
            [first_factor, jnp.ones((seq_len, padding), first_factor.dtype)],
            axis=-1,
        )
        second_factor = jnp.concatenate(
            [second_factor, jnp.zeros((seq_len, padding), second_factor.dtype)],
            axis=-1,
        )
    # These factors index global positions, so they stay correct once Q/K carry a
    # context-sharded sequence axis: each shard multiplies by the rows it holds.
    first_factor = jnp.where(disable_rope, 1.0, first_factor)[None, :, None, :]
    second_factor = jnp.where(disable_rope, 0.0, second_factor)[None, :, None, :]

    def _apply(x: Float[Array, "B S H D"]) -> Float[Array, "B S H D"]:
        dtype = x.dtype
        flipped = jnp.flip(x.reshape(*x.shape[:-1], head_dim // 2, 2), axis=-1).reshape(x.shape)
        return (first_factor * x + second_factor * flipped).astype(dtype)

    return _apply(q), _apply(k)


class ShortConv(eqx.Module):
    """Depthwise causal 1-D convolution over the sequence axis (Inkling-style SConv).

    A kernel of ``W`` taps mixes each channel with its own ``W-1`` causal predecessors,
    ``out[t] = sum_{lag} weight[lag] * x[t-lag]``, independently per channel. Identity-init
    (``weight[0]=1``, later taps 0) makes it a pass-through at step 0. Weights are tiny (``W*C``) and
    routed to Adam. Context shards exchange a left halo of ``W-1`` sequence positions.

    The body dispatches to ``levanter.kernels.triton.short_conv``, which selects a streaming Triton
    kernel on GPU and the pad-and-shift weighted sum everywhere else; see that module's docstring.
    """

    weight: Float[Array, "W C"]
    kernel_size: int = eqx.field(static=True)

    @staticmethod
    def init(channels: int, kernel_size: int) -> "ShortConv":
        weight = jnp.zeros((kernel_size, channels)).at[0].set(1.0)
        # FSDP-shard the channel dim so the grad reduce-scatters instead of all-reducing; the
        # forward gathers the weight back to replicated.
        return ShortConv(weight=reshard(weight, P(None, _FSDP_AXES)), kernel_size=kernel_size)

    def __call__(self, x: Float[Array, "B S C"], segment_ids: Int[Array, "B S"] | None = None) -> Float[Array, "B S C"]:
        # With segment_ids (packed documents), a tap that reaches into a previous document is
        # zeroed so the conv never mixes across a boundary; the lag-0 (current-token) tap is
        # always kept.
        weight = reshard(self.weight, P(None, None))
        return short_conv(weight, x, segment_ids, batch_axes=_BATCH_AXES)


class CausalSelfAttention(eqx.Module):
    w_q: Float[Array, "D NH"]
    w_k: Float[Array, "D MH"]
    w_v: Float[Array, "D MH"]
    w_o: Float[Array, "NH D"]
    attn_gate: Float[Array, "D N"]
    sconv_k: "ShortConv | None"  # SConv after the K projection (cfg.sconv)
    cfg: GrugModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "CausalSelfAttention":
        k_q, k_k, k_v, k_o = random.split(key, 4)
        d, n, m, h = cfg.hidden_dim, cfg.num_heads, cfg.stored_kv_heads, cfg.inferred_head_dim
        return CausalSelfAttention(
            w_q=reshard(_init_weight(k_q, (d, n * h), cfg.initializer_std), P(_FSDP_AXES, "model")),
            w_k=reshard(_init_weight(k_k, (d, m * h), cfg.initializer_std), P(_FSDP_AXES, "model")),
            w_v=reshard(_init_weight(k_v, (d, m * h), cfg.initializer_std), P(_FSDP_AXES, "model")),
            w_o=reshard(_init_weight(k_o, (n * h, d), cfg.initializer_std), P("model", _FSDP_AXES)),
            attn_gate=reshard(jnp.zeros((d, n)), P(None, None)),
            sconv_k=(ShortConv.init(m * h, cfg.sconv_kernel) if cfg.sconv and "k" in cfg.sconv_sites else None),
            cfg=cfg,
        )

    @named_call
    def __call__(
        self,
        x: Float[Array, "B S D"],
        mask: AttentionMask | jax.Array,
        disable_rope: bool | jax.Array = False,
        is_global: bool | jax.Array = False,
        global_query_scale: Float[Array, "B S"] | None = None,
    ) -> Float[Array, "B S D"]:
        head_dim = self.cfg.inferred_head_dim
        seq_len = x.shape[1]
        # The residual's sequence layout (context-sharded under CP, or None). K/V norm and RoPE
        # stay in it, the attention output returns to it, and `w_o` writes it.
        residual_seq_axis = _sequence_axis_of(x)

        if self.cfg.fp8_recipe in _DENSE_FP8:
            # One MXFP8 projection quantizes x once for all three.
            q_flat, k_flat, v_flat = _proj_parts(self.cfg, x, (self.w_q, self.w_k, self.w_v))
        else:
            q_flat = jnp.einsum("bsh,hd->bsd", x, self.w_q)
            k_flat = jnp.einsum("bsh,hd->bsd", x, self.w_k)
            v_flat = jnp.einsum("bsh,hd->bsd", x, self.w_v)
        # SConv: depthwise causal conv after the K projection. segment_ids (packed-document
        # boundaries) come from the mask so the conv never mixes across a document boundary.
        _seg = mask.segment_ids if isinstance(mask, AttentionMask) else None
        sconv_segment_ids = _seg[0] if _seg is not None else None
        if self.sconv_k is not None:
            k_flat = self.sconv_k(k_flat, sconv_segment_ids)
        q = rearrange(q_flat, "... (n d) -> ... n d", d=head_dim)
        k = rearrange(k_flat, "... (m d) -> ... m d", d=head_dim)
        v = rearrange(v_flat, "... (m d) -> ... m d", d=head_dim)

        if self.cfg.local_kv_heads is not None and self.cfg.global_kv_heads is not None:
            stored_kv_heads = self.cfg.stored_kv_heads

            # Both branches must agree on sharding, not just shape: `lax.cond` compares full types
            # under explicit mesh axes. The pass-through case keeps the projection's `model`-sharded
            # head axis, while the align case slices to one head -- which cannot stay sharded -- and
            # broadcasts back, giving an identical shape with a different sharding. Reshard both to
            # the same spec. This is a no-op wherever the mesh leaves `model` at one, which is why
            # the hero shape never hit it despite also setting local_kv_heads != global_kv_heads.
            #
            # Replicate the head axis rather than pinning it to `model`: a shape can carry fewer
            # KV heads than the model axis is wide (d768 stores one), and the KV tensors are small
            # enough -- at most a dozen heads of 128 -- that replication is not worth a special case.
            #
            # Keep the projection's sequence layout: under context parallelism the K/V gather
            # happens once, right before attention, so norm and RoPE run on the local shard and
            # the gather is not trapped inside this cond.
            kv_spec = P(_BATCH_AXES, residual_seq_axis, None, None)

            def _logical_kv(projection: jax.Array, num_kv_heads: int) -> jax.Array:
                # Replicate before slicing, not after: narrowing a `model`-sharded head axis to a
                # count that does not divide the mesh axis is unsupported.
                projection = reshard(projection, kv_spec)
                if num_kv_heads == stored_kv_heads:
                    return projection
                return align_kv_heads(projection[:, :, :num_kv_heads, :], num_q_heads=stored_kv_heads)

            k, v = jax.lax.cond(
                jnp.asarray(is_global, dtype=jnp.bool_),
                lambda kv: (
                    _logical_kv(kv[0], self.cfg.global_kv_heads),
                    _logical_kv(kv[1], self.cfg.global_kv_heads),
                ),
                lambda kv: (
                    _logical_kv(kv[0], self.cfg.local_kv_heads),
                    _logical_kv(kv[1], self.cfg.local_kv_heads),
                ),
                (k, v),
            )

        q = rms_norm(q)
        k = rms_norm(k)

        # Half-RoPE: apply rotary embedding only to the first half of Q/K head_dim (second half is
        # rope-free on every layer). ``disable_rope`` skips RoPE entirely on this layer -- long/global
        # layers run rope-free. It rides in as a traced per-layer scalar from the layer scan, so RoPE
        # is always computed and selected with ``jnp.where`` rather than a per-layer ``lax.cond``.
        if self.cfg.rope_fused:
            q, k = _apply_rotary_embedding_fused(
                q,
                k,
                seq_len=seq_len,
                head_dim=head_dim,
                rotary_dim=head_dim // 2,
                rope=self.cfg.rope,
                disable_rope=disable_rope,
            )
        else:

            def _rope(qh: jax.Array, kh: jax.Array) -> tuple[jax.Array, jax.Array]:
                half = head_dim // 2
                q_rot, k_rot = apply_rotary_embedding(
                    qh[..., :half], kh[..., :half], seq_len=seq_len, head_dim=half, rope=self.cfg.rope
                )
                return (
                    jnp.concatenate([q_rot, qh[..., half:]], axis=-1),
                    jnp.concatenate([k_rot, kh[..., half:]], axis=-1),
                )

            if isinstance(disable_rope, bool):
                if not disable_rope:
                    q, k = _rope(q, k)
            else:
                q_roped, k_roped = _rope(q, k)
                keep = ~jnp.asarray(disable_rope, dtype=jnp.bool_)
                q = jnp.where(keep, q_roped, q)
                k = jnp.where(keep, k_roped, k)
        q = q * self.cfg.qk_mult
        if self.cfg.qk_mult_long_scale != 1.0:
            q = q * jnp.where(is_global, self.cfg.qk_mult_long_scale, 1.0)
        # Q holds this row's position-dependent scale from here on, so FA4's zigzag query swap carries it.
        if global_query_scale is not None:
            q = q * jnp.where(is_global, global_query_scale, 1.0)[..., None, None].astype(q.dtype)
        seq_axis = _seq_axis(get_abstract_mesh())
        attn_out = attention(
            q,
            k,
            v,
            mask,
            implementation=self.cfg.attention_implementation,
            context_layout=self.cfg.attention_context_layout,
            context_axis=seq_axis,
        )
        if seq_axis is not None:
            attn_out = reshard_sequence_axis(attn_out, residual_seq_axis)
        # Exclusive Self Attention (XSA): subtract the component of yᵢ parallel to vᵢ, per head.
        # zᵢ = yᵢ - (yᵢᵀvᵢ / ‖vᵢ‖²) vᵢ.
        aligned_v = align_kv_heads(v, num_q_heads=attn_out.shape[2])
        # GPU XSA with GQA can give attn_out a backend-specific head sharding;
        # match v to that dynamic sharding before the per-head projection math.
        aligned_v = reshard(aligned_v, _partition_spec_of(attn_out) or P(_BATCH_AXES, None, None, "model"))
        dot = jnp.sum(attn_out * aligned_v, axis=-1, keepdims=True)
        v_norm_sq = jnp.sum(aligned_v * aligned_v, axis=-1, keepdims=True)
        attn_out = attn_out - (dot / (v_norm_sq + 1e-6)) * aligned_v
        # Headwise gating: sigmoid(x @ attn_gate) produces one scalar per head.
        gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dn->bsn", x, self.attn_gate))[..., None]
        attn_out = gate * attn_out
        # Merge heads into hidden dim while keeping model-axis sharding for w_o and the residual's
        # sequence layout: pinning the sequence to None here would all-gather it over context and
        # run w_o on the whole sequence on every context shard.
        attn_out = jnp.reshape(
            attn_out,
            (*attn_out.shape[:-2], attn_out.shape[-2] * attn_out.shape[-1]),
            out_sharding=P(_BATCH_AXES, residual_seq_axis, "model"),
        )
        return _proj(self.cfg, attn_out, self.w_o, out_sharding=P(_BATCH_AXES, residual_seq_axis, None))


class RMSNorm(eqx.Module):
    weight: jax.Array
    eps: float = eqx.field(static=True)

    @staticmethod
    def init(dim: int, eps: float) -> "RMSNorm":
        return RMSNorm(weight=jnp.ones((dim,), dtype=jnp.float32), eps=eps)

    @named_call
    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        weight = unshard(self.weight)
        dtype = x.dtype
        x = x.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
        normed = x * jax.lax.rsqrt(variance + self.eps)
        return (normed * weight).astype(dtype)


class GatedNorm(eqx.Module):
    """Learnable per-dimension gating. Compensates for AdamH's bounded activation norms.
    See https://arxiv.org/abs/2601.22966v1"""

    w_down: jax.Array
    w_up: jax.Array

    @staticmethod
    def init(hidden_dim: int, initializer_std: float, *, key: PRNGKeyArray) -> "GatedNorm":
        k_down, k_up = random.split(key)
        return GatedNorm(
            w_down=reshard(_init_weight(k_down, (hidden_dim, _GATED_NORM_RANK), initializer_std), P(None, None)),
            w_up=reshard(_init_weight(k_up, (_GATED_NORM_RANK, hidden_dim), initializer_std), P(None, None)),
        )

    @named_call
    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        gate_hidden = jnp.einsum("...d,dr->...r", x, self.w_down)
        # TODO: silu activation here isn't explored, just cargo-culted from Qwen. Likely low-hanging ablation fruit
        # (e.g. compare no activation, relu, etc.).
        gate_hidden = jax.nn.silu(gate_hidden)
        gate = jax.nn.sigmoid(jnp.einsum("...r,rd->...d", gate_hidden, self.w_up))
        return x * gate.astype(x.dtype)


class DenseMLP(eqx.Module):
    w_gate: jax.Array
    w_up: jax.Array
    w_down: jax.Array

    @staticmethod
    def init(hidden_dim: int, intermediate_dim: int, initializer_std: float, *, key: PRNGKeyArray) -> "DenseMLP":
        k_gate, k_up, k_down = random.split(key, 3)
        return DenseMLP(
            w_gate=reshard(
                _init_weight(k_gate, (hidden_dim, intermediate_dim), initializer_std), P(_FSDP_AXES, "model")
            ),
            w_up=reshard(_init_weight(k_up, (hidden_dim, intermediate_dim), initializer_std), P(_FSDP_AXES, "model")),
            w_down=reshard(
                _init_weight(k_down, (intermediate_dim, hidden_dim), initializer_std), P("model", _FSDP_AXES)
            ),
        )

    @named_call
    def __call__(
        self,
        x: Float[Array, "B S D"],
        *,
        activation: MoeActivation = ActivationFunctionEnum.silu,
    ) -> Float[Array, "B S D"]:
        if isinstance(activation, ActivationFunctionEnum):
            activation_fn = activation.to_jax_fn()
        else:
            activation_fn = activation

        x_flat = _flatten_tokens(x)
        gate = jnp.einsum("td,dm->tm", x_flat, self.w_gate)
        up = jnp.einsum("td,dm->tm", x_flat, self.w_up)
        out_flat = jnp.einsum("tm,md->td", activation_fn(gate) * up, self.w_down, out_sharding=_token_spec())
        return _unflatten_tokens(out_flat, x)


def _shared_experts_fused(
    cfg: GrugModelConfig, shared: tuple[DenseMLP, ...], x: Float[Array, "B S D"]
) -> Float[Array, "B S D"]:
    """The sum of the SwiGLU shared experts as two projections: one onto every expert's gate/up columns, and one
    from their concatenated hidden activations through the stacked ``w_down``. Same function as summing each
    ``DenseMLP``; under an MXFP8 dense ``fp8_recipe`` it quantizes ``x`` and the hidden activations once."""
    x_flat = _flatten_tokens(x)
    parts = iter(_proj_parts(cfg, x_flat, tuple(w for e in shared for w in (e.w_gate, e.w_up))))
    hidden = [jax.nn.silu(gate) * up for gate, up in zip(parts, parts, strict=True)]
    w_down = jnp.concatenate([expert.w_down for expert in shared], axis=0)
    out_flat = _proj(cfg, jnp.concatenate(hidden, axis=-1), w_down, out_sharding=_token_spec())
    return _unflatten_tokens(out_flat, x)


def _summarize_router_metrics(router_metrics: dict[str, jax.Array]) -> dict[str, jax.Array | SummaryStats]:
    routing_entropy = router_metrics["routing_entropy_per_layer"]
    routing_counts = router_metrics["routing_counts_per_layer"]
    load_balancing_loss = router_metrics["load_balancing_loss_per_layer"]
    router_z_loss = router_metrics["router_z_loss_per_layer"]
    capacity_overflow = router_metrics["capacity_overflow_per_layer"]
    sender_capacity_overflow = router_metrics["sender_capacity_overflow_per_layer"]
    receiver_capacity_overflow = router_metrics["receiver_capacity_overflow_per_layer"]
    skipped_assignments = router_metrics["skipped_assignments_per_layer"]
    margin_min = router_metrics["margin_min_per_layer"]  # HIST estimator's live grid lo per layer (0 under TOPK)
    margin_max = router_metrics["margin_max_per_layer"]  # HIST estimator's live grid hi per layer (0 under TOPK)
    qb_beta = router_metrics.get("qb_beta_per_layer")  # per-layer per-expert beta; router_bias = -qb_beta
    num_layers = int(routing_entropy.shape[0])

    # Per-layer total assignments = sum of routing_counts over experts (= tokens * k).
    assignments_per_layer = jnp.sum(routing_counts.astype(jnp.float32), axis=-1)
    capacity_overflow_rate = capacity_overflow.astype(jnp.float32) / jnp.maximum(assignments_per_layer, 1.0)
    sender_overflow_rate = sender_capacity_overflow.astype(jnp.float32) / jnp.maximum(assignments_per_layer, 1.0)
    receiver_overflow_rate = receiver_capacity_overflow.astype(jnp.float32) / jnp.maximum(assignments_per_layer, 1.0)
    total_positions_per_layer = assignments_per_layer + skipped_assignments.astype(jnp.float32)
    skipped_fraction = skipped_assignments.astype(jnp.float32) / jnp.maximum(total_positions_per_layer, 1.0)

    out: dict[str, jax.Array | SummaryStats] = {
        "train/router/routing_entropy_mean": jnp.mean(routing_entropy),
        "train/router/load_balancing_loss": jnp.mean(load_balancing_loss),
        "train/router/router_z_loss": jnp.mean(router_z_loss),
        "train/router/routing_counts_per_layer": routing_counts,
        "train/router/capacity_overflow_rate_mean": jnp.mean(capacity_overflow_rate),
        "train/router/sender_overflow_rate_mean": jnp.mean(sender_overflow_rate),
        "train/router/receiver_overflow_rate_mean": jnp.mean(receiver_overflow_rate),
        "train/router/skipped_padding_fraction_mean": jnp.mean(skipped_fraction),
        # QB HIST margin range: min over layers and max over layers, plus per-layer below.
        "train/router/margin_min": jnp.min(margin_min),
        "train/router/margin_max": jnp.max(margin_max),
        "qb_beta_per_layer": qb_beta,
    }
    if "overflow_rounds_per_layer" in router_metrics:
        out["train/router/overflow_rounds_max"] = jnp.max(router_metrics["overflow_rounds_per_layer"])
    if qb_beta is not None:
        # Router bias applied to the logits is -qb_beta; log the extent of the per-expert bias.
        out["train/router/bias_min"] = -jnp.max(qb_beta)
        out["train/router/bias_max"] = -jnp.min(qb_beta)
    for i in range(num_layers):
        out[f"train/router/layer_{i}/routing_entropy"] = routing_entropy[i]
        out[f"train/router/layer_{i}/load_balancing_loss"] = load_balancing_loss[i]
        out[f"train/router/layer_{i}/router_z_loss"] = router_z_loss[i]
        out[f"train/router/layer_{i}/routing_hist"] = _histogram_from_expert_counts(routing_counts[i])
        out[f"train/router/layer_{i}/capacity_overflow_rate"] = capacity_overflow_rate[i]
        out[f"train/router/layer_{i}/margin_min"] = margin_min[i]
        out[f"train/router/layer_{i}/margin_max"] = margin_max[i]
    return out


def _histogram_from_expert_counts(expert_counts: jax.Array) -> SummaryStats:
    counts = jnp.asarray(expert_counts, dtype=jnp.float32)
    num_experts = counts.shape[0]
    expert_ids = jnp.arange(num_experts, dtype=jnp.float32)
    num = jnp.sum(counts)
    sum_values = jnp.sum(counts * expert_ids)
    sum_squares = jnp.sum(counts * expert_ids * expert_ids)
    nonzero = counts > 0
    min_value = jnp.where(nonzero, expert_ids, jnp.inf).min()
    max_value = jnp.where(nonzero, expert_ids, -jnp.inf).max()
    min_value = jnp.where(num > 0, min_value, 0.0)
    max_value = jnp.where(num > 0, max_value, 0.0)
    bucket_limits = jnp.arange(num_experts + 1, dtype=jnp.float32)
    histogram = Histogram(bucket_limits=bucket_limits, bucket_counts=counts)
    return SummaryStats.from_reduced_values(
        min=min_value,
        max=max_value,
        num=num,
        nonzero_count=jnp.sum(nonzero),
        sum=sum_values,
        sum_squares=sum_squares,
        histogram=histogram,
    )


def _bincount_upper_quantile(
    s_local: jax.Array,
    token_valid_local: jax.Array,
    *,
    num_experts: int,
    n_bins: int,
    lo: jax.Array,
    hi: jax.Array,
    target_rank: jax.Array | float,
    token_axes: tuple[str, ...],
) -> jax.Array:
    """Per-expert (1-K/E) upper quantile of ``s_local`` via one fused bincount over ``[lo, hi]``.

    Runs inside a ``shard_map``: a single ``jnp.bincount`` over an expert-major flat index
    (``expert*n_bins + bin``, clip-to-edge) builds the local per-expert histogram, one integer ``psum``
    pools it globally, and beta is read from the top-cumulative counts, interpolated in the crossing bin.
    """
    bin_width = (hi - lo) / n_bins
    expert_ids = jnp.arange(num_experts, dtype=jnp.int32)[None, :]
    idx = jnp.clip(((s_local - lo) / bin_width).astype(jnp.int32), 0, n_bins - 1)
    flat = jnp.where(
        token_valid_local[:, None],
        expert_ids * n_bins + idx,
        num_experts * n_bins,
    ).reshape(-1)
    local_counts = jnp.bincount(flat, length=num_experts * n_bins).reshape(num_experts, n_bins)
    counts = jax.lax.psum(local_counts, axis_name=token_axes).astype(jnp.float32)
    cum_from_top = jnp.cumsum(counts[:, ::-1], axis=-1)[:, ::-1]  # #{margins in bins >= b}
    bstar = jnp.clip(jnp.sum((cum_from_top >= target_rank).astype(jnp.int32), axis=-1) - 1, 0, n_bins - 1)
    ct_b = jnp.take_along_axis(cum_from_top, bstar[:, None], axis=-1)[:, 0]
    h_b = jnp.take_along_axis(counts, bstar[:, None], axis=-1)[:, 0]
    lower_edge = lo + bstar.astype(jnp.float32) * bin_width
    return lower_edge + bin_width * (ct_b - target_rank) / jnp.maximum(h_b, 1.0)


def _qb_beta_hist(
    s_ma: jax.Array,
    token_valid: jax.Array,
    mesh: jax.sharding.AbstractMesh,
    *,
    num_experts_per_token: int,
    num_experts: int,
    n_bins: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Global (1-K/E)-quantile of the logit margins over the live ``[min, max]`` grid (this step's).

    A ``pmin``/``pmax`` sets the grid to the exact current range of the margins, then
    ``_bincount_upper_quantile`` reads the per-expert threshold. Replaces the per-device ``top_k`` +
    ``pmean`` estimate with a smoother global quantile at the cost of the per-expert count reduction.

    Padding is omitted from the histogram and from the dynamic target rank. Returns
    ``(beta, margin_min, margin_max)``: the per-expert threshold plus the live margin
    range (the grid ``lo``/``hi``), surfaced for logging.
    """

    token_axes = _token_axes(mesh)

    def _fn(s_local: jax.Array, valid_local: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        # pmin/pmax have no autodiff rule and the range is a control quantity, so detach their inputs;
        # the bincount path drops tangents at the integer bin cast, so it needs none downstream either.
        valid_margin = valid_local[:, None]
        lo = jax.lax.pmin(
            jax.lax.stop_gradient(jnp.min(jnp.where(valid_margin, s_local, jnp.inf))),
            axis_name=token_axes,
        )
        hi = jax.lax.pmax(
            jax.lax.stop_gradient(jnp.max(jnp.where(valid_margin, s_local, -jnp.inf))),
            axis_name=token_axes,
        )
        valid_tokens = jax.lax.psum(jnp.sum(valid_local, dtype=jnp.int32), axis_name=token_axes)
        lo = jnp.where(valid_tokens > 0, lo, 0)
        hi = jnp.where(valid_tokens > 0, hi, 0)
        hi_grid = jnp.maximum(hi, lo + 1e-6)  # guard a degenerate all-equal range
        target_rank = valid_tokens.astype(jnp.float32) * num_experts_per_token / num_experts
        beta = _bincount_upper_quantile(
            s_local,
            valid_local,
            num_experts=num_experts,
            n_bins=n_bins,
            lo=lo,
            hi=hi_grid,
            target_rank=target_rank,
            token_axes=token_axes,
        )
        beta = jnp.where(valid_tokens > 0, beta, 0)
        return beta, lo, hi  # surface the live margin range for logging

    return shard_map(
        _fn,
        mesh=mesh,
        in_specs=(P(token_axes, None), P(token_axes)),
        out_specs=(P(), P(), P()),
    )(s_ma, token_valid)


def validate_replay_experts(replay_experts: np.ndarray, config: GrugModelConfig) -> None:
    """Check host captures in the model's expert order before packing or narrowing their IDs.

    A layer with no capture uses K zeros. An actual route can include expert zero once.
    """
    k = config.num_experts_per_token
    if k < 2 or replay_experts.shape[-2:] != (config.num_layers, k):
        raise ValueError("Route capture must match the model's layer count and top-k (at least two)")
    if not np.issubdtype(replay_experts.dtype, np.integer):
        raise ValueError("Captured expert IDs must be integers")
    # Bound sorting scratch space independently of the context length.
    rows = replay_experts.reshape(-1, k)
    for start in range(0, len(rows), _REPLAY_VALIDATION_ROWS):
        ordered = np.sort(rows[start : start + _REPLAY_VALIDATION_ROWS], axis=-1)
        if np.any(ordered[:, 0] < 0) or np.any(ordered[:, -1] >= config.num_experts):
            raise ValueError("Captured expert ID outside the model's expert bank")
        repeated = np.any(ordered[:, 1:] == ordered[:, :-1], axis=-1)
        if np.any(repeated & (ordered[:, -1] != 0)):
            raise ValueError("Captured route contains duplicate expert IDs")


class _LayerReplay(NamedTuple):
    experts: Integer[Array, "T K"]
    captured: Bool[Array, "T 1"]


class MoEMLP(eqx.Module):
    """QB-routed MoE with sigmoid combine weights."""

    router: jax.Array
    router_bias: jax.Array
    expert_mlp: MoEExpertMlp
    w_latent_down: jax.Array | None
    latent_norm: RMSNorm | None
    w_latent_up: jax.Array | None
    cfg: GrugModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "MoEMLP":
        k_router, k_expert, k_down, k_up = random.split(key, 4)
        mesh = get_abstract_mesh()

        expert_axis_size = _mesh_axis_size(mesh, "expert")
        if cfg.num_experts % expert_axis_size != 0:
            raise ValueError(f"num_experts={cfg.num_experts} must be divisible by expert axis size={expert_axis_size}")

        d, e = cfg.hidden_dim, cfg.num_experts
        # Routed experts live in the latent space; the router reads the full-width token, so its
        # own projection keeps `hidden_dim`.
        expert_width = cfg.latent_dim if cfg.latent_dim is not None else d
        latent = cfg.latent_dim
        return MoEMLP(
            router=reshard(_init_weight(k_router, (d, e), cfg.initializer_std), P(None, None)),
            router_bias=jnp.zeros((e,)),
            w_latent_down=(
                None
                if latent is None
                else reshard(_init_weight(k_down, (d, latent), cfg.initializer_std), P(_FSDP_AXES, "model"))
            ),
            latent_norm=None if latent is None else RMSNorm.init(latent, cfg.layer_norm_eps),
            w_latent_up=(
                None
                if latent is None
                else reshard(_init_weight(k_up, (latent, d), cfg.initializer_std), P("model", _FSDP_AXES))
            ),
            expert_mlp=MoEExpertMlp.init(
                num_experts=cfg.num_experts,
                hidden_dim=expert_width,
                intermediate_dim=cfg.intermediate_dim,
                initializer_std=cfg.initializer_std,
                key=k_expert,
                implementation=cfg.moe_implementation,
                activation=ActivationFunctionEnum.silu,
                capacity_factor=cfg.capacity_factor,
                pooled_transport_capacity_factor=cfg.pooled_transport_capacity_factor,
                expert_chunks=cfg.expert_chunks,
                num_expert_waves=cfg.num_expert_waves,
                shadow_experts=cfg.shadow_experts,
                overflow_rounds=cfg.overflow_rounds,
                mxfp8=_expert_mxfp8(cfg),
                pspecs=MoEExpertMlpPspecs(expert=_EXPERT_WEIGHT_AXES),
            ),
            cfg=cfg,
        )

    @named_call
    def __call__(
        self,
        x: Float[Array, "B S D"],
        token_valid: Bool[Array, "B S"],
        replay: _LayerReplay | None = None,
    ) -> tuple[Float[Array, "B S D"], dict[str, jax.Array]]:
        x_flat = _flatten_tokens(x)
        token_valid_flat = _flatten_tokens(token_valid)
        # Keep the router path in fp32 before top-k, softmax, and QB statistics.
        router_logits = jnp.einsum("td,de->te", x_flat, reshard(self.router, P(None, None))).astype(jnp.float32)
        biased_logits = router_logits + jax.lax.stop_gradient(self.router_bias)
        router_probs = jax.nn.softmax(router_logits, axis=-1)
        # Select top-(K+1) on biased logits; the (K+1)-th is the QB threshold alpha.
        selected_experts = _router_top_k(biased_logits, self.cfg.num_experts_per_token + 1)
        qb_alpha = jnp.take_along_axis(biased_logits, selected_experts[:, -1:], axis=-1)
        selected_experts = selected_experts[:, :-1]
        if replay is not None:
            # Replay only the discrete choice. Gradients still flow through the live gate scores.
            use_recorded = replay.captured & token_valid_flat[:, None]
            selected_experts = jnp.where(use_recorded, replay.experts.astype(jnp.int32), selected_experts)
        # Sigmoid combine weights on unbiased logits for selected experts.
        unbiased_topk = jnp.take_along_axis(router_logits, selected_experts, axis=-1)
        combine_weights_f = jax.nn.sigmoid(unbiased_topk)
        # Renormalize K combine weights to sum to ``_ROUTING_RENORM_SUM`` (baked in).
        denom = jnp.sum(combine_weights_f, axis=-1, keepdims=True)
        combine_weights_f = combine_weights_f * (_ROUTING_RENORM_SUM / (denom + 1e-9))
        combine_weights = combine_weights_f.astype(x.dtype)
        mesh = get_abstract_mesh()
        # Per-shard partials only; the cross-device reduction happens once after the layer scan.
        router_stats = moe_routing_stats_local(
            reshard(selected_experts, _token_spec()),
            reshard(router_probs, _token_spec()),
            reshard(router_logits, _token_spec()),
            reshard(token_valid_flat, _token_spec()),
            mesh,
            batch_axes=_token_axes(mesh),
            num_experts=self.cfg.num_experts,
        )
        # Sharded QB: estimate each expert's threshold beta from the margins `s - alpha`.
        s_minus_alpha = reshard(router_logits - qb_alpha, _token_spec())
        if self.cfg.qb_estimator == QbEstimator.HIST:
            beta, margin_min, margin_max = _qb_beta_hist(
                s_minus_alpha,
                reshard(token_valid_flat, _token_spec()),
                mesh,
                num_experts_per_token=self.cfg.num_experts_per_token,
                num_experts=self.cfg.num_experts,
                n_bins=self.cfg.qb_hist_bins,
            )
            router_stats["qb_beta"] = beta
            router_stats["margin_min"] = margin_min
            router_stats["margin_max"] = margin_max
        else:
            token_axes = _token_axes(mesh)

            def _local_qb_beta(s_ma, valid):
                qb_count = qb_topk_physical_count(
                    s_ma.shape[0],
                    num_experts_per_token=self.cfg.num_experts_per_token,
                    num_experts=self.cfg.num_experts,
                )
                # The cross-shard weighted mean is deferred to `reduce_moe_routing_stats`, and beta is
                # not read until the next step.
                beta, valid_count = qb_beta_topk_shard(
                    s_ma,
                    valid,
                    physical_count=qb_count,
                    num_experts_per_token=self.cfg.num_experts_per_token,
                    num_experts=self.cfg.num_experts,
                )
                return beta[None, :], valid_count[None]

            router_stats["qb_beta_local"], router_stats["qb_beta_weight_local"] = shard_map(
                _local_qb_beta,
                mesh=mesh,
                in_specs=(P(token_axes, None), P(token_axes)),
                out_specs=(P(token_axes, None), P(token_axes)),
            )(s_minus_alpha, reshard(token_valid_flat, _token_spec()))
            # TOPK has no histogram grid, so no live margin range to surface. Reshard the
            # placeholder onto the run's mesh: a bare constant carries an empty-mesh sharding,
            # and stacking that through the router stats leaves the train step's inputs placed
            # inconsistently with the compiled executable under offloaded pinned-host state.
            zero = reshard(jnp.zeros((), dtype=jnp.float32), P())
            router_stats["margin_min"] = zero
            router_stats["margin_max"] = zero

        # LatentMoE: compress before dispatch so the expert-parallel all-to-all carries
        # `latent_dim`-wide rows in both directions. The router above already read the full-width
        # token, and the shared experts in the enclosing block never see this path.
        routed_input = x_flat
        if self.w_latent_down is not None and self.latent_norm is not None:
            routed_input = _proj(self.cfg, x_flat, self.w_latent_down.astype(x_flat.dtype), out_sharding=_token_spec())
            # Keep the expert input scale independent of the down-projection initialization.
            routed_input = self.latent_norm(routed_input)
        moe_out = self.expert_mlp(
            routed_input,
            selected_experts.astype(jnp.int32),
            combine_weights,
            token_valid=token_valid_flat,
            mesh=get_abstract_mesh(),
            report_capacity_overflow=self.cfg.report_capacity_overflow,
        )
        if self.cfg.report_capacity_overflow:
            routed_flat, capacity_overflow = moe_out
            dropped_assignments = capacity_overflow.dropped
            sender_dropped_assignments = capacity_overflow.sender_dropped
            receiver_dropped_assignments = capacity_overflow.receiver_dropped
            skipped_assignments = capacity_overflow.padding_skipped
            if capacity_overflow.overflow_round_count is not None:
                router_stats["overflow_rounds"] = capacity_overflow.overflow_round_count
        else:
            routed_flat = moe_out
            dropped_assignments = _zero_dropped_assignments()
            sender_dropped_assignments = _zero_dropped_assignments()
            receiver_dropped_assignments = _zero_dropped_assignments()
            skipped_assignments = padding_skipped_assignments(token_valid_flat, topk=self.cfg.num_experts_per_token)
        routed_flat = tree_checkpoint_name(routed_flat, MOE_OUTPUT_REMAT_NAME)
        router_stats["capacity_overflow"] = dropped_assignments
        router_stats["sender_capacity_overflow"] = sender_dropped_assignments
        router_stats["receiver_capacity_overflow"] = receiver_dropped_assignments
        router_stats["skipped_assignments"] = skipped_assignments

        # Expand after the combine: `expert_mlp` already returns the weight-summed expert output,
        # which is the vector the paper's W_up acts on.
        if self.w_latent_up is not None:
            routed_flat = _proj(
                self.cfg, routed_flat, self.w_latent_up.astype(routed_flat.dtype), out_sharding=_token_spec()
            )

        return _unflatten_tokens(routed_flat, x), router_stats


class Block(eqx.Module):
    rms_attn: RMSNorm
    attn_gated_norm: GatedNorm
    attn: CausalSelfAttention
    rms_mlp: RMSNorm
    mlp_gated_norm: GatedNorm
    mlp: MoEMLP
    shared: tuple[DenseMLP, ...] | None
    sconv_attn: "ShortConv | None"  # SConv on the attention branch output (cfg.sconv)
    sconv_mlp: "ShortConv | None"  # SConv on the MoE branch output (cfg.sconv)

    @staticmethod
    def init(cfg: GrugModelConfig, *, key: PRNGKeyArray) -> "Block":
        attn_key, mlp_key, shared_key, gn_attn_key, gn_mlp_key = random.split(key, 5)
        shared = None
        if cfg.shared_expert_intermediate_dim > 0:
            num_shared_experts = cfg.num_shared_experts
            per_expert_dim = cfg.shared_expert_intermediate_dim
            if num_shared_experts == 1:
                shared_keys = (shared_key,)
            else:
                shared_keys = tuple(random.split(shared_key, num_shared_experts))
            shared = tuple(
                DenseMLP.init(cfg.hidden_dim, per_expert_dim, cfg.initializer_std, key=key) for key in shared_keys
            )
        return Block(
            rms_attn=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            attn_gated_norm=GatedNorm.init(cfg.hidden_dim, cfg.initializer_std, key=gn_attn_key),
            attn=CausalSelfAttention.init(cfg, key=attn_key),
            rms_mlp=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            mlp_gated_norm=GatedNorm.init(cfg.hidden_dim, cfg.initializer_std, key=gn_mlp_key),
            mlp=MoEMLP.init(cfg, key=mlp_key),
            shared=shared,
            sconv_attn=(
                ShortConv.init(cfg.hidden_dim, cfg.sconv_kernel) if cfg.sconv and "attn" in cfg.sconv_sites else None
            ),
            sconv_mlp=(
                ShortConv.init(cfg.hidden_dim, cfg.sconv_kernel) if cfg.sconv and "mlp" in cfg.sconv_sites else None
            ),
        )

    @named_call
    def __call__(
        self,
        x: Float[Array, "B S D"],
        mask: AttentionMask | jax.Array,
        disable_rope: bool | jax.Array = False,
        is_global: bool | jax.Array = False,
        global_query_scale: Float[Array, "B S"] | None = None,
        replay: _LayerReplay | None = None,
    ) -> tuple[Float[Array, "B S D"], dict[str, jax.Array]]:
        # A remat policy acts on named intermediates, and a block argument is not one. This
        # reassignment routes every use below through the name, which lets the policy offload it.
        x = tree_checkpoint_name(x, LAYER_CARRY_REMAT_NAME)
        # segment_ids (packed-document boundaries) for the branch-output SConvs; None when unpacked.
        _seg = mask.segment_ids if isinstance(mask, AttentionMask) else None
        sconv_segment_ids = _seg[0] if _seg is not None else None

        attn_in = self.attn_gated_norm(self.rms_attn(x))
        attn_out = self.attn(
            attn_in, mask, disable_rope=disable_rope, is_global=is_global, global_query_scale=global_query_scale
        )
        if self.sconv_attn is not None:
            attn_out = self.sconv_attn(attn_out, sconv_segment_ids)
        x = x + attn_out
        mlp_in = self.mlp_gated_norm(self.rms_mlp(x))
        token_valid = token_validity_from_attention_mask(mask, batch_size=x.shape[0], sequence_length=x.shape[1])
        mlp_out, router_stats = self.mlp(mlp_in, token_valid, replay)
        if self.shared is not None:
            if self.attn.cfg.fp8_recipe in _DENSE_FP8:
                mlp_out = mlp_out + _shared_experts_fused(self.attn.cfg, self.shared, mlp_in)
            else:
                for shared_expert in self.shared:
                    mlp_out = mlp_out + shared_expert(mlp_in, activation=ActivationFunctionEnum.silu)
        if self.sconv_mlp is not None:
            mlp_out = self.sconv_mlp(mlp_out, sconv_segment_ids)
        x = x + mlp_out
        return x, router_stats


def _long_layer_schedule(num_layers: int, global_every: int) -> jax.Array:
    # Every global_every-th layer is full-causal, and the last layer always is, so a depth that is
    # not a multiple of global_every still ends on a global-context layer.
    layer_indices = jnp.arange(num_layers)
    return (((layer_indices + 1) % global_every) == 0) | (layer_indices == num_layers - 1)


class Transformer(eqx.Module):
    token_embed: jax.Array
    embed_norm: RMSNorm
    embed_gated_norm: GatedNorm
    output_proj: jax.Array
    stacked_blocks: ArrayStacked[Block]
    final_norm: RMSNorm
    final_gated_norm: GatedNorm
    config: GrugModelConfig = eqx.field(static=True)

    @staticmethod
    def init(
        cfg_or_vocab: GrugModelConfig | Axis,
        config: GrugModelConfig | None = None,
        *,
        key: PRNGKeyArray,
    ) -> "Transformer":
        if isinstance(cfg_or_vocab, Axis):
            if config is None:
                raise ValueError("config must be provided when initializing with a Vocab axis")
            cfg = (
                config
                if cfg_or_vocab.size == config.vocab_size
                else dataclasses.replace(config, vocab_size=cfg_or_vocab.size)
            )
        else:
            if config is not None:
                raise ValueError("config must not be provided when initializing directly from GrugModelConfig")
            cfg = cfg_or_vocab

        embed_key, out_key, embed_gn_key, final_gn_key, *block_keys = random.split(key, cfg.num_layers + 4)
        token_embed = reshard(
            _init_weight(embed_key, (cfg.vocab_size, cfg.hidden_dim), cfg.initializer_std), _EMBED_PARTITION_SPEC
        )
        output_proj = reshard(
            _init_weight(out_key, (cfg.hidden_dim, cfg.vocab_size), cfg.initializer_std), _LM_HEAD_PARTITION_SPEC
        )
        stacked_blocks = ArrayStacked.init(cfg.num_layers, Block)(cfg, key=jnp.stack(block_keys))
        return Transformer(
            token_embed=token_embed,
            embed_norm=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            embed_gated_norm=GatedNorm.init(cfg.hidden_dim, cfg.initializer_std, key=embed_gn_key),
            output_proj=output_proj,
            stacked_blocks=stacked_blocks,
            final_norm=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps),
            final_gated_norm=GatedNorm.init(cfg.hidden_dim, cfg.initializer_std, key=final_gn_key),
            config=cfg,
        )

    @property
    def Vocab(self) -> Axis:
        return Axis("vocab", self.config.vocab_size)

    @named_call
    def __call__(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
        *,
        replay_experts: Integer[Array, "B S L K"] | None = None,
    ) -> tuple[Float[Array, "B S D"], dict[str, jax.Array]]:
        """Return normalized hidden states and router statistics.

        Check ``replay_experts`` with ``validate_replay_experts`` before dispatch. IDs index the
        resident expert bank. Put each generated token's routes on the preceding predictor
        position within its document, starting at the final prompt token of each turn.
        Leave uncaptured positions zero.
        """
        cfg = self.config
        layer_experts = captured = None
        if replay_experts is not None:
            expected = (*token_ids.shape, cfg.num_layers, cfg.num_experts_per_token)
            if replay_experts.shape != expected or cfg.num_experts_per_token < 2:
                raise ValueError(f"Expected prediction-aligned expert IDs of shape {expected} with top-k >= 2")
            if not jnp.issubdtype(replay_experts.dtype, jnp.integer):
                raise ValueError("Captured expert IDs must be integers")
            # Follow the same context-shard order as the MLP. SkyRL falls back to native
            # routing for the entire token when any layer has an all-zero sentinel.
            flat = _flatten_tokens(replay_experts)
            captured = jnp.all(jnp.any(flat != 0, axis=-1), axis=-1, keepdims=True)
            layer_experts = jnp.moveaxis(flat, 1, 0)
        hidden = _embedding_gather(self.token_embed, token_ids)
        hidden = self.embed_gated_norm(self.embed_norm(hidden))

        # Local layers use a sliding window; every global_every-th layer is full causal.
        long_mask = AttentionMask.causal()
        if isinstance(mask, AttentionMask) and mask.segment_ids is not None:
            # Pin the per-token [B, S] segment ids batch-sharded before they enter the layer-scan
            # and use one array for both sides of self-attention. Resharding the original tuple
            # separately loses object identity and adds a runtime equality conditional whose output
            # is pinned to device 0.
            q_segment_ids, _ = mask.segment_ids
            q_segment_ids = _batch_reshard(q_segment_ids)
            long_mask = AttentionMask(
                is_causal=True, segment_ids=(q_segment_ids, q_segment_ids), context_halo=mask.context_halo
            )

        if cfg.remat_mode == "save_moe":
            remat_policy = jax.checkpoint_policies.save_only_these_names(*MOE_REMAT_SAVE_NAMES)
        elif cfg.remat_mode == OFFLOAD_CARRY_REMAT_MODE:
            # XLA stacks each offloaded name's scan residuals into one pinned allocation.
            # Adding names is therefore not free. The carry alone fits. The carry plus the
            # attention residuals exceeds the host memory the run has.
            remat_policy = jax.checkpoint_policies.save_and_offload_only_these_names(
                names_which_can_be_saved=[MOE_OUTPUT_REMAT_NAME],
                names_which_can_be_offloaded=[LAYER_CARRY_REMAT_NAME],
                offload_src="device",
                offload_dst="pinned_host",
            )
        else:
            remat_policy = None

        # Homogeneous scan: one compiled Block body over the stacked layers. The per-layer
        # short/long choice rides in as a Bool[num_layers] scan input.
        mask_schedule = _long_layer_schedule(cfg.num_layers, cfg.global_every)
        # Precompute the FA4 per-token metadata for both the full-causal (long) and sliding-window
        # (short) layers outside the scan, then select per layer with a jnp.where inside the body:
        # the sliding window is a static AttentionMask field the scan body cannot vary, so the
        # per-layer window rides in as the selected bound arrays. ``valid`` is window-independent, so
        # it is shared; long/global layers run rope-free (``disable_rope`` is the per-layer scalar).
        batch_size, seq_len = hidden.shape[0], hidden.shape[1]
        long_lower_bounds, valid = fa4_cute_segment_bounds(
            long_mask, batch_size=batch_size, seq_len=seq_len, sliding_window=None
        )
        short_lower_bounds, _ = fa4_cute_segment_bounds(
            long_mask, batch_size=batch_size, seq_len=seq_len, sliding_window=cfg.sliding_window
        )
        # The bounds hold global key positions, so a context-parallel run splits them along
        # the sequence exactly like Q.
        bounds_spec = P(_BATCH_AXES, _seq_axis(get_abstract_mesh()))
        long_lower_bounds = reshard(long_lower_bounds, bounds_spec)
        short_lower_bounds = reshard(short_lower_bounds, bounds_spec)
        valid = reshard(valid, bounds_spec)
        global_query_scale = _global_query_scale(cfg, long_lower_bounds, valid)

        def _scan_layers(
            carry_hidden: Float[Array, "B S D"],
            scan_inputs: tuple[Block, jax.Array, jax.Array | None],
        ) -> tuple[Float[Array, "B S D"], dict[str, jax.Array]]:
            layer, layer_use_long_mask, experts = scan_inputs
            use_long = jnp.asarray(layer_use_long_mask, dtype=jnp.bool_)
            layer_mask = long_mask.for_layer(
                long_lower_bounds, short_lower_bounds, valid, window=cfg.sliding_window, use_global=use_long
            )
            return eqx.filter_checkpoint(layer, policy=remat_policy)(
                carry_hidden,
                layer_mask,
                use_long,
                use_long,
                global_query_scale,
                _LayerReplay(experts, captured) if experts is not None and captured is not None else None,
            )

        hidden, stacked_router_stats = jax.lax.scan(
            _scan_layers, hidden, xs=(self.stacked_blocks.stacked, mask_schedule, layer_experts)
        )
        # One cross-device reduction for the whole stack of layers, instead of one inside every
        # scan iteration. See `moe_routing_stats_local`.
        reduced_router_stats = reduce_moe_routing_stats(
            stacked_router_stats,
            num_experts=cfg.num_experts,
            num_experts_per_token=cfg.num_experts_per_token,
        )
        router_metrics = {
            "routing_entropy_per_layer": reduced_router_stats["routing_entropy"],
            "routing_counts_per_layer": reduced_router_stats["routing_counts"],
            "load_balancing_loss_per_layer": reduced_router_stats["load_balancing_loss"],
            "router_z_loss_per_layer": reduced_router_stats["router_z_loss"],
            "qb_beta_per_layer": reduced_router_stats["qb_beta"],
            "capacity_overflow_per_layer": stacked_router_stats["capacity_overflow"],
            "sender_capacity_overflow_per_layer": stacked_router_stats["sender_capacity_overflow"],
            "receiver_capacity_overflow_per_layer": stacked_router_stats["receiver_capacity_overflow"],
            "skipped_assignments_per_layer": stacked_router_stats["skipped_assignments"],
            "margin_min_per_layer": stacked_router_stats["margin_min"],
            "margin_max_per_layer": stacked_router_stats["margin_max"],
        }
        if "overflow_rounds" in stacked_router_stats:
            router_metrics["overflow_rounds_per_layer"] = stacked_router_stats["overflow_rounds"]
        hidden = self.final_gated_norm(self.final_norm(hidden))
        return hidden, router_metrics

    @named_call
    def logits(
        self,
        token_ids: Int[Array, "B S"],
        mask: AttentionMask | jax.Array | None = None,
    ) -> Float[Array, "B S V"]:
        hidden, _ = self(token_ids, mask=mask)
        return jnp.einsum("bsh,hd->bsd", hidden, self.output_proj, out_sharding=_activation_spec(hidden))

    def to_state_dict(self, prefix: str | None = None) -> dict[str, jax.Array]:
        return grugmoe_inference_state_dict(self, prefix=prefix)

    def next_token_loss(
        self,
        token_ids: Int[Array, "B S"],
        loss_weight: Float[Array, "B S"] | None,
        *,
        mask: AttentionMask | jax.Array | None = None,
        replay_experts: Integer[Array, "B S L K"] | None = None,
        reduction: str = "mean",
        logsumexp_weight: float | None = None,
        loss_dtype: jnp.dtype = jnp.float32,
        return_router_metrics: bool = False,
    ) -> jax.Array | tuple[jax.Array, dict[str, jax.Array | SummaryStats]]:
        hidden, router_metrics = self(token_ids, mask=mask, replay_experts=replay_experts)
        labels = jnp.pad(token_ids[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32)
        if loss_weight is not None:
            loss_weight = loss_weight.astype(loss_dtype)

        # NOTE (2026-08-17): gradients from this loss differ from hero runs before
        # this date, and the difference is intentional. "xla_fast_bwd" keeps the
        # same forward -- the loss is bitwise identical -- but its backward is the
        # scan/one-hot/bf16-tensor-core rewrite, whose grad_x and grad_w are ~30%
        # CLOSER to a float32 reference than the old "xla" backward (rel-RMS
        # 2.170e-03 -> 1.445e-03 for grad_x, 1.946e-03 -> 1.433e-03 for grad_w,
        # measured at this exact CE shape on GB200). Widening _CE_BLOCK_SIZES'
        # b_block_size above moves grad_w too, for the same reason: it removes a
        # bf16 accumulation across batch blocks. If you are diffing a checkpoint
        # against an older run, this is why. Set LEVANTER_CE_XLA_FAST_BWD=0 to
        # force the old backward back on without editing code, or swap this to
        # implementation="xla" for a code-level A/B.
        # A per-token loss has no fixed row cotangents, so it keeps "xla_fast_bwd".
        grad_in_forward_token_block_size = (
            self.config.ce_grad_in_forward_token_block_size if reduction != "none" else None
        )
        grad_in_forward = grad_in_forward_token_block_size is not None
        cross_entropy_loss = fused_linear_softmax_cross_entropy_loss(
            hidden,
            self.output_proj,
            labels,
            weight=loss_weight,
            reduction=reduction,
            logsumexp_weight=logsumexp_weight,
            dtype=loss_dtype,
            implementation=None if grad_in_forward else "xla_fast_bwd",
            block_sizes=None if grad_in_forward else _CE_BLOCK_SIZES,
            grad_in_forward_token_block_size=grad_in_forward_token_block_size,
        )
        # Router z-loss is logged for monitoring only; it is not added to the training loss.
        loss = cross_entropy_loss
        if return_router_metrics:
            summarized_metrics = _summarize_router_metrics(router_metrics)
            summarized_metrics["train/cross_entropy_loss"] = cross_entropy_loss
            num_moe_layers = router_metrics["router_z_loss_per_layer"].shape[0]
            summarized_metrics["train/router/z_loss_logging_only"] = (
                jnp.sum(router_metrics["router_z_loss_per_layer"]) / num_moe_layers
            )
            if self.config.report_capacity_overflow:
                # Keep the per-layer int32 counts (each fits int32); the trainer sums them over layers on
                # the host in int64. Summing here with jnp.sum overflows int32 at large batch (e.g. batch
                # 4096: 4096*4096*8*48 ~ 6.4e9 assignments > 2.1e9) and breaks the total==sender+receiver
                # accounting check, since jax_enable_x64 is off so an in-device int64 sum silently downcasts.
                summarized_metrics[MOE_DROPPED_ASSIGNMENTS_METRIC] = router_metrics["capacity_overflow_per_layer"]
                summarized_metrics[MOE_SENDER_DROPPED_ASSIGNMENTS_METRIC] = router_metrics[
                    "sender_capacity_overflow_per_layer"
                ]
                summarized_metrics[MOE_RECEIVER_DROPPED_ASSIGNMENTS_METRIC] = router_metrics[
                    "receiver_capacity_overflow_per_layer"
                ]
                summarized_metrics[MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC] = router_metrics[
                    "skipped_assignments_per_layer"
                ]
                summarized_metrics[MOE_VALID_ASSIGNMENTS_METRIC] = jnp.sum(
                    router_metrics["routing_counts_per_layer"], axis=-1, dtype=jnp.int32
                )
            return loss, summarized_metrics
        return loss


def _init_weight(key: PRNGKeyArray, shape: tuple[int, ...], std: float) -> Float[Array, "..."]:
    return std * random.truncated_normal(key, -3, 3, shape)


def debug_mesh_and_token_pspec(num_devices: int) -> tuple[jax.sharding.AbstractMesh, P]:
    """Return a small abstract mesh and token sharding for lowering contract tests."""
    if num_devices <= 0:
        raise ValueError(f"num_devices must be positive, got {num_devices}")
    expert = 2 if num_devices % 2 == 0 else 1
    data = max(1, num_devices // expert)
    axis_names = ("replica_dcn", "data", "expert", "context", "model")
    mesh = jax.sharding.AbstractMesh(
        axis_sizes=(1, data, expert, 1, 1),
        axis_names=axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(axis_names),
    )
    return mesh, P(("replica_dcn", "data", "expert"), None)


def apply_qb_betas(model: Transformer, qb_betas: jax.Array) -> Transformer:
    """Set router biases from QB betas (computed on previous step)."""
    new_bias = -qb_betas
    new_bias = new_bias - jnp.mean(new_bias, axis=-1, keepdims=True)
    return eqx.tree_at(lambda t: t.stacked_blocks.stacked.mlp.router_bias, model, new_bias)


class InferenceWeightLayout(StrEnum):
    DIRECT = "direct"
    LINEAR = "linear"


@dataclass(frozen=True)
class InferenceWeightSpec:
    """An inference tensor's native checkpoint leaf, layer, and matrix layout."""

    name: str
    path: str
    layout: InferenceWeightLayout = InferenceWeightLayout.DIRECT
    layer_index: int | None = None

    def output_shape(self, native_shape: tuple[int, ...]) -> tuple[int, ...]:
        shape = native_shape if self.layer_index is None else native_shape[1:]
        if self.layout == InferenceWeightLayout.LINEAR:
            return (*shape[:-2], shape[-1], shape[-2])
        return shape


def grugmoe_inference_weight_specs(config: GrugModelConfig) -> tuple[InferenceWeightSpec, ...]:
    """The shared native-to-inference mapping for device and streaming exports."""
    direct = InferenceWeightLayout.DIRECT
    linear = InferenceWeightLayout.LINEAR
    specs = [
        InferenceWeightSpec("model.embed_tokens.weight", "token_embed"),
        InferenceWeightSpec("model.embed_norm.weight", "embed_norm/weight"),
        InferenceWeightSpec("model.embed_gated_norm.down_proj.weight", "embed_gated_norm/w_down", linear),
        InferenceWeightSpec("model.embed_gated_norm.up_proj.weight", "embed_gated_norm/w_up", linear),
        InferenceWeightSpec("model.norm.weight", "final_norm/weight"),
        InferenceWeightSpec("model.final_gated_norm.down_proj.weight", "final_gated_norm/w_down", linear),
        InferenceWeightSpec("model.final_gated_norm.up_proj.weight", "final_gated_norm/w_up", linear),
        InferenceWeightSpec("lm_head.weight", "output_proj", linear),
    ]
    block_weights = [
        ("input_layernorm.weight", "rms_attn/weight", direct),
        ("attn_gated_norm.down_proj.weight", "attn_gated_norm/w_down", linear),
        ("attn_gated_norm.up_proj.weight", "attn_gated_norm/w_up", linear),
        ("self_attn.q_proj.weight", "attn/w_q", linear),
        ("self_attn.k_proj.weight", "attn/w_k", linear),
        ("self_attn.v_proj.weight", "attn/w_v", linear),
        ("self_attn.o_proj.weight", "attn/w_o", linear),
        ("self_attn.attn_gate.weight", "attn/attn_gate", linear),
        ("post_attention_layernorm.weight", "rms_mlp/weight", direct),
        ("mlp_gated_norm.down_proj.weight", "mlp_gated_norm/w_down", linear),
        ("mlp_gated_norm.up_proj.weight", "mlp_gated_norm/w_up", linear),
        ("mlp.router.weight", "mlp/router", linear),
        ("mlp.router.bias", "mlp/router_bias", direct),
        ("mlp.experts.gate_proj.weight", "mlp/expert_mlp/w_gate", linear),
        ("mlp.experts.up_proj.weight", "mlp/expert_mlp/w_up", linear),
        ("mlp.experts.down_proj.weight", "mlp/expert_mlp/w_down", linear),
    ]
    if config.latent_dim is not None:
        block_weights.extend(
            [
                ("mlp.latent_down_proj.weight", "mlp/w_latent_down", linear),
                ("mlp.latent_norm.weight", "mlp/latent_norm/weight", direct),
                ("mlp.latent_up_proj.weight", "mlp/w_latent_up", linear),
            ]
        )
    if config.sconv:
        for site, name, path in (
            ("k", "self_attn.sconv_k", "attn/sconv_k"),
            ("attn", "sconv_attn", "sconv_attn"),
            ("mlp", "sconv_mlp", "sconv_mlp"),
        ):
            if site in config.sconv_sites:
                block_weights.append((f"{name}.weight", f"{path}/weight", direct))
    if config.shared_expert_intermediate_dim > 0:
        for expert in range(config.num_shared_experts):
            for projection in ("gate", "up", "down"):
                block_weights.append(
                    (f"shared_experts.{expert}.{projection}_proj.weight", f"shared/{expert}/w_{projection}", linear)
                )
    for layer in range(config.num_layers):
        specs.extend(
            InferenceWeightSpec(f"model.layers.{layer}.{name}", f"stacked_blocks/stacked/{path}", layout, layer)
            for name, path, layout in block_weights
        )
    return tuple(specs)


def grugmoe_inference_state_dict(model: Transformer, prefix: str | None = None) -> dict[str, jax.Array]:
    paths = jax.tree.leaves(leaf_key_paths(model))
    native = {path.replace(".", "/"): value for path, value in zip(paths, jax.tree.leaves(model), strict=True)}
    tensors = {}
    for spec in grugmoe_inference_weight_specs(model.config):
        value = native[spec.path]
        if spec.layer_index is not None:
            value = value[spec.layer_index]
        if spec.layout == InferenceWeightLayout.LINEAR:
            value = jnp.swapaxes(value, -1, -2)
        name = spec.name if prefix is None else f"{prefix}.{spec.name}"
        tensors[name] = value
    return tensors


__all__ = [
    "GRUG_MOE_ARCHITECTURE",
    "GRUG_MOE_ARTIFACT_SCHEMA_VERSION",
    "GRUG_MOE_ARTIFACT_SCHEMA_VERSION_KEY",
    "GRUG_MOE_MODEL_TYPE",
    "Block",
    "CausalSelfAttention",
    "DenseMLP",
    "GatedNorm",
    "GrugModelConfig",
    "GrugMoeHfConfig",
    "MoEMLP",
    "MoeActivation",
    "RMSNorm",
    "ShortConv",
    "Transformer",
    "debug_mesh_and_token_pspec",
    "grugmoe_inference_state_dict",
    "validate_replay_experts",
]
