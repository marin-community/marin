# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowball: a first-class Levanter snapshot of the production 67/2 GrugMoE architecture.

Snowball is a *pinned* architectural snapshot of the June 67B A2B GrugMoE recipe, exposed as a
Levanter ``LmConfig`` / ``LmHeadModel`` so the existing HF BF16 export can be discovered, loaded,
and scored (and eventually served) through the standard Levanter stack.

"Grug" is a family, not a single model: the dense base template and the MoE variant differ, and
within MoE there are genuinely different architectures (attention mode, PKO on/off, long-layer
RoPE on/off, expert count, shared-expert on/off, sliding-window schedule). Snowball pins one
validated recipe -- the June production choices -- and reuses the shared array-first primitives in
``levanter.grug`` verbatim so its forward is numerically identical to the training path. Off-recipe
checkpoints are rejected rather than silently reinterpreted with June semantics.

The forward math here is a faithful copy of ``experiments/grug/moe/model.py`` (which cannot be
imported from ``levanter`` due to the dependency direction). A parity harness on the marin side
guards against drift.
"""

import dataclasses
import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Any, Literal, NamedTuple, Optional, Type, cast, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from einops import rearrange
from jax import core, random
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jax.sharding import get_abstract_mesh, reshard
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

import haliax as hax
from haliax import Axis, NamedArray, NamedOrNumeric
from haliax.partitioning import ResourceMapping
from haliax.state_dict import ModuleWithStateDictSerialization, StateDict

from levanter.compat.hf_checkpoints import HfLmCheckpointConverter, HFCompatConfig
from levanter.grug._moe.common import MoeDispatchCounts, _TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS, _init_weight
from levanter.grug.attention import (
    AttentionMask,
    GrugAttentionImplementation,
    RotaryConfig,
    align_kv_heads,
    apply_rotary_embedding,
    attention,
    reshard_sequence_axis,
    token_validity_from_attention_mask,
)
from levanter.grug.attention.fixed_schedule import (
    FixedScheduleSpec,
    fixed_schedule_attention,
    materialize_contiguous_kv,
)
from levanter.grug.grug_moe import MoEExpertMlpPspecs, MoeImplementation, MoEExpertMlp, validate_captured_experts
from levanter.grug.sharding import (
    Pembed_vocab,
    Plm_head,
    _current_mesh,
    _current_sharding,
    _mesh_axis_size,
    unshard,
)
from levanter.inference.page_table import PageBatchInfo, PageTableSpec
from levanter.kernels.logsumexp import batch_invariant_logsumexp, batch_invariant_selected_logprobs
from levanter.kernels.pallas.fixed_schedule_linear import fixed_schedule_linear
from levanter.kernels.pallas.autotune_utils import named_sharding_of
from levanter.kernels.pallas.rms_norm import batch_invariant_rms_norm
from levanter.kernels.pallas.xsa import xsa_forward
from levanter.layers.attention import AttentionMask as LmHeadAttentionMask
from levanter.layers.kv_cache import KvPageCache, ListCache, StackedKvPageCache
from levanter.layers.paged_attention import PagedAttentionImplementation, ragged_paged_attention_append
from levanter.layers.rms_norm import RmsNorm, RmsNormImplementation, rms_norm
from levanter.metrics import Metric, ReductionType
from levanter.models.lm_model import LmConfig, LmHeadModel, split_activations
from levanter.models.loss import next_token_ids, next_token_loss_weight
from levanter.data.text.examples import LmExample
from levanter.data.text.named_examples import named_lm_inputs
from levanter.sharding import partition_spec_of
from levanter.utils.activation import ActivationFunctionEnum
from levanter.utils.logging import silence_transformer_nag
from levanter.utils.profiling import named_call


silence_transformer_nag()
from transformers import AutoConfig  # noqa: E402
from transformers import PretrainedConfig as HfConfig  # noqa: E402


# --- Pinned recipe constants (June 67B A2B production choices) ---------------------------------

GRUG_MOE_MODEL_TYPE = "grug_moe"
GRUG_MOE_ARCHITECTURE = "GrugMoeForCausalLM"
GRUG_MOE_ATTENTION_MODE = "production"
GRUG_MOE_ARTIFACT_SCHEMA_VERSION_KEY = "grugmoe_artifact_schema_version"
GRUG_MOE_ARTIFACT_SCHEMA_VERSION = 1
_KV_HEAD_AXIS = "kv_head"

# A published config.json carries exactly one spelling per field. ``from_hf_config`` deliberately
# accepts more spellings than the exporter may write, so the two lists are not interchangeable:
# reads are tolerant (old artifacts keep loading), writes are strict. A config carrying both
# spellings of a field can load as two different models, since backends disagree on which wins.
#
# (published name, config attribute) for every field that has more than one accepted spelling.
GRUG_MOE_CANONICAL_CONFIG_FIELDS: tuple[tuple[str, str], ...] = (
    ("hidden_size", "hidden_dim"),
    ("num_hidden_layers", "num_layers"),
    ("num_attention_heads", "num_heads"),
    ("num_key_value_heads", "num_kv_heads"),
    ("max_position_embeddings", "max_seq_len"),
    ("rms_norm_eps", "layer_norm_eps"),
    ("initializer_range", "initializer_std"),
    ("num_experts", "num_experts"),
    ("num_experts_per_tok", "num_experts_per_token"),
    ("moe_intermediate_size", "intermediate_dim"),
    ("shared_expert_intermediate_size", "shared_expert_intermediate_dim"),
)

# Spellings the exporter must never emit, though from_hf_config still reads them.
GRUG_MOE_BANNED_CONFIG_ALIASES = frozenset(
    {
        "attention_head_dim",
        "hidden_dim",
        "intermediate_dim",
        "intermediate_size",
        "shared_expert_intermediate_dim",
        "num_local_experts",
        "num_experts_per_token",
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "max_seq_len",
        "layer_norm_eps",
        "initializer_std",
    }
)


def validate_single_name_config(serialized: dict, config: Any) -> None:
    """Check a serialized config.json against the single-name contract.

    Each canonical name must be present with the value held by the corresponding attribute of
    ``config``, and no banned alias may appear. ``config`` may be any object exposing the grug
    attribute names (``SnowballConfig`` and the experiment ``GrugModelConfig`` both do).
    """
    for published, attribute in GRUG_MOE_CANONICAL_CONFIG_FIELDS:
        expected = getattr(config, attribute)
        actual = serialized.get(published)
        if actual != expected:
            raise ValueError(f"config.json {published}={actual!r}, expected {expected!r}")
    leaked = GRUG_MOE_BANNED_CONFIG_ALIASES & serialized.keys()
    if leaked:
        raise ValueError(f"banned config aliases in config.json: {sorted(leaked)}")


_GATED_NORM_RANK = 128
_CACHE_LAYER_AXIS = "layer"
_FUSED_APPEND_MAX_TOKENS = 32
# June recipe: every _LONG_ATTENTION_INTERVAL-th layer and the last layer run full-causal attention.
_LONG_ATTENTION_INTERVAL = 4
_ROUTING_RENORM_SUM = 2.5
_QK_RMS_NORM_EPS = 1e-6
ProjectionImplementation = Literal["native", "fixed_schedule"]
_FIXED_SCHEDULE: ProjectionImplementation = "fixed_schedule"
# June 67B qk_mult (YaRN mscale 1.3*(0.1*ln(65536/8192)+1)); used as the field default and the
# from_hf_config fallback so the two never drift. Real grug_moe exports always carry qk_mult.
_DEFAULT_QK_MULT = 1.5703274004183786
_BATCH_AXES: tuple[str, ...] = ("replica_dcn", "data", "expert")
_FSDP_AXES: tuple[str, ...] = ("data", "context")


def _context_axis() -> str | None:
    mesh = _current_mesh()
    return "context" if mesh is not None and not mesh.empty and _mesh_axis_size(mesh, "context") > 1 else None


def _activation_spec(*tail: Any) -> P:
    return P(_BATCH_AXES, _context_axis(), *tail)


def _token_spec() -> P:
    context = _context_axis()
    return P((*_BATCH_AXES, context) if context is not None else _BATCH_AXES)


def _hf_attr(config: HfConfig, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if hasattr(config, name):
            return getattr(config, name)
    return default


class GrugMoeHfConfig(HfConfig):
    """HF config class for the ``grug_moe`` model type (registered with ``AutoConfig``)."""

    model_type = GRUG_MOE_MODEL_TYPE


# --- Config ------------------------------------------------------------------------------------


@LmConfig.register_subclass("snowball")
@dataclass(frozen=True)
class SnowballConfig(HFCompatConfig):
    """Pinned snapshot of the June 67B A2B GrugMoE architecture.

    Only shape/size knobs are configurable; the architectural switches (QB-routed MoE, GatedNorm,
    XSA, half-RoPE on short layers, NoPE + full-causal on long layers, PKO disabled) are pinned to
    the June recipe. All fields are defaulted so the config is no-arg constructible, which the HF
    discovery path (``HfLmCheckpointConverter.from_hf``) requires.
    """

    vocab_size: int = 128256
    hidden_dim: int = 2560
    intermediate_dim: int = 1280
    shared_expert_intermediate_dim: int = 2560
    num_experts: int = 256
    num_experts_per_token: int = 4
    num_layers: int = 26
    num_heads: int = 20
    num_kv_heads: int = 5
    head_dim: Optional[int] = 128
    max_seq_len: int = 65536
    sliding_window: int = 2048
    layer_norm_eps: float = 1e-5
    initializer_std: float = 0.0098821
    qk_mult: float = _DEFAULT_QK_MULT
    rope: RotaryConfig = dataclasses.field(default_factory=RotaryConfig)
    attention_implementation: GrugAttentionImplementation | Literal["fixed_schedule"] | None = None
    """Select Grug attention or the bounded fixed schedule shared with paged decode."""
    projection_implementation: ProjectionImplementation = dataclasses.field(
        default="native", metadata={"fingerprint_omit_value": "native"}
    )
    """Use fixed per-row dense projections in both learner and serving paths on TPUv4."""
    replay_precision: Literal["standard", "zero_kl"] = dataclasses.field(
        default="standard", metadata={"fingerprint_omit_value": "standard"}
    )
    moe_implementation: Optional[MoeImplementation] = None
    """Training dispatch backend. The June H100 golden used ``"sonic"``."""
    decode_moe_implementation: Literal["auto", "ring"] = dataclasses.field(
        default="auto", metadata={"fingerprint_omit_value": "auto"}
    )
    """Dropless expert-parallel dispatch for paged prefill and generation. ``"auto"`` reads selected
    experts for eligible one-row-per-shard batches and otherwise uses grouped ring. ``"ring"`` always
    uses grouped ring. Local experts use ``moe_implementation``."""
    router_dot_fp32: bool = False
    """Upcast compute-view router operands before the dot; does not change storage or HF metadata."""
    moe_capacity_factor: Optional[float] = None
    """Expert-parallel capacity. ``None`` (the default) resolves to a dropless factor for the
    active mesh and dispatch backend. A numeric factor uses that backend's capacity rule.
    This is a runtime setting omitted from HF metadata."""
    fp32_activations: bool = False
    """Compute the SiLU and sigmoid activations in FP32 and cast to the input dtype once: GatedNorm, the attention
    head gate, the shared MLP and the routed experts. Off, they run in the compute dtype. A runtime knob like
    ``router_dot_fp32``: not exported in HF metadata."""
    router_combine_fp32: bool = False
    """Keep the routed combine in FP32: FP32 combine weights, weighted expert outputs, per-token sum and
    expert-axis reduction, cast to the compute dtype once at the end. Off, the weights are cast to the compute
    dtype first. A runtime knob like ``router_dot_fp32``: not exported in HF metadata."""

    reference_checkpoint: Optional[str] = None
    tokenizer: Optional[str] = None

    def __post_init__(self) -> None:
        if self.replay_precision not in ("standard", "zero_kl"):
            raise ValueError(f"Unknown replay precision: {self.replay_precision!r}")
        if self.attention_implementation == "fixed_schedule":
            _validate_fixed_shared_attention_config(self)
        if self.strict_replay and (
            self.projection_implementation != "fixed_schedule"
            or self.attention_implementation != "fixed_schedule"
            or self.moe_implementation != "ring"
            or self.decode_moe_implementation != "ring"
        ):
            raise ValueError("Use SnowballConfig.with_zero_kl_replay() to select the complete replay profile")
        if self.projection_implementation not in get_args(ProjectionImplementation):
            raise ValueError(f"Unknown Snowball projection implementation: {self.projection_implementation!r}")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads for grouped-query attention")
        if self.num_experts_per_token > self.num_experts:
            raise ValueError("num_experts_per_token must be <= num_experts")
        if self.decode_moe_implementation not in ("auto", "ring"):
            raise ValueError(f"Unknown decode_moe_implementation={self.decode_moe_implementation!r}")
        if self.moe_capacity_factor is not None and not self.moe_capacity_factor > 0:
            raise ValueError(f"moe_capacity_factor must be positive, got {self.moe_capacity_factor}")
        if self.shared_expert_intermediate_dim <= 0:
            raise ValueError("snowball requires an always-on shared expert (shared_expert_intermediate_dim > 0)")
        if self.fp32_activations and self.moe_implementation == "sonic_cute":
            raise ValueError("fp32_activations cannot use moe_implementation='sonic_cute': its kernel fuses BF16 SiLU")
        if self.router_combine_fp32 and self.moe_implementation in ("sonic", "sonic_cute"):
            raise ValueError(f"router_combine_fp32 cannot use moe_implementation={self.moe_implementation!r}")
        if self.moe_implementation in _TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS:
            raise ValueError(
                f"snowball cannot use moe_implementation={self.moe_implementation!r}: it requires "
                "pooled_transport_capacity_factor, which SnowballConfig does not set"
            )
        _ = self.inferred_head_dim

    def with_zero_kl_replay(self) -> "SnowballConfig":
        """Select shared TPUv4 arithmetic for the bounded four-slot replay fixture.

        Use FP32 parameters and activations, BF16 serving KV and raw policy scores.
        The model pins native matmul precision to highest in both layer scans.
        """
        return dataclasses.replace(
            self,
            replay_precision="zero_kl",
            attention_implementation="fixed_schedule",
            projection_implementation="fixed_schedule",
            moe_implementation="ring",
            decode_moe_implementation="ring",
        )

    @property
    def strict_replay(self) -> bool:
        return self.replay_precision == "zero_kl"

    def init_attention_backend(self) -> "_GrugAttention | _FixedAttention":
        """Resolve device defaults at model initialization, after distributed setup."""
        implementation = self.attention_implementation
        if implementation == "fixed_schedule":
            return _FixedAttention(self)
        if implementation is None and jax.default_backend() == "gpu":
            implementation = "gpu_fa4_cute"
        return _GrugAttention(self, implementation)

    @property
    def projections(self) -> "_Projections":
        return _FIXED_PROJECTIONS if self.projection_implementation == _FIXED_SCHEDULE else _NATIVE_PROJECTIONS

    @property
    def normalize_qk(self) -> Callable[[Array], Array]:
        return _fixed_qk_norm if self.strict_replay else _native_qk_norm

    @property
    def xsa(self) -> Callable[[Array, Array], Array]:
        return _fixed_xsa if self.strict_replay else _native_xsa

    def project_vocabulary(self, x: Array, weight: Array, layout: P) -> Array:
        """Apply the serving vocabulary projection to all rows or a sampled subset."""
        if self.projection_implementation == _FIXED_SCHEDULE:
            return _fixed_projection(x, weight)
        return jnp.einsum("...d,dv->...v", x, weight, out_sharding=layout)

    def matmul_precision(self):
        return jax.default_matmul_precision("highest") if self.strict_replay else nullcontext()

    def cache_layout(self, kv_axis: str, *, stacked: bool) -> P:
        """Replicate the strict fixture, otherwise shard interleaved heads."""
        if self.strict_replay:
            return P()
        return P(None, None, None, kv_axis, None) if stacked else P(None, None, kv_axis, None)

    def init_norm(self) -> RmsNorm:
        """Apply the learned scale in FP32 before rounding back to the activation dtype."""
        return RmsNorm.init(
            self.hidden_dim,
            eps=self.layer_norm_eps,
            use_weight=True,
            use_bias=False,
            storage_spec=P(None),
            compute_spec=P(None),
            implementation="batch_invariant_pallas_tpu" if self.strict_replay else "reference",
            reference_weight_dtype=jnp.float32,
        )

    @property
    def Embed(self) -> Axis:
        return Axis("embed", self.hidden_dim)

    @property
    def inferred_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} not divisible by num_heads={self.num_heads}; set head_dim explicitly"
            )
        return self.hidden_dim // self.num_heads

    @property
    def model_type(self) -> Type["SnowballLMHeadModel"]:  # pyrefly: ignore[bad-override]
        return SnowballLMHeadModel

    @property
    def requires_explicit_mesh_axes(self) -> bool:
        # Snowball reshards every leaf and activation with jax.sharding.reshard(out_sharding=...)
        # over raw Grug PartitionSpecs, which only lower under an AxisType.Explicit mesh.
        return True

    @classmethod
    def from_hf_config(cls, hf_config: HfConfig) -> "SnowballConfig":
        _assert_snowball_recipe(hf_config)
        rope = RotaryConfig(theta=float(_hf_attr(hf_config, ("rope_theta",), 10000.0)))
        return cls(
            vocab_size=int(_hf_attr(hf_config, ("vocab_size",), 128256)),
            hidden_dim=int(_hf_attr(hf_config, ("hidden_dim", "hidden_size"), 2560)),
            intermediate_dim=int(
                _hf_attr(hf_config, ("intermediate_dim", "moe_intermediate_size", "intermediate_size"), 1280)
            ),
            shared_expert_intermediate_dim=int(
                _hf_attr(hf_config, ("shared_expert_intermediate_dim", "shared_expert_intermediate_size"), 2560)
            ),
            num_experts=int(_hf_attr(hf_config, ("num_experts", "num_local_experts"), 256)),
            num_experts_per_token=int(_hf_attr(hf_config, ("num_experts_per_token", "num_experts_per_tok"), 4)),
            num_layers=int(_hf_attr(hf_config, ("num_layers", "num_hidden_layers"), 26)),
            num_heads=int(_hf_attr(hf_config, ("num_heads", "num_attention_heads"), 20)),
            num_kv_heads=int(_hf_attr(hf_config, ("num_kv_heads", "num_key_value_heads"), 5)),
            head_dim=_hf_attr(hf_config, ("head_dim", "attention_head_dim"), 128),
            max_seq_len=int(_hf_attr(hf_config, ("max_seq_len", "max_position_embeddings"), 65536)),
            sliding_window=int(_hf_attr(hf_config, ("sliding_window",), 2048)),
            layer_norm_eps=float(_hf_attr(hf_config, ("layer_norm_eps", "rms_norm_eps"), 1e-5)),
            initializer_std=float(_hf_attr(hf_config, ("initializer_std", "initializer_range"), 0.0098821)),
            qk_mult=float(_hf_attr(hf_config, ("qk_mult",), _DEFAULT_QK_MULT)),
            rope=rope,
        )

    def to_hf_config(self, vocab_size: int, config_overrides: Optional[dict] = None) -> GrugMoeHfConfig:
        # One name per field: core fields take the universal transformers spelling, MoE fields the
        # most common public spelling, and grug-specific extras keep their bare names. Emitting a
        # second spelling for any of these is what GRUG_MOE_BANNED_CONFIG_ALIASES forbids.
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
            # grug-specific (no public equivalent)
            "qk_mult": self.qk_mult,
            "grugmoe_attention_mode": GRUG_MOE_ATTENTION_MODE,
            GRUG_MOE_ARTIFACT_SCHEMA_VERSION_KEY: GRUG_MOE_ARTIFACT_SCHEMA_VERSION,
        }
        if config_overrides is not None:
            config.update(config_overrides)
        return GrugMoeHfConfig(**config)

    def hf_checkpoint_converter(  # pyrefly: ignore[bad-override]
        self, ref_checkpoint: Optional[str] = None
    ) -> HfLmCheckpointConverter["SnowballConfig"]:  # type: ignore[type-var]
        ref = self.reference_checkpoint if ref_checkpoint is None else ref_checkpoint
        return HfLmCheckpointConverter(
            self.__class__,
            reference_checkpoint=ref,
            HfConfigClass=GrugMoeHfConfig,
            tokenizer=self.tokenizer if self.tokenizer is not None else ref,
        )


def _assert_snowball_recipe(hf_config: HfConfig) -> None:
    """Reject checkpoints whose HF-visible architecture is not the pinned June recipe.

    ``disable_pko`` / ``disable_long_rope`` are NOT written to config.json, so absence implies June
    semantics; only explicit contradicting values are rejected. Environment/runtime facts (expert
    mesh axis > 1, MoE impl) are validated at model/mesh build, not here.
    """
    model_type = getattr(hf_config, "model_type", None)
    if model_type != GRUG_MOE_MODEL_TYPE:
        raise ValueError(f"snowball only loads model_type={GRUG_MOE_MODEL_TYPE!r}, got {model_type!r}")
    mode = getattr(hf_config, "grugmoe_attention_mode", GRUG_MOE_ATTENTION_MODE)
    if mode != GRUG_MOE_ATTENTION_MODE:
        raise ValueError(
            f"snowball pins grugmoe_attention_mode={GRUG_MOE_ATTENTION_MODE!r}, got {mode!r}; "
            "this checkpoint uses a different Grug attention recipe and needs its own named snapshot."
        )
    schema = getattr(hf_config, GRUG_MOE_ARTIFACT_SCHEMA_VERSION_KEY, GRUG_MOE_ARTIFACT_SCHEMA_VERSION)
    if int(schema) != GRUG_MOE_ARTIFACT_SCHEMA_VERSION:
        raise ValueError(f"snowball supports artifact schema {GRUG_MOE_ARTIFACT_SCHEMA_VERSION}, got {schema}.")
    for flag in ("disable_pko", "disable_long_rope"):
        val = getattr(hf_config, flag, True)
        if val is not True:
            raise ValueError(
                f"snowball pins {flag}=True (June recipe); checkpoint has {flag}={val!r}. "
                "Off-recipe Grug variants need their own named snapshot."
            )


# --- Layers (faithful array-first snapshot of experiments/grug/moe/model.py) --------------------


def silu_fp32(x: jax.Array) -> jax.Array:
    """Apply SiLU in FP32 and cast once to the input dtype."""
    return jax.nn.silu(x.astype(jnp.float32)).astype(x.dtype)


def sigmoid_fp32(x: jax.Array) -> jax.Array:
    """Sigmoid computed in FP32 and cast to the input dtype once."""
    return jax.nn.sigmoid(x.astype(jnp.float32)).astype(x.dtype)


def _native_qk_norm(x: jax.Array) -> jax.Array:
    return rms_norm(x, _QK_RMS_NORM_EPS)


def _fixed_qk_norm(x: jax.Array) -> jax.Array:
    original_sharding = named_sharding_of(x)
    if original_sharding is not None and not original_sharding.mesh.empty:
        row_axes = next(iter(original_sharding.spec), None)
        x = reshard(x, P(row_axes, None, None, None))
    weight = jnp.ones((x.shape[-1],), dtype=jnp.float32)
    output = batch_invariant_rms_norm(x, weight, _QK_RMS_NORM_EPS, "pallas_tpu")
    if original_sharding is not None and not original_sharding.mesh.empty:
        return reshard(output, original_sharding)
    return output


def _native_xsa(y: jax.Array, v: jax.Array) -> jax.Array:
    dot = jnp.sum(y * v, axis=-1, keepdims=True)
    v_norm_sq = jnp.sum(v * v, axis=-1, keepdims=True)
    return y - (dot / (v_norm_sq + 1e-6)) * v


def _fixed_xsa(y: jax.Array, v: jax.Array) -> jax.Array:
    return xsa_forward(y, v, "pallas_tpu")


def _fixed_projection(x: jax.Array, weight: jax.Array) -> jax.Array:
    contraction, output = weight.shape
    flat = x.reshape(-1, contraction)
    sharding = jax.typeof(flat).sharding if isinstance(flat, core.Tracer) else flat.sharding
    if isinstance(sharding, NamedSharding):
        flat = reshard(flat, P(next(iter(sharding.spec), None), None))
        weight = reshard(weight, P())
    projected = fixed_schedule_linear(flat, weight)
    return projected.reshape((*x.shape[:-1], output))


def _partition_match(aligned_v: jax.Array, attn_out: jax.Array) -> jax.Array:
    """Match aligned_v's sharding to attn_out (backend attention can pick its own head sharding)."""
    sharding = jax.typeof(attn_out).sharding if isinstance(attn_out, core.Tracer) else attn_out.sharding
    if isinstance(sharding, NamedSharding):
        return reshard(aligned_v, sharding.spec)
    return reshard(aligned_v, _activation_spec(None, "model"))


def _native_projection(x: jax.Array, weight: jax.Array) -> jax.Array:
    return jnp.einsum("...d,dh->...h", x, weight)


def _native_output(x: jax.Array, weight: jax.Array) -> jax.Array:
    return jnp.einsum("bsh,hd->bsd", x, weight, out_sharding=_activation_spec())


def _keep_layout(x: jax.Array, _target: jax.Array) -> jax.Array:
    return x


class _Projections(NamedTuple):
    """Dense contractions and layout restoration for residual and gated operations."""

    linear: Callable[[Array, Array], Array]
    output: Callable[[Array, Array], Array]
    align: Callable[[Array, Array], Array]


_NATIVE_PROJECTIONS = _Projections(_native_projection, _native_output, _keep_layout)
_FIXED_PROJECTIONS = _Projections(_fixed_projection, _fixed_projection, _partition_match)


class GatedNorm(eqx.Module):
    """Learnable per-dimension gating (rank-128 low-rank gate on the RMS-normed input)."""

    w_down: jax.Array
    w_up: jax.Array
    fp32_activations: bool = eqx.field(static=True, default=False)
    projections: _Projections = eqx.field(static=True, default=_NATIVE_PROJECTIONS)

    @staticmethod
    def init(
        hidden_dim: int,
        initializer_std: float,
        *,
        key: PRNGKeyArray,
        fp32_activations: bool = False,
        projections: _Projections = _NATIVE_PROJECTIONS,
    ) -> "GatedNorm":
        k_down, k_up = random.split(key)
        return GatedNorm(
            w_down=_init_weight(k_down, (hidden_dim, _GATED_NORM_RANK), initializer_std, P(None, None)),
            w_up=_init_weight(k_up, (_GATED_NORM_RANK, hidden_dim), initializer_std, P(None, None)),
            fp32_activations=fp32_activations,
            projections=projections,
        )

    @named_call
    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        silu, sigmoid = (silu_fp32, sigmoid_fp32) if self.fp32_activations else (jax.nn.silu, jax.nn.sigmoid)
        project = self.projections.linear
        gate = sigmoid(project(silu(project(x, self.w_down)), self.w_up))
        return x * self.projections.align(gate.astype(x.dtype), x)


def _inference_kv_heads(config: SnowballConfig, kv_axis: str) -> int:
    if kv_axis == "model":
        return config.num_kv_heads
    mesh = _current_mesh()
    if _mesh_axis_size(mesh, "model") != 1:
        raise ValueError("Expert-sharded KV requires model_axis_size=1")
    expert_size = _mesh_axis_size(mesh, "expert")
    return (config.num_kv_heads + expert_size - 1) // expert_size * expert_size


@dataclass(frozen=True)
class _GrugAttention:
    cfg: SnowballConfig
    implementation: GrugAttentionImplementation | None

    def __call__(self, q: Array, k: Array, v: Array, mask: AttentionMask) -> Array:
        context = _context_axis()
        out = attention(q, k, v, mask, implementation=self.implementation, context_axis=context)
        return reshard_sequence_axis(out, context) if context is not None else out

    def decode(
        self,
        q: Array,
        k: Array,
        v: Array,
        cache: KvPageCache,
        batch_info: PageBatchInfo,
        pos_ids: Array,
        *,
        mode: Literal["short", "long"],
        implementation: PagedAttentionImplementation | None,
        kv_axis: Literal["model", "expert"],
    ) -> tuple[Array, KvPageCache]:
        cfg = self.cfg
        head_dim = cfg.inferred_head_dim
        kv_heads = _inference_kv_heads(cfg, kv_axis)
        extra_heads = kv_heads - cfg.num_kv_heads
        cache_k, cache_v = k[:, 0], v[:, 0]
        q = q.reshape(q.shape[0], cfg.num_kv_heads, cfg.num_heads // cfg.num_kv_heads, head_dim)
        if extra_heads:
            cache_k = jnp.pad(cache_k, ((0, 0), (0, extra_heads), (0, 0)))
            cache_v = jnp.pad(cache_v, ((0, 0), (0, extra_heads), (0, 0)))
            q = jnp.pad(q, ((0, 0), (0, extra_heads), (0, 0), (0, 0)))
        cache_k = reshard(cache_k, P(None, kv_axis, None))
        cache_v = reshard(cache_v, P(None, kv_axis, None))
        q = reshard(q, P(None, kv_axis, None, None))
        # The scheduler assigns contiguous suffixes to exclusive writers.
        out, pages = ragged_paged_attention_append(
            q,
            cache.kv_pages.array,
            batch_info,
            k=cache_k,
            v=cache_v,
            sm_scale=head_dim**-0.5,
            sliding_window=cfg.sliding_window if mode == "short" else None,
            implementation=implementation,
            max_fused_append_tokens=_FUSED_APPEND_MAX_TOKENS,
        )
        if kv_axis == "expert":
            out = reshard(out, P(_BATCH_AXES, None, None, None))[:, : cfg.num_kv_heads]
        out = out.reshape(q.shape[0], 1, cfg.num_heads, head_dim)
        return out, KvPageCache(hax.named(pages, cache.kv_pages.axes))


@dataclass(frozen=True)
class _FixedAttention:
    cfg: SnowballConfig

    def __call__(self, q: Array, k: Array, v: Array, mask: AttentionMask) -> Array:
        if not mask.is_causal or mask.segment_ids is not None or mask.fa4_bounds is not None:
            raise ValueError(
                "Snowball fixed shared attention requires an unsegmented causal mask without custom bounds"
            )
        return _fixed_shared_attention_with_vjp(q, k, v, mask, self.cfg)

    def decode(
        self,
        q: Array,
        k: Array,
        v: Array,
        cache: KvPageCache,
        batch_info: PageBatchInfo,
        pos_ids: Array,
        *,
        mode: Literal["short", "long"],
        implementation: PagedAttentionImplementation | None,
        kv_axis: Literal["model", "expert"],
    ) -> tuple[Array, KvPageCache]:
        cfg = self.cfg
        head_dim = cfg.inferred_head_dim
        axes = (
            batch_info.new_token_dests.axes[0],
            Axis(_KV_HEAD_AXIS, cfg.num_kv_heads),
            Axis("head_size", head_dim),
        )
        cache = cache.update(
            batch_info, hax.named(reshard(k[:, 0], P()), axes), hax.named(reshard(v[:, 0], P()), axes)
        )
        out = _fixed_shared_attention_decode(q, cache, batch_info, pos_ids, use_long=mode == "long", cfg=cfg)
        return out, cache


class SnowballAttention(eqx.Module):
    """GQA + half-RoPE + XSA + per-head sigmoid gate (pinned production attention).

    ``is_long`` layers (every 4th + last) run full-causal with RoPE disabled (NoPE); short layers
    run sliding-window with half-RoPE. PKO is disabled in the June recipe, so it is not implemented.
    """

    w_q: Float[Array, "D NH"]
    w_k: Float[Array, "D MH"]
    w_v: Float[Array, "D MH"]
    w_o: Float[Array, "NH D"]
    attn_gate: Float[Array, "D N"]
    cfg: SnowballConfig = eqx.field(static=True)
    attend: _GrugAttention | _FixedAttention = eqx.field(static=True, init=False)
    projections: _Projections = eqx.field(static=True, init=False)
    normalize_qk: Callable[[Array], Array] = eqx.field(static=True, init=False)
    xsa: Callable[[Array, Array], Array] = eqx.field(static=True, init=False)

    def __post_init__(self):
        # Replacing the config on a loaded block must also switch its kernels.
        self.attend = self.cfg.init_attention_backend()
        self.projections = self.cfg.projections
        self.normalize_qk = self.cfg.normalize_qk
        self.xsa = self.cfg.xsa

    @staticmethod
    def init(cfg: SnowballConfig, *, key: PRNGKeyArray) -> "SnowballAttention":
        k_q, k_k, k_v, k_o = random.split(key, 4)
        d, n, m, h = cfg.hidden_dim, cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
        return SnowballAttention(
            w_q=_init_weight(k_q, (d, n * h), cfg.initializer_std, P(_FSDP_AXES, "model")),
            w_k=_init_weight(k_k, (d, m * h), cfg.initializer_std, P(_FSDP_AXES, "model")),
            w_v=_init_weight(k_v, (d, m * h), cfg.initializer_std, P(_FSDP_AXES, "model")),
            w_o=_init_weight(k_o, (n * h, d), cfg.initializer_std, P("model", _FSDP_AXES)),
            attn_gate=reshard(jnp.zeros((d, n)), P(None, None)),
            cfg=cfg,
        )

    @named_call
    def __call__(
        self,
        x: Float[Array, "B S D"],
        mask: AttentionMask,
        disable_rope: bool = False,
    ) -> Float[Array, "B S D"]:
        q, k, v = self._project_qkv(x, disable_rope=disable_rope)
        out = self.attend(q, k, v, mask)
        return self._project_output(x, out, v)

    def _project_qkv(
        self, x: jax.Array, *, disable_rope: bool, position_ids: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        head_dim = self.cfg.inferred_head_dim
        project = self.projections.linear
        q = rearrange(project(x, self.w_q), "... (n d) -> ... n d", d=head_dim)
        k = rearrange(project(x, self.w_k), "... (m d) -> ... m d", d=head_dim)
        v = rearrange(project(x, self.w_v), "... (m d) -> ... m d", d=head_dim)
        q, k = self.normalize_qk(q), self.normalize_qk(k)
        # Half-RoPE: rotary on the first half of head_dim only (second half is rope-free).
        if not disable_rope:
            half = head_dim // 2
            q_rot, k_rot = apply_rotary_embedding(
                q[..., :half],
                k[..., :half],
                seq_len=x.shape[1],
                head_dim=half,
                rope=self.cfg.rope,
                position_ids=position_ids,
            )
            q_tail, k_tail = q[..., half:], k[..., half:]
            q = jnp.concatenate([self.projections.align(q_rot, q_tail), q_tail], axis=-1)
            k = jnp.concatenate([self.projections.align(k_rot, k_tail), k_tail], axis=-1)
        return q * self.cfg.qk_mult, k, v

    def _project_output(self, x: jax.Array, attn_out: jax.Array, v: jax.Array) -> jax.Array:
        aligned_v = align_kv_heads(v, num_q_heads=attn_out.shape[2])
        attn_out = self.xsa(attn_out, _partition_match(aligned_v, attn_out))
        sigmoid = sigmoid_fp32 if self.cfg.fp32_activations else jax.nn.sigmoid
        gate = (2 * sigmoid(self.projections.linear(x, self.attn_gate)))[..., None]
        attn_out = self.projections.align(gate, attn_out) * attn_out
        attn_out = jnp.reshape(
            attn_out,
            (*attn_out.shape[:-2], attn_out.shape[-2] * attn_out.shape[-1]),
            out_sharding=_activation_spec("model"),
        )
        return self.projections.align(self.projections.output(attn_out, self.w_o), x)

    @named_call
    def decode(
        self,
        x: jax.Array,
        cache: KvPageCache,
        batch_info: PageBatchInfo,
        pos_ids: jax.Array,
        *,
        mode: Literal["short", "long"],
        implementation: PagedAttentionImplementation | None = None,
        kv_axis: Literal["model", "expert"] = "model",
    ) -> tuple[jax.Array, KvPageCache]:
        """Write the new keys and values, then attend over each request's cached prefix."""
        q, k, v = self._project_qkv(x, disable_rope=mode == "long", position_ids=pos_ids[:, None])
        out, cache = self.attend.decode(
            q, k, v, cache, batch_info, pos_ids, mode=mode, implementation=implementation, kv_axis=kv_axis
        )
        return self._project_output(x, out, v), cache


def _fixed_attention_spec(cfg: SnowballConfig, window: int | None) -> FixedScheduleSpec:
    return FixedScheduleSpec(
        num_q_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.inferred_head_dim,
        sliding_window=None if window is None else min(window, cfg.max_seq_len),
    )


def _fixed_grid_attention(q, pages, page_indices, valid, spec: FixedScheduleSpec) -> jax.Array:
    # Both paths use the same full grid. The validity mask selects the live query rows.
    positions = jnp.broadcast_to(jnp.arange(spec.max_kv_len, dtype=jnp.int32), (spec.max_num_seqs, spec.max_kv_len))
    lengths = jnp.full((spec.max_num_seqs,), spec.max_kv_len, dtype=jnp.int32)
    return fixed_schedule_attention(q, pages, lengths, page_indices, lengths, positions, valid, spec=spec)


def _fixed_shared_attention_forward(
    q: jax.Array, k: jax.Array, v: jax.Array, mask: AttentionMask, *, cfg: SnowballConfig
) -> jax.Array:
    """Run the bounded four-slot fixed forward for a causal layer schedule."""
    spec = _fixed_attention_spec(cfg, mask.sliding_window)
    if q.shape != (spec.max_num_seqs, spec.max_kv_len, spec.num_q_heads, spec.head_dim):
        raise ValueError("Snowball fixed shared attention requires q shape [4, 256, Q, 128]")
    expected_kv_shape = (spec.max_num_seqs, spec.max_kv_len, spec.num_kv_heads, spec.head_dim)
    if k.shape != expected_kv_shape or v.shape != expected_kv_shape:
        raise ValueError("Snowball fixed shared attention requires K/V shape [4, 256, KV, 128]")
    page_indices = jnp.arange(spec.num_physical_pages, dtype=jnp.int32).reshape(spec.max_num_seqs, spec.pages_per_seq)
    pages = materialize_contiguous_kv(k, v, page_indices, spec=spec)
    valid = jnp.ones((spec.max_num_seqs, spec.max_kv_len), dtype=jnp.bool_)
    return _fixed_grid_attention(q.astype(jnp.float32), pages, page_indices, valid, spec)


def _fixed_shared_attention_reference(
    q: jax.Array, k: jax.Array, v: jax.Array, sliding_window: int | None
) -> jax.Array:
    """Evaluate contiguous grouped-query attention with the forward kernel’s cast order."""
    if not get_abstract_mesh().empty:
        # Training can annotate the singleton expert axis on sequence. Q and K
        # form independent sequence dimensions, so contract with batch-only sharding.
        q, k, v = (reshard(value, P("data", None, None, None)) for value in (q, k, v))
    scale = jnp.asarray(1.0 / math.sqrt(q.shape[-1]), dtype=jnp.float32)
    q_compute = q.astype(jnp.float32)
    k_compute = k.astype(jnp.bfloat16)
    v_compute = v.astype(jnp.bfloat16)
    # Keep the BF16 head-reduction adjoint while making dot operands explicitly FP32.
    k_aligned = align_kv_heads(k_compute, num_q_heads=q.shape[2]).astype(jnp.float32)
    v_aligned = align_kv_heads(v_compute, num_q_heads=q.shape[2]).astype(jnp.float32)
    scores = jnp.einsum(
        "bqhd,bkhd->bhqk",
        q_compute * scale,
        k_aligned,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    positions = jnp.arange(q.shape[1])
    allowed = positions[None, None, None, :] <= positions[None, None, :, None]
    if sliding_window is not None:
        allowed &= positions[None, None, None, :] > positions[None, None, :, None] - sliding_window
    scores = jnp.where(allowed, scores, -1e9)
    weights = jax.nn.softmax(scores, axis=-1)
    return jnp.einsum(
        "bhqk,bkhd->bqhd",
        weights,
        v_aligned,
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _fixed_shared_attention_with_vjp(
    q: jax.Array, k: jax.Array, v: jax.Array, mask: AttentionMask, cfg: SnowballConfig
) -> jax.Array:
    return _fixed_shared_attention_forward(q, k, v, mask, cfg=cfg)


def _fixed_shared_attention_with_vjp_fwd(
    q: jax.Array, k: jax.Array, v: jax.Array, mask: AttentionMask, cfg: SnowballConfig
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    return _fixed_shared_attention_forward(q, k, v, mask, cfg=cfg), (q, k, v)


def _fixed_shared_attention_with_vjp_bwd(
    mask: AttentionMask,
    cfg: SnowballConfig,
    residuals: tuple[jax.Array, jax.Array, jax.Array],
    cotangent: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    del cfg
    q, k, v = residuals
    _, pullback = jax.vjp(
        lambda q_, k_, v_: _fixed_shared_attention_reference(q_, k_, v_, mask.sliding_window), q, k, v
    )
    cotangent = cotangent.astype(jnp.float32)
    if not get_abstract_mesh().empty:
        cotangent = reshard(cotangent, P("data", None, None, None))
    dq, dk, dv = pullback(cotangent)
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)


_fixed_shared_attention_with_vjp.defvjp(_fixed_shared_attention_with_vjp_fwd, _fixed_shared_attention_with_vjp_bwd)


def _validate_fixed_decode_layout(
    batch_info: PageBatchInfo, pos_ids: jax.Array, rows: int, spec: FixedScheduleSpec
) -> None:
    if batch_info.page_indices.array.shape != (
        spec.max_num_seqs,
        spec.pages_per_seq,
    ) or batch_info.slot_ids.array.shape != (spec.max_num_seqs,):
        raise ValueError("Snowball fixed shared decode requires four slots and two pages per slot")
    if batch_info.page_size != spec.page_size:
        raise ValueError("Snowball fixed shared decode requires page_size=128")
    metadata = (batch_info.page_indices, batch_info.slot_ids, batch_info.seq_lens, batch_info.cu_q_lens)
    if any(value.array.dtype != jnp.int32 for value in metadata):
        raise ValueError("Snowball fixed shared decode requires int32 page and sequence metadata")
    if batch_info.seq_lens.array.shape != (spec.max_num_seqs,) or batch_info.cu_q_lens.array.shape != (
        spec.max_num_seqs + 1,
    ):
        raise ValueError("Snowball fixed shared decode requires four sequence lengths")
    if pos_ids.shape != (rows,) or pos_ids.dtype != jnp.int32:
        raise ValueError("Snowball fixed shared decode positions must be int32")


def _fixed_suffix_positions(
    lengths: jax.Array, offsets: jax.Array, used: jax.Array, positions: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Map packed queries to their sequences and check their absolute positions."""
    rows = jnp.arange(positions.shape[0], dtype=jnp.int32)
    sequences = jnp.clip(
        jnp.sum((rows[:, None] >= offsets[None, :-1]) & used[None, :], axis=1) - 1, 0, lengths.size - 1
    )
    # Each packed span ends at the corresponding sequence's newest cached token.
    expected = lengths[sequences] - (offsets[sequences + 1] - rows)
    return sequences, (positions >= 0) & (positions == expected)


def _fixed_shared_attention_decode(
    q: jax.Array,
    cache: KvPageCache,
    batch_info: PageBatchInfo,
    pos_ids: jax.Array,
    *,
    use_long: bool,
    cfg: SnowballConfig,
) -> jax.Array:
    """Run fixed shared attention over the bounded cached four-slot layout."""
    spec = _fixed_attention_spec(cfg, None if use_long else cfg.sliding_window)
    _validate_fixed_decode_layout(batch_info, pos_ids, q.shape[0], spec)
    used = jnp.arange(spec.max_num_seqs, dtype=jnp.int32) < batch_info.num_seqs
    sequences, position_valid = _fixed_suffix_positions(
        batch_info.seq_lens.array, batch_info.cu_q_lens.array, used, pos_ids
    )
    active = jnp.arange(q.shape[0], dtype=jnp.int32) < batch_info.num_new_tokens
    safe_positions = jnp.clip(pos_ids, 0, spec.max_kv_len - 1)
    grid = jnp.zeros((spec.max_num_seqs, spec.max_kv_len, cfg.num_heads, cfg.inferred_head_dim), dtype=jnp.float32)
    valid = jnp.zeros((spec.max_num_seqs, spec.max_kv_len), dtype=jnp.bool_)
    q_update = q[:, 0].astype(jnp.float32)
    q_sharding = jax.typeof(q_update).sharding if isinstance(q_update, core.Tracer) else q_update.sharding
    if not isinstance(q_sharding, NamedSharding):
        raise ValueError("Snowball fixed shared decode requires an Explicit query sharding")
    q_spec = tuple(q_sharding.spec)
    grid_sharding = NamedSharding(q_sharding.mesh, P(q_spec[0], None, q_spec[1], q_spec[2]))
    grid = jax.sharding.reshard(grid, grid_sharding)
    grid = jax.lax.with_sharding_constraint(grid, grid_sharding)
    # The engine pads packed batches with INVALID rows. Drop their writes;
    # clipping them into the grid could overwrite a real query in that slot.
    write_positions = jnp.where(active & position_valid, pos_ids, spec.max_kv_len)
    grid = grid.at[sequences, write_positions].set(q_update, mode="drop", out_sharding=grid_sharding)
    valid = valid.at[sequences, write_positions].set(True, mode="drop")
    slots = batch_info.slot_ids.array
    pages = batch_info.page_indices.array
    needed = jnp.arange(spec.pages_per_seq)[None, :] * spec.page_size < batch_info.seq_lens.array[:, None]
    visible_pages_valid = jnp.all(~(used[:, None] & needed) | ((pages >= 0) & (pages < spec.num_physical_pages)))
    # Future pages may remain unallocated until a generated input reaches them.
    # The fixed kernel still prefetches them, so provide an in-range address;
    # its unchanged causal mask excludes these future keys from every query.
    safe_pages = jnp.clip(pages, 0, spec.num_physical_pages - 1)
    metadata_valid = (
        (batch_info.num_seqs >= 0)
        & (batch_info.num_seqs <= spec.max_num_seqs)
        & (batch_info.cu_q_lens.array[0] == 0)
        & (batch_info.num_new_tokens >= 0)
        & (batch_info.num_new_tokens <= q.shape[0])
        & jnp.all(
            ~used
            | (
                (batch_info.cu_q_lens.array[1:] >= batch_info.cu_q_lens.array[:-1])
                & (batch_info.cu_q_lens.array[1:] <= q.shape[0])
            )
        )
        & jnp.all(~used | ((batch_info.seq_lens.array >= 0) & (batch_info.seq_lens.array <= spec.max_kv_len)))
        & jnp.all(~used | ((slots >= 0) & (slots < spec.max_num_seqs)))
        & jnp.all(
            (slots[:, None] != slots[None, :])
            | ~used[:, None]
            | ~used[None, :]
            | jnp.eye(spec.max_num_seqs, dtype=jnp.bool_)
        )
        & visible_pages_valid
        & jnp.all(~active | position_valid)
    )
    out = _fixed_grid_attention(grid, cache.kv_pages.array, safe_pages, valid, spec)
    out_sharding = NamedSharding(q_sharding.mesh, P(q_spec[0], q_spec[1], q_spec[2]))
    out = out.at[sequences, safe_positions].get(out_sharding=out_sharding)[:, None, ...]
    return jnp.where(metadata_valid, jnp.where(active[:, None, None, None], out, 0), jnp.nan)


def _validate_fixed_shared_attention_config(cfg: SnowballConfig) -> None:
    """Reject shapes outside the one qualified Snowball shared-forward fixture."""
    expected = {
        "hidden_dim": 128,
        "intermediate_dim": 32,
        "shared_expert_intermediate_dim": 32,
        "num_experts": 2,
        "num_experts_per_token": 1,
        "num_layers": (1, 2),
        "num_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 128,
        "vocab_size": 23,
        "max_seq_len": 256,
    }
    actual = {name: cfg.inferred_head_dim if name == "head_dim" else getattr(cfg, name) for name in expected}
    unsupported = {
        name: (actual[name], value)
        for name, value in expected.items()
        if actual[name] not in (value if isinstance(value, tuple) else (value,))
    }
    if unsupported:
        raise ValueError(f"Snowball fixed shared attention only supports the bounded fixture: {unsupported}")


def _validate_fixed_shared_attention_public_mask(mask: AttentionMask) -> None:
    if (
        not mask.is_causal
        or mask.sliding_window is not None
        or mask.segment_ids is not None
        or mask.fa4_bounds is not None
    ):
        raise ValueError("Snowball fixed shared attention requires an unsegmented causal mask without custom bounds")


class DenseMLP(eqx.Module):
    """Always-on shared expert (SwiGLU)."""

    w_gate: jax.Array
    w_up: jax.Array
    w_down: jax.Array
    fp32_activations: bool = eqx.field(static=True, default=False)
    projection_implementation: ProjectionImplementation = eqx.field(static=True, default="native")

    @staticmethod
    def init(
        hidden_dim: int,
        intermediate_dim: int,
        initializer_std: float,
        *,
        key: PRNGKeyArray,
        fp32_activations: bool = False,
        projection_implementation: ProjectionImplementation = "native",
    ) -> "DenseMLP":
        k_gate, k_up, k_down = random.split(key, 3)
        return DenseMLP(
            w_gate=_init_weight(k_gate, (hidden_dim, intermediate_dim), initializer_std, P(_FSDP_AXES, "model")),
            w_up=_init_weight(k_up, (hidden_dim, intermediate_dim), initializer_std, P(_FSDP_AXES, "model")),
            w_down=_init_weight(k_down, (intermediate_dim, hidden_dim), initializer_std, P("model", _FSDP_AXES)),
            fp32_activations=fp32_activations,
            projection_implementation=projection_implementation,
        )

    @named_call
    def __call__(self, x: Float[Array, "B S D"]) -> Float[Array, "B S D"]:
        silu = silu_fp32 if self.fp32_activations else jax.nn.silu
        if self.projection_implementation == _FIXED_SCHEDULE:
            gate = _fixed_projection(x, self.w_gate)
            up = _fixed_projection(x, self.w_up)
            return _partition_match(_fixed_projection(silu(gate) * up, self.w_down), x)
        b, s, _ = x.shape
        x_flat = jnp.reshape(x, (b * s, x.shape[-1]), out_sharding=_token_spec())
        gate = jnp.einsum("td,dm->tm", x_flat, self.w_gate)
        up = jnp.einsum("td,dm->tm", x_flat, self.w_up)
        out_flat = jnp.einsum("tm,md->td", silu(gate) * up, self.w_down, out_sharding=_token_spec())
        return jax.lax.reshape(out_flat, (b, s, out_flat.shape[-1]), out_sharding=_activation_spec())


class MoeForwardStats(eqx.Module):
    """Selected routes and globally counted valid dispatch losses from one forward.

    Backends mask invalid assignments before counting drops. Receiver losses are
    counted after sender selection, so their sum counts each lost assignment once.
    Padding skips are not capacity drops, and padding does not consume capacity. The
    training forward (``activations``, ``compute_next_token_loss``) skips the same
    padding, read from negative segment ids in its attention mask, so these counts
    describe it whenever its mask marks the padding that ``token_valid`` excludes.
    """

    routes: Array
    sender_dropped: Array
    receiver_dropped: Array

    @property
    def dropped(self) -> Array:
        return self.sender_dropped + self.receiver_dropped


class SnowballRouteReplay(eqx.Module):
    """Layer-ordered expert IDs and the packed positions with recorded routes."""

    expert_ids: Array  # [layers, *token_axes, top_k]
    replayed: NamedArray


class MoeForwardOutput(NamedTuple):
    """One MoE-bearing forward's output with its optional observers.

    ``routes`` is set when the caller asked for the selected expert ids. ``counts``
    is set when the caller enabled capacity reporting with ``collect_counts``.
    """

    output: Array
    routes: Array | None
    counts: MoeDispatchCounts | None


class SnowballMoEMLP(eqx.Module):
    """QB-routed MoE with sigmoid combine weights and frozen routing biases.

    The loaded ``router_bias`` already includes the exported QB updates. This forward
    never updates it or computes QB-beta statistics. The checked dispatch path also
    returns capacity losses for valid assignments.
    """

    router: jax.Array
    router_bias: jax.Array
    expert_mlp: MoEExpertMlp
    cfg: SnowballConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: SnowballConfig, *, key: PRNGKeyArray) -> "SnowballMoEMLP":
        k_router, k_expert = random.split(key, 2)
        expert_axis_size = _mesh_axis_size(_current_mesh(), "expert")
        if cfg.num_experts % expert_axis_size != 0:
            raise ValueError(f"num_experts={cfg.num_experts} must be divisible by expert axis size={expert_axis_size}")
        d, e = cfg.hidden_dim, cfg.num_experts
        return SnowballMoEMLP(
            router=_init_weight(k_router, (d, e), cfg.initializer_std, P(None, None)),
            router_bias=jnp.zeros((e,)),
            expert_mlp=MoEExpertMlp.init(
                num_experts=cfg.num_experts,
                hidden_dim=cfg.hidden_dim,
                intermediate_dim=cfg.intermediate_dim,
                initializer_std=cfg.initializer_std,
                key=k_expert,
                implementation=cfg.moe_implementation,
                activation=silu_fp32 if cfg.fp32_activations else ActivationFunctionEnum.silu,
                capacity_factor=cfg.moe_capacity_factor,
                combine_in_fp32=cfg.router_combine_fp32,
                pspecs=MoEExpertMlpPspecs(hidden=_FSDP_AXES),
            ),
            cfg=cfg,
        )

    @named_call
    def __call__(self, x: Float[Array, "B S D"]) -> Float[Array, "B S D"]:
        return self._forward(x, return_routes=False).output

    def with_routes(self, x: Float[Array, "B S D"]) -> tuple[Float[Array, "B S D"], Int[Array, "B S K"]]:
        """The routed output and the selected expert ids [B, S, K], as used (an observer)."""
        result = self._forward(x, return_routes=True)
        assert result.routes is not None
        return result.output, result.routes

    def decode(self, x: Float[Array, "T 1 D"], token_valid: Bool[Array, "T"]) -> Float[Array, "T 1 D"]:
        """Run dropless experts for packed prompt and generation tokens."""
        mlp = self
        if _mesh_axis_size(_current_mesh(), "expert") > 1:
            # The dispatcher reserves dropless capacity even on the grouped ring fallback.
            implementation: MoeImplementation = (
                "selected_ep_decode" if self.cfg.decode_moe_implementation == "auto" else "ring"
            )
            experts = dataclasses.replace(self.expert_mlp, implementation=implementation, capacity_factor=None)
            mlp = dataclasses.replace(self, expert_mlp=experts)
        return mlp._forward(x, return_routes=False, token_valid=token_valid).output

    def _forward(
        self,
        x: Float[Array, "B S D"],
        return_routes: bool,
        token_valid: Array | None = None,
        *,
        collect_counts: bool = False,
        replay: tuple[Array, Array] | None = None,
    ) -> MoeForwardOutput:
        """``token_valid`` keeps padding out of expert capacity; ``collect_counts`` also returns the drop counts."""
        b, s, _ = x.shape
        x_flat = jnp.reshape(x, (b * s, x.shape[-1]), out_sharding=_token_spec())
        router_input = x_flat
        router_weight = reshard(self.router, P(None, None))
        if self.cfg.router_dot_fp32:
            router_input = router_input.astype(jnp.float32)
            router_weight = router_weight.astype(jnp.float32)
        router_logits = jnp.einsum("td,de->te", router_input, router_weight).astype(jnp.float32)
        # Safetensors loading can shard the bias over data. Replicate it to keep the expert axis unsharded.
        biased_logits = router_logits + unshard(self.router_bias)
        _, selected_experts = jax.lax.top_k(biased_logits, self.cfg.num_experts_per_token + 1)
        selected_experts = selected_experts[:, :-1]
        if replay is not None:
            expert_ids, replayed = replay
            token_axis = _token_spec()[0]
            expert_ids = reshard(expert_ids, P(token_axis, None))
            replayed = reshard(replayed, P(token_axis))
            selected_experts = jnp.where(replayed[:, None], expert_ids, selected_experts)
        # Sigmoid combine weights on UNbiased logits for the selected experts, renormed to sum to 2.5.
        unbiased_topk = jnp.take_along_axis(router_logits, selected_experts, axis=-1)
        combine_weights_f = jax.nn.sigmoid(unbiased_topk)
        denom = jnp.sum(combine_weights_f, axis=-1, keepdims=True)
        combine_weights_f = combine_weights_f * (_ROUTING_RENORM_SUM / (denom + 1e-9))
        combine_weights = combine_weights_f if self.cfg.router_combine_fp32 else combine_weights_f.astype(x.dtype)

        valid_flat = None if token_valid is None else reshard(token_valid.reshape(b * s), P(_token_spec()[0]))
        result = self.expert_mlp(
            x_flat,
            selected_experts.astype(jnp.int32),
            combine_weights,
            mesh=get_abstract_mesh(),
            token_valid=valid_flat,
            report_capacity_overflow=collect_counts,
        )
        counts = None
        if collect_counts:
            routed_flat, counts = cast(tuple[Array, MoeDispatchCounts], result)
        else:
            routed_flat = cast(Array, result)
        out = jax.lax.reshape(routed_flat, (b, s, routed_flat.shape[-1]), out_sharding=_activation_spec())
        if not return_routes:
            return MoeForwardOutput(out, None, counts)
        # Replicated: a small int array, so the observer adds no sharding constraint to the forward.
        ids = reshard(selected_experts.astype(jnp.int32), P(None, None))
        return MoeForwardOutput(out, jnp.reshape(ids, (b, s, ids.shape[-1])), counts)


class SnowballBlock(eqx.Module):
    rms_attn: RmsNorm
    attn_gated_norm: GatedNorm
    attn: SnowballAttention
    rms_mlp: RmsNorm
    mlp_gated_norm: GatedNorm
    mlp: SnowballMoEMLP
    shared: DenseMLP

    def with_packed_experts(self) -> "SnowballBlock":
        """Pack the two routed expert input projections for inference."""
        return eqx.tree_at(lambda block: block.mlp.expert_mlp, self, self.mlp.expert_mlp.with_packed_gate_up())

    @staticmethod
    def init(cfg: SnowballConfig, *, key: PRNGKeyArray) -> "SnowballBlock":
        attn_key, mlp_key, shared_key, gn_attn_key, gn_mlp_key = random.split(key, 5)
        return SnowballBlock(
            rms_attn=cfg.init_norm(),
            attn_gated_norm=GatedNorm.init(
                cfg.hidden_dim,
                cfg.initializer_std,
                key=gn_attn_key,
                fp32_activations=cfg.fp32_activations,
                projections=cfg.projections,
            ),
            attn=SnowballAttention.init(cfg, key=attn_key),
            rms_mlp=cfg.init_norm(),
            mlp_gated_norm=GatedNorm.init(
                cfg.hidden_dim,
                cfg.initializer_std,
                key=gn_mlp_key,
                fp32_activations=cfg.fp32_activations,
                projections=cfg.projections,
            ),
            mlp=SnowballMoEMLP.init(cfg, key=mlp_key),
            shared=DenseMLP.init(
                cfg.hidden_dim,
                cfg.shared_expert_intermediate_dim,
                cfg.initializer_std,
                key=shared_key,
                fp32_activations=cfg.fp32_activations,
                projection_implementation=cfg.projection_implementation,
            ),
        )

    @named_call
    def __call__(
        self,
        x: Float[Array, "B S D"],
        short_mask: AttentionMask,
        long_mask: AttentionMask,
        use_long: Bool[Array, ""],
    ) -> Float[Array, "B S D"]:
        return self._forward(x, short_mask, long_mask, use_long, return_routes=False).output

    def _forward(
        self,
        x: Float[Array, "B S D"],
        short_mask: AttentionMask,
        long_mask: AttentionMask,
        use_long: Bool[Array, ""],
        return_routes: bool,
        token_valid: Array | None = None,
        *,
        collect_counts: bool = False,
        replay: tuple[Array, Array] | None = None,
    ) -> MoeForwardOutput:
        attn_in = self.attn_gated_norm(self.rms_attn(x))
        # ``lax.cond`` keeps a uniform per-layer body so the transformer can scan the layers:
        # long layers use the full causal mask and disable RoPE (NoPE); short layers use the
        # sliding-window mask and keep RoPE. Both branches are the same shape.
        attn_out = jax.lax.cond(
            jnp.asarray(use_long, dtype=jnp.bool_),
            lambda _: self.attn(attn_in, long_mask, disable_rope=True),
            lambda _: self.attn(attn_in, short_mask, disable_rope=False),
            operand=None,
        )
        x = x + attn_out
        mlp_in = self.mlp_gated_norm(self.rms_mlp(x))
        routed = self.mlp._forward(mlp_in, return_routes, token_valid, collect_counts=collect_counts, replay=replay)
        return MoeForwardOutput(x + (routed.output + self.shared(mlp_in)), routed.routes, routed.counts)

    def decode(
        self,
        x: Array,
        cache: KvPageCache,
        batch_info: PageBatchInfo,
        pos_ids: Array,
        use_long: bool | Bool[Array, ""],
        token_valid: Array,
        *,
        implementation: PagedAttentionImplementation | None = None,
        kv_axis: Literal["model", "expert"] = "model",
    ) -> tuple[Array, KvPageCache]:
        attn_in = self.attn_gated_norm(self.rms_attn(x))

        def attend(long_context: bool):
            return self.attn.decode(
                attn_in,
                cache,
                batch_info,
                pos_ids,
                mode="long" if long_context else "short",
                implementation=implementation,
                kv_axis=kv_axis,
            )

        if isinstance(use_long, bool):
            attn_out, cache = attend(use_long)
        else:
            attn_out, cache = jax.lax.cond(use_long, lambda: attend(True), lambda: attend(False))
        x = x + attn_out
        mlp_in = self.mlp_gated_norm(self.rms_mlp(x))
        return x + (self.mlp.decode(mlp_in, token_valid) + self.shared(mlp_in)), cache


def _is_long_attention_layer(index, num_layers: int):
    return ((index + 1) % _LONG_ATTENTION_INTERVAL == 0) | (index == num_layers - 1)


def long_attention_layer_mask(num_layers: int) -> jnp.ndarray:
    """Bool[num_layers], True where a layer runs full-causal attention instead of the sliding window."""
    return _is_long_attention_layer(jnp.arange(num_layers), num_layers)


def num_long_attention_layers(num_layers: int) -> int:
    """Number of layers that run full-causal attention, counted without JAX for FLOP estimates."""
    return sum(_is_long_attention_layer(i, num_layers) for i in range(num_layers))


class SnowballTransformer(eqx.Module):
    token_embed: jax.Array
    embed_norm: RmsNorm
    embed_gated_norm: GatedNorm
    output_proj: jax.Array
    blocks: tuple[SnowballBlock, ...]
    final_norm: RmsNorm
    final_gated_norm: GatedNorm
    config: SnowballConfig = eqx.field(static=True)

    def validate_replay(self) -> None:
        """Check the strict profile before either forward or allocating the serving cache."""
        if not self.config.strict_replay:
            return
        FixedScheduleSpec().attention_mesh()
        if any(x.dtype != jnp.float32 for x in jax.tree.leaves(self) if eqx.is_inexact_array(x)):
            raise ValueError("The zero-KL replay profile requires FP32 parameters")

    @staticmethod
    def init(cfg: SnowballConfig, *, key: PRNGKeyArray) -> "SnowballTransformer":
        embed_key, out_key, embed_gn_key, final_gn_key, *block_keys = random.split(key, cfg.num_layers + 4)
        token_embed = _init_weight(embed_key, (cfg.vocab_size, cfg.hidden_dim), cfg.initializer_std, Pembed_vocab)
        output_proj = _init_weight(out_key, (cfg.hidden_dim, cfg.vocab_size), cfg.initializer_std, Plm_head)
        blocks = tuple(SnowballBlock.init(cfg, key=block_keys[i]) for i in range(cfg.num_layers))
        return SnowballTransformer(
            token_embed=token_embed,
            embed_norm=cfg.init_norm(),
            embed_gated_norm=GatedNorm.init(
                cfg.hidden_dim,
                cfg.initializer_std,
                key=embed_gn_key,
                fp32_activations=cfg.fp32_activations,
                projections=cfg.projections,
            ),
            output_proj=output_proj,
            blocks=blocks,
            final_norm=cfg.init_norm(),
            final_gated_norm=GatedNorm.init(
                cfg.hidden_dim,
                cfg.initializer_std,
                key=final_gn_key,
                fp32_activations=cfg.fp32_activations,
                projections=cfg.projections,
            ),
            config=cfg,
        )

    def __call__(self, token_ids: Int[Array, "B S"], mask: Optional[AttentionMask] = None) -> Float[Array, "B S D"]:
        return self._forward(token_ids, mask, return_routes=False).output

    def with_stats(
        self, token_ids: Array, token_valid: Array, mask: AttentionMask | None = None
    ) -> tuple[Array, MoeForwardStats]:
        """Run causal attention with document segments, dispatch validity and counts."""
        result = self._forward(token_ids, mask, True, token_valid, collect_counts=True)
        assert result.routes is not None and result.counts is not None
        stats = MoeForwardStats(result.routes, result.counts.sender_dropped, result.counts.receiver_dropped)
        return result.output, stats

    @named_call(name="SnowballTransformer")
    def _forward(
        self,
        token_ids: Int[Array, "B S"],
        mask: Optional[AttentionMask],
        return_routes: bool,
        token_valid: Array | None = None,
        *,
        collect_counts: bool = False,
        replay: tuple[Array, Array] | None = None,
    ) -> MoeForwardOutput:
        if self.embed_norm.implementation == "batch_invariant_pallas_tpu" and _context_axis() is not None:
            raise ValueError("Batch-invariant TPU RMSNorm requires an unsharded context axis")
        cfg = self.config
        self.validate_replay()
        if mask is None:
            mask = AttentionMask.causal()
        if cfg.attention_implementation == "fixed_schedule":
            _validate_fixed_shared_attention_public_mask(mask)
        segment_ids = mask.segment_ids if isinstance(mask, AttentionMask) else None
        if token_valid is None and segment_ids is not None:
            # Padding (negative segment ids) must not take expert capacity from real tokens.
            token_valid = token_validity_from_attention_mask(
                mask, batch_size=token_ids.shape[0], sequence_length=token_ids.shape[1]
            )
        short_mask = AttentionMask(is_causal=True, sliding_window=cfg.sliding_window, segment_ids=segment_ids)
        long_mask = AttentionMask(is_causal=True, sliding_window=None, segment_ids=segment_ids)

        token_ids = reshard(token_ids, P(_BATCH_AXES, _context_axis()))
        if token_valid is not None:
            token_valid = reshard(token_valid, P(_BATCH_AXES, _context_axis()))
        hidden = self.token_embed.at[token_ids].get(out_sharding=_activation_spec())
        hidden = self.embed_gated_norm(self.embed_norm(hidden))

        # Scan the layers instead of a Python loop so XLA plans HBM for ONE layer's MoE expert
        # buffers at a time. Unrolling keeps every layer's buffers live simultaneously (temp scales
        # linearly with depth), which OOMs the 67B on 8xH100. The stacked blocks + per-layer long
        # schedule feed a single uniform scan body (June recipe: long layers = every 4th + the last).
        num_blocks = len(self.blocks)
        stacked = jax.tree_util.tree_map(lambda *layers: jnp.stack(layers), *self.blocks)
        long_schedule = long_attention_layer_mask(num_blocks)

        def _scan_layer(carry: Float[Array, "B S D"], layer_inputs):
            layer, use_long, layer_expert_ids = layer_inputs
            result = layer._forward(
                carry,
                short_mask,
                long_mask,
                use_long,
                return_routes,
                token_valid,
                collect_counts=collect_counts,
                replay=(layer_expert_ids, replay[1]) if replay is not None else None,
            )
            return result.output, (result.routes, result.counts)

        # Bound routed-expert activation memory during the backward pass as well as forward.
        with cfg.matmul_precision():
            hidden, (routes, counts) = jax.lax.scan(
                jax.checkpoint(_scan_layer), hidden, (stacked, long_schedule, None if replay is None else replay[0])
            )
        return MoeForwardOutput(self.final_gated_norm(self.final_norm(hidden)), routes, counts)


# --- LmHeadModel adapter -----------------------------------------------------------------------


class _DecodeMode(StrEnum):
    SCAN = "scan"
    UNROLL = "unroll"
    SPLIT_CACHE = "split_cache"


def _reshape_token_valid(input_ids: NamedArray, token_valid: NamedArray) -> Array:
    if token_valid.axes != input_ids.axes or token_valid.dtype != jnp.bool_:
        raise ValueError("token_valid must be boolean with the token axes")
    return token_valid.array.reshape(-1, input_ids.array.shape[-1])


class SnowballLMHeadModel(ModuleWithStateDictSerialization, LmHeadModel[SnowballConfig]):
    """Levanter ``LmHeadModel`` boundary over the array-first Snowball transformer.

    Normalizes named-axis inputs to raw ``[B, S]`` arrays for the grug forward and wraps the raw
    hidden state back into a ``NamedArray`` so the standard LM head / loss / scoring path works.
    """

    transformer: SnowballTransformer
    _config: SnowballConfig = eqx.field(static=True)
    _paged_attention: PagedAttentionImplementation | None = eqx.field(static=True, default=None)
    _decode_mode: _DecodeMode = eqx.field(static=True, default=_DecodeMode.SCAN)
    _kv_axis: Literal["model", "expert"] = eqx.field(static=True, default="model")

    @property
    def has_expert_sharded_kv(self) -> bool:
        return self._kv_axis == "expert"

    @property
    def inference_cache_axis_resources(self) -> ResourceMapping:
        return {_KV_HEAD_AXIS: () if self.config.strict_replay else self._kv_axis}

    def with_expert_sharded_kv(self) -> "SnowballLMHeadModel":
        """Shard paged KV heads across the expert axis during generation."""
        return dataclasses.replace(self, _kv_axis="expert")

    def with_paged_attention(self, implementation: PagedAttentionImplementation) -> "SnowballLMHeadModel":
        """Select the attention backend for cache-based generation."""
        if self.config.attention_implementation == "fixed_schedule":
            raise ValueError("Fixed-schedule attention owns both the full and paged forward")
        return dataclasses.replace(self, _paged_attention=implementation)

    def with_packed_experts(self) -> "SnowballLMHeadModel":
        """Keep routed gate and up weights in the grouped inference layout."""
        blocks = tuple(block.with_packed_experts() for block in self.transformer.blocks)
        return eqx.tree_at(lambda model: model.transformer.blocks, self, blocks)

    def with_rmsnorm(self, implementation: RmsNormImplementation) -> "SnowballLMHeadModel":
        """Select weighted RMSNorm for both the learner and paged decode.

        The default ``reference`` uses JAX. Both batch-invariant implementations
        require a hidden width divisible by 128. The Pallas TPU implementation
        also requires an unsharded context axis.
        """
        if self.config.strict_replay and implementation != "batch_invariant_pallas_tpu":
            raise ValueError("Zero-KL replay requires batch-invariant TPU RMSNorm")
        transformer = jax.tree.map(
            lambda layer: (
                dataclasses.replace(layer, implementation=implementation) if isinstance(layer, RmsNorm) else layer
            ),
            self.transformer,
            is_leaf=lambda layer: isinstance(layer, RmsNorm),
        )
        return dataclasses.replace(self, transformer=transformer)

    def with_unrolled_decode(self) -> "SnowballLMHeadModel":
        """Return a model that unrolls its layer loop during token decode."""
        if self._decode_mode is _DecodeMode.SPLIT_CACHE:
            return self
        return dataclasses.replace(self, _decode_mode=_DecodeMode.UNROLL)

    def with_split_decode_cache(self) -> "SnowballLMHeadModel":
        """Keep one KV buffer per layer for unrolled token decode."""
        return dataclasses.replace(self, _decode_mode=_DecodeMode.SPLIT_CACHE)

    @property
    def config(self) -> SnowballConfig:
        return self._config

    @property
    def Vocab(self) -> Axis:
        return Axis("vocab", self._config.vocab_size)

    @classmethod
    def init(cls, Vocab: Axis, config: SnowballConfig, *, key: PRNGKeyArray) -> "SnowballLMHeadModel":
        cfg = config if Vocab.size == config.vocab_size else dataclasses.replace(config, vocab_size=Vocab.size)
        return SnowballLMHeadModel(SnowballTransformer.init(cfg, key=key), cfg)

    def activations(  # pyrefly: ignore[bad-override]  # narrows the MoE-optional aux return to a plain NamedArray
        self,
        input_ids: NamedArray,
        attn_mask: Optional[LmHeadAttentionMask | NamedArray] = None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        return self._activations(input_ids, return_routes=False, attn_mask=attn_mask)[0]

    def activations_with_routes(
        self, input_ids: NamedArray, attn_mask: LmHeadAttentionMask | NamedArray | None = None
    ) -> tuple[NamedArray, Array]:
        """The activations and every layer's selected expert ids ``[L, B, S, K]`` from this forward (an observer)."""
        hidden, routes, _ = self._activations(input_ids, return_routes=True, attn_mask=attn_mask)
        assert routes is not None
        return hidden, routes

    def activations_with_stats(
        self,
        input_ids: NamedArray,
        token_valid: NamedArray,
        *,
        attn_mask: LmHeadAttentionMask | NamedArray | None = None,
    ) -> tuple[NamedArray, MoeForwardStats]:
        """Return hidden states, routes and raw per-call valid-assignment counts.

        Callers must sum the count arrays across microbatches for update totals.
        ``token_valid`` excludes padding from capacity here. The training forward
        excludes the padding its attention mask marks with negative segment ids
        (see ``MoeForwardStats``).
        """
        sequence = input_ids.array.shape[-1]
        hidden, stats = self.transformer.with_stats(
            input_ids.array.reshape(-1, sequence),
            _reshape_token_valid(input_ids, token_valid),
            mask=self._attention_mask(input_ids, attn_mask),
        )
        hidden = hidden.reshape(*input_ids.array.shape, self.Embed.size)
        return hax.named(hidden, (*input_ids.axes, self.Embed)), stats

    def _attention_mask(
        self, input_ids: NamedArray, attn_mask: LmHeadAttentionMask | NamedArray | None
    ) -> AttentionMask | None:
        """Preserve document IDs while the model retains its short/long causal windows."""
        if attn_mask is None:
            return None
        if not isinstance(attn_mask, LmHeadAttentionMask):
            raise ValueError("Snowball accepts structured causal document masks, not dense masks")
        if not attn_mask.is_causal or attn_mask.explicit_mask is not None or attn_mask.causal_offset is not None:
            raise ValueError("Snowball document masks cannot override the model's causal/window policy")
        if attn_mask.segment_ids is None:
            return AttentionMask.causal()
        sequence = input_ids.array.shape[-1]
        query, keys = attn_mask.segment_ids
        # The native Grug -> named reader deliberately gives KV its own axis.
        # Normalize that alias before broadcasting/flattening, preserving values.
        if "key_position" in keys.axis_names:
            key_position = keys.resolve_axis("key_position")
            position = input_ids.axes[-1]
            if key_position.size != position.size or position.name in keys.axis_names:
                raise ValueError("Snowball key_position must match the input position axis exactly")
            keys = keys.rename({"key_position": position})
        query = query.broadcast_to(input_ids.axes).array.reshape(-1, sequence)
        keys = keys.broadcast_to(input_ids.axes).array.reshape(-1, sequence)
        query = reshard(query, P(_BATCH_AXES, _context_axis()))
        keys = reshard(keys, P(_BATCH_AXES, None))
        return AttentionMask.causal().with_segment_ids(query, keys)

    def prepare_route_replay(self, expert_ids: Array, replayed: NamedArray) -> SnowballRouteReplay:
        """Validate recorded expert IDs on the host before a learner JIT."""
        expected = (self.config.num_layers, *replayed.array.shape, self.config.num_experts_per_token)
        ids = np.asarray(expert_ids)
        if ids.shape != expected or ids.dtype.kind not in "iu" or replayed.dtype != jnp.bool_:
            raise ValueError(f"Expected integer expert IDs of shape {expected} and a boolean replay mask")
        recorded = np.broadcast_to(np.asarray(replayed.array), ids.shape[:-1])
        validate_captured_experts(ids[recorded], self.config.num_experts)
        return SnowballRouteReplay(jnp.asarray(ids, dtype=jnp.int32), replayed)

    def _activations(
        self,
        input_ids: NamedArray,
        return_routes: bool,
        attn_mask: LmHeadAttentionMask | NamedArray | None,
        *,
        collect_counts: bool = False,
        route_replay: SnowballRouteReplay | None = None,
        token_valid: NamedArray | None = None,
    ) -> tuple[NamedArray, Array | None, MoeDispatchCounts | None]:
        Pos = input_ids.resolve_axis(self.Pos.name)
        raw = input_ids.array
        lead = raw.shape[:-1]
        s = raw.shape[-1]
        b = int(np.prod(lead)) if lead else 1
        tokens = reshard(raw.reshape(b, s), P(_BATCH_AXES, _context_axis()))
        # [B, S, D], and [L, B, S, K] with return_routes
        mask = self._attention_mask(input_ids, attn_mask)
        valid = None if token_valid is None else _reshape_token_valid(input_ids, token_valid)
        replay = None
        if route_replay is not None:
            if route_replay.replayed.axes != input_ids.axes:
                raise ValueError("Route replay must use the learner's token axes")
            replayed = route_replay.replayed.array.reshape(b, s)
            if valid is not None:
                replayed = replayed & valid
            expert_ids = route_replay.expert_ids.reshape(
                self.config.num_layers, b * s, self.config.num_experts_per_token
            )
            replay = (expert_ids, replayed.reshape(b * s))
        result = self.transformer._forward(
            tokens,
            mask,
            return_routes,
            valid,
            collect_counts=collect_counts,
            replay=replay,
        )
        hidden = (
            result.output.reshape(*lead, s, self.Embed.size) if lead else result.output.reshape(s, self.Embed.size)
        )
        out_axes = (*input_ids.axes, self.Embed) if lead else (Pos, self.Embed)
        return hax.named(hidden, out_axes), result.routes, result.counts

    def next_token_loss_and_metrics(
        self,
        example: LmExample,
        *,
        key=None,
        batch_axis="batch",
        route_replay: SnowballRouteReplay | None = None,
        token_valid: NamedArray | None = None,
        **kwargs,
    ):
        """Return loss and the fraction of valid expert assignments dropped.

        Both the dispatch mask and the metric exclude negative segment IDs
        and positions marked false in ``token_valid``.
        """
        tokens, mask = named_lm_inputs(example, self.Pos, batch_axis)
        if mask.segment_ids is not None:
            real = mask.segment_ids[0].broadcast_to(tokens.axes) >= 0
            token_valid = real if token_valid is None else token_valid & real
        activations, _, counts = self._activations(
            tokens,
            False,
            mask,
            collect_counts=True,
            route_replay=route_replay,
            token_valid=token_valid,
        )
        assert counts is not None
        loss = self._loss_from_activations(tokens, example.loss_weight, activations, **kwargs)
        num_tokens = (
            float(example.tokens.size) if token_valid is None else jnp.sum(token_valid.array, dtype=jnp.float32)
        )
        assignments = num_tokens * self.config.num_experts_per_token * self.config.num_layers
        return loss, {
            "moe/dropped_assignment_fraction": Metric(
                _value=counts.dropped.sum(dtype=jnp.float32), _count=assignments, reduction=ReductionType.MEAN
            )
        }

    def project_logits(self, activations: NamedArray) -> NamedArray:
        if self.config.projection_implementation != _FIXED_SCHEDULE:
            return super().project_logits(activations)
        logits = _fixed_projection(activations.array, self.transformer.output_proj)
        return hax.named(logits, (*activations.axes[:-1], self.Vocab))

    def _loss_from_activations(
        self,
        tokens: NamedArray,
        weights: jax.Array,
        activations: NamedArray | tuple[NamedArray, NamedOrNumeric],
        *,
        reduction: Optional[hax.ReductionFunction] = cast(Optional[hax.ReductionFunction], hax.mean),
        reduction_axis: Optional[hax.AxisSelection] = None,
        logsumexp_weight: Optional[float] = None,
        loss_dtype: Optional[jnp.dtype] = jnp.float32,
        logit_soft_cap: Optional[float] = None,
    ) -> jnp.ndarray:
        if self.config.projection_implementation != _FIXED_SCHEDULE:
            return super()._loss_from_activations(
                tokens,
                weights,
                activations,
                reduction=reduction,
                reduction_axis=reduction_axis,
                logsumexp_weight=logsumexp_weight,
                loss_dtype=loss_dtype,
                logit_soft_cap=logit_soft_cap,
            )
        hidden, aux_loss = split_activations(activations)
        # Objective weights can be boolean masks. Policy scores always use FP32.
        logits = self.project_logits(hidden).astype(jnp.float32)
        if logit_soft_cap is not None:
            logits = hax.tanh(logits / logit_soft_cap) * logit_soft_cap
        targets = next_token_ids(self.Pos.name, tokens)
        loss = hax.named(-batch_invariant_selected_logprobs(logits.array, targets.array), logits.axes[:-1])
        if logsumexp_weight:
            normalizers = hax.named(batch_invariant_logsumexp(logits.array), logits.axes[:-1])
            loss = loss + logsumexp_weight * hax.square(normalizers)
        loss_weight = next_token_loss_weight(tokens.resolve_axis(self.Pos.name), hax.named(weights, tokens.axes))
        return (hax.nn.loss.reduce_loss(loss, reduction, reduction_axis, weight=loss_weight) + aux_loss).array

    def get_lm_head(self) -> NamedArray:
        return hax.named(reshard(self.transformer.output_proj, P(None, "model")), (self.Embed, self.Vocab))

    def scale_token_updates(self, token_ids: Sequence[int], multiplier: float) -> "SnowballLMHeadModel":
        """Scale selected embedding rows and LM-head columns in the update tree."""
        embed, head = self.transformer.token_embed, self.transformer.output_proj
        if any(i < 0 or i >= embed.shape[0] for i in token_ids):
            raise ValueError(f"token ids {tuple(token_ids)} must lie in the {embed.shape[0]}-token vocabulary")
        scales = jnp.ones((embed.shape[0],), dtype=jnp.float32).at[jnp.asarray(token_ids)].set(multiplier)
        embed = embed * scales[:, None].astype(embed.dtype)
        head = head * scales[None, :].astype(head.dtype)
        return eqx.tree_at(lambda m: (m.transformer.token_embed, m.transformer.output_proj), self, (embed, head))

    def resize_vocab(self, new_size: int, key: Optional[PRNGKeyArray] = None) -> "SnowballLMHeadModel":
        old = self._config.vocab_size
        if new_size == old:
            return self
        te = _resize_axis(self.transformer.token_embed, 0, new_size, self._config.initializer_std, key)
        op = _resize_axis(self.transformer.output_proj, 1, new_size, self._config.initializer_std, key)
        new_cfg = dataclasses.replace(self._config, vocab_size=new_size)
        new_tf = eqx.tree_at(lambda t: (t.token_embed, t.output_proj, t.config), self.transformer, (te, op, new_cfg))
        return dataclasses.replace(self, transformer=new_tf, _config=new_cfg)

    def initial_layer_cache(self, spec: PageTableSpec, *, dtype: jnp.dtype) -> KvPageCache:
        """Allocate interleaved KV pages directly on the model's head sharding."""
        if _context_axis() is not None:
            raise ValueError("Snowball paged inference requires context_axis_size=1")
        self.transformer.validate_replay()
        if self.config.strict_replay and dtype != jnp.bfloat16:
            raise ValueError("The zero-KL replay profile requires BF16 serving KV")
        axes = (
            Axis("page", spec.num_pages),
            Axis("slot", spec.page_size),
            Axis(_KV_HEAD_AXIS, 2 * _inference_kv_heads(self.config, self._kv_axis)),
            Axis("head_size", self.config.inferred_head_dim),
        )
        layout = self.config.cache_layout(self._kv_axis, stacked=False)
        sharding = _current_sharding(layout)
        pages = jnp.zeros(tuple(axis.size for axis in axes), dtype, out_sharding=sharding)
        return KvPageCache(hax.named(pages, axes))

    def layer_cache_specs(self, spec: PageTableSpec, window_cache_pages: int) -> tuple[PageTableSpec, ...]:
        """Select full-context or sliding-window capacity for each split layer."""
        layers = len(self.transformer.blocks)
        if num_long_attention_layers(layers) == layers:
            raise ValueError("A compact window cache requires sliding-window layers")
        window_spec = dataclasses.replace(spec, num_pages=window_cache_pages)
        return tuple(spec if _is_long_attention_layer(i, layers) else window_spec for i in range(layers))

    def initial_cache(
        self, spec: PageTableSpec, *, dtype: jnp.dtype, window_cache_pages: int | None = None
    ) -> StackedKvPageCache | ListCache[KvPageCache]:
        """Allocate paged KV state on a serving mesh with context parallelism disabled."""
        if window_cache_pages is not None:
            specs = self.layer_cache_specs(spec, window_cache_pages)
            return ListCache(tuple(self.initial_layer_cache(layer, dtype=dtype) for layer in specs))
        layer = Axis(_CACHE_LAYER_AXIS, len(self.transformer.blocks))
        pages = self.initial_layer_cache(spec, dtype=dtype).kv_pages
        stacked = pages.broadcast_axis(layer).rearrange((layer, ...))
        # Interleaved K/V heads stay adjacent within each head shard.
        layout = self.config.cache_layout(self._kv_axis, stacked=True)
        stacked = hax.named(reshard(stacked.array, layout), stacked.axes)
        cache = StackedKvPageCache(stacked)
        return _split_layer_cache(cache, self._kv_axis) if self._decode_mode is _DecodeMode.SPLIT_CACHE else cache

    @named_call
    def decode(
        self,
        input_ids: NamedArray,
        kv_cache: StackedKvPageCache | ListCache[KvPageCache],
        batch_info: PageBatchInfo,
        pos_ids: NamedArray,
        *,
        logit_positions: NamedArray | None = None,
        window_batch: PageBatchInfo | None = None,
    ) -> tuple[NamedArray, StackedKvPageCache | ListCache[KvPageCache]]:
        """Update paged KV state and return logits for the requested input rows.

        When supplied, logit_positions indexes the flat input array. Its axes
        replace the input position axis in the returned logits.
        """
        with self.config.matmul_precision():
            hidden, updated_cache = self._decode_hidden(
                input_ids, kv_cache, batch_info, pos_ids, window_batch=window_batch
            )
        hidden = self.transformer.final_gated_norm(self.transformer.final_norm(hidden))
        if logit_positions is not None:
            rows = hidden[:, 0].at[logit_positions.array].get(out_sharding=P())
            logits = self.config.project_vocabulary(rows, self.transformer.output_proj, P())
            return hax.named(logits, (*logit_positions.axes, self.Vocab)), updated_cache

        logits = self.config.project_vocabulary(hidden, self.transformer.output_proj, _activation_spec("model"))
        return hax.named(logits[:, 0], (*input_ids.axes, self.Vocab)), updated_cache

    def _decode_hidden(
        self,
        input_ids: NamedArray,
        kv_cache: StackedKvPageCache | ListCache[KvPageCache],
        batch_info: PageBatchInfo,
        pos_ids: NamedArray,
        *,
        window_batch: PageBatchInfo | None = None,
    ) -> tuple[jax.Array, StackedKvPageCache | ListCache[KvPageCache]]:
        if input_ids.ndim != 1 or pos_ids.axes != input_ids.axes:
            raise ValueError("Snowball decode requires matching flat token and position arrays")
        num_layers = len(self.transformer.blocks)
        cache_layers = (
            len(kv_cache) if isinstance(kv_cache, ListCache) else kv_cache.kv_pages.axis_size(_CACHE_LAYER_AXIS)
        )
        if cache_layers != num_layers:
            raise ValueError("Snowball decode requires one KV cache per transformer layer")
        tokens = reshard(input_ids.array[:, None], P(_BATCH_AXES, None))
        hidden = self.transformer.token_embed.at[tokens].get(out_sharding=_activation_spec())
        hidden = self.transformer.embed_gated_norm(self.transformer.embed_norm(hidden))
        token_valid = jnp.arange(tokens.shape[0]) < batch_info.num_new_tokens

        def decode_layer(block, hidden, cache, use_long):
            layer_batch = window_batch if window_batch is not None and not use_long else batch_info
            return block.decode(
                hidden,
                cache,
                layer_batch,
                pos_ids.array,
                use_long,
                token_valid,
                implementation=self._paged_attention,
                kv_axis=self._kv_axis,
            )

        unroll = self._decode_mode is not _DecodeMode.SCAN and batch_info.is_decode
        # Full and window layers have different page counts, so they cannot be stacked for prefill.
        if isinstance(kv_cache, ListCache) and (unroll or window_batch is not None):
            layers = []
            for layer_index, (block, cache) in enumerate(zip(self.transformer.blocks, kv_cache, strict=True)):
                use_long = _is_long_attention_layer(layer_index, num_layers)
                hidden, cache = decode_layer(block, hidden, cache, use_long)
                layers.append(cache)
            return hidden, ListCache(tuple(layers))

        stacked_cache = _stack_layer_cache(kv_cache, self._kv_axis) if isinstance(kv_cache, ListCache) else kv_cache
        cache_axes = stacked_cache.kv_pages.axes[1:]

        def layer_step(carry, layer_data):
            x, pages = carry
            layer, block, use_long = layer_data
            layer_pages = jax.lax.dynamic_index_in_dim(pages, layer, keepdims=False)
            cache = KvPageCache(hax.named(layer_pages, cache_axes))
            x, cache = decode_layer(block, x, cache, use_long)
            pages = jax.lax.dynamic_update_index_in_dim(pages, cache.kv_pages.array, layer, axis=0)
            return (x, pages), None

        initial = (hidden, stacked_cache.kv_pages.array)
        if unroll:
            state = initial
            for layer_index, block in enumerate(self.transformer.blocks):
                use_long = _is_long_attention_layer(layer_index, num_layers)
                state, _ = layer_step(state, (layer_index, block, use_long))
            hidden, cache_pages = state
        else:
            stacked = jax.tree_util.tree_map(lambda *layers: jnp.stack(layers), *self.transformer.blocks)
            layer_data = (jnp.arange(num_layers), stacked, long_attention_layer_mask(num_layers))
            (hidden, cache_pages), _ = jax.lax.scan(layer_step, initial, layer_data)
        updated_cache = StackedKvPageCache(hax.named(cache_pages, stacked_cache.kv_pages.axes))
        return hidden, (
            _split_layer_cache(updated_cache, self._kv_axis) if isinstance(kv_cache, ListCache) else updated_cache
        )

    # --- state dict (bidirectional HF serialization) ---
    def to_state_dict(self, prefix: Optional[str] = None) -> StateDict:
        return snowball_to_state_dict(self.transformer, prefix=prefix)

    def from_state_dict(self, state_dict: StateDict, prefix: Optional[str] = None) -> "SnowballLMHeadModel":
        new_tf = snowball_from_state_dict(self.transformer, state_dict, prefix=prefix)
        return dataclasses.replace(self, transformer=new_tf)


def _split_layer_cache(cache: StackedKvPageCache, kv_axis: str) -> ListCache[KvPageCache]:
    pages = cache.kv_pages
    layer_sharding = P(None, None, kv_axis, None)
    return ListCache(
        tuple(
            KvPageCache(hax.named(reshard(layer, layer_sharding), pages.axes[1:]))
            for layer in jnp.unstack(pages.array, axis=0)
        )
    )


def _stack_layer_cache(caches: ListCache[KvPageCache], kv_axis: str) -> StackedKvPageCache:
    layer = Axis(_CACHE_LAYER_AXIS, len(caches))
    pages = hax.stack(layer, [cache.kv_pages for cache in caches])
    return StackedKvPageCache(hax.named(reshard(pages.array, P(None, None, None, kv_axis, None)), pages.axes))


def _resize_axis(arr: jax.Array, axis: int, new_size: int, std: float, key) -> jax.Array:
    old = arr.shape[axis]
    if new_size == old:
        return arr
    if new_size < old:
        return jax.lax.slice_in_dim(arr, 0, new_size, axis=axis)
    pad_shape = list(arr.shape)
    pad_shape[axis] = new_size - old
    if key is None:
        pad = jnp.zeros(pad_shape, dtype=arr.dtype)
    else:
        pad = (std * random.truncated_normal(key, -3, 3, tuple(pad_shape))).astype(arr.dtype)
    return jnp.concatenate([arr, pad], axis=axis)


# --- State-dict mapping (canonical HF keys; inverse of grugmoe_inference_state_dict) ------------


def _with_prefix(prefix: Optional[str], name: str) -> str:
    return name if prefix is None else f"{prefix}.{name}"


def _T(value: jax.Array) -> jax.Array:
    return jnp.swapaxes(value, -1, -2)


def snowball_embeddings_to_state_dict(model: SnowballTransformer, prefix: Optional[str] = None) -> StateDict:
    """Export the embeddings boundary using canonical HF keys."""
    tensors = {
        "model.embed_tokens.weight": model.token_embed,
        "model.embed_norm.weight": model.embed_norm.weight,
        "model.embed_gated_norm.down_proj.weight": _T(model.embed_gated_norm.w_down),
        "model.embed_gated_norm.up_proj.weight": _T(model.embed_gated_norm.w_up),
    }
    return {_with_prefix(prefix, name): value for name, value in tensors.items()}


def snowball_final_to_state_dict(model: SnowballTransformer, prefix: Optional[str] = None) -> StateDict:
    """Export the final boundary using canonical HF keys."""
    tensors = {
        "model.norm.weight": model.final_norm.weight,
        "model.final_gated_norm.down_proj.weight": _T(model.final_gated_norm.w_down),
        "model.final_gated_norm.up_proj.weight": _T(model.final_gated_norm.w_up),
        "lm_head.weight": _T(model.output_proj),
    }
    return {_with_prefix(prefix, name): value for name, value in tensors.items()}


def snowball_block_to_state_dict(block: SnowballBlock, layer_index: int, prefix: Optional[str] = None) -> StateDict:
    """Export one layer under its global HF layer index."""
    gate, up = block.mlp.expert_mlp.split_gate_up()
    p = f"model.layers.{layer_index}"
    tensors = {
        f"{p}.input_layernorm.weight": block.rms_attn.weight,
        f"{p}.attn_gated_norm.down_proj.weight": _T(block.attn_gated_norm.w_down),
        f"{p}.attn_gated_norm.up_proj.weight": _T(block.attn_gated_norm.w_up),
        f"{p}.self_attn.q_proj.weight": _T(block.attn.w_q),
        f"{p}.self_attn.k_proj.weight": _T(block.attn.w_k),
        f"{p}.self_attn.v_proj.weight": _T(block.attn.w_v),
        f"{p}.self_attn.o_proj.weight": _T(block.attn.w_o),
        f"{p}.self_attn.attn_gate.weight": _T(block.attn.attn_gate),
        f"{p}.post_attention_layernorm.weight": block.rms_mlp.weight,
        f"{p}.mlp_gated_norm.down_proj.weight": _T(block.mlp_gated_norm.w_down),
        f"{p}.mlp_gated_norm.up_proj.weight": _T(block.mlp_gated_norm.w_up),
        f"{p}.mlp.router.weight": _T(block.mlp.router),
        f"{p}.mlp.router.bias": block.mlp.router_bias,
        f"{p}.mlp.experts.gate_proj.weight": _T(gate),
        f"{p}.mlp.experts.up_proj.weight": _T(up),
        f"{p}.mlp.experts.down_proj.weight": _T(block.mlp.expert_mlp.w_down),
        f"{p}.shared_expert.gate_proj.weight": _T(block.shared.w_gate),
        f"{p}.shared_expert.up_proj.weight": _T(block.shared.w_up),
        f"{p}.shared_expert.down_proj.weight": _T(block.shared.w_down),
    }
    return {_with_prefix(prefix, name): value for name, value in tensors.items()}


def _get(state_dict: StateDict, prefix: Optional[str], name: str) -> jax.Array:
    return jnp.asarray(state_dict[_with_prefix(prefix, name)])


def snowball_embeddings_from_state_dict(
    template: SnowballTransformer, state_dict: StateDict, prefix: Optional[str] = None
) -> SnowballTransformer:
    """Load canonical HF embeddings weights into the current mesh."""
    g = lambda name: _get(state_dict, prefix, name)  # noqa: E731
    m = template
    m = eqx.tree_at(lambda t: t.token_embed, m, _reshard(g("model.embed_tokens.weight"), Pembed_vocab))
    m = eqx.tree_at(lambda t: t.embed_norm.weight, m, g("model.embed_norm.weight"))
    m = eqx.tree_at(
        lambda t: t.embed_gated_norm.w_down, m, _reshard_replicated(_T(g("model.embed_gated_norm.down_proj.weight")))
    )
    m = eqx.tree_at(
        lambda t: t.embed_gated_norm.w_up, m, _reshard_replicated(_T(g("model.embed_gated_norm.up_proj.weight")))
    )
    return m


def snowball_final_from_state_dict(
    template: SnowballTransformer, state_dict: StateDict, prefix: Optional[str] = None
) -> SnowballTransformer:
    """Load canonical HF final weights into the current mesh."""
    g = lambda name: _get(state_dict, prefix, name)  # noqa: E731
    m = template
    m = eqx.tree_at(lambda t: t.final_norm.weight, m, g("model.norm.weight"))
    m = eqx.tree_at(
        lambda t: t.final_gated_norm.w_down, m, _reshard_replicated(_T(g("model.final_gated_norm.down_proj.weight")))
    )
    m = eqx.tree_at(
        lambda t: t.final_gated_norm.w_up, m, _reshard_replicated(_T(g("model.final_gated_norm.up_proj.weight")))
    )
    m = eqx.tree_at(lambda t: t.output_proj, m, _reshard(_T(g("lm_head.weight")), Plm_head))

    return m


def _expert_import_spec(weight: jax.Array | jax.ShapeDtypeStruct, fallback: P) -> P:
    # HF loading can supply a shape-only template with optional concrete placement.
    if isinstance(weight, jax.ShapeDtypeStruct):
        return weight.sharding.spec if isinstance(weight.sharding, NamedSharding) else fallback
    spec = partition_spec_of(weight)
    return fallback if spec is None else spec


def snowball_block_from_state_dict(
    template: SnowballBlock, state_dict: StateDict, layer_index: int, prefix: Optional[str] = None
) -> SnowballBlock:
    """Load canonical HF block weights into the current mesh."""
    g = lambda name: _get(state_dict, prefix, name)  # noqa: E731
    m = template
    p = f"model.layers.{layer_index}"
    m = eqx.tree_at(lambda t: t.rms_attn.weight, m, g(f"{p}.input_layernorm.weight"))
    m = eqx.tree_at(
        lambda t: t.attn_gated_norm.w_down,
        m,
        _reshard_replicated(_T(g(f"{p}.attn_gated_norm.down_proj.weight"))),
    )
    m = eqx.tree_at(
        lambda t: t.attn_gated_norm.w_up,
        m,
        _reshard_replicated(_T(g(f"{p}.attn_gated_norm.up_proj.weight"))),
    )
    m = eqx.tree_at(lambda t: t.attn.w_q, m, _reshard(_T(g(f"{p}.self_attn.q_proj.weight")), P(_FSDP_AXES, "model")))
    m = eqx.tree_at(lambda t: t.attn.w_k, m, _reshard(_T(g(f"{p}.self_attn.k_proj.weight")), P(_FSDP_AXES, "model")))
    m = eqx.tree_at(lambda t: t.attn.w_v, m, _reshard(_T(g(f"{p}.self_attn.v_proj.weight")), P(_FSDP_AXES, "model")))
    m = eqx.tree_at(lambda t: t.attn.w_o, m, _reshard(_T(g(f"{p}.self_attn.o_proj.weight")), P("model", _FSDP_AXES)))
    m = eqx.tree_at(lambda t: t.attn.attn_gate, m, _reshard_replicated(_T(g(f"{p}.self_attn.attn_gate.weight"))))
    m = eqx.tree_at(lambda t: t.rms_mlp.weight, m, g(f"{p}.post_attention_layernorm.weight"))
    m = eqx.tree_at(
        lambda t: t.mlp_gated_norm.w_down,
        m,
        _reshard_replicated(_T(g(f"{p}.mlp_gated_norm.down_proj.weight"))),
    )
    m = eqx.tree_at(
        lambda t: t.mlp_gated_norm.w_up,
        m,
        _reshard_replicated(_T(g(f"{p}.mlp_gated_norm.up_proj.weight"))),
    )
    m = eqx.tree_at(lambda t: t.mlp.router, m, _reshard_replicated(_T(g(f"{p}.mlp.router.weight"))))
    m = eqx.tree_at(lambda t: t.mlp.router_bias, m, g(f"{p}.mlp.router.bias"))
    experts = template.mlp.expert_mlp
    # In a packed template both projections share the gate matrix's placement.
    up_template = experts.w_gate if experts.w_up is None else experts.w_up
    loaded = dataclasses.replace(
        experts,
        w_gate=_reshard(
            _T(g(f"{p}.mlp.experts.gate_proj.weight")),
            _expert_import_spec(experts.w_gate, _EXPERT_GATE_UP_SPEC),
        ),
        w_up=_reshard(
            _T(g(f"{p}.mlp.experts.up_proj.weight")),
            _expert_import_spec(up_template, _EXPERT_GATE_UP_SPEC),
        ),
        w_down=_reshard(
            _T(g(f"{p}.mlp.experts.down_proj.weight")),
            _expert_import_spec(experts.w_down, _EXPERT_DOWN_SPEC),
        ),
    )
    if experts.w_up is None:
        loaded = loaded.with_packed_gate_up()
    m = eqx.tree_at(lambda t: t.mlp.expert_mlp, m, loaded)
    m = eqx.tree_at(
        lambda t: t.shared.w_gate,
        m,
        _reshard(_T(g(f"{p}.shared_expert.gate_proj.weight")), P(_FSDP_AXES, "model")),
    )
    m = eqx.tree_at(
        lambda t: t.shared.w_up,
        m,
        _reshard(_T(g(f"{p}.shared_expert.up_proj.weight")), P(_FSDP_AXES, "model")),
    )
    m = eqx.tree_at(
        lambda t: t.shared.w_down,
        m,
        _reshard(_T(g(f"{p}.shared_expert.down_proj.weight")), P("model", _FSDP_AXES)),
    )
    return m


def snowball_to_state_dict(model: SnowballTransformer, prefix: Optional[str] = None) -> StateDict:
    tensors = snowball_embeddings_to_state_dict(model, prefix)
    tensors.update(snowball_final_to_state_dict(model, prefix))
    for index, block in enumerate(model.blocks):
        tensors.update(snowball_block_to_state_dict(block, index, prefix))
    return tensors


def snowball_from_state_dict(
    template: SnowballTransformer, state_dict: StateDict, prefix: Optional[str] = None
) -> SnowballTransformer:
    """Load HF weights with their Grug partition specs rather than replicating raw leaves."""
    model = snowball_embeddings_from_state_dict(template, state_dict, prefix)
    model = snowball_final_from_state_dict(model, state_dict, prefix)
    blocks = tuple(
        snowball_block_from_state_dict(block, state_dict, index, prefix) for index, block in enumerate(model.blocks)
    )
    return eqx.tree_at(lambda model: model.blocks, model, blocks)


_EXPERT_GATE_UP_SPEC = P("expert", _FSDP_AXES, "model")
_EXPERT_DOWN_SPEC = P("expert", "model", _FSDP_AXES)


def _reshard_replicated(arr: jax.Array) -> jax.Array:
    return _reshard(arr, P(None, None))


def _reshard(arr: jax.Array, spec: P) -> jax.Array:
    sharding = _current_sharding(spec)
    return arr if sharding is None else reshard(arr, sharding)


# Register the HF config so ``AutoConfig.from_pretrained`` resolves ``grug_moe`` without remote code.
AutoConfig.register(GRUG_MOE_MODEL_TYPE, GrugMoeHfConfig, exist_ok=True)


__all__ = [
    "GRUG_MOE_ARCHITECTURE",
    "GRUG_MOE_MODEL_TYPE",
    "GrugMoeHfConfig",
    "SnowballConfig",
    "SnowballLMHeadModel",
    "snowball_from_state_dict",
    "snowball_to_state_dict",
]
