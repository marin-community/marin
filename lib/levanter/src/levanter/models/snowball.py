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
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple, Optional, Type, TypeAlias, cast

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
from haliax.jax_utils import named_call
from haliax.state_dict import ModuleWithStateDictSerialization, StateDict

from levanter.compat.hf_checkpoints import HFCheckpointConverter, HFCompatConfig
from levanter.grug._moe.common import MoeDispatchCounts, _TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS
from levanter.grug._moe.selected_gpu import replicated_decode_matvec
from levanter.grug.attention import (
    FUSED_KV_APPEND_MAX_TOKENS,
    FUSED_KV_PREFILL_MAX_TOKENS,
    AttentionMask,
    GrugAttentionImplementation,
    PagedAttentionImplementation,
    RotaryConfig,
    align_kv_heads,
    apply_rotary_embedding,
    attention,
    ragged_paged_attention,
    ragged_paged_attention_append,
    token_validity_from_attention_mask,
)
from levanter.grug.attention._token_local import token_local_paged_decode, token_local_paged_prefill
from levanter.grug.attention.fixed_schedule import (
    FixedScheduleSpec,
    fixed_schedule_attention,
    materialize_contiguous_kv,
)
from levanter.grug.grug_moe import (
    MoEExpertMlpPspecs,
    MoeImplementation,
    MoEExpertMlp,
    PreparedMoERouteCapture,
    MoERouteCapture,
    prepare_moe_route_capture,
    validate_prepared_moe_route_capture,
)
from levanter.grug.sharding import (
    Pembed_vocab,
    Plm_head,
    _current_mesh,
    _mesh_axis_size,
    _reshard_for_init,
    unshard,
)
from levanter.inference.page_table import PageBatchInfo, PageTableSpec
from levanter.kernels.pallas.fixed_schedule_linear import fixed_schedule_linear
from levanter.kernels.pallas.rms_norm import Implementation as BatchInvariantRmsNormImplementation
from levanter.kernels.pallas.rms_norm import batch_invariant_rms_norm
from levanter.kernels.pallas.rms_norm.reference import MAX_FLATTENED_ROWS
from levanter.kernels.pallas.xsa import xsa_forward
from levanter.layers.attention import AttentionMask as LmHeadAttentionMask
from levanter.layers.kv_cache import KvPageCache, ListCache, StackedKvPageCache
from levanter.models.lm_model import LmConfig, LmExample, LmHeadModel, split_activations
from levanter.models.loss import next_token_loss
from levanter.utils.activation import ActivationFunctionEnum
from levanter.utils.logging import silence_transformer_nag

silence_transformer_nag()
from transformers import AutoConfig  # noqa: E402
from transformers import PretrainedConfig as HfConfig  # noqa: E402

# --- Pinned recipe constants (June 67B A2B production choices) ---------------------------------

GRUG_MOE_MODEL_TYPE = "grug_moe"
GRUG_MOE_ARCHITECTURE = "GrugMoeForCausalLM"
GRUG_MOE_ATTENTION_MODE = "production"
GRUG_MOE_ARTIFACT_SCHEMA_VERSION_KEY = "grugmoe_artifact_schema_version"
GRUG_MOE_ARTIFACT_SCHEMA_VERSION = 1
SnowballProjectionImplementation = Literal["native", "fixed_schedule"]
SnowballDecodeExpertImplementation = Literal["grouped", "separate", "split"]
SnowballKvAppendImplementation = Literal["separate", "fused"]
EXPERT_LOCAL_KV_SHARDING: Literal["expert_local"] = "expert_local"
SnowballDecodeCache = StackedKvPageCache | ListCache[KvPageCache]
SnowballGatedNormImplementation = Literal["native", "fixed_schedule"]
SnowballRMSNormImplementation: TypeAlias = Literal["native"] | BatchInvariantRmsNormImplementation
SnowballQKRMSNormImplementation: TypeAlias = Literal["native"] | BatchInvariantRmsNormImplementation
SnowballSharedAttentionImplementation: TypeAlias = Literal["native", "fixed_schedule"]

_FIXED_SCHEDULE_BLOCK_SIZE = 128


class SnowballRouteCaptureBatch(NamedTuple):
    """Public route captures bound to the exact packed token layout they came from."""

    route_captures: tuple[PreparedMoERouteCapture, ...]
    token_ids: jax.Array
    segment_ids: tuple[jax.Array, jax.Array] | None
    position_ids: jax.Array | None = None

    def assert_binding(
        self,
        tokens: jax.Array,
        segments: tuple[jax.Array, jax.Array] | None,
        positions: jax.Array | None,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None, jax.Array | None]:
        """Reject changes to the scoring coordinates, including under JIT."""

        def check(actual: jax.Array, captured: jax.Array, name: str) -> jax.Array:
            message = f"route captures are bound to different {name}"
            if actual.shape != captured.shape:
                raise ValueError(message)
            if isinstance(actual, jax.core.Tracer) or isinstance(captured, jax.core.Tracer):
                return eqx.error_if(actual, jnp.any(actual != captured), message)
            if not np.array_equal(actual, captured):
                raise ValueError(message)
            return actual

        tokens = check(tokens, self.token_ids, "token IDs or packed order")
        if (segments is None) != (self.segment_ids is None):
            raise ValueError("route captures are bound to different packed segment IDs")
        if segments is not None:
            assert self.segment_ids is not None
            segments = (
                check(segments[0], self.segment_ids[0], "packed segment IDs"),
                check(segments[1], self.segment_ids[1], "packed segment IDs"),
            )
        if (positions is None) != (self.position_ids is None):
            raise ValueError("route captures are bound to different position IDs")
        if positions is not None:
            assert self.position_ids is not None
            positions = check(positions, self.position_ids, "position IDs")
        return tokens, segments, positions


class SnowballDecodeRouteCaptureBatch(NamedTuple):
    """Routes captured from one cached decode batch, with its serving layout."""

    route_captures: tuple[PreparedMoERouteCapture, ...]
    token_ids: jax.Array
    position_ids: jax.Array
    token_valid: jax.Array
    batch_info: PageBatchInfo

    def as_teacher_forced(
        self,
        input_ids: hax.NamedArray,
        position_ids: jax.Array,
        token_valid: jax.Array,
        *,
        segment_ids: tuple[jax.Array, jax.Array] | None = None,
        batch_info: PageBatchInfo,
    ) -> SnowballRouteCaptureBatch:
        """Bind these routes to an identical contiguous teacher-forced layout."""
        if segment_ids is not None:
            raise ValueError("decode route captures do not contain a serving segment binding")
        _validate_page_batch_identity(self.batch_info, batch_info)
        actual_tokens = np.asarray(input_ids.array).reshape(-1)
        actual_positions = np.asarray(position_ids).reshape(-1)
        actual_valid = np.asarray(token_valid).reshape(-1)
        if not np.array_equal(np.asarray(self.token_ids).reshape(-1), actual_tokens):
            raise ValueError("decode route captures are bound to different token IDs or packed order")
        if not np.array_equal(np.asarray(self.position_ids).reshape(-1), actual_positions):
            raise ValueError("decode route captures are bound to different position IDs")
        if not np.array_equal(np.asarray(self.token_valid).reshape(-1), actual_valid):
            raise ValueError("decode route captures are bound to different token validity")
        if not np.array_equal(actual_positions, np.arange(actual_positions.size, dtype=actual_positions.dtype)):
            raise ValueError("decode route captures require contiguous teacher-forced positions")
        return SnowballRouteCaptureBatch(self.route_captures, input_ids.array, None)

    @staticmethod
    def concatenate(*captures: "SnowballDecodeRouteCaptureBatch") -> "SnowballDecodeRouteCaptureBatch":
        """Join one sequence's valid prefill and continuation captures in serving order."""
        if len(captures) < 2:
            raise ValueError("concatenate requires a prefill and at least one continuation capture")
        first = captures[0]
        if int(np.asarray(first.batch_info.num_seqs)) != 1:
            raise ValueError("route capture concatenation supports exactly one serving sequence")
        rows = []
        previous_info = None
        previous_seq_len = 0
        for capture in captures:
            valid_rows, valid_count = _validate_decode_capture_metadata(capture, previous_info)
            if (
                previous_info is not None
                and int(np.asarray(capture.batch_info.seq_lens.array)[0]) != previous_seq_len + valid_count
            ):
                raise ValueError("decode route captures must advance sequence length by valid token count")
            rows.append(valid_rows)
            previous_info = capture.batch_info
            previous_seq_len = int(np.asarray(capture.batch_info.seq_lens.array)[0])

        token_ids = jnp.concatenate([capture.token_ids.reshape(-1)[row] for capture, row in zip(captures, rows)])
        position_ids = jnp.concatenate([capture.position_ids.reshape(-1)[row] for capture, row in zip(captures, rows)])
        token_valid = jnp.ones((token_ids.shape[0],), dtype=jnp.bool_)
        if not np.array_equal(np.asarray(position_ids), np.arange(token_ids.shape[0], dtype=np.int32)):
            raise ValueError("route capture calls must have contiguous absolute positions")
        routes = tuple(
            PreparedMoERouteCapture(
                selected_experts=jnp.concatenate(
                    [
                        jnp.asarray(np.asarray(capture.route_captures[layer].selected_experts)[row])
                        for capture, row in zip(captures, rows)
                    ]
                ),
                token_valid=token_valid,
                qb_alpha=jnp.concatenate(
                    [
                        jnp.asarray(np.asarray(capture.route_captures[layer].qb_alpha)[row])
                        for capture, row in zip(captures, rows)
                    ]
                ),
            )
            for layer in range(len(first.route_captures))
        )
        return SnowballDecodeRouteCaptureBatch(routes, token_ids, position_ids, token_valid, captures[-1].batch_info)


def _validate_page_batch_identity(expected: PageBatchInfo, actual: PageBatchInfo) -> None:
    """Reject a decode capture paired with a different serving layout."""
    if expected.page_size != actual.page_size:
        raise ValueError("decode route captures are bound to a different page size")
    for field, expected_array, actual_array in (
        ("slot_ids", expected.slot_ids.array, actual.slot_ids.array),
        ("page_indices", expected.page_indices.array, actual.page_indices.array),
        ("seq_lens", expected.seq_lens.array, actual.seq_lens.array),
        ("cu_q_lens", expected.cu_q_lens.array, actual.cu_q_lens.array),
        ("new_token_dests", expected.new_token_dests.array, actual.new_token_dests.array),
        ("num_seqs", expected.num_seqs, actual.num_seqs),
    ):
        if not np.array_equal(np.asarray(expected_array), np.asarray(actual_array)):
            raise ValueError(f"decode route captures are bound to different {field}")


def _validate_page_batch_prefix_identity(expected: PageBatchInfo, actual: PageBatchInfo) -> None:
    """Validate the serving slot and already-materialized pages across decode calls."""
    if expected.page_size != actual.page_size:
        raise ValueError("decode route captures are bound to a different page size")
    if not np.array_equal(np.asarray(expected.slot_ids.array), np.asarray(actual.slot_ids.array)):
        raise ValueError("decode route captures are bound to different serving slots")
    expected_length = int(np.asarray(expected.seq_lens.array)[0])
    page_count = (expected_length + expected.page_size - 1) // expected.page_size
    expected_pages = np.asarray(expected.page_indices.array)[0, :page_count]
    actual_pages = np.asarray(actual.page_indices.array)[0, :page_count]
    if not np.array_equal(expected_pages, actual_pages):
        raise ValueError("decode route captures are bound to different prefix pages")
    if int(np.asarray(actual.seq_lens.array)[0]) < expected_length:
        raise ValueError("decode route captures must advance sequence length")


def _validate_decode_capture_metadata(
    capture: SnowballDecodeRouteCaptureBatch, previous: PageBatchInfo | None
) -> tuple[np.ndarray, int]:
    """Validate one single-sequence decode call before its rows enter replay order."""
    info = capture.batch_info
    if int(np.asarray(info.num_seqs)) != 1:
        raise ValueError("route capture concatenation supports exactly one serving sequence")
    token_ids = np.asarray(capture.token_ids).reshape(-1)
    positions = np.asarray(capture.position_ids).reshape(-1)
    valid = np.asarray(capture.token_valid).reshape(-1)
    destinations = np.asarray(info.new_token_dests.array).reshape(-1)
    if len(token_ids) != len(positions) or len(token_ids) != len(valid) or len(token_ids) != len(destinations):
        raise ValueError("decode route capture arrays must share the serving token length")
    rows = np.flatnonzero(valid)
    valid_count = len(rows)
    cu_q_lens = np.asarray(info.cu_q_lens.array).reshape(-1)
    if cu_q_lens.shape != (2,) or int(cu_q_lens[0]) != 0 or int(cu_q_lens[1]) != valid_count:
        raise ValueError("decode route capture cu_q_lens does not match valid token count")
    seq_len = int(np.asarray(info.seq_lens.array)[0])
    start = seq_len - valid_count
    if start < 0 or not np.array_equal(positions[rows], np.arange(start, seq_len, dtype=positions.dtype)):
        raise ValueError("decode route capture positions do not match the serving prefix")
    page_indices = np.asarray(info.page_indices.array)[0]
    page_count = (seq_len + info.page_size - 1) // info.page_size
    if page_indices.shape[0] < page_count or np.any(page_indices[:page_count] < 0):
        raise ValueError("decode route capture page table is missing a required page")
    expected_destinations = np.full_like(destinations, -1)
    expected_destinations[rows] = (
        page_indices[positions[rows] // info.page_size] * info.page_size + positions[rows] % info.page_size
    )
    if not np.array_equal(destinations, expected_destinations):
        raise ValueError("decode route capture destinations do not match the page table")
    if np.any(valid == 0) and np.any(destinations[valid == 0] >= 0):
        raise ValueError("padded decode route rows must have invalid destinations")
    if previous is not None:
        _validate_page_batch_prefix_identity(previous, info)
    for route in capture.route_captures:
        if not np.array_equal(np.asarray(route.token_valid).reshape(-1), valid):
            raise ValueError("per-layer route validity does not match serving validity")
    return rows, valid_count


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
# June recipe: every _LONG_ATTENTION_INTERVAL-th layer and the last layer run full-causal attention.
_LONG_ATTENTION_INTERVAL = 4
_ROUTING_RENORM_SUM = 2.5
_QK_RMS_NORM_EPS = 1e-6  # q/k rms_norm uses the function default 1e-6, NOT layer_norm_eps
# June 67B qk_mult (YaRN mscale 1.3*(0.1*ln(65536/8192)+1)); used as the field default and the
# from_hf_config fallback so the two never drift. Real grug_moe exports always carry qk_mult.
_DEFAULT_QK_MULT = 1.5703274004183786
_BATCH_AXES: tuple[str, ...] = ("replica_dcn", "data", "expert")
_FSDP_AXES: tuple[str, ...] = ("data", "context")


def is_long_attention_layer(layer: int, num_layers: int) -> bool:
    """Return whether the indexed Snowball layer attends to its entire context."""
    return (layer + 1) % _LONG_ATTENTION_INTERVAL == 0 or layer == num_layers - 1


def _context_axis() -> str | None:
    mesh = _current_mesh()
    return "context" if mesh is not None and not mesh.empty and _mesh_axis_size(mesh, "context") > 1 else None


def _activation_spec(*tail: Any) -> P:
    return P(_BATCH_AXES, _context_axis(), *tail)


def _token_spec() -> P:
    context = _context_axis()
    return P((*_BATCH_AXES, context) if context is not None else _BATCH_AXES)


def _reshard_sequence(x: jax.Array, axis: str | None) -> jax.Array:
    sharding = jax.typeof(x).sharding if isinstance(x, core.Tracer) else x.sharding
    if not isinstance(sharding, NamedSharding):
        return x
    spec = sharding.spec
    return reshard(x, P(spec[0], axis, *spec[2:]))


def _hf_attr(config: HfConfig, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if hasattr(config, name):
            return getattr(config, name)
    return default


class GrugMoeHfConfig(HfConfig):
    """HF config class for the ``grug_moe`` model type (registered with ``AutoConfig``)."""

    model_type = GRUG_MOE_MODEL_TYPE


def _init_weight(key: PRNGKeyArray, shape: tuple[int, ...], std: float) -> Float[Array, "..."]:
    return std * random.truncated_normal(key, -3, 3, shape)


def rms_norm(x: jax.Array, eps: float = _QK_RMS_NORM_EPS) -> jax.Array:
    """Non-parametric RMS norm over the last dimension (used on Q/K, eps=1e-6)."""
    variance = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
    return (x * jax.lax.rsqrt(variance + eps)).astype(x.dtype)


def _bounded_rms_norm(
    x: jax.Array,
    weight: jax.Array,
    eps: float,
    implementation: BatchInvariantRmsNormImplementation,
) -> jax.Array:
    """Apply the bounded RMS primitive to flattened row chunks without changing their layout."""
    if x.size // x.shape[-1] <= MAX_FLATTENED_ROWS:
        return _match_activation_layout(batch_invariant_rms_norm(x, weight, eps, implementation), x)

    flat_x = x.reshape((-1, x.shape[-1]))
    sharding = jax.typeof(flat_x).sharding if isinstance(flat_x, core.Tracer) else flat_x.sharding
    output_sharding = sharding.spec if isinstance(sharding, NamedSharding) else None
    chunks: list[jax.Array] = []
    for start in range(0, flat_x.shape[0], MAX_FLATTENED_ROWS):
        end = start + MAX_FLATTENED_ROWS
        if output_sharding is None:
            chunk = flat_x[start:end]
        else:
            chunk = flat_x.at[start:end].get(out_sharding=output_sharding)
        chunks.append(batch_invariant_rms_norm(chunk, weight, eps, implementation))
    return _match_activation_layout(jnp.concatenate(chunks, axis=0).reshape(x.shape), x)


def _qk_rms_norm(
    x: jax.Array,
    implementation: SnowballQKRMSNormImplementation,
) -> jax.Array:
    if implementation == "native":
        return rms_norm(x)

    original_x = x
    normalized_x = _normalize_qk_rms_layout(x)
    sharding = (
        jax.typeof(normalized_x).sharding if isinstance(normalized_x, jax.core.Tracer) else normalized_x.sharding
    )
    if implementation == "reference" and isinstance(sharding, NamedSharding) and not sharding.mesh.empty:
        output = jax.shard_map(
            lambda local_x: _qk_rms_norm_local(local_x, implementation),
            mesh=sharding.mesh,
            in_specs=sharding.spec,
            out_specs=sharding.spec,
            check_vma=False,
        )(normalized_x)
    else:
        output = _qk_rms_norm_local(normalized_x, implementation)
    return _match_activation_layout(output, original_x)


def _qk_rms_norm_local(
    x: jax.Array,
    implementation: SnowballQKRMSNormImplementation,
) -> jax.Array:
    hidden = x.shape[-1]
    weight = jnp.ones((hidden,), dtype=jnp.float32)
    output = _bounded_rms_norm(x.reshape((-1, hidden)), weight, _QK_RMS_NORM_EPS, implementation)
    return _match_activation_layout(output.reshape(x.shape), x)


# --- Config ------------------------------------------------------------------------------------


@LmConfig.register_subclass("snowball")
@dataclass(frozen=True)
class SnowballConfig(HFCompatConfig):
    """Pinned snapshot of the June 67B A2B GrugMoE architecture.

    Only shape/size knobs are configurable; the architectural switches (QB-routed MoE, GatedNorm,
    XSA, half-RoPE on short layers, NoPE + full-causal on long layers, PKO disabled) are pinned to
    the June recipe. All fields are defaulted so the config is no-arg constructible, which the HF
    discovery path (``HFCheckpointConverter.from_hf``) requires.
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
    attention_implementation: Optional[GrugAttentionImplementation] = None
    inference_attention_implementation: PagedAttentionImplementation | None = None
    inference_decode_implementation: Literal["scan", "unrolled", "unrolled_split_cache"] = "scan"
    inference_max_unrolled_prefill_tokens: int = 512
    inference_expert_implementation: SnowballDecodeExpertImplementation = "grouped"
    inference_kv_sharding: Literal["model", "expert", "expert_local"] = "model"
    inference_decode_token_layout: Literal["packed", "replicated"] = "packed"
    inference_replicate_window_kv: bool = False
    inference_kv_append: SnowballKvAppendImplementation = "separate"
    # Runtime knob, not an architectural switch: selects the MoE dispatch backend (None -> "ring").
    # The June H100 golden was produced with "sonic"; match it for exact-tolerance parity there.
    moe_implementation: Optional[MoeImplementation] = None
    router_dot_fp32: bool = False
    """Upcast compute-view router operands before the dot; does not change storage or HF metadata."""
    moe_capacity_factor: float = 1.0
    """Expert-parallel capacity: each expert shard keeps at most ``factor x assignments / shards`` routed
    assignments and silently drops the rest. At the expert-axis size it covers every assignment (dropless). A
    runtime knob like ``router_dot_fp32``: not exported in HF metadata."""
    fp32_activations: bool = False
    """Compute the SiLU and sigmoid activations in FP32 and cast to the input dtype once: GatedNorm, the attention
    head gate, the shared MLP and the routed experts. Off, they run in the compute dtype. A runtime knob like
    ``router_dot_fp32``: not exported in HF metadata."""

    head_gate_fp32: bool = False
    """Compute the attention gate in FP32, then round it once to the activation dtype."""
    xsa_fp32: bool = False
    """Compute the exclusive-self-attention projection in FP32, then round back to the activation dtype."""
    projection_implementation: SnowballProjectionImplementation = "native"
    # Runtime knob only; fixed-schedule gating is opt-in.
    gated_norm_implementation: SnowballGatedNormImplementation = "native"
    # Runtime knob only; it is intentionally omitted from the HF architectural config.
    rms_norm_implementation: SnowballRMSNormImplementation = "native"
    # Runtime knob only; selects the accepted shared arithmetic for non-parametric Q/K RMSNorm.
    qk_rms_norm_implementation: SnowballQKRMSNormImplementation = "native"
    # Runtime-only bounded forward selector; it is intentionally omitted from checkpoint config.
    shared_attention_implementation: SnowballSharedAttentionImplementation = "native"

    reference_checkpoint: Optional[str] = None
    tokenizer: Optional[str] = None

    def inference_kv_ranks(self) -> int:
        """Validate GPU-local KV and return the number of independent page pools."""
        if self.inference_kv_sharding != EXPERT_LOCAL_KV_SHARDING:
            return 1
        if self.inference_replicate_window_kv:
            raise ValueError("Token-local Snowball KV requires rank-local sliding-window pages")
        mesh = _current_mesh()
        ranks = _mesh_axis_size(mesh, "expert")
        if ranks < 2 or any(_mesh_axis_size(mesh, axis) != 1 for axis in ("replica_dcn", "data", "model", "context")):
            raise ValueError("Token-local Snowball KV requires an expert mesh with a single token shard per rank")
        if (
            self.inference_attention_implementation != "gpu"
            or self.inference_decode_implementation != "unrolled_split_cache"
            or self.inference_kv_append != "separate"
            or self.inference_decode_token_layout != "packed"
            or self.projection_implementation != "native"
            or self.shared_attention_implementation != "native"
        ):
            raise ValueError(
                "Token-local Snowball KV requires packed GPU decode with native projections and split caches"
            )
        return ranks

    def __post_init__(self) -> None:
        if self.projection_implementation not in ("native", "fixed_schedule"):
            raise ValueError(f"unknown Snowball projection implementation: {self.projection_implementation!r}")
        if self.gated_norm_implementation not in ("native", "fixed_schedule"):
            raise ValueError("unknown Snowball gated-norm implementation: " f"{self.gated_norm_implementation!r}")
        if self.rms_norm_implementation not in ("native", "reference", "pallas_tpu"):
            raise ValueError(f"unknown Snowball RMSNorm implementation: {self.rms_norm_implementation!r}")
        if self.qk_rms_norm_implementation not in ("native", "reference", "pallas_tpu"):
            raise ValueError(f"unknown Snowball Q/K RMSNorm implementation: {self.qk_rms_norm_implementation!r}")
        if self.shared_attention_implementation not in ("native", "fixed_schedule"):
            raise ValueError(
                "unknown Snowball shared attention implementation: " f"{self.shared_attention_implementation!r}"
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads for grouped-query attention")
        if self.num_experts_per_token > self.num_experts:
            raise ValueError("num_experts_per_token must be <= num_experts")
        if not self.moe_capacity_factor > 0:
            raise ValueError(f"moe_capacity_factor must be positive, got {self.moe_capacity_factor}")
        if self.inference_max_unrolled_prefill_tokens < 0:
            raise ValueError("inference_max_unrolled_prefill_tokens must be nonnegative")
        if self.shared_expert_intermediate_dim <= 0:
            raise ValueError("snowball requires an always-on shared expert (shared_expert_intermediate_dim > 0)")
        if self.fp32_activations and self.moe_implementation == "sonic_cute":
            raise ValueError("fp32_activations cannot use moe_implementation='sonic_cute': its kernel fuses BF16 SiLU")
        if self.moe_implementation in _TRANSPORT_CAPACITY_MOE_IMPLEMENTATIONS:
            raise ValueError(
                f"snowball cannot use moe_implementation={self.moe_implementation!r}: it requires "
                "pooled_transport_capacity_factor, which SnowballConfig does not set"
            )
        _ = self.inferred_head_dim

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
    def matches_hf_config(cls, hf_config: HfConfig) -> bool:
        return getattr(hf_config, GRUG_MOE_ARTIFACT_SCHEMA_VERSION_KEY, 1) == GRUG_MOE_ARTIFACT_SCHEMA_VERSION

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
    ) -> HFCheckpointConverter["SnowballConfig"]:  # type: ignore[type-var]
        ref = self.reference_checkpoint if ref_checkpoint is None else ref_checkpoint
        return HFCheckpointConverter(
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


class RMSNorm(eqx.Module):
    """Parametric RMS norm (eps = layer_norm_eps = 1e-5)."""

    weight: jax.Array
    eps: float = eqx.field(static=True)
    implementation: SnowballRMSNormImplementation = eqx.field(static=True)

    @staticmethod
    def init(dim: int, eps: float, implementation: SnowballRMSNormImplementation = "native") -> "RMSNorm":
        return RMSNorm(weight=jnp.ones((dim,), dtype=jnp.float32), eps=eps, implementation=implementation)

    @staticmethod
    def _validate_pallas_layout(x: jax.Array) -> None:
        """Reject context-sharded leading axes before the accepted kernel flattens them."""
        sharding = jax.typeof(x).sharding if isinstance(x, jax.core.Tracer) else x.sharding
        if not isinstance(sharding, NamedSharding):
            return
        spec = tuple(sharding.spec)
        if len(spec) < x.ndim:
            spec += (None,) * (x.ndim - len(spec))
        for entry in spec[1:-1]:
            axes = entry if isinstance(entry, tuple) else (() if entry is None else (entry,))
            if any(int(sharding.mesh.shape[axis]) > 1 for axis in axes):
                raise ValueError("Snowball pallas_tpu RMSNorm does not support partitioning a later leading axis")

    @named_call
    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        weight = unshard(self.weight)
        if self.implementation != "native":
            implementation = cast(BatchInvariantRmsNormImplementation, self.implementation)
            if implementation == "pallas_tpu":
                self._validate_pallas_layout(x)
            return _bounded_rms_norm(x, weight, self.eps, implementation)
        dtype = x.dtype
        x = x.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
        normed = x * jax.lax.rsqrt(variance + self.eps)
        return (normed * weight).astype(dtype)


def _normalize_qk_rms_layout(x: jax.Array) -> jax.Array:
    """Remove harmless size-one head annotations before flattening Q/K rows."""
    sharding = jax.typeof(x).sharding if isinstance(x, jax.core.Tracer) else x.sharding
    if not isinstance(sharding, NamedSharding):
        return x
    RMSNorm._validate_pallas_layout(x)
    spec = tuple(sharding.spec)
    if len(spec) < x.ndim:
        spec += (None,) * (x.ndim - len(spec))
    for entry in spec[1:]:
        axes = entry if isinstance(entry, tuple) else (() if entry is None else (entry,))
        if any(int(sharding.mesh.shape[axis]) > 1 for axis in axes):
            raise ValueError("Snowball Q/K RMSNorm supports only row-sharded, hidden-replicated layouts")
    return reshard(x, P(spec[0], *([None] * (x.ndim - 1))))


class GatedNorm(eqx.Module):
    """Learnable per-dimension gating (rank-128 low-rank gate on the RMS-normed input)."""

    w_down: jax.Array
    w_up: jax.Array
    implementation: SnowballGatedNormImplementation = eqx.field(static=True)
    fp32_activations: bool = eqx.field(static=True, default=False)

    @staticmethod
    def init(
        hidden_dim: int,
        initializer_std: float,
        *,
        key: PRNGKeyArray,
        implementation: SnowballGatedNormImplementation = "native",
        fp32_activations: bool = False,
    ) -> "GatedNorm":
        k_down, k_up = random.split(key)
        return GatedNorm(
            w_down=reshard(_init_weight(k_down, (hidden_dim, _GATED_NORM_RANK), initializer_std), P(None, None)),
            w_up=reshard(_init_weight(k_up, (_GATED_NORM_RANK, hidden_dim), initializer_std), P(None, None)),
            fp32_activations=fp32_activations,
            implementation=implementation,
        )

    @named_call
    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        silu, sigmoid = (silu_fp32, sigmoid_fp32) if self.fp32_activations else (jax.nn.silu, jax.nn.sigmoid)
        if self.implementation == "fixed_schedule":
            flat_x = x.reshape(-1, x.shape[-1])
            gate_hidden = fixed_schedule_linear(flat_x, self.w_down).reshape(*x.shape[:-1], _GATED_NORM_RANK)
        else:
            gate_hidden = jnp.einsum("...d,dr->...r", x, self.w_down)
        gate_hidden = silu(gate_hidden)
        if self.implementation == "fixed_schedule":
            gate_logits = fixed_schedule_linear(gate_hidden.reshape(-1, _GATED_NORM_RANK), self.w_up).reshape(*x.shape)
        else:
            gate_logits = jnp.einsum("...r,rd->...d", gate_hidden, self.w_up)
        gate = sigmoid(gate_logits)
        gate = _match_activation_layout(gate.astype(x.dtype), x)
        return x * gate


def _inference_kv_layout(cfg: SnowballConfig) -> tuple[str, int]:
    if cfg.inference_kv_sharding == "model":
        return "model", cfg.num_kv_heads
    mesh = _current_mesh()
    if _mesh_axis_size(mesh, "model") != 1 or cfg.shared_attention_implementation == "fixed_schedule":
        raise ValueError("Expert-sharded KV requires model_axis_size=1 and native paged attention")
    expert_size = _mesh_axis_size(mesh, "expert")
    padded_heads = (cfg.num_kv_heads + expert_size - 1) // expert_size * expert_size
    return "expert", padded_heads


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

    @staticmethod
    def init(cfg: SnowballConfig, *, key: PRNGKeyArray) -> "SnowballAttention":
        k_q, k_k, k_v, k_o = random.split(key, 4)
        d, n, m, h = cfg.hidden_dim, cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
        return SnowballAttention(
            w_q=_reshard_for_init(_init_weight(k_q, (d, n * h), cfg.initializer_std), P(_FSDP_AXES, "model")),
            w_k=_reshard_for_init(_init_weight(k_k, (d, m * h), cfg.initializer_std), P(_FSDP_AXES, "model")),
            w_v=_reshard_for_init(_init_weight(k_v, (d, m * h), cfg.initializer_std), P(_FSDP_AXES, "model")),
            w_o=_reshard_for_init(_init_weight(k_o, (n * h, d), cfg.initializer_std), P("model", _FSDP_AXES)),
            attn_gate=reshard(jnp.zeros((d, n)), P(None, None)),
            cfg=cfg,
        )

    @named_call
    def __call__(
        self,
        x: Float[Array, "B S D"],
        mask: AttentionMask,
        disable_rope: bool = False,
        position_ids: Int[Array, "B S"] | None = None,
    ) -> Float[Array, "B S D"]:
        q, k, v = self._project_qkv(x, disable_rope=disable_rope, position_ids=position_ids)
        context = _context_axis()
        local_v = v
        if context is not None:
            q = _reshard_sequence(q, context)
            k = _reshard_sequence(k, None)
            v = _reshard_sequence(v, None)
        implementation = self.cfg.attention_implementation
        if implementation is None and jax.default_backend() == "gpu":
            implementation = "gpu_fa4_cute"
        if self.cfg.shared_attention_implementation == "fixed_schedule":
            attn_out = _fixed_shared_attention(q, k, v, mask, cfg=self.cfg)
        else:
            attn_out = attention(q, k, v, mask, implementation=implementation)
        if context is not None:
            attn_out = _reshard_sequence(attn_out, context)
        return self._project_output(x, attn_out, local_v)

    def _project_qkv(
        self,
        x: jax.Array,
        *,
        disable_rope: bool,
        position_ids: jax.Array | None = None,
        replicated_token: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        head_dim = self.cfg.inferred_head_dim

        if self.cfg.projection_implementation == "fixed_schedule":
            project = lambda weight: _fixed_schedule_projection(x, weight)
        elif replicated_token:
            project = lambda weight: replicated_decode_matvec(x, weight)
        else:
            project = lambda weight: jnp.einsum("bsh,hd->bsd", x, weight)

        q = rearrange(project(self.w_q), "... (n d) -> ... n d", d=head_dim)
        k = rearrange(project(self.w_k), "... (m d) -> ... m d", d=head_dim)
        v = rearrange(project(self.w_v), "... (m d) -> ... m d", d=head_dim)

        q = _qk_rms_norm(q, self.cfg.qk_rms_norm_implementation)
        k = _qk_rms_norm(k, self.cfg.qk_rms_norm_implementation)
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
            q = jnp.concatenate([_partition_match(q_rot, q_tail), q_tail], axis=-1)
            k = jnp.concatenate([_partition_match(k_rot, k_tail), k_tail], axis=-1)
        return q * self.cfg.qk_mult, k, v

    def _project_output(
        self, x: jax.Array, attn_out: jax.Array, v: jax.Array, *, replicated_token: bool = False
    ) -> jax.Array:
        aligned_v = align_kv_heads(v, num_q_heads=attn_out.shape[2])
        aligned_v = _partition_match(aligned_v, attn_out)
        # Exclusive Self-Attention: subtract the component of y parallel to v, per head.
        attention_dtype = attn_out.dtype
        fixed_projection = self.cfg.projection_implementation == "fixed_schedule"
        if fixed_projection and not self.cfg.xsa_fp32:
            xsa_implementation = "pallas_tpu" if jax.default_backend() == "tpu" else "reference"
            attn_out = xsa_forward(attn_out, aligned_v, xsa_implementation)
        else:
            if self.cfg.xsa_fp32:
                attn_out, aligned_v = attn_out.astype(jnp.float32), aligned_v.astype(jnp.float32)
            dot = jnp.sum(attn_out * aligned_v, axis=-1, keepdims=True)
            v_norm_sq = jnp.sum(aligned_v * aligned_v, axis=-1, keepdims=True)
            attn_out = (attn_out - (dot / (v_norm_sq + 1e-6)) * aligned_v).astype(attention_dtype)
        # Headwise gating: 2 * sigmoid(x @ attn_gate), one scalar per head.
        if fixed_projection:
            gate_logits = _fixed_schedule_projection(x, self.attn_gate)
        else:
            gate_logits = jnp.einsum("bsd,dn->bsn", x, self.attn_gate)
        if self.cfg.head_gate_fp32:
            gate = (2 * jax.nn.sigmoid(gate_logits.astype(jnp.float32))).astype(attention_dtype)[..., None]
        else:
            sigmoid = sigmoid_fp32 if self.cfg.fp32_activations else jax.nn.sigmoid
            gate = 2 * sigmoid(gate_logits)[..., None]
        gate = _partition_match(gate, attn_out)
        attn_out = gate * attn_out
        attn_out = jnp.reshape(
            attn_out,
            (*attn_out.shape[:-2], attn_out.shape[-2] * attn_out.shape[-1]),
            out_sharding=P(None, None, "model") if replicated_token else _activation_spec("model"),
        )
        if self.cfg.projection_implementation == "fixed_schedule":
            output = _fixed_schedule_projection(attn_out, self.w_o)
            return _match_activation_layout(output, x)
        if replicated_token:
            return replicated_decode_matvec(attn_out, self.w_o)
        return jnp.einsum("bsh,hd->bsd", attn_out, self.w_o, out_sharding=_activation_spec())

    @named_call
    def decode(
        self,
        x: jax.Array,
        cache: KvPageCache,
        batch_info: PageBatchInfo,
        pos_ids: jax.Array,
        *,
        use_long: bool,
        kv_append: SnowballKvAppendImplementation = "separate",
        max_active_tokens: int | None = None,
        replicated_token: bool = False,
        phase: Literal["prefill", "decode"] = "decode",
    ) -> tuple[jax.Array, KvPageCache]:
        """Attend a flat batch of serving tokens with the June attention recipe."""
        cfg = self.cfg
        head_dim = cfg.inferred_head_dim
        if replicated_token and cfg.inference_replicate_window_kv and use_long is False:
            kv_axis, kv_heads = "model", cfg.num_kv_heads
        else:
            kv_axis, kv_heads = _inference_kv_layout(cfg)
        extra_heads = kv_heads - cfg.num_kv_heads
        q, k, v = self._project_qkv(
            x, disable_rope=use_long, position_ids=pos_ids[:, None], replicated_token=replicated_token
        )
        if cfg.inference_kv_sharding == EXPERT_LOCAL_KV_SHARDING:
            out, cache = self._attend_local_pages(q, k[:, 0], v[:, 0], cache, batch_info, use_long, phase)
            return self._project_output(x, out.reshape(x.shape[0], 1, cfg.num_heads, head_dim), v), cache
        token_axis = batch_info.new_token_dests.axes[0].resize(x.shape[0])
        kv_axes = (token_axis, Axis("kv_head", kv_heads), Axis("head_size", head_dim))
        cache_k, cache_v = k[:, 0], v[:, 0]
        if extra_heads:
            cache_k = jnp.pad(cache_k, ((0, 0), (0, extra_heads), (0, 0)))
            cache_v = jnp.pad(cache_v, ((0, 0), (0, extra_heads), (0, 0)))
        cache_k = reshard(cache_k, P(None, kv_axis, None))
        cache_v = reshard(cache_v, P(None, kv_axis, None))
        if kv_append == "separate":
            cache = cache.update(
                batch_info,
                hax.named(cache_k, kv_axes),
                hax.named(cache_v, kv_axes),
                max_active_tokens=max_active_tokens,
            )
        if cfg.shared_attention_implementation == "fixed_schedule":
            out = _fixed_shared_attention_decode(q, cache, batch_info, pos_ids, use_long=use_long, cfg=cfg)
            return self._project_output(x, out, v), cache
        q = q.reshape(x.shape[0], cfg.num_kv_heads, cfg.num_heads // cfg.num_kv_heads, head_dim)
        if extra_heads:
            q = jnp.pad(q, ((0, 0), (0, extra_heads), (0, 0), (0, 0)))
        q = reshard(q, P(None, kv_axis, None, None))
        implementation = cfg.inference_attention_implementation
        if implementation is None and cfg.attention_implementation == "reference":
            implementation = "reference"
        pages = (
            cache.kv_pages.array,
            batch_info.seq_lens.array,
            batch_info.page_indices.array,
            batch_info.cu_q_lens.array,
            batch_info.num_seqs,
        )
        sliding_window = None if use_long else cfg.sliding_window
        if kv_append == "fused":
            out, updated = ragged_paged_attention_append(
                q,
                cache_k.astype(cache.kv_pages.dtype),
                cache_v.astype(cache.kv_pages.dtype),
                *pages,
                sm_scale=head_dim**-0.5,
                sliding_window=sliding_window,
            )
            cache = KvPageCache(hax.named(updated, cache.kv_pages.axes))
        else:
            out = ragged_paged_attention(
                q,
                *pages,
                sm_scale=head_dim**-0.5,
                sliding_window=sliding_window,
                implementation=implementation,
            )
        if kv_axis == "expert":
            output_spec = P() if replicated_token else P(_BATCH_AXES, None, None, None)
            out = reshard(out, output_spec)[:, : cfg.num_kv_heads]
        out = out.reshape(x.shape[0], 1, cfg.num_heads, head_dim)
        return self._project_output(x, out, v, replicated_token=replicated_token), cache

    def _attend_local_pages(self, q, k, v, cache, batch, use_long, phase: Literal["prefill", "decode"]):
        heads = self.cfg.num_kv_heads
        head_dim = self.cfg.inferred_head_dim
        q = q.reshape(q.shape[0], heads, self.cfg.num_heads // heads, head_dim)
        pages = cache.kv_pages.array
        window = None if use_long else self.cfg.sliding_window
        scale = head_dim**-0.5
        if phase == "prefill":
            out, pages = token_local_paged_prefill(
                reshard(q, P()),
                reshard(k, P()),
                reshard(v, P()),
                pages,
                batch.page_indices.array,
                batch.seq_lens.array,
                batch.cu_q_lens.array,
                batch.num_seqs,
                batch.new_token_dests.array,
                scale=scale,
                sliding_window=window,
                row_axes=_BATCH_AXES,
            )
        else:
            ranks = _mesh_axis_size(_current_mesh(), "expert")
            per_rank = pages.shape[0] // ranks
            offsets = (jnp.arange(q.shape[0], dtype=jnp.int32) // (q.shape[0] // ranks)) * per_rank
            indices = batch.page_indices.array - offsets[:, None]
            indices = jnp.where((indices >= 0) & (indices < per_rank), indices, -1)
            destinations = batch.new_token_dests.array - offsets * batch.page_size
            rows = P(_BATCH_AXES)
            out, pages = token_local_paged_decode(
                reshard(q, rows),
                reshard(k, rows),
                reshard(v, rows),
                pages,
                reshard(indices, rows),
                reshard(batch.seq_lens.array, rows),
                reshard(destinations, rows),
                scale=scale,
                sliding_window=window,
                row_axes=_BATCH_AXES,
            )
        return out, KvPageCache(hax.named(pages, cache.kv_pages.axes))


def _fixed_shared_attention(
    q: jax.Array, k: jax.Array, v: jax.Array, mask: AttentionMask, *, cfg: SnowballConfig
) -> jax.Array:
    """Run the bounded four-slot fixed forward with a reference reverse mode."""
    return _fixed_shared_attention_with_vjp(q, k, v, mask, cfg)


def _fixed_shared_attention_forward(
    q: jax.Array, k: jax.Array, v: jax.Array, mask: AttentionMask, *, cfg: SnowballConfig
) -> jax.Array:
    """Run the bounded four-slot fixed forward for a causal layer schedule."""
    _validate_fixed_shared_attention_config(cfg)
    if q.shape != (4, 256, cfg.num_heads, cfg.inferred_head_dim):
        raise ValueError("Snowball fixed shared attention requires q shape [4, 256, Q, 128]")
    expected_kv_shape = (4, 256, cfg.num_kv_heads, cfg.inferred_head_dim)
    if k.shape != expected_kv_shape or v.shape != expected_kv_shape:
        raise ValueError("Snowball fixed shared attention requires K/V shape [4, 256, KV, 128]")
    if not mask.is_causal or mask.segment_ids is not None:
        raise ValueError("Snowball fixed shared attention requires an unsegmented causal mask")
    spec = FixedScheduleSpec(
        num_q_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.inferred_head_dim,
        sliding_window=mask.sliding_window,
    )
    page_indices = jnp.arange(spec.num_physical_pages, dtype=jnp.int32).reshape(spec.max_num_seqs, spec.pages_per_seq)
    pages = materialize_contiguous_kv(k, v, page_indices, spec=spec)
    positions = jnp.broadcast_to(jnp.arange(spec.max_kv_len, dtype=jnp.int32), (spec.max_num_seqs, spec.max_kv_len))
    valid = jnp.ones((spec.max_num_seqs, spec.max_kv_len), dtype=jnp.bool_)
    return fixed_schedule_attention(
        q.astype(jnp.float32),
        pages,
        jnp.full((spec.max_num_seqs,), spec.max_kv_len, dtype=jnp.int32),
        page_indices,
        jnp.full((spec.max_num_seqs,), spec.max_kv_len, dtype=jnp.int32),
        positions,
        valid,
        spec=spec,
    )


def _fixed_shared_attention_reference(
    q: jax.Array, k: jax.Array, v: jax.Array, sliding_window: int | None
) -> jax.Array:
    """Evaluate the cast-aware contiguous grouped-query attention used by the VJP."""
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
    _validate_fixed_shared_attention_config(cfg)
    spec = FixedScheduleSpec(
        num_q_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.inferred_head_dim,
        sliding_window=None if use_long else cfg.sliding_window,
    )
    if batch_info.page_indices.array.shape != (4, 2) or batch_info.slot_ids.array.shape != (4,):
        raise ValueError("Snowball fixed shared decode requires four slots and two pages per slot")
    if batch_info.page_size != spec.page_size:
        raise ValueError("Snowball fixed shared decode requires page_size=128")
    metadata = (batch_info.page_indices, batch_info.slot_ids, batch_info.seq_lens, batch_info.cu_q_lens)
    if any(value.array.dtype != jnp.int32 for value in metadata):
        raise ValueError("Snowball fixed shared decode requires int32 page and sequence metadata")
    if batch_info.seq_lens.array.shape != (4,) or batch_info.cu_q_lens.array.shape != (5,):
        raise ValueError("Snowball fixed shared decode requires four sequence lengths")
    if pos_ids.shape != (q.shape[0],) or pos_ids.dtype != jnp.int32:
        raise ValueError("Snowball fixed shared decode positions must be int32")
    token_rows = jnp.arange(q.shape[0], dtype=jnp.int32)
    starts = batch_info.cu_q_lens.array[:-1]
    used = jnp.arange(spec.max_num_seqs, dtype=jnp.int32) < batch_info.num_seqs
    sequences = jnp.clip(jnp.sum((token_rows[:, None] >= starts[None, :]) & used[None, :], axis=1) - 1, 0, 3)
    safe_positions = jnp.clip(pos_ids, 0, spec.max_kv_len - 1)
    position_valid = (pos_ids >= 0) & (pos_ids < spec.max_kv_len)
    active = token_rows < batch_info.num_new_tokens
    grid = jnp.zeros((4, 256, cfg.num_heads, cfg.inferred_head_dim), dtype=jnp.float32)
    valid = jnp.zeros((4, 256), dtype=jnp.bool_)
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
    counts = jnp.zeros((4, 256), dtype=jnp.int32).at[sequences, write_positions].add(1, mode="drop")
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
        & jnp.all(~used | ((batch_info.seq_lens.array >= 0) & (batch_info.seq_lens.array <= 256)))
        & jnp.all(~used | ((slots >= 0) & (slots < 4)))
        & jnp.all((slots[:, None] != slots[None, :]) | ~used[:, None] | ~used[None, :] | jnp.eye(4, dtype=jnp.bool_))
        & visible_pages_valid
        & jnp.all(~active | position_valid)
        & jnp.all(~active | (pos_ids < batch_info.seq_lens.array[jnp.clip(sequences, 0, 3)]))
        & jnp.all(counts <= 1)
    )
    positions = jnp.broadcast_to(jnp.arange(256, dtype=jnp.int32), (4, 256))
    out = fixed_schedule_attention(
        grid,
        cache.kv_pages.array,
        jnp.full((4,), 256, dtype=jnp.int32),
        safe_pages,
        jnp.full((4,), 256, dtype=jnp.int32),
        positions,
        valid,
        spec=spec,
    )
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
    if not mask.is_causal or mask.sliding_window is not None or mask.segment_ids is not None:
        raise ValueError("Snowball fixed shared attention requires an unsegmented causal mask")


def _partition_match(aligned_v: jax.Array, attn_out: jax.Array) -> jax.Array:
    """Match aligned_v's sharding to attn_out (backend attention can pick its own head sharding)."""
    sharding = jax.typeof(attn_out).sharding if isinstance(attn_out, core.Tracer) else attn_out.sharding
    if isinstance(sharding, NamedSharding):
        return reshard(aligned_v, sharding.spec)
    return reshard(aligned_v, _activation_spec(None, "model"))


def _match_activation_layout(value: jax.Array, reference: jax.Array) -> jax.Array:
    """Match a pointwise activation to the existing layout of its input."""
    target = jax.typeof(reference).sharding if isinstance(reference, core.Tracer) else reference.sharding
    if not isinstance(target, NamedSharding):
        return value
    current = jax.typeof(value).sharding if isinstance(value, core.Tracer) else value.sharding
    if isinstance(current, NamedSharding) and current == target:
        return value
    if target.mesh.empty:
        return value
    return jax.sharding.reshard(value, target)


def _fixed_schedule_projection(x: jax.Array, weight: jax.Array) -> jax.Array:
    """Apply the accepted fixed schedule after bounded feature-dimension padding."""
    contraction_dim = x.shape[-1]
    output_dim = weight.shape[-1]
    padded_contraction_dim = (
        (contraction_dim + _FIXED_SCHEDULE_BLOCK_SIZE - 1) // _FIXED_SCHEDULE_BLOCK_SIZE
    ) * _FIXED_SCHEDULE_BLOCK_SIZE
    padded_output_dim = (
        (output_dim + _FIXED_SCHEDULE_BLOCK_SIZE - 1) // _FIXED_SCHEDULE_BLOCK_SIZE
    ) * _FIXED_SCHEDULE_BLOCK_SIZE
    flat_x = x.reshape((-1, contraction_dim))
    if padded_contraction_dim != contraction_dim:
        flat_x = jnp.pad(flat_x, ((0, 0), (0, padded_contraction_dim - contraction_dim)))
        weight = jnp.pad(weight, ((0, padded_contraction_dim - contraction_dim), (0, 0)))
    if padded_output_dim != output_dim:
        weight = jnp.pad(weight, ((0, 0), (0, padded_output_dim - output_dim)))
    if padded_contraction_dim != contraction_dim or padded_output_dim != output_dim:
        # Keep the padding adjoint outside the replicated-gradient collective;
        # TPUv4 can otherwise fuse a cropped slice with a padded reduce-scatter.
        weight = jax.lax.optimization_barrier(weight)
    x_sharding = jax.typeof(flat_x).sharding if isinstance(flat_x, core.Tracer) else flat_x.sharding
    if isinstance(x_sharding, NamedSharding):
        flat_x = reshard(flat_x, P(tuple(x_sharding.spec)[0], None))
    weight_sharding = jax.typeof(weight).sharding if isinstance(weight, core.Tracer) else weight.sharding
    if isinstance(weight_sharding, NamedSharding):
        weight = reshard(weight, P(None, None))
    output = fixed_schedule_linear(flat_x, weight)[:, :output_dim]
    return output.reshape((*x.shape[:-1], output_dim))


class DenseMLP(eqx.Module):
    """Always-on shared expert (SwiGLU)."""

    w_gate: jax.Array
    w_up: jax.Array
    w_down: jax.Array
    projection_implementation: SnowballProjectionImplementation = eqx.field(static=True)
    fp32_activations: bool = eqx.field(static=True, default=False)

    @staticmethod
    def init(
        hidden_dim: int,
        intermediate_dim: int,
        initializer_std: float,
        *,
        key: PRNGKeyArray,
        fp32_activations: bool = False,
        projection_implementation: SnowballProjectionImplementation = "native",
    ) -> "DenseMLP":
        k_gate, k_up, k_down = random.split(key, 3)
        return DenseMLP(
            w_gate=_reshard_for_init(
                _init_weight(k_gate, (hidden_dim, intermediate_dim), initializer_std), P(_FSDP_AXES, "model")
            ),
            w_up=_reshard_for_init(
                _init_weight(k_up, (hidden_dim, intermediate_dim), initializer_std), P(_FSDP_AXES, "model")
            ),
            w_down=_reshard_for_init(
                _init_weight(k_down, (intermediate_dim, hidden_dim), initializer_std), P("model", _FSDP_AXES)
            ),
            fp32_activations=fp32_activations,
            projection_implementation=projection_implementation,
        )

    @named_call
    def __call__(self, x: Float[Array, "B S D"], *, replicated_token: bool = False) -> Float[Array, "B S D"]:
        b, s, _ = x.shape
        x_flat = rearrange(x, "b s d -> (b s) d")
        silu = silu_fp32 if self.fp32_activations else jax.nn.silu
        if self.projection_implementation == "fixed_schedule":
            gate = _fixed_schedule_projection(x_flat, self.w_gate)
            up = _fixed_schedule_projection(x_flat, self.w_up)
            out_flat = _fixed_schedule_projection(silu(gate) * up, self.w_down)
        elif replicated_token:
            gate = replicated_decode_matvec(x_flat, self.w_gate)
            up = replicated_decode_matvec(x_flat, self.w_up)
            out_flat = replicated_decode_matvec(silu(gate) * up, self.w_down)
        else:
            x_flat = jnp.reshape(x, (b * s, x.shape[-1]), out_sharding=_token_spec())
            gate = jnp.einsum("td,dm->tm", x_flat, self.w_gate)
            up = jnp.einsum("td,dm->tm", x_flat, self.w_up)
            out_flat = jnp.einsum("tm,md->td", silu(gate) * up, self.w_down, out_sharding=_token_spec())
            return jax.lax.reshape(out_flat, (b, s, out_flat.shape[-1]), out_sharding=_activation_spec())
        output = rearrange(out_flat, "(b s) d -> b s d", b=b, s=s)
        return output if replicated_token else reshard(output, _activation_spec())


class MoeForwardStats(eqx.Module):
    """Selected routes and globally counted valid dispatch losses from one forward.

    Backends mask invalid assignments before counting drops. Receiver losses are
    counted after sender selection, so their sum counts each lost assignment once.
    Padding skips are not capacity drops, and padding does not consume capacity in
    this forward. Use the same validity mask as the scored batch when
    comparing counts with its training forward.
    """

    routes: Array
    sender_dropped: Array
    receiver_dropped: Array

    @property
    def dropped(self) -> Array:
        return self.sender_dropped + self.receiver_dropped


class MoeForwardOutput(NamedTuple):
    """One MoE-bearing forward's output with its optional observers.

    ``routes`` is set when the caller asked for the selected expert ids. ``counts``
    is set when the caller passed ``token_valid`` and the dispatch counted drops.
    """

    output: Array
    routes: Array | None
    counts: MoeDispatchCounts | None
    capture: PreparedMoERouteCapture | None = None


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
            router=reshard(_init_weight(k_router, (d, e), cfg.initializer_std), P(None, None)),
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
                pspecs=MoEExpertMlpPspecs(hidden=_FSDP_AXES),
            ),
            cfg=cfg,
        )

    def capture_routes(self, x: Float[Array, "B S D"], *, token_valid: Bool[Array, "T"]) -> PreparedMoERouteCapture:
        """Capture this layer's route IDs and actual validity in flattened order."""
        b, s, _ = x.shape
        x_flat = rearrange(x, "b s d -> (b s) d")
        if token_valid.shape == (b, s):
            token_valid = token_valid.reshape(b * s)
        elif token_valid.shape != (b * s,):
            raise ValueError("token_valid must match Snowball's flattened token order")
        router_logits = self._router_logits(x_flat)
        topk_logits, selected_experts = jax.lax.top_k(
            router_logits + unshard(self.router_bias), self.cfg.num_experts_per_token + 1
        )
        capture = MoERouteCapture(
            selected_experts=jax.lax.stop_gradient(selected_experts[:, :-1].astype(jnp.int32)),
            token_valid=jax.lax.stop_gradient(token_valid),
            qb_alpha=jax.lax.stop_gradient(topk_logits[:, -1:]),
        )
        return prepare_moe_route_capture(
            capture,
            token_valid,
            num_experts=self.cfg.num_experts,
            num_experts_per_token=self.cfg.num_experts_per_token,
        )

    @named_call
    def __call__(
        self,
        x: Float[Array, "B S D"],
        *,
        token_valid: jax.Array | None = None,
        route_capture: PreparedMoERouteCapture | None = None,
        capture_routes: bool = False,
        expert_implementation: SnowballDecodeExpertImplementation = "grouped",
        max_active_tokens: int | None = None,
    ) -> Float[Array, "B S D"] | tuple[Float[Array, "B S D"], PreparedMoERouteCapture]:
        result = self._forward(
            x,
            False,
            token_valid,
            route_capture=route_capture,
            capture_routes=capture_routes,
            expert_implementation=expert_implementation,
            max_active_tokens=max_active_tokens,
        )
        if capture_routes:
            assert result.capture is not None
            return result.output, result.capture
        return result.output

    def with_routes(self, x: Float[Array, "B S D"]) -> tuple[Float[Array, "B S D"], Int[Array, "B S K"]]:
        """Return the routed output and selected expert IDs [B, S, K]."""
        result = self._forward(x, return_routes=True)
        assert result.routes is not None
        return result.output, result.routes

    def _router_logits(self, router_input: jax.Array) -> jax.Array:
        router_weight = reshard(self.router, P(None, None))
        if self.cfg.router_dot_fp32:
            router_input = router_input.astype(jnp.float32)
            router_weight = router_weight.astype(jnp.float32)
        return jnp.einsum("td,de->te", router_input, router_weight).astype(jnp.float32)

    def _forward(
        self,
        x: Float[Array, "B S D"],
        return_routes: bool,
        token_valid: Array | None = None,
        *,
        report_capacity: bool = False,
        route_capture: PreparedMoERouteCapture | None = None,
        capture_routes: bool = False,
        expert_implementation: SnowballDecodeExpertImplementation = "grouped",
        max_active_tokens: int | None = None,
    ) -> MoeForwardOutput:
        b, s, _ = x.shape
        x_flat = rearrange(x, "b s d -> (b s) d")
        if token_valid is None and (capture_routes or route_capture is not None or expert_implementation != "grouped"):
            token_valid = jnp.ones((b * s,), dtype=jnp.bool_)
        if token_valid is not None and token_valid.shape == (b, s):
            token_valid = token_valid.reshape(b * s)
        elif token_valid is not None and token_valid.shape != (b * s,):
            raise ValueError("token_valid must match Snowball's flattened token order")
        if route_capture is not None and not isinstance(route_capture, PreparedMoERouteCapture):
            raise TypeError("route_capture must be prepared with prepare_moe_route_capture")
        capture_is_traced = route_capture is not None and any(
            isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(route_capture)
        )
        if route_capture is not None and not capture_is_traced:
            assert token_valid is not None
            validate_prepared_moe_route_capture(
                route_capture,
                token_valid,
                num_experts=self.cfg.num_experts,
                num_experts_per_token=self.cfg.num_experts_per_token,
            )
        router_logits = self._router_logits(x_flat)
        # router_bias is [E]; replicate it (like the norm weights) so the add keeps the expert axis
        # unsharded. A safetensors load auto-shards [E] over `data` when E % data == 0, which would
        # otherwise make router_logits + router_bias illegally sharded on multi-device meshes.
        biased_logits = router_logits + unshard(self.router_bias)
        topk_logits = None
        if route_capture is None:
            # Select top-(K+1) on biased logits; the (K+1)-th is only the QB threshold (unused at inference).
            topk_logits, selected_experts = jax.lax.top_k(biased_logits, self.cfg.num_experts_per_token + 1)
            selected_experts = selected_experts[:, :-1]
        else:
            assert token_valid is not None
            token_valid = eqx.error_if(
                token_valid,
                jnp.any(route_capture.token_valid != token_valid),
                "route capture token_valid does not match the learner validity mask",
            )
            if route_capture.selected_experts.shape != (b * s, self.cfg.num_experts_per_token):
                raise ValueError("route_capture must align with Snowball's flattened token order")
            # Serving captures are host-prepared, and scan/checkpoint transformations can alter
            # the inferred token sharding. Match the actual router-logit input before gathering so
            # replay has the same compiled VJP contract as ordinary top-k routing.
            if isinstance(router_logits, core.Tracer):
                router_sharding = jax.typeof(router_logits).sharding
            else:
                router_sharding = router_logits.sharding
            if isinstance(router_sharding, NamedSharding):
                selected_experts = reshard(route_capture.selected_experts, router_sharding.spec)
            else:
                selected_experts = reshard(route_capture.selected_experts, _token_spec())
        # Sigmoid combine weights on UNbiased logits for the selected experts, renormed to sum to 2.5.
        unbiased_topk = jnp.take_along_axis(router_logits, selected_experts, axis=-1)
        combine_weights_f = jax.nn.sigmoid(unbiased_topk)
        denom = jnp.sum(combine_weights_f, axis=-1, keepdims=True)
        combine_weights_f = combine_weights_f * (_ROUTING_RENORM_SUM / (denom + 1e-9))
        combine_weights = combine_weights_f.astype(x.dtype)

        counts = None
        if expert_implementation == "grouped":
            if token_valid is not None:
                token_valid = reshard(token_valid, P(_token_spec()[0]))
            result = self.expert_mlp(
                x_flat,
                selected_experts.astype(jnp.int32),
                combine_weights,
                token_valid=token_valid,
                mesh=get_abstract_mesh(),
                report_capacity_overflow=report_capacity,
            )
            if report_capacity:
                routed_flat, counts = cast(tuple[Array, MoeDispatchCounts], result)
            else:
                routed_flat = cast(Array, result)
        else:
            assert token_valid is not None
            if expert_implementation == "split":
                expert_mlp = partial(self.expert_mlp.decode_small_ep, max_active_tokens=max_active_tokens)
            else:
                expert_mlp = self.expert_mlp.ring_ep
            routed_flat = expert_mlp(
                x_flat,
                selected_experts.astype(jnp.int32),
                combine_weights,
                token_valid=token_valid,
                mesh=get_abstract_mesh(),
            )
        if expert_implementation == "split" and max_active_tokens == 1 and b * s == 1:
            routed = rearrange(routed_flat, "(b s) d -> b s d", b=b, s=s)
        else:
            routed = jax.lax.reshape(routed_flat, (b, s, routed_flat.shape[-1]), out_sharding=_activation_spec())
        ids = None
        if return_routes:
            ids = reshard(selected_experts.astype(jnp.int32), P(None, None)).reshape(b, s, -1)
        capture = None
        if capture_routes:
            capture = route_capture
            if capture is None:
                assert topk_logits is not None and token_valid is not None
                capture = PreparedMoERouteCapture(
                    selected_experts=jax.lax.stop_gradient(selected_experts.astype(jnp.int32)),
                    token_valid=jax.lax.stop_gradient(token_valid.astype(jnp.bool_)),
                    qb_alpha=jax.lax.stop_gradient(topk_logits[:, -1:].astype(jnp.float32)),
                )
        return MoeForwardOutput(routed, ids, counts, capture)


class SnowballBlock(eqx.Module):
    rms_attn: RMSNorm
    attn_gated_norm: GatedNorm
    attn: SnowballAttention
    rms_mlp: RMSNorm
    mlp_gated_norm: GatedNorm
    mlp: SnowballMoEMLP
    shared: DenseMLP

    def with_packed_experts(self) -> "SnowballBlock":
        """Use packed gate and up projections for this layer's inference."""
        return eqx.tree_at(lambda block: block.mlp.expert_mlp, self, self.mlp.expert_mlp.with_packed_gate_up())

    @staticmethod
    def init(cfg: SnowballConfig, *, key: PRNGKeyArray) -> "SnowballBlock":
        attn_key, mlp_key, shared_key, gn_attn_key, gn_mlp_key = random.split(key, 5)
        return SnowballBlock(
            rms_attn=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps, cfg.rms_norm_implementation),
            attn_gated_norm=GatedNorm.init(
                cfg.hidden_dim,
                cfg.initializer_std,
                key=gn_attn_key,
                implementation=cfg.gated_norm_implementation,
                fp32_activations=cfg.fp32_activations,
            ),
            attn=SnowballAttention.init(cfg, key=attn_key),
            rms_mlp=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps, cfg.rms_norm_implementation),
            mlp_gated_norm=GatedNorm.init(
                cfg.hidden_dim,
                cfg.initializer_std,
                key=gn_mlp_key,
                implementation=cfg.gated_norm_implementation,
                fp32_activations=cfg.fp32_activations,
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
        position_ids: Int[Array, "B S"] | None = None,
    ) -> Float[Array, "B S D"]:
        return self.forward(x, short_mask, long_mask, use_long, return_routes=False, position_ids=position_ids)[0]

    def forward(
        self,
        x: Float[Array, "B S D"],
        short_mask: AttentionMask,
        long_mask: AttentionMask,
        use_long: Bool[Array, ""],
        return_routes: bool,
        position_ids: Int[Array, "B S"] | None = None,
    ) -> tuple[Float[Array, "B S D"], Array | None]:
        """The block output and, with ``return_routes``, the MoE's selected expert ids [B, S, K] (an observer)."""
        result = self._forward(x, short_mask, long_mask, use_long, return_routes, position_ids=position_ids)
        return result.output, result.routes

    def _forward(
        self,
        x: Float[Array, "B S D"],
        short_mask: AttentionMask,
        long_mask: AttentionMask,
        use_long: Bool[Array, ""],
        return_routes: bool,
        token_valid: Array | None = None,
        position_ids: Int[Array, "B S"] | None = None,
        *,
        route_capture: PreparedMoERouteCapture | None = None,
        capture_routes: bool = False,
        report_capacity: bool = False,
    ) -> MoeForwardOutput:
        attn_in = self.attn_gated_norm(self.rms_attn(x))
        # ``lax.cond`` keeps a uniform per-layer body so the transformer can scan the layers:
        # long layers use the full causal mask and disable RoPE (NoPE); short layers use the
        # sliding-window mask and keep RoPE. Both branches are the same shape.
        if self.attn.cfg.num_layers == 1:
            # The sole layer is always long. Do not trace an unused short branch:
            # its default window can exceed the bounded fixed KV capacity.
            attn_out = self.attn(attn_in, long_mask, disable_rope=True, position_ids=position_ids)
        else:
            attn_out = jax.lax.cond(
                jnp.asarray(use_long, dtype=jnp.bool_),
                lambda _: self.attn(attn_in, long_mask, disable_rope=True, position_ids=position_ids),
                lambda _: self.attn(attn_in, short_mask, disable_rope=False, position_ids=position_ids),
                operand=None,
            )
        x = x + attn_out
        mlp_in = self.mlp_gated_norm(self.rms_mlp(x))
        routed = self.mlp._forward(
            mlp_in,
            return_routes,
            token_valid,
            route_capture=route_capture,
            capture_routes=capture_routes,
            report_capacity=report_capacity,
        )
        return MoeForwardOutput(
            x + (routed.output + self.shared(mlp_in)), routed.routes, routed.counts, routed.capture
        )

    def capture_routes(
        self,
        x: Float[Array, "B S D"],
        short_mask: AttentionMask,
        long_mask: AttentionMask,
        use_long: bool,
        token_valid: Bool[Array, "T"],
    ) -> tuple[Float[Array, "B S D"], PreparedMoERouteCapture]:
        """Capture expert choices from this block's scoring forward."""
        result = self._forward(x, short_mask, long_mask, use_long, False, token_valid, capture_routes=True)
        assert result.capture is not None
        return result.output, result.capture


def long_attention_layer_mask(num_layers: int) -> jnp.ndarray:
    """Bool[num_layers], True where a layer runs full-causal attention instead of the sliding window."""
    idx = jnp.arange(num_layers)
    return ((idx % _LONG_ATTENTION_INTERVAL) == _LONG_ATTENTION_INTERVAL - 1) | (idx == num_layers - 1)


def num_long_attention_layers(num_layers: int) -> int:
    """Number of layers that run full-causal attention, counted without JAX for FLOP estimates."""
    return sum(
        1
        for i in range(num_layers)
        if i % _LONG_ATTENTION_INTERVAL == _LONG_ATTENTION_INTERVAL - 1 or i == num_layers - 1
    )


class SnowballTransformer(eqx.Module):
    token_embed: jax.Array
    embed_norm: RMSNorm
    embed_gated_norm: GatedNorm
    output_proj: jax.Array
    blocks: tuple[SnowballBlock, ...]
    final_norm: RMSNorm
    final_gated_norm: GatedNorm
    config: SnowballConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: SnowballConfig, *, key: PRNGKeyArray) -> "SnowballTransformer":
        embed_key, out_key, embed_gn_key, final_gn_key, *block_keys = random.split(key, cfg.num_layers + 4)
        token_embed = _reshard_for_init(
            _init_weight(embed_key, (cfg.vocab_size, cfg.hidden_dim), cfg.initializer_std), Pembed_vocab
        )
        output_proj = _reshard_for_init(
            _init_weight(out_key, (cfg.hidden_dim, cfg.vocab_size), cfg.initializer_std), Plm_head
        )
        blocks = tuple(SnowballBlock.init(cfg, key=block_keys[i]) for i in range(cfg.num_layers))
        return SnowballTransformer(
            token_embed=token_embed,
            embed_norm=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps, cfg.rms_norm_implementation),
            embed_gated_norm=GatedNorm.init(
                cfg.hidden_dim,
                cfg.initializer_std,
                key=embed_gn_key,
                implementation=cfg.gated_norm_implementation,
                fp32_activations=cfg.fp32_activations,
            ),
            output_proj=output_proj,
            blocks=blocks,
            final_norm=RMSNorm.init(cfg.hidden_dim, cfg.layer_norm_eps, cfg.rms_norm_implementation),
            final_gated_norm=GatedNorm.init(
                cfg.hidden_dim,
                cfg.initializer_std,
                key=final_gn_key,
                implementation=cfg.gated_norm_implementation,
                fp32_activations=cfg.fp32_activations,
            ),
            config=cfg,
        )

    @named_call
    def __call__(
        self,
        token_ids: Int[Array, "B S"],
        mask: Optional[AttentionMask] = None,
        *,
        position_ids: Int[Array, "B S"] | None = None,
        route_captures: tuple[PreparedMoERouteCapture, ...] | None = None,
    ) -> Float[Array, "B S D"]:
        return self._forward(
            token_ids, mask, return_routes=False, position_ids=position_ids, route_captures=route_captures
        ).output

    def with_routes(
        self,
        token_ids: Int[Array, "B S"],
        mask: Optional[AttentionMask] = None,
        *,
        position_ids: Int[Array, "B S"] | None = None,
    ) -> tuple[Float[Array, "B S D"], Int[Array, "L B S K"]]:
        """The final hidden state [B, S, D] and every layer's selected expert ids [L, B, S, K], collected from the
        forward as run (an observer: routing is not recomputed or changed)."""
        result = self._forward(token_ids, mask, return_routes=True, position_ids=position_ids)
        assert result.routes is not None
        return result.output, result.routes

    def with_stats(
        self,
        token_ids: Array,
        token_valid: Array,
        mask: AttentionMask | None = None,
        *,
        position_ids: Int[Array, "B S"] | None = None,
    ) -> tuple[Array, MoeForwardStats]:
        """Run causal attention with document segments, dispatch validity and counts."""
        result = self._forward(token_ids, mask, True, token_valid, position_ids=position_ids)
        assert result.routes is not None and result.counts is not None
        stats = MoeForwardStats(result.routes, result.counts.sender_dropped, result.counts.receiver_dropped)
        return result.output, stats

    def _forward(
        self,
        token_ids: Int[Array, "B S"],
        mask: Optional[AttentionMask],
        return_routes: bool,
        token_valid: Array | None = None,
        position_ids: Int[Array, "B S"] | None = None,
        *,
        route_captures: tuple[PreparedMoERouteCapture, ...] | None = None,
    ) -> MoeForwardOutput:
        cfg = self.config
        if mask is None:
            mask = AttentionMask.causal()
        if cfg.shared_attention_implementation == "fixed_schedule":
            _validate_fixed_shared_attention_public_mask(mask)
        segment_ids = mask.segment_ids if isinstance(mask, AttentionMask) else None
        short_mask = AttentionMask(is_causal=True, sliding_window=cfg.sliding_window, segment_ids=segment_ids)
        long_mask = AttentionMask(is_causal=True, sliding_window=None, segment_ids=segment_ids)

        token_ids = reshard(token_ids, P(_BATCH_AXES, _context_axis()))
        if position_ids is not None:
            position_ids = reshard(position_ids, P(_BATCH_AXES, _context_axis()))
        if token_valid is not None:
            token_valid = reshard(token_valid, P(_BATCH_AXES, _context_axis()))
        report_capacity = token_valid is not None
        if token_valid is None and (segment_ids is not None or route_captures is not None):
            token_valid = token_validity_from_attention_mask(
                mask, batch_size=token_ids.shape[0], sequence_length=token_ids.shape[1]
            )
        if route_captures is not None:
            assert token_valid is not None
            token_valid = token_valid.reshape(-1)
        hidden = self.token_embed.at[token_ids].get(out_sharding=_activation_spec())
        hidden = self.embed_gated_norm(self.embed_norm(hidden))

        # Scan the layers instead of a Python loop so XLA plans HBM for ONE layer's MoE expert
        # buffers at a time. Unrolling keeps every layer's buffers live simultaneously (temp scales
        # linearly with depth), which OOMs the 67B on 8xH100. The stacked blocks + per-layer long
        # schedule feed a single uniform scan body (June recipe: long layers = every 4th + the last).
        num_blocks = len(self.blocks)
        stacked = jax.tree_util.tree_map(lambda *layers: jnp.stack(layers), *self.blocks)
        long_schedule = long_attention_layer_mask(num_blocks)
        if route_captures is not None:
            if len(route_captures) != num_blocks:
                raise ValueError("route_captures must contain one capture per Snowball layer")
            if not isinstance(token_valid, jax.core.Tracer):
                for route_capture in route_captures:
                    validate_prepared_moe_route_capture(
                        route_capture,
                        token_valid,
                        num_experts=self.config.num_experts,
                        num_experts_per_token=self.config.num_experts_per_token,
                    )
            stacked_captures = jax.tree_util.tree_map(lambda *captures: jnp.stack(captures), *route_captures)
        else:
            stacked_captures = None

        def _scan_layer(carry: Float[Array, "B S D"], layer_inputs):
            layer, use_long, route_capture = layer_inputs
            result = layer._forward(
                carry,
                short_mask,
                long_mask,
                use_long,
                return_routes,
                token_valid,
                position_ids,
                route_capture=route_capture,
                report_capacity=report_capacity,
            )
            return result.output, (result.routes, result.counts)

        # Rematerialize each layer individually to bound the learner's activation memory.
        hidden, (routes, counts) = jax.lax.scan(
            jax.checkpoint(_scan_layer), hidden, (stacked, long_schedule, stacked_captures)
        )
        return MoeForwardOutput(self.final_gated_norm(self.final_norm(hidden)), routes, counts)

    def capture_route_captures(
        self, token_ids: Int[Array, "B S"], mask: Optional[AttentionMask] = None
    ) -> tuple[PreparedMoERouteCapture, ...]:
        """Capture one route batch per layer from an ordinary model forward.

        This is an explicit host-side preparation entry point. The returned captures are
        aligned to the flattened token IDs and mask supplied here; replay validates that
        same alignment at the public adapter boundary.
        """
        if mask is None:
            mask = AttentionMask.causal()
        if self.config.shared_attention_implementation == "fixed_schedule":
            _validate_fixed_shared_attention_public_mask(mask)
        segment_ids = mask.segment_ids if isinstance(mask, AttentionMask) else None
        short_mask = AttentionMask(is_causal=True, sliding_window=self.config.sliding_window, segment_ids=segment_ids)
        long_mask = AttentionMask(is_causal=True, sliding_window=None, segment_ids=segment_ids)
        token_ids = reshard(token_ids, P(_BATCH_AXES, _context_axis()))
        token_valid = token_validity_from_attention_mask(
            mask, batch_size=token_ids.shape[0], sequence_length=token_ids.shape[1]
        ).reshape(-1)
        hidden = self.token_embed.at[token_ids].get(out_sharding=_activation_spec())
        hidden = self.embed_gated_norm(self.embed_norm(hidden))
        captures = []
        for layer_index, block in enumerate(self.blocks):
            hidden, capture = block.capture_routes(
                hidden,
                short_mask,
                long_mask,
                layer_index % _LONG_ATTENTION_INTERVAL == _LONG_ATTENTION_INTERVAL - 1
                or layer_index == len(self.blocks) - 1,
                token_valid,
            )
            captures.append(capture)
        return tuple(captures)


# --- LmHeadModel adapter -----------------------------------------------------------------------


class SnowballLMHeadModel(ModuleWithStateDictSerialization, LmHeadModel[SnowballConfig]):
    """Levanter ``LmHeadModel`` boundary over the array-first Snowball transformer.

    Normalizes named-axis inputs to raw ``[B, S]`` arrays for the grug forward and wraps the raw
    hidden state back into a ``NamedArray`` so the standard LM head / loss / scoring path works.
    """

    transformer: SnowballTransformer
    _config: SnowballConfig = eqx.field(static=True)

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

    def capture_route_captures(
        self,
        input_ids: NamedArray,
        attn_mask: Optional[LmHeadAttentionMask | NamedArray] = None,
    ) -> SnowballRouteCaptureBatch:
        """Capture actual per-layer routes for this public token/mask batch."""
        raw = input_ids.array
        lead = raw.shape[:-1]
        sequence_length = raw.shape[-1]
        batch_size = int(np.prod(lead)) if lead else 1
        tokens = reshard(raw.reshape(batch_size, sequence_length), P(_BATCH_AXES, _context_axis()))
        grug_mask = self._attention_mask(input_ids, attn_mask)
        segments = None if grug_mask is None else grug_mask.segment_ids
        return SnowballRouteCaptureBatch(
            self.transformer.capture_route_captures(tokens, grug_mask),
            tokens,
            segments,
        )

    def activations(  # pyrefly: ignore[bad-override]  # narrows the MoE-optional aux return to a plain NamedArray
        self,
        input_ids: NamedArray,
        attn_mask: Optional[LmHeadAttentionMask | NamedArray] = None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
        route_captures: SnowballRouteCaptureBatch | None = None,
    ) -> NamedArray:
        if route_captures is not None and not isinstance(route_captures, SnowballRouteCaptureBatch):
            raise TypeError("public replay requires a bound SnowballRouteCaptureBatch")
        return self._activations(
            input_ids, return_routes=False, attn_mask=attn_mask, pos_ids=pos_ids, route_captures=route_captures
        )[0]

    def activations_with_routes(
        self, input_ids: NamedArray, attn_mask: LmHeadAttentionMask | NamedArray | None = None
    ) -> tuple[NamedArray, Array]:
        """The activations and every layer's selected expert ids ``[L, B, S, K]`` from this forward (an observer)."""
        hidden, routes = self._activations(input_ids, return_routes=True, attn_mask=attn_mask)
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
        Pass the training batch's validity mask for comparable dispatch counts.
        """
        if token_valid.axes != input_ids.axes or token_valid.dtype != jnp.bool_:
            raise ValueError("token_valid must be boolean with the token axes")
        sequence = input_ids.array.shape[-1]
        hidden, stats = self.transformer.with_stats(
            input_ids.array.reshape(-1, sequence),
            token_valid.array.reshape(-1, sequence),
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

    def _activations(
        self,
        input_ids: NamedArray,
        return_routes: bool,
        attn_mask: LmHeadAttentionMask | NamedArray | None,
        pos_ids: NamedArray | None = None,
        route_captures: SnowballRouteCaptureBatch | None = None,
    ) -> tuple[NamedArray, Array | None]:
        Pos = input_ids.resolve_axis(self.Pos.name)
        raw = input_ids.array
        lead = raw.shape[:-1]
        s = raw.shape[-1]
        b = int(np.prod(lead)) if lead else 1
        grug_mask = self._attention_mask(input_ids, attn_mask)
        tokens = raw.reshape(b, s)
        positions = None if pos_ids is None else pos_ids.array.reshape(b, s)
        captures = None
        if route_captures is not None:
            segments = None if grug_mask is None else grug_mask.segment_ids
            tokens, checked_segments, positions = route_captures.assert_binding(tokens, segments, positions)
            if checked_segments is not None:
                assert grug_mask is not None
                grug_mask = dataclasses.replace(grug_mask, segment_ids=checked_segments)
            captures = route_captures.route_captures
        tokens = reshard(tokens, P(_BATCH_AXES, _context_axis()))
        if return_routes:
            hidden, routes = self.transformer.with_routes(tokens, grug_mask, position_ids=positions)
        else:
            hidden = self.transformer(tokens, grug_mask, position_ids=positions, route_captures=captures)
            routes = None
        hidden = hidden.reshape(*lead, s, self.Embed.size) if lead else hidden.reshape(s, self.Embed.size)
        out_axes = (*input_ids.axes, self.Embed) if lead else (Pos, self.Embed)
        return hax.named(hidden, out_axes), routes

    def __call__(
        self,
        input_ids: NamedArray,
        attn_mask: Optional[LmHeadAttentionMask | NamedArray] = None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
        route_captures: SnowballRouteCaptureBatch | None = None,
    ) -> NamedArray:
        """Compute public LM logits, optionally replaying a prepared route batch."""
        hidden = self.activations(
            input_ids,
            attn_mask,
            key=key,
            pos_ids=pos_ids,
            route_captures=route_captures,
        )
        return self._project_lm_head(hidden)

    def _project_lm_head(self, hidden: NamedArray) -> NamedArray:
        if self.config.projection_implementation != "fixed_schedule":
            return hax.dot(hidden, self.get_lm_head(), axis=self.Embed)
        logits = _fixed_schedule_projection(hidden.array, self.transformer.output_proj)
        return hax.named(logits, (*hidden.axes[:-1], self.Vocab))

    def compute_next_token_loss(
        self,
        example: LmExample,
        *,
        key=None,
        reduction: Optional[hax.ReductionFunction] = cast(Optional[hax.ReductionFunction], hax.mean),
        reduction_axis: Optional[hax.AxisSelection] = None,
        logsumexp_weight: Optional[float] = None,
        loss_dtype: Optional[jnp.dtype] = jnp.float32,
        logit_soft_cap: Optional[float] = None,
        route_captures: SnowballRouteCaptureBatch | None = None,
    ) -> jnp.ndarray | NamedArray:
        """Compute next-token loss, optionally replaying a bound route capture batch.

        Replay fixes expert IDs and ``qb_alpha`` from the capture while current model parameters
        still determine combine weights and gradients. Captures contain no dispatch drop masks,
        capacity state, or router auxiliary losses; those training-time effects are not replayed.
        """
        return self._compute_next_token_loss_from_activations(
            example,
            self.activations(example.tokens, example.attn_mask, key=key, route_captures=route_captures),
            reduction=reduction,
            reduction_axis=reduction_axis,
            logsumexp_weight=logsumexp_weight,
            loss_dtype=loss_dtype,
            logit_soft_cap=logit_soft_cap,
        )

    def _compute_next_token_loss_from_activations(
        self,
        example: LmExample,
        activation_result: NamedArray | tuple[NamedArray, NamedOrNumeric],
        *,
        reduction: Optional[hax.ReductionFunction],
        reduction_axis: Optional[hax.AxisSelection],
        logsumexp_weight: Optional[float],
        loss_dtype: Optional[jnp.dtype],
        logit_soft_cap: Optional[float],
    ) -> jnp.ndarray | NamedArray:
        if self.config.projection_implementation != "fixed_schedule":
            return super()._compute_next_token_loss_from_activations(
                example,
                activation_result,
                reduction=reduction,
                reduction_axis=reduction_axis,
                logsumexp_weight=logsumexp_weight,
                loss_dtype=loss_dtype,
                logit_soft_cap=logit_soft_cap,
            )
        activations, aux_loss = split_activations(activation_result)
        loss = next_token_loss(
            self.Pos,
            self.Vocab,
            self._project_lm_head(activations),
            example.tokens,
            loss_weight=example.loss_weight,
            reduction=reduction,
            reduction_axis=reduction_axis,
            logsumexp_weight=logsumexp_weight,
            logit_soft_cap=logit_soft_cap,
            dtype=example.loss_weight.dtype if example.loss_weight is not None else loss_dtype,
        )
        return loss + aux_loss

    def get_lm_head(self) -> NamedArray:
        return hax.named(reshard(self.transformer.output_proj, P(None, "model")), (self.Embed, self.Vocab))

    def resize_vocab(self, new_size: int, key: Optional[PRNGKeyArray] = None) -> "SnowballLMHeadModel":
        old = self._config.vocab_size
        if new_size == old:
            return self
        te = _resize_axis(self.transformer.token_embed, 0, new_size, self._config.initializer_std, key)
        op = _resize_axis(self.transformer.output_proj, 1, new_size, self._config.initializer_std, key)
        new_cfg = dataclasses.replace(self._config, vocab_size=new_size)
        new_tf = eqx.tree_at(lambda t: (t.token_embed, t.output_proj, t.config), self.transformer, (te, op, new_cfg))
        return SnowballLMHeadModel(new_tf, new_cfg)

    def initial_cache(self, spec: PageTableSpec, *, dtype) -> StackedKvPageCache:
        """Allocate paged KV state on a serving mesh with context parallelism disabled."""
        page = self.initial_layer_cache(spec, dtype=dtype).kv_pages
        layer = Axis("layer", len(self.transformer.blocks))
        stacked = page.broadcast_axis(layer).rearrange((layer, ...))
        if self.config.inference_kv_sharding == EXPERT_LOCAL_KV_SHARDING:
            pages = reshard(stacked.array, P(None, "expert"))
        else:
            kv_axis, _ = _inference_kv_layout(self.config)
            pages = reshard(stacked.array, P(None, None, None, kv_axis, None))
        return StackedKvPageCache(hax.named(pages, stacked.axes))

    def initial_layer_cache(self, spec: PageTableSpec, *, dtype) -> KvPageCache:
        """Allocate the interleaved paged KV cache for one serving layer."""
        if _context_axis() is not None:
            raise ValueError("Snowball paged inference requires context_axis_size=1")
        cfg = self.config
        if cfg.inference_kv_sharding == EXPERT_LOCAL_KV_SHARDING:
            axes = (
                Axis("page", spec.num_pages),
                Axis("slot", spec.page_size),
                Axis("kv_head", 2 * cfg.num_kv_heads),
                Axis("head_size", cfg.inferred_head_dim),
            )
            pages = jnp.zeros(tuple(axis.size for axis in axes), dtype=dtype, out_sharding=P("expert"))
            return KvPageCache(hax.named(pages, axes))
        kv_axis, kv_head_count = _inference_kv_layout(cfg)
        kv_heads, head_size = Axis("kv_head", kv_head_count), Axis("head_size", cfg.inferred_head_dim)
        page = KvPageCache.init(spec, kv_heads, head_size, dtype=dtype).kv_pages
        # Interleaved K/V heads stay adjacent within each tensor-parallel shard.
        pages = reshard(page.array, P(None, None, kv_axis, None))
        return KvPageCache(hax.named(pages, page.axes))

    def decode(
        self,
        input_ids: NamedArray,
        kv_cache: SnowballDecodeCache,
        batch_info: PageBatchInfo,
        pos_ids: NamedArray,
        *,
        key=None,
        max_active_tokens: int | None = None,
        window_batch_info: PageBatchInfo | None = None,
    ) -> tuple[NamedArray, SnowballDecodeCache]:
        """Prefill or decode using the existing two-value generation protocol.

        `max_active_tokens` is a static bound on the number of valid packed rows.
        """
        logits, caches, _ = self._decode(
            input_ids,
            kv_cache,
            batch_info,
            pos_ids,
            key=key,
            capture_routes=False,
            max_active_tokens=max_active_tokens,
            window_batch_info=window_batch_info,
        )
        return logits, caches

    def decode_with_route_captures(
        self,
        input_ids: NamedArray,
        kv_cache: SnowballDecodeCache,
        batch_info: PageBatchInfo,
        pos_ids: NamedArray,
        *,
        sample_indices: NamedArray | None = None,
        max_active_tokens: int | None = None,
        window_batch_info: PageBatchInfo | None = None,
    ) -> tuple[NamedArray, SnowballDecodeCache, SnowballDecodeRouteCaptureBatch]:
        """Return the logits, cache and expert assignments from one serving forward."""
        logits, caches, captures = self._decode(
            input_ids,
            kv_cache,
            batch_info,
            pos_ids,
            capture_routes=True,
            sample_indices=sample_indices,
            max_active_tokens=max_active_tokens,
            window_batch_info=window_batch_info,
        )
        assert captures is not None
        return logits, caches, captures

    def decode_for_sampling(
        self,
        input_ids: NamedArray,
        kv_cache: SnowballDecodeCache,
        batch_info: PageBatchInfo,
        pos_ids: NamedArray,
        sample_indices: NamedArray,
        *,
        window_batch_info: PageBatchInfo | None = None,
    ) -> tuple[NamedArray, SnowballDecodeCache]:
        """Prefill the cache and project only the rows needed by the sampler."""
        if self.config.projection_implementation != "native":
            raise ValueError("Selected-row decoding requires Snowball's native projection")
        logits, caches, _ = self._decode(
            input_ids,
            kv_cache,
            batch_info,
            pos_ids,
            capture_routes=False,
            sample_indices=sample_indices,
            window_batch_info=window_batch_info,
        )
        return logits, caches

    @named_call
    def _decode(
        self,
        input_ids: NamedArray,
        kv_cache: SnowballDecodeCache,
        batch_info: PageBatchInfo,
        pos_ids: NamedArray,
        *,
        key=None,
        capture_routes: bool,
        sample_indices: NamedArray | None = None,
        max_active_tokens: int | None = None,
        window_batch_info: PageBatchInfo | None = None,
    ) -> tuple[NamedArray, SnowballDecodeCache, SnowballDecodeRouteCaptureBatch | None]:
        """Prefill or decode packed sequences using absolute positions and paged KV state.

        Tokens occupy a flat position axis, with a valid prefix described by batch_info.
        Expert-parallel inference uses dropless ring dispatch so unrelated requests and
        padded tokens cannot change a token's routed result.
        """
        if input_ids.ndim != 1 or pos_ids.axes != input_ids.axes:
            raise ValueError("Snowball decode requires matching flat token and position arrays")
        num_layers = len(self.transformer.blocks)
        num_caches = len(kv_cache) if isinstance(kv_cache, ListCache) else kv_cache.kv_pages.axis_size("layer")
        if num_caches != num_layers:
            raise ValueError("Snowball decode requires one KV cache per transformer layer")
        # Small prefill batches can reuse static layer operands. Large batches
        # use scan to keep compilation bounded.
        unroll_prefill = (
            self.config.inference_decode_implementation == "unrolled_split_cache"
            and input_ids.array.shape[0] <= self.config.inference_max_unrolled_prefill_tokens
        )
        unroll = self.config.inference_decode_implementation != "scan" and (sample_indices is None or unroll_prefill)
        expert_size = _mesh_axis_size(_current_mesh(), "expert")
        replicated_token = (
            self.config.inference_decode_token_layout == "replicated"
            and self.config.inference_expert_implementation == "split"
            and self.config.projection_implementation == "native"
            and self.config.shared_attention_implementation == "native"
            and max_active_tokens == 1
            and expert_size > 1
            and sample_indices is None
        )
        tokens = (
            reshard(input_ids.array[:1, None], P())
            if replicated_token
            else reshard(input_ids.array[:, None], P(_BATCH_AXES, None))
        )
        positions = reshard(pos_ids.array[:1], P()) if replicated_token else pos_ids.array
        hidden = self.transformer.token_embed.at[tokens].get(
            out_sharding=P() if replicated_token else _activation_spec()
        )
        hidden = self.transformer.embed_gated_norm(self.transformer.embed_norm(hidden))
        attention_phase: Literal["prefill", "decode"] = "decode" if sample_indices is None else "prefill"
        local_decode = self.config.inference_kv_sharding == EXPERT_LOCAL_KV_SHARDING and attention_phase == "decode"
        token_valid = (
            batch_info.seq_lens.array > 0 if local_decode else jnp.arange(tokens.shape[0]) < batch_info.num_new_tokens
        )
        expert_implementation: SnowballDecodeExpertImplementation = "grouped"
        if expert_size > 1:
            if self.config.inference_expert_implementation == "separate" or (
                sample_indices is not None and jax.default_backend() == "tpu"
            ):
                expert_implementation = "separate"
            elif sample_indices is None and (replicated_token or tokens.shape[0] == expert_size):
                expert_implementation = self.config.inference_expert_implementation
        fused_append_limit = FUSED_KV_APPEND_MAX_TOKENS if sample_indices is None else FUSED_KV_PREFILL_MAX_TOKENS
        kv_append = self.config.inference_kv_append if tokens.shape[0] <= fused_append_limit else "separate"
        if kv_append == "fused" and (
            self.config.inference_attention_implementation != "tpu_v3"
            or self.config.shared_attention_implementation != "native"
        ):
            raise ValueError("Fused Snowball KV append requires native tpu_v3 attention")

        def inference_block(block):
            if expert_size == 1:
                return block
            experts = dataclasses.replace(
                block.mlp.expert_mlp, implementation="ring", capacity_factor=float(expert_size)
            )
            return eqx.tree_at(lambda b: b.mlp.expert_mlp, block, experts)

        def layer_forward(x, cache, block, use_long, layer_info):
            attn_in = block.attn_gated_norm(block.rms_attn(x))
            if isinstance(use_long, bool) or num_layers == 1:
                attn_out, cache = block.attn.decode(
                    attn_in,
                    cache,
                    layer_info,
                    positions,
                    use_long=True if num_layers == 1 else use_long,
                    kv_append=kv_append,
                    max_active_tokens=max_active_tokens,
                    replicated_token=replicated_token,
                    phase=attention_phase,
                )
            else:
                attn_out, cache = jax.lax.cond(
                    use_long,
                    lambda _: block.attn.decode(
                        attn_in,
                        cache,
                        layer_info,
                        positions,
                        use_long=True,
                        kv_append=kv_append,
                        max_active_tokens=max_active_tokens,
                        replicated_token=replicated_token,
                        phase=attention_phase,
                    ),
                    lambda _: block.attn.decode(
                        attn_in,
                        cache,
                        layer_info,
                        positions,
                        use_long=False,
                        kv_append=kv_append,
                        max_active_tokens=max_active_tokens,
                        replicated_token=replicated_token,
                        phase=attention_phase,
                    ),
                    operand=None,
                )
            x = x + attn_out
            mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
            routed = block.mlp._forward(
                mlp_in,
                False,
                token_valid,
                capture_routes=capture_routes,
                expert_implementation=expert_implementation,
                max_active_tokens=max_active_tokens,
            )
            x = x + (routed.output + block.shared(mlp_in, replicated_token=replicated_token))
            return x, cache, routed.capture

        captures = []
        if isinstance(kv_cache, ListCache):
            if not unroll:
                raise ValueError("Per-layer KV buffers require unrolled Snowball decode")
            updated = []
            for layer, (block, cache) in enumerate(zip(self.transformer.blocks, kv_cache, strict=True)):
                use_long = is_long_attention_layer(layer, num_layers)
                layer_info = window_batch_info if window_batch_info is not None and not use_long else batch_info
                hidden, layer_cache, capture = layer_forward(
                    hidden, cache, inference_block(block), use_long, layer_info
                )
                updated.append(layer_cache)
                if capture is not None:
                    captures.append(capture)
            caches = ListCache(tuple(updated))
        else:
            cache_axes = kv_cache.kv_pages.axes[1:]

            def layer_step(carry, layer_data):
                x, pages = carry
                layer, block, use_long = layer_data
                layer_pages = jax.lax.dynamic_index_in_dim(pages, layer, keepdims=False)
                cache = KvPageCache(hax.named(layer_pages, cache_axes))
                layer_info = window_batch_info if window_batch_info is not None and use_long is False else batch_info
                x, cache, capture = layer_forward(x, cache, block, use_long, layer_info)
                pages = jax.lax.dynamic_update_index_in_dim(pages, cache.kv_pages.array, layer, axis=0)
                return (x, pages), capture

            state = (hidden, kv_cache.kv_pages.array)
            if unroll:
                for layer, block in enumerate(self.transformer.blocks):
                    state, capture = layer_step(
                        state, (layer, inference_block(block), is_long_attention_layer(layer, num_layers))
                    )
                    if capture is not None:
                        captures.append(capture)
            else:
                stacked = jax.tree_util.tree_map(lambda *layers: jnp.stack(layers), *self.transformer.blocks)
                state, stacked_captures = jax.lax.scan(
                    layer_step,
                    state,
                    (jnp.arange(num_layers), inference_block(stacked), long_attention_layer_mask(num_layers)),
                )
                if stacked_captures is not None:
                    captures.extend(jax.tree.map(lambda x: x[layer], stacked_captures) for layer in range(num_layers))
            hidden, cache_pages = state
            caches = StackedKvPageCache(hax.named(cache_pages, kv_cache.kv_pages.axes))
        hidden = self.transformer.final_gated_norm(self.transformer.final_norm(hidden))
        if sample_indices is not None:
            hidden = hidden[:, 0].at[sample_indices.array].get(out_sharding=P())
            logits = jnp.einsum("pd,dv->pv", hidden, self.transformer.output_proj, out_sharding=P())
            logits = hax.named(logits, (*sample_indices.axes, self.Vocab))
        else:
            if self.config.projection_implementation == "fixed_schedule":
                logits = _fixed_schedule_projection(hidden, self.transformer.output_proj)
            else:
                logits = jnp.einsum(
                    "bsd,dv->bsv",
                    hidden,
                    self.transformer.output_proj,
                    out_sharding=P(None, None, "model") if replicated_token else _activation_spec("model"),
                )
            if replicated_token:
                logits = jnp.pad(logits, ((0, input_ids.size - 1), (0, 0), (0, 0)))
            logits = hax.named(logits[:, 0], (*input_ids.axes, self.Vocab))
        if not capture_routes:
            return logits, caches, None
        assert len(captures) == num_layers
        if replicated_token:
            padding = (0, input_ids.size - 1)
            captures = [
                jax.tree.map(lambda x: jnp.pad(x, (padding, *((0, 0),) * (x.ndim - 1))), capture)
                for capture in captures
            ]
            token_valid = jnp.pad(token_valid, (padding,))
        return (
            logits,
            caches,
            SnowballDecodeRouteCaptureBatch(tuple(captures), input_ids.array, pos_ids.array, token_valid, batch_info),
        )

    # --- state dict (bidirectional HF serialization) ---
    def to_state_dict(self, prefix: Optional[str] = None) -> StateDict:
        return snowball_to_state_dict(self.transformer, prefix=prefix)

    def from_state_dict(self, state_dict: StateDict, prefix: Optional[str] = None) -> "SnowballLMHeadModel":
        new_tf = snowball_from_state_dict(self.transformer, state_dict, prefix=prefix)
        return SnowballLMHeadModel(new_tf, self._config)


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


def _get_expert_bank(
    state_dict: StateDict, prefix: str | None, layer: str, projection: str, num_experts: int
) -> jax.Array:
    name = f"{layer}.mlp.experts.{projection}.weight"
    if _with_prefix(prefix, name) in state_dict:
        return _get(state_dict, prefix, name)
    return jnp.stack(
        [
            _get(state_dict, prefix, f"{layer}.mlp.experts.{expert}.{projection}.weight")
            for expert in range(num_experts)
        ]
    )


def snowball_embeddings_from_state_dict(
    template: SnowballTransformer, state_dict: StateDict, prefix: Optional[str] = None
) -> SnowballTransformer:
    """Load canonical HF embeddings weights into the current mesh."""
    g = lambda name: _get(state_dict, prefix, name)  # noqa: E731
    m = template
    m = eqx.tree_at(lambda t: t.token_embed, m, _reshard_for_init(g("model.embed_tokens.weight"), Pembed_vocab))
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
    m = eqx.tree_at(lambda t: t.output_proj, m, _reshard_for_init(_T(g("lm_head.weight")), Plm_head))

    return m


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
    experts = m.mlp.expert_mlp
    num_experts = m.mlp.cfg.num_experts
    loaded_experts = dataclasses.replace(
        experts,
        w_gate=_reshard(_T(_get_expert_bank(state_dict, prefix, p, "gate_proj", num_experts)), _EXPERT_GATE_UP_SPEC),
        w_up=_reshard(_T(_get_expert_bank(state_dict, prefix, p, "up_proj", num_experts)), _EXPERT_GATE_UP_SPEC),
        w_down=_reshard(_T(_get_expert_bank(state_dict, prefix, p, "down_proj", num_experts)), _EXPERT_DOWN_SPEC),
    )
    if experts.w_up is None:
        loaded_experts = loaded_experts.with_packed_gate_up()
    m = eqx.tree_at(lambda t: t.mlp.expert_mlp, m, loaded_experts)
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
    return _reshard_for_init(arr, P(None, None))


def _reshard(arr: jax.Array, spec: P) -> jax.Array:
    return _reshard_for_init(arr, spec)


# Register the HF config so ``AutoConfig.from_pretrained`` resolves ``grug_moe`` without remote code.
AutoConfig.register(GRUG_MOE_MODEL_TYPE, GrugMoeHfConfig, exist_ok=True)


__all__ = [
    "GRUG_MOE_ARCHITECTURE",
    "GRUG_MOE_MODEL_TYPE",
    "GrugMoeHfConfig",
    "SnowballConfig",
    "SnowballDecodeRouteCaptureBatch",
    "SnowballLMHeadModel",
    "snowball_from_state_dict",
    "snowball_to_state_dict",
]
