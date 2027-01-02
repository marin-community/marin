# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Normal Levanter LM boundaries around the array-only Llama implementation."""

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Final, Mapping, Optional, cast

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
from haliax import Axis, NamedArray
from haliax.jax_utils import maybe_rng_split
from haliax.nn.scan import ScanCheckpointPolicy as NamedScanCheckpointPolicy
from haliax.partitioning import round_axis_for_partitioning
from haliax.state_dict import ModuleWithStateDictSerialization
from jax.sharding import AbstractMesh, Mesh, PartitionSpec as P, get_abstract_mesh, reshard
from jaxtyping import PRNGKeyArray
from transformers import PreTrainedTokenizerBase
from transformers import PretrainedConfig as HfConfig
from transformers import LlamaConfig as HfLlamaConfig

from levanter.compat.hf_checkpoints import HfLmCheckpointConverter
from levanter.compat.hf_config import RepoRef, hf_rope_config
from levanter.data.text.examples import LmExample
from levanter.data.text.named_examples import grug_attention_mask_from_named
from levanter.grug.attention import AttentionMask as RawAttentionMask
from levanter.layers.attention import AttentionBackend, AttentionMask
from levanter.layers.scan_checkpoint import ScanCheckpointPolicy
from levanter.layers.rotary import (
    DefaultRotaryEmbeddingsConfig,
    Llama3RotaryEmbeddingsConfig,
    RotaryEmbeddingsConfig,
    YarnRotaryEmbeddingsConfig,
)
from levanter.models.llama import LlamaConfig
from levanter.sharding import partition_spec_of
from levanter.models.llama_native import (
    NATIVE_LLAMA_MODEL_TYPE,
    NativeLlamaConfig,
    NativeLlamaModel,
    NativeLlamaSharding,
)
from levanter.models.lm_model import LmConfig, LmHeadModel, ModelPlacement
from levanter.tokenizers import MarinTokenizer


_FSDP_AXIS = "data"
_TENSOR_PARALLEL_AXIS = "model"
_REFERENCE_ATTENTION: Final = "reference"


@LmConfig.register_subclass(NATIVE_LLAMA_MODEL_TYPE)
@dataclass(frozen=True)
class NativeLlamaLmConfig(LlamaConfig):
    """Llama training configuration with raw-array parameters and explicit placement.

    The default attention backend is the portable reference implementation.
    Select ``splash`` explicitly to use the native TPU Splash implementation.
    """

    def __post_init__(self):
        super().__post_init__()
        if not self.scan_layers:
            raise ValueError("llama_native requires scan_layers: true")
        if self.attn_backend not in (
            None,
            AttentionBackend.DEFAULT,
            AttentionBackend.VANILLA,
            AttentionBackend.SPLASH,
        ):
            raise ValueError("llama_native supports vanilla/reference or splash attention")
        if self.flash_attention_block_size is not None:
            raise ValueError("llama_native does not support flash_attention_block_size")
        if not isinstance(
            self.rope, (DefaultRotaryEmbeddingsConfig, Llama3RotaryEmbeddingsConfig, YarnRotaryEmbeddingsConfig)
        ):
            raise ValueError(f"Unsupported llama_native RoPE configuration: {type(self.rope).__name__}")
        self.native_config(1)

    @property
    def requires_explicit_mesh_axes(self) -> bool:
        return True

    @property
    def owns_parameter_placement(self) -> bool:
        return True

    def vocab_axis_for_mesh(self, Vocab: Axis, placement: ModelPlacement) -> Axis:
        mesh = get_abstract_mesh()
        sharding = NativeLlamaSharding.from_mesh(mesh)
        batch = placement.batch_axes
        batch_axes = (batch,) if isinstance(batch, str) else batch or ()
        if tuple(axis for axis in batch_axes if mesh.shape[axis] > 1) != tuple(
            axis for axis in sharding.batch_axes if mesh.shape[axis] > 1
        ):
            raise ValueError("llama_native requires the standard data-parallel batch axes")
        if placement.compute_mapping.get("position") is not None:
            raise ValueError("llama_native does not support sequence parallelism")
        if placement.compute_mapping.get("embed") is not None:
            raise ValueError("llama_native gathers the FSDP embed dimension for computation")
        if placement.parameter_mapping.get("embed", _FSDP_AXIS) != _FSDP_AXIS:
            raise ValueError("llama_native uses the data axis for FSDP")
        for mapping in (placement.compute_mapping, placement.parameter_mapping):
            for dimension in ("mlp", "heads", "kv_head", "vocab"):
                if mapping.get(dimension, _TENSOR_PARALLEL_AXIS) != _TENSOR_PARALLEL_AXIS:
                    raise ValueError(f"llama_native uses the model axis for {dimension}")
        return round_axis_for_partitioning(Vocab, {Vocab.name: sharding.model_axis})

    @property
    def model_type(self) -> type["NativeLlamaLmHeadModel"]:  # pyrefly: ignore[bad-override]
        return NativeLlamaLmHeadModel

    @classmethod
    def from_hf_config(cls, hf_config: HfConfig) -> "NativeLlamaLmConfig":
        named_config = LlamaConfig.from_hf_config(hf_config)
        fields = {field.name: getattr(named_config, field.name) for field in dataclasses.fields(named_config)}
        fields["head_dim"] = hf_config.head_dim
        config = cls(**fields)
        config.validate_hf_config(hf_config)
        return config

    def validate_hf_export(self) -> None:
        """Require the standard HF Llama normalization and bias conventions."""
        if (
            self.hybrid_norm
            or self.input_embedding_norm
            or self.use_qk_norm
            or not self.use_layer_norm_weight
            or self.use_bias
        ):
            raise ValueError("llama_native HF export requires standard weighted RMSNorm and bias-free projections")

    def to_hf_config(self, vocab_size: int, config_overrides: Optional[dict] = None) -> HfLlamaConfig:
        self.validate_hf_export()
        # Reuse the architecture translation without its untyped legacy linear
        # scaling dictionary, then emit matching Transformers 4/5 RoPE metadata.
        unscaled = dataclasses.replace(self, rope=DefaultRotaryEmbeddingsConfig(theta=self.rope.theta))
        fields = LlamaConfig.to_hf_config(unscaled, vocab_size).to_dict()
        _, scaling = self.rope.to_hf_config()
        if isinstance(self.rope, DefaultRotaryEmbeddingsConfig):
            scaling = None if self.rope.factor == 1 else {"rope_type": "linear", "factor": self.rope.factor}
        elif isinstance(self.rope, YarnRotaryEmbeddingsConfig):
            assert scaling is not None
            scaling["attention_factor"] = self.rope.attention_factor
        fields.update(
            architectures=["LlamaForCausalLM"],
            head_dim=self.actual_head_size,
            rope_theta=self.rope.theta,
            rope_scaling=scaling,
            rope_parameters={"rope_theta": self.rope.theta, **(scaling or {"rope_type": "default"})},
        )
        fields.update(config_overrides or {})
        return HfLlamaConfig.from_dict(fields)

    def hf_checkpoint_converter(
        self,
        ref_checkpoint: RepoRef | str | None = None,
        *,
        tokenizer: MarinTokenizer | PreTrainedTokenizerBase | None = None,
    ) -> HfLmCheckpointConverter:
        return HfLmCheckpointConverter(
            type(self),
            reference_checkpoint=self.reference_checkpoint if ref_checkpoint is None else ref_checkpoint,
            HfConfigClass=HfLlamaConfig,
            tokenizer=tokenizer if tokenizer is not None else self.tokenizer,
        )

    def hf_checkpoint_converter_for_source(
        self,
        ref: RepoRef | str | None,
        tokenizer: MarinTokenizer | PreTrainedTokenizerBase,
        *,
        check_tokenizer: bool = False,
    ) -> HfLmCheckpointConverter:
        # The data tokenizer is authoritative for native initialization. Only
        # compare against a tokenizer explicitly configured on the model.
        if check_tokenizer and self.tokenizer is not None:
            self.hf_checkpoint_converter().warn_if_tokenizer_mismatch(tokenizer)
        return self.hf_checkpoint_converter(ref, tokenizer=tokenizer)

    def with_hf_architecture(self, converter: HfLmCheckpointConverter) -> "NativeLlamaLmConfig":
        # Replace the architecture while preserving the caller's runtime and source settings.
        loaded = type(self).from_hf_config(converter.default_hf_config)
        return dataclasses.replace(
            loaded,
            attn_backend=self.attn_backend,
            gradient_checkpointing=self.gradient_checkpointing,
            scan_layers=self.scan_layers,
            flash_attention_block_size=self.flash_attention_block_size,
            upcast_attn=self.upcast_attn,
            reference_checkpoint=str(converter.reference_checkpoint),
            tokenizer=self.tokenizer,  # The converter is bound to the data tokenizer separately.
        )

    def hf_checkpoint_vocab(self, hf_config: HfConfig, tokenizer_vocab: Axis) -> Axis:
        self.validate_hf_config(hf_config)
        if tokenizer_vocab.size > hf_config.vocab_size:
            raise ValueError("Tokenizer vocabulary exceeds the native HF checkpoint vocabulary")
        return tokenizer_vocab.resize(hf_config.vocab_size)

    def validate_hf_config(self, hf_config: HfConfig) -> None:
        """Reject HF architectures whose weights would change meaning under this configuration."""
        if hf_config.model_type != "llama":
            raise ValueError("llama_native HF initialization requires a Llama checkpoint")
        if (
            self.hybrid_norm
            or self.input_embedding_norm
            or self.use_qk_norm
            or not self.use_layer_norm_weight
            or any(getattr(hf_config, name, False) for name in ("hybrid_norm", "input_embedding_norm", "use_qk_norm"))
            or not getattr(hf_config, "use_layer_norm_weight", True)
        ):
            raise ValueError("llama_native HF initialization requires standard weighted RMSNorm")
        # The native use_bias also enables norm biases, which standard HF Llama
        # does not serialize even when attention_bias or mlp_bias is enabled.
        if self.use_bias or hf_config.attention_bias or hf_config.mlp_bias:
            raise ValueError("llama_native HF initialization supports only bias-free Llama")
        if hf_config.attention_dropout != 0:
            raise ValueError("llama_native HF initialization does not support attention dropout")
        expected = {
            "hidden_size": self.hidden_dim,
            "intermediate_size": self.intermediate_dim,
            "num_hidden_layers": self.num_layers,
            "num_attention_heads": self.num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "head_dim": self.actual_head_size,
            "tie_word_embeddings": self.tie_word_embeddings,
            "hidden_act": self.activation_function.value,
            "rms_norm_eps": self.layer_norm_epsilon,
        }
        for name, value in expected.items():
            actual = getattr(hf_config, name)
            if actual != value:
                raise ValueError(f"llama_native HF {name} mismatch: checkpoint={actual}, configured={value}")
        theta, scaling = hf_rope_config(hf_config)
        if getattr(hf_config, "partial_rotary_factor", 1.0) != 1.0 or (
            scaling is not None and scaling.get("partial_rotary_factor", 1.0) != 1.0
        ):
            raise ValueError("llama_native HF initialization requires full-head RoPE")
        rope_type = (scaling.get("rope_type") or scaling.get("type") or "default") if scaling else "default"
        if rope_type == "default" and scaling is not None and scaling.get("factor", 1.0) != 1.0:
            raise ValueError("llama_native HF default RoPE ignores factor; scaled RoPE must declare linear")
        rope = RotaryEmbeddingsConfig.from_hf_config(theta, scaling)
        if rope != self.rope:
            raise ValueError("llama_native HF RoPE parameters must match the configured RoPE")
        if isinstance(rope, YarnRotaryEmbeddingsConfig) and scaling is not None:
            if not scaling.get("truncate", True):
                raise ValueError("llama_native HF YaRN requires the integer correction ramp")
            expected_factor = rope.attention_factor
            attention_factor = scaling.get("attention_factor")
            if attention_factor is None:
                mscale, mscale_all_dim = scaling.get("mscale"), scaling.get("mscale_all_dim")
                attention_factor = (
                    dataclasses.replace(rope, mscale=mscale).attention_factor
                    / dataclasses.replace(rope, mscale=mscale_all_dim).attention_factor
                    if mscale and mscale_all_dim
                    else dataclasses.replace(rope, mscale=1.0).attention_factor
                )
            if attention_factor != expected_factor:
                raise ValueError("llama_native HF YaRN attention factor does not match the configured RoPE")

    def validate_sharding(
        self, sharding: NativeLlamaSharding, mesh: Mesh | AbstractMesh, vocab_size: int | None = None
    ) -> None:
        self.native_config(vocab_size or 1).validate_sharding(sharding, mesh, vocab_size)

    def checkpoint_vocab_size(self, metadata: Mapping[str, Any]) -> int | None:
        return self.native_config(1).checkpoint_vocab_size(metadata)

    def native_config(self, vocab_size: int) -> NativeLlamaConfig:
        """Resolve tokenizer vocabulary and the supported architecture fields."""
        fields = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(NativeLlamaConfig)
            if field.name not in {"vocab_size", "rope", "attention_implementation"}
        }
        if isinstance(self.gradient_checkpointing, NamedScanCheckpointPolicy):
            fields["gradient_checkpointing"] = ScanCheckpointPolicy(**dataclasses.asdict(self.gradient_checkpointing))
        return NativeLlamaConfig(
            vocab_size=vocab_size,
            rope=self.rope,
            attention_implementation=(
                "tpu_splash" if self.attn_backend == AttentionBackend.SPLASH else _REFERENCE_ATTENTION
            ),
            **fields,
        )

    def build(  # pyrefly: ignore[bad-override]  # This config selects a different LmHeadModel implementation.
        self, Vocab: Axis, *, key: PRNGKeyArray
    ) -> "NativeLlamaLmHeadModel":
        return NativeLlamaLmHeadModel.init(Vocab, self, key=key)


class NativeLlamaLmHeadModel(ModuleWithStateDictSerialization, LmHeadModel[NativeLlamaLmConfig]):
    """Named input/loss/evaluation boundary; every model parameter is a raw array."""

    native: NativeLlamaModel
    _config: NativeLlamaLmConfig = eqx.field(static=True)

    @property
    def config(self) -> NativeLlamaLmConfig:
        return self._config

    @property
    def Vocab(self) -> Axis:
        return Axis("vocab", self.native.config.vocab_size)

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        return self.native.config.checkpoint_metadata()

    @property
    def _batch_partition(self) -> tuple[str, ...] | None:
        mesh = get_abstract_mesh()
        return tuple(axis for axis in self.native.sharding.batch_axes if mesh.shape[axis] > 1) or None

    @classmethod
    def init(
        cls,
        Vocab: Axis,
        config: NativeLlamaLmConfig,
        *,
        key: PRNGKeyArray,
    ) -> "NativeLlamaLmHeadModel":
        mesh = get_abstract_mesh()
        sharding = NativeLlamaSharding.from_mesh(mesh)
        config.validate_sharding(sharding, mesh, Vocab.size)
        return cls(config.native_config(Vocab.size).build(key=key, sharding=sharding), config)

    def _attention_mask(
        self, mask: AttentionMask | NamedArray | None, token_axes: tuple[Axis, ...]
    ) -> RawAttentionMask | jax.Array:
        if mask is None:
            # The normal LM API treats None as unmasked. The raw model's default
            # is causal, so represent the unmasked case explicitly.
            return RawAttentionMask()
        Pos = token_axes[-1]
        KeyPos = Pos.alias(self.KeyPos.name)
        batch_axes = token_axes[:-1]
        dense = mask if isinstance(mask, NamedArray) else None
        if isinstance(mask, AttentionMask):
            if (
                mask.causal_offset is not None
                or mask.explicit_mask is not None
                or mask.bidirectional_window is not None
            ):
                dense = mask.materialize(Pos, KeyPos)
            else:
                if mask.segment_ids is not None:
                    query, key = mask.segment_ids
                    query = query.broadcast_to((*batch_axes, Pos))
                    if key.has_axis(Pos.name):
                        key = key.rename({Pos.name: KeyPos.name})
                    key = key.broadcast_to((*batch_axes, KeyPos))
                    mask = dataclasses.replace(mask, segment_ids=(query, key))
                return grug_attention_mask_from_named(mask)
        if self.native.config.attention_implementation != _REFERENCE_ATTENTION:
            raise ValueError(
                "Dense, offset and bidirectional attention masks require llama_native reference attention"
            )
        assert dense is not None
        # Named masks use truth values; raw attention also accepts additive biases.
        return dense.astype(jnp.bool_).broadcast_to((*batch_axes, Pos, KeyPos)).array

    def activations(
        self,
        input_ids: NamedArray,
        attn_mask: Optional[AttentionMask | NamedArray] = None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        Pos = input_ids.resolve_axis(self.Pos.name)
        ordered = input_ids.rearrange((..., Pos))
        if ordered.ndim not in (1, 2):
            raise ValueError("llama_native expects tokens with position and at most one batch axis")
        tokens = ordered.array
        unbatched = tokens.ndim == 1
        if unbatched:
            # Keep the unbatched LM API usable on a data-sharded model. Identical
            # examples occupy each batch partition; only one output is returned.
            batch_size = math.prod(get_abstract_mesh().shape[axis] for axis in self.native.sharding.batch_axes)
            tokens = jnp.broadcast_to(tokens, (batch_size, tokens.shape[0]))
        positions = None
        if pos_ids is not None:
            positions = pos_ids.broadcast_to(ordered.axes).array
            if unbatched:
                positions = jnp.broadcast_to(positions, tokens.shape)
        mask = self._attention_mask(attn_mask, ordered.axes)
        hidden = self.native.activations(
            tokens,
            mask,
            pos_ids=positions,
            key=key,
        )
        if unbatched:
            # Gather before removing the data-sharded dimension so its transpose
            # restores the original cotangent layout, including unit mesh axes.
            hidden = reshard(hidden, P(None, None, None))[0]
        else:
            hidden = reshard(hidden, P(self._batch_partition, None, None))
        return hax.named(hidden, (*ordered.axes, self.Embed)).rearrange((*input_ids.axes, self.Embed))

    def get_lm_head(self) -> NamedArray:
        # The shared CE kernel partitions examples and requires a complete head
        # on each participant. Storage remains FSDP/tensor-parallel.
        return hax.named(reshard(self.native.get_lm_head(), P(None, None)), (self.Vocab, self.Embed))

    def compute_next_token_loss(
        self,
        example: LmExample,
        *,
        batch_axis: str = "batch",
        key=None,
        reduction: Optional[hax.ReductionFunction] = cast(hax.ReductionFunction, hax.mean),
        reduction_axis: Optional[hax.AxisSelection] = None,
        logsumexp_weight: Optional[float] = None,
        loss_dtype: Optional[jnp.dtype] = jnp.float32,
        logit_soft_cap: Optional[float] = None,
    ):
        spec = P(self._batch_partition, None) if example.tokens.ndim == 2 else P(None)
        tokens = reshard(example.tokens, spec)
        weights = reshard(example.loss_weight, spec)
        if (
            tokens.ndim == 2
            and reduction_axis is None
            and logit_soft_cap is None
            and reduction in (None, hax.mean, hax.sum)
        ):
            loss = self.native.next_token_loss(
                tokens,
                weights,
                mask=example.attn_mask,
                key=key,
                logsumexp_weight=logsumexp_weight,
                loss_dtype=loss_dtype or jnp.float32,
                reduction="none" if reduction is None else "mean" if reduction is hax.mean else "sum",
            )
            if reduction is None:
                original = partition_spec_of(example.tokens)
                return reshard(loss, original if original is not None else spec)
            return loss

        # Named reductions can select individual axes.
        mapping = {batch_axis: self._batch_partition} if self._batch_partition is not None else {}
        with hax.axis_mapping(mapping):
            return super().compute_next_token_loss(
                dataclasses.replace(example, tokens=tokens, loss_weight=weights),
                batch_axis=batch_axis,
                key=key,
                reduction=reduction,
                reduction_axis=reduction_axis,
                logsumexp_weight=logsumexp_weight,
                loss_dtype=loss_dtype,
                logit_soft_cap=logit_soft_cap,
            )

    def resize_vocab(self, new_size: int, key: Optional[PRNGKeyArray] = None) -> "NativeLlamaLmHeadModel":
        if new_size == self.Vocab.size:
            return self
        embed_key, head_key = maybe_rng_split(key, 2)
        # The existing resize helper concatenates old rows with padding. Gather
        # its resize axis so both pieces share a layout, then restore storage.
        embeddings = hax.named(
            reshard(self.native.token_embeddings, P(None, self.native.sharding.fsdp_axis)), (self.Vocab, self.Embed)
        )
        embeddings = hax.tree_util.resize_axis(embeddings, self.Vocab, new_size, key=embed_key)
        head = self.native.lm_head
        if head is not None:
            weight = hax.tree_util.resize_axis(self.get_lm_head(), self.Vocab, new_size, key=head_key)
            head = dataclasses.replace(head, weight=reshard(weight.array, self.native.sharding.column_storage))
        native = dataclasses.replace(
            self.native,
            token_embeddings=reshard(embeddings.array, self.native.sharding.column_storage),
            lm_head=head,
            config=dataclasses.replace(self.native.config, vocab_size=new_size),
        )
        return dataclasses.replace(self, native=native)

    def to_state_dict(self, prefix: str | None = None) -> dict[str, jax.Array]:
        return self.native.to_state_dict(prefix)

    def from_state_dict(self, state_dict, prefix: str | None = None) -> "NativeLlamaLmHeadModel":
        return dataclasses.replace(self, native=self.native.from_state_dict(state_dict, prefix))
