# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import abc
import dataclasses
from dataclasses import dataclass
from typing import Any, Generic, Mapping, Optional, Protocol, Type, TypeVar, cast

import draccus
from draccus.parsers.decoding import decode_dataclass
import equinox as eqx
import jax
import jax.numpy as jnp
import haliax.nn as hnn
from haliax.jax_utils import maybe_rng_split
from haliax.partitioning import ResourceMapping, round_axis_for_partitioning
from jaxtyping import PRNGKeyArray
from typing_extensions import Self

import haliax as hax
from haliax import Axis, NamedArray, NamedOrNumeric

from levanter.data.text.examples import LmExample
from levanter.data.text.named_examples import named_lm_inputs
from levanter.layers.attention import AttentionMask
from levanter.metrics import Metric
from levanter.models.loss import maybe_fused_next_token_loss


LmConfigT = TypeVar("LmConfigT", bound="LmConfig")
LmT = TypeVar("LmT", bound="LmHeadModel")


def _decode_scan_policy(policy: str | dict | bool):
    if isinstance(policy, dict):
        return decode_dataclass(hax.ScanCheckpointPolicy, policy)
    return hax.ScanCheckpointPolicy.from_bool_or_str(policy)


draccus.decode.register(hax.ScanCheckpointPolicy, _decode_scan_policy)
draccus.encode.register(hax.ScanCheckpointPolicy, lambda policy: policy)


class SupportsResizeEmbeddings(Protocol):
    """Embedding module that can grow or shrink its vocabulary axis."""

    def resize_embeddings(self, new_size: int, key: Optional[PRNGKeyArray] = None) -> Self: ...


EmbeddingsT = TypeVar("EmbeddingsT", bound=SupportsResizeEmbeddings)


def resize_embeddings_and_lm_head(
    Vocab: Axis,
    embeddings: EmbeddingsT,
    lm_head: Optional[hnn.Linear],
    new_size: int,
    key: Optional[PRNGKeyArray] = None,
) -> tuple[EmbeddingsT, Optional[hnn.Linear]]:
    """Resize the input embeddings and optional (untied) lm_head to ``new_size`` tokens.

    Shared by the standard LM-head model layout where ``embeddings`` exposes ``resize_embeddings``
    and ``lm_head`` is a ``Linear`` whose ``Out`` axis is the vocabulary ``Vocab``. When the head is
    tied to the embeddings (``lm_head is None``), only the embeddings are resized.
    """
    k1, k2 = maybe_rng_split(key, 2)
    new_embeddings = embeddings.resize_embeddings(new_size, key=k1)
    if lm_head is None:
        return new_embeddings, None
    new_lm_matrix = hax.tree_util.resize_axis(lm_head.weight, Vocab, new_size, key=k2)
    new_lm_head = dataclasses.replace(lm_head, Out=Vocab.resize(new_size), weight=new_lm_matrix)
    return new_embeddings, new_lm_head


@dataclass(frozen=True)
class ModelPlacement:
    """Framework mappings available to a model under the active device mesh."""

    parameter_mapping: ResourceMapping
    compute_mapping: ResourceMapping

    @property
    def batch_axes(self):
        return self.compute_mapping.get("batch")

    def evaluation_mapping(self, mesh) -> ResourceMapping:
        """Remove unit mesh axes from the batch placement used by named evaluation."""
        batch = self.batch_axes
        axes = (batch,) if isinstance(batch, str) else batch or ()
        return {**self.compute_mapping, "batch": tuple(axis for axis in axes if mesh.shape[axis] > 1)}


# TODO: for some reason, pyrefly doesn't like the discover_packages_path argument?
@dataclass(frozen=True)
class LmConfig(draccus.PluginRegistry, abc.ABC, Generic[LmT], discover_packages_path="levanter.models"):  # type: ignore
    max_seq_len: int

    @property
    @abc.abstractmethod
    def model_type(cls) -> Type[LmT]:
        pass

    @property
    def KeyPos(self) -> Axis:
        return self.max_Pos.alias("key_position")

    @property
    def max_Pos(self) -> Axis:
        return Axis("position", self.max_seq_len)

    @property
    def requires_explicit_mesh_axes(self) -> bool:
        """Whether this model's forward/sharding needs an ``AxisType.Explicit`` device mesh.

        Models that reshard with ``jax.sharding.reshard(..., out_sharding=)`` over named
        ``PartitionSpec``s (e.g. Snowball/Grug) require explicit mesh axes. The default
        haliax named-axis partitioning does not, so this is ``False`` for most models.
        Consumers that build the mesh (e.g. the marin-serve Levanter backend) read this to
        decide whether to set ``TrainerConfig.use_explicit_mesh_axes``.
        """
        return False

    @property
    def owns_parameter_placement(self) -> bool:
        """Whether checkpoint templates carry the model's complete parameter placement."""
        return False

    def vocab_axis_for_mesh(self, Vocab: Axis, placement: ModelPlacement) -> Axis:
        """Round a fresh model vocabulary to its parameter partition size."""
        return round_axis_for_partitioning(Vocab, placement.parameter_mapping)

    def checkpoint_vocab(self, Vocab: Axis, metadata: Mapping[str, Any]) -> Axis:
        """Use the stored vocabulary after validating the checkpoint architecture."""
        size = self.checkpoint_vocab_size(metadata)
        if size is None:
            return Vocab
        if Vocab.size > size:
            raise ValueError("Tokenizer vocabulary exceeds the checkpoint vocabulary")
        return Vocab.resize(size)

    def checkpoint_vocab_size(self, metadata: Mapping[str, Any]) -> int | None:
        """Return the complete checkpoint vocabulary when the model records it."""
        return None

    @property
    @abc.abstractmethod
    def Embed(self) -> Axis:
        pass

    def flops_per_token(self, vocab_size: int, context_length: int) -> Optional[float]:
        return None

    def total_trainable_params(self, vocab_size: int) -> Optional[float]:
        return None

    def build(self, Vocab: Axis, *, key: PRNGKeyArray) -> "LmT":
        return self.model_type.init(Vocab, self, key=key)  # type: ignore


def split_activations(
    activations: NamedArray | tuple[NamedArray, NamedOrNumeric],
) -> tuple[NamedArray, NamedOrNumeric]:
    """Normalize an ``activations`` return value into ``(hidden_states, aux_loss)``.

    [`LmHeadModel.activations`][] returns either a bare hidden-state array or, for MoE heads that add a
    router auxiliary loss, a ``(hidden_states, aux_loss)`` tuple. Callers that only need the hidden
    states use ``x, _ = split_activations(...)``; the aux loss defaults to ``0``.
    """
    if isinstance(activations, tuple):
        return activations
    return activations, 0


class LmHeadModel(eqx.Module, Generic[LmConfigT]):
    """
    Superclass for models with a language modeling head.
    """

    @property
    @abc.abstractmethod
    def config(self) -> LmConfigT:
        pass

    @property
    @abc.abstractmethod
    def Vocab(self) -> Axis:
        pass

    @property
    def inference_cache_axis_resources(self) -> ResourceMapping:
        """Return model-required overrides for the inference cache's named axes."""
        return {}

    @property
    def Pos(self) -> Axis:
        return self.config.max_Pos

    @property
    def KeyPos(self) -> Axis:
        return self.config.KeyPos

    @property
    def max_length(self) -> int:
        """Maximum sequence length the model supports for inputs."""
        return self.config.max_seq_len

    @property
    def Embed(self) -> Axis:
        return self.config.Embed

    @classmethod
    @abc.abstractmethod
    def init(cls, Vocab: Axis, config: LmConfigT, *, key: PRNGKeyArray) -> "LmHeadModel[LmConfigT]":
        pass

    def __call__(
        self,
        input_ids: NamedArray,
        attn_mask: Optional[AttentionMask | NamedArray] = None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray:
        """
        Compute the logits for the next token in a sequence.
        Args:
            input_ids: token IDs with shape [..., Pos]
            attn_mask: attention mask with shape [..., Pos, KeyPos]
            key: PRNGKeyArray for random number generation

        Returns:
            NamedArray: logits with shape [..., Pos, Vocab]

        """
        try:
            x = self.activations(input_ids, attn_mask, key=key, pos_ids=pos_ids)
        except TypeError:
            # For backward compatibility with models that don't yet support pos_ids
            x = self.activations(input_ids, attn_mask, key=key)

        lm_logits = hax.dot(x, self.get_lm_head(), axis=self.Embed)

        return lm_logits

    @abc.abstractmethod
    def activations(
        self,
        input_ids: NamedArray,
        attn_mask: Optional[AttentionMask | NamedArray] = None,
        *,
        key=None,
        pos_ids: NamedArray | None = None,
    ) -> NamedArray | tuple[NamedArray, NamedOrNumeric]:
        """
        Compute the activations for the next token in a sequence.
        Args:
            input_ids: token IDs with shape {Pos}
            attn_mask: attention mask with shape {Pos, KeyPos}
            key: PRNGKeyArray for random number generation

        Returns:
            NamedArray: activations with shape {Pos, Embed}

        """
        pass

    @abc.abstractmethod
    def get_lm_head(self) -> hax.NamedArray:
        """
        The language modeling head of the model. Should have shape {Embed, Vocab}.
        """
        raise NotImplementedError("get_lm_head not implemented")

    @abc.abstractmethod
    def resize_vocab(self, new_size: int, key: Optional[PRNGKeyArray] = None) -> "LmHeadModel[LmConfigT]":
        """
        Resizes the vocabulary of the model. Key may be provided to use random initialization, otherwise, there
        should be some deterministic initialization of any new parameters.
        """
        pass

    @property
    def vocab_size(self) -> int:
        return self.Vocab.size

    def evaluation_logits(self, example: LmExample) -> NamedArray:
        """Project the hidden states for evaluation, discarding auxiliary MoE losses."""
        tokens, mask = named_lm_inputs(example, self.Pos)
        hidden, _ = split_activations(self.activations(tokens, key=None, attn_mask=mask))
        return hax.dot(hidden, self.get_lm_head(), axis=self.Embed)

    def compute_next_token_loss(
        self,
        example: LmExample,
        *,
        batch_axis: str = "batch",
        key=None,
        reduction: Optional[hax.ReductionFunction] = cast(Optional[hax.ReductionFunction], hax.mean),
        reduction_axis: Optional[hax.AxisSelection] = None,
        logsumexp_weight: Optional[float] = None,
        loss_dtype: Optional[jnp.dtype] = jnp.float32,
        logit_soft_cap: Optional[float] = None,
        include_aux_loss: bool | None = None,
    ) -> jnp.ndarray:
        """Compute weighted next-token losses, reducing over the requested axes.

        By default (``include_aux_loss=None``), auxiliary model losses (such as MoE router
        load-balancing losses) are added only when ``reduction is not None``; unreduced
        per-position losses exclude them. Pass ``include_aux_loss=False`` to exclude auxiliary
        losses from reduced losses as well.
        """
        tokens, mask = named_lm_inputs(example, self.Pos, batch_axis)
        return self._loss_from_activations(
            tokens,
            example.loss_weight,
            self.activations(tokens, mask, key=key),
            reduction=reduction,
            reduction_axis=reduction_axis,
            logsumexp_weight=logsumexp_weight,
            loss_dtype=loss_dtype,
            logit_soft_cap=logit_soft_cap,
            include_aux_loss=include_aux_loss,
        )

    def next_token_loss_and_metrics(
        self, example: LmExample, *, key=None, **kwargs
    ) -> tuple[jnp.ndarray, dict[str, Metric]]:
        """Compute the training loss and any metrics returned by its forward pass."""
        return self.compute_next_token_loss(example, key=key, **kwargs), {}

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
        include_aux_loss: bool | None = None,
    ) -> jnp.ndarray:
        if include_aux_loss is True and reduction is None:
            raise ValueError(
                "include_aux_loss=True requires a reduction; scalar auxiliary losses cannot be added to per-position losses"
            )
        add_aux_loss = reduction is not None if include_aux_loss is None else include_aux_loss
        activations, aux_loss = split_activations(activations)
        loss = maybe_fused_next_token_loss(
            self.Pos,
            self.Embed,
            self.Vocab,
            activations,
            self.get_lm_head(),
            tokens,
            loss_weight=hax.named(weights, tokens.axes),
            reduction=reduction,
            reduction_axis=reduction_axis,
            logsumexp_weight=logsumexp_weight,
            dtype=loss_dtype,
            logit_soft_cap=logit_soft_cap,
        )
        if add_aux_loss:
            loss = loss + aux_loss
        return loss.array
