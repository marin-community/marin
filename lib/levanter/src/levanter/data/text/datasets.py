# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import abc
import asyncio
import dataclasses
import functools
import logging
import zlib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, TypeAlias, TypeVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from draccus import ChoiceRegistry, field
from haliax import Axis
from jaxtyping import PRNGKeyArray
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.timing import log_time

import levanter
import levanter.config
from levanter.data.dataset import AsyncDataset
from levanter.data.dataset import MappedAsyncDataset
from levanter.data.mixture import (
    ConcatDataset,
    MixtureDataset,
    StopStrategy,
    rescale_mixture_schedule_for_batch_schedule,
)
from levanter.data.packing import GreedyPrepackedDataset
from levanter.data.passthrough_tokenizer import PassthroughTokenizer
from levanter.grug.attention import AttentionMask as GrugAttentionMask
from levanter.data.sharded_datasource import (
    ShardedDataSource,
    UrlDataSource,
    datasource_from_hf_or_none,
)
from levanter.data.text.cache import (
    build_lm_dataset_cache,
    load_lm_dataset_cache,
    load_lm_dataset_cache_from_ledger,
)
from levanter.data.text.examples import GrugLmExample
from levanter.data.text.named_examples import named_lm_example_from_grug
from levanter.data.text.formats import (
    ChatLmDatasetFormat,
    LmDatasetFormatBase,
    PrebuiltLmDatasetFormat,
    ProcessedChatDict,
    SerializedChatLmDatasetFormat,
    TextLmDatasetFormat,
    TokenSeqDict,
)
from levanter.data.text.serialized_chat import mask_serialized_chat
from levanter.data.text.length_bucket import (
    LengthBucket,
    LengthBucketIndex,
    LengthBucketTokenSeqDataset,
    load_bucket_length_stats,
)
from levanter.models.lm_model import LmExample
from levanter.schedule import BatchSchedule, IntSchedule
from levanter.store.cache import CacheCatalog, CacheCatalogEntry, CacheLedger, CacheOptions, TreeCache
from levanter.tokenizers import MarinTokenizer, load_tokenizer as load_marin_tokenizer
from levanter.utils.jax_utils import key_iterator
from levanter.utils.thread_utils import blocking_wait
from levanter.utils.logging import silence_transformer_nag

silence_transformer_nag()  # noqa

T_co = TypeVar("T_co", covariant=True)

logger = logging.getLogger("levanter.data.text")
CACHE_METADATA_WORKERS = 32


class TokenSeqDataset(AsyncDataset[TokenSeqDict]):
    """
    A dataset that yields fixed-length token sequences from an underlying TreeCache.

    :param doc_cache: the TreeCache to read from
    :param seq_len: The max length of sequences to emit
    """

    def __init__(self, doc_cache: TreeCache[dict], seq_len: int, loss_weights_key: str | None = None):
        self.doc_cache = doc_cache
        self.seq_len = seq_len
        self.loss_weights_key = loss_weights_key

    async def async_len(self) -> int:
        return await self.doc_cache.async_flat_field_length("input_ids") // self.seq_len

    def is_finite(self) -> bool:
        return True

    async def get_batch(self, indices: Sequence[int]) -> Sequence[TokenSeqDict]:
        if not indices:
            return []

        ds_len = await self.async_len()
        if ds_len < max(indices) + 1:
            raise ValueError("Requested indices beyond the end of the dataset")

        offsets = np.array(indices, dtype=np.int64) * self.seq_len
        token_batch = await self.doc_cache.get_flat_field_batch("input_ids", offsets, self.seq_len)
        if self.loss_weights_key is None:
            return [{"input_ids": tokens} for tokens in token_batch]

        weight_batch = await self.doc_cache.get_flat_field_batch(self.loss_weights_key, offsets, self.seq_len)
        return [
            {"input_ids": tokens, "loss_weights": weights}
            for tokens, weights in zip(token_batch, weight_batch, strict=True)
        ]


class PaddedTokenSeqDataset(TokenSeqDataset):
    """Retain a continuous token stream's final sequence with masked right padding."""

    async def async_len(self) -> int:
        tokens = await self.doc_cache.async_flat_field_length("input_ids")
        return (tokens + self.seq_len - 1) // self.seq_len

    async def get_batch(self, indices: Sequence[int]) -> Sequence[TokenSeqDict]:
        if not indices:
            return []

        token_count = await self.doc_cache.async_flat_field_length("input_ids")
        full_sequences, remainder = divmod(token_count, self.seq_len)
        sequence_count = full_sequences + (remainder > 0)
        if min(indices) < 0 or max(indices) >= sequence_count:
            raise ValueError("Requested indices beyond the end of the dataset")

        full_indices = [index for index in indices if index < full_sequences]
        examples = dict(zip(full_indices, await super().get_batch(full_indices), strict=True))
        for example in examples.values():
            example["valid_tokens"] = np.ones(self.seq_len, dtype=bool)
        if full_sequences in indices:
            offset = full_sequences * self.seq_len
            (tokens,) = await self.doc_cache.get_flat_field_batch("input_ids", [offset], remainder)
            padded: TokenSeqDict = {
                "input_ids": np.pad(tokens, (0, self.seq_len - remainder)),
                "valid_tokens": np.arange(self.seq_len) < remainder,
            }
            if self.loss_weights_key is not None:
                (weights,) = await self.doc_cache.get_flat_field_batch(self.loss_weights_key, [offset], remainder)
                padded["loss_weights"] = np.pad(weights, (0, self.seq_len - remainder))
            examples[full_sequences] = padded

        return [examples[index] for index in indices]


def _single_cpu_sharding() -> jax.sharding.SingleDeviceSharding:
    return jax.sharding.SingleDeviceSharding(jax.local_devices(backend="cpu")[0])


class NamedLmDataset(MappedAsyncDataset[GrugLmExample, LmExample]):
    """Adapter that wraps unnamed examples into Levanter's NamedArray-based LmExample."""

    def __init__(self, dataset: AsyncDataset[GrugLmExample], Pos: Axis):
        self.dataset = dataset
        self.Pos = Pos
        sharding = _single_cpu_sharding()

        @functools.partial(eqx.filter_jit)
        def _to_named(example: GrugLmExample) -> LmExample:
            out = named_lm_example_from_grug(example, Pos)
            out = jax.lax.with_sharding_constraint(out, sharding)
            return out

        super().__init__(dataset, _to_named)

    async def async_len(self) -> int:
        return await self.dataset.async_len()


class CausalLmDataset(MappedAsyncDataset[TokenSeqDict, GrugLmExample]):
    def __init__(
        self,
        dataset: AsyncDataset[TokenSeqDict],
        Pos: Axis,
        *,
        eos_id: int | None = None,
        block_cross_document_attention: bool = True,
    ):
        self.dataset = dataset
        self.Pos = Pos
        self.eos_id = eos_id
        self.block_cross_document_attention = block_cross_document_attention

        sharding = _single_cpu_sharding()

        @functools.partial(eqx.filter_jit)
        def _create_lm_example(example_dict: TokenSeqDict) -> GrugLmExample:
            example = GrugLmExample.causal(
                tokens=example_dict["input_ids"],
                loss_weight=example_dict.get("loss_weights"),
                eos_id=eos_id,
                block_cross_document_attention=block_cross_document_attention,
            )

            if "valid_tokens" in example_dict:
                valid = example_dict["valid_tokens"]
                segments = example.attn_mask.segment_ids
                segment_ids = jnp.zeros_like(example.tokens) if segments is None else segments[0]
                segment_ids = jnp.where(valid, segment_ids, -1)
                example = dataclasses.replace(
                    example,
                    loss_weight=example.loss_weight * jnp.roll(valid, -1),
                    attn_mask=example.attn_mask.with_segment_ids(segment_ids),
                )

            example = jax.lax.with_sharding_constraint(example, sharding)

            return example

        super().__init__(self.dataset, _create_lm_example)

    async def async_len(self) -> int:
        return await self.dataset.async_len()


def _identity_loss_weight(loss_weight: np.ndarray) -> np.ndarray:
    return loss_weight


class PrebuiltLmDataset(MappedAsyncDataset[dict, GrugLmExample]):
    """
    A dataset that maps prebuilt cache entries to GrugLmExample instances.
    """

    def __init__(
        self,
        dataset: AsyncDataset[dict],
        Pos: Axis,
        *,
        input_ids_key: str,
        loss_weights_key: str | None,
        loss_weight_transform: Callable[[np.ndarray], np.ndarray] | None,
        eos_id: int | None = None,
        block_cross_document_attention: bool = True,
    ):
        self.dataset = dataset
        self.Pos = Pos
        self.eos_id = eos_id
        self.block_cross_document_attention = block_cross_document_attention
        self.input_ids_key = input_ids_key
        self.loss_weights_key = loss_weights_key
        self.loss_weight_transform = loss_weight_transform or _identity_loss_weight

        sharding = _single_cpu_sharding()

        if loss_weights_key is None:

            def _create_unweighted_lm_example(tokens: jax.Array) -> GrugLmExample:
                example = GrugLmExample.causal(
                    tokens=tokens,
                    eos_id=eos_id,
                    block_cross_document_attention=block_cross_document_attention,
                )
                example = jax.lax.with_sharding_constraint(example, sharding)
                return example

            create_unweighted_lm_example = cast(
                Callable[[jax.Array], GrugLmExample],
                eqx.filter_jit(_create_unweighted_lm_example),
            )

            def _map(example: dict) -> GrugLmExample:
                return create_unweighted_lm_example(example[input_ids_key])

        else:

            def _create_weighted_lm_example(tokens: jax.Array, loss_weight: jax.Array) -> GrugLmExample:
                example = GrugLmExample.causal(
                    tokens=tokens,
                    loss_weight=loss_weight,
                    eos_id=eos_id,
                    block_cross_document_attention=block_cross_document_attention,
                )
                example = jax.lax.with_sharding_constraint(example, sharding)
                return example

            create_weighted_lm_example = cast(
                Callable[[jax.Array, jax.Array], GrugLmExample],
                eqx.filter_jit(_create_weighted_lm_example),
            )

            def _map(example: dict) -> GrugLmExample:
                loss_weight = example[loss_weights_key]
                loss_weight = self.loss_weight_transform(loss_weight)
                return create_weighted_lm_example(example[input_ids_key], loss_weight)

        super().__init__(self.dataset, _map)


@dataclass(frozen=True)
class LmDatasetSourceConfigBase(ChoiceRegistry):
    """This class represents a dataset source with URLs or hf name/id."""

    tags: list[str] | None = None
    """tags for the dataset. Typically the name of the dataset in the config will be added as a tag as well"""
    cache_dir: str | None = None  # Optionally override the cache dir for this component
    format: LmDatasetFormatBase = field(default_factory=TextLmDatasetFormat)
    """format of the dataset."""

    @abc.abstractmethod
    def get_shard_source(self, split) -> ShardedDataSource[dict] | None:
        raise NotImplementedError

    def load_cache(
        self, split, tokenizer: MarinTokenizer, override_cache_dir: str | None = None, enforce_eos=True
    ) -> TreeCache[dict]:
        base_cache = override_cache_dir if override_cache_dir is not None else self.cache_dir
        if base_cache is None:
            raise ValueError("cache_dir must be set or override_cache_dir must be provided")
        return load_lm_dataset_cache(prefix_join(base_cache, split), self.format, tokenizer, enforce_eos=enforce_eos)

    @classmethod
    def default_choice_name(cls) -> str | None:
        return "url"


@LmDatasetSourceConfigBase.register_subclass("hf")
@dataclass(frozen=True)
class HfDatasetSourceConfig(LmDatasetSourceConfigBase):
    """
    This class represents a dataset source with hf id and optional name.
    """

    id: str = dataclasses.field(kw_only=True)
    name: str | None = None  # name for hf dataset
    revision: str | None = None  # revision, branch, or tag for hf dataset
    stream: bool = True  # whether to use streaming when doing hf
    splits: list[str] | None = None

    def get_shard_source(self, split) -> ShardedDataSource[dict] | None:
        if self.splits is not None and split not in self.splits:
            logger.warning(f"Splits {split} not found for {self.id} {self.name}")
            return None
        if self.id is not None:
            return datasource_from_hf_or_none(
                self.id, split=split, name=self.name, revision=self.revision, streaming=self.stream
            )


@LmDatasetSourceConfigBase.register_subclass("url")
@dataclass(frozen=True)
class UrlDatasetSourceConfig(LmDatasetSourceConfigBase):
    train_urls: list[str] = field(default_factory=list)
    validation_urls: list[str] = field(default_factory=list)

    def get_shard_source(self, split) -> ShardedDataSource[dict] | None:
        split_urls = self.urls_for_split(split)

        if len(split_urls) == 0:
            return None

        return UrlDataSource(split_urls)

    def urls_for_split(self, split):
        if split == "train":
            urls = self.train_urls
        elif split == "validation":
            urls = self.validation_urls
        else:
            raise ValueError(f"Unknown split {split}")

        # it's ok for there to be no urls for a split, but if there are, they need to be findable
        if len(urls) == 0:
            return []
        return urls


@dataclass(frozen=True)
class DatasetComponentBase(ChoiceRegistry):
    @classmethod
    def default_choice_name(cls) -> str | None:
        return "cached"


@DatasetComponentBase.register_subclass("cached")
@dataclass(frozen=True)
class DatasetComponent(DatasetComponentBase):
    """A single cache-backed dataset component with optional source."""

    source: LmDatasetSourceConfigBase | None = None
    cache_dir: str | None = None
    format: LmDatasetFormatBase = field(default_factory=TextLmDatasetFormat)
    pack: bool | int | None = None
    pack_lookahead_window: int | None = None
    """Opt-in bounded first-fit lookahead for the packer, in documents. ``None`` (default)
    keeps the sequential packer; see [pack_documents][levanter.data.packing.pack_documents]."""
    tags: list[str] | None = None
    split: str = "validation"
    flat_cache: bool = False
    """Treat ``cache_dir`` as the cache root directly, without appending ``/<split>``."""


@DatasetComponentBase.register_subclass("direct")
@dataclass(frozen=True)
class DirectDatasetComponent(DatasetComponentBase):
    """A programmatic dataset component that supplies AsyncDataset examples directly."""

    datasets: Mapping[str, AsyncDataset[GrugLmExample]]
    tags: list[str] | None = None


@DatasetComponentBase.register_subclass("concat")
@dataclass(frozen=True)
class ConcatDatasetComponent(DatasetComponentBase):
    """A logical component formed by concatenating cache-backed children."""

    children: dict[str, DatasetComponent]
    tags: list[str] | None = None


@DatasetComponentBase.register_subclass("hierarchical_cached")
@dataclass(frozen=True)
class HierarchicalMixtureDatasetComponent(DatasetComponentBase):
    """A top-level component backed by a weighted mixture of child cache-backed components."""

    components: dict[str, DatasetComponent]
    train_weights: dict[str, float]
    token_counts: dict[str, int] | None = None
    tags: list[str] | None = None

    def __post_init__(self):
        if not self.components:
            raise ValueError("HierarchicalMixtureDatasetComponent requires at least one child component.")

        unknown_weights = set(self.train_weights) - set(self.components)
        if unknown_weights:
            raise ValueError(
                f"Train weight keys must be a subset of child component keys, got unknown keys {sorted(unknown_weights)}"
            )

        if self.token_counts is not None:
            missing_token_counts = set(self.components) - set(self.token_counts)
            if missing_token_counts:
                raise ValueError(
                    f"Token counts must cover every child component, missing {sorted(missing_token_counts)}"
                )


@DatasetComponentBase.register_subclass("length_skew")
@dataclass(frozen=True)
class LengthSkewDatasetComponent(DatasetComponentBase):
    """Split a training cache into virtual buckets with a relative long-token sampling weight."""

    child: DatasetComponent
    threshold: int
    long_weight: float
    stats_path: str
    stats_key: str


def _length_bucket_weights(component: LengthSkewDatasetComponent, seq_len: int) -> dict[LengthBucket, float]:
    stats = load_bucket_length_stats(component.stats_path).buckets[component.stats_key]
    long_tokens = stats.tokens_above[component.threshold]
    if component.long_weight <= 0:
        raise ValueError("The long-token sampling weight must be positive")
    weights = {
        bucket: tokens * multiplier
        for bucket, tokens, multiplier in (
            (LengthBucket.SHORT, stats.total_tokens - long_tokens, 1.0),
            (LengthBucket.LONG, long_tokens, component.long_weight),
        )
        if tokens >= seq_len
    }
    total = sum(weights.values())
    if not total:
        raise ValueError(f"Length-skew component {component.stats_key} has no {seq_len}-token sequences")
    return {bucket: weight / total for bucket, weight in weights.items()}


def _effective_pack(component: DatasetComponent) -> bool | int:
    if component.pack is not None:
        return component.pack
    fmt = component.format
    if isinstance(fmt, TextLmDatasetFormat | SerializedChatLmDatasetFormat):
        return False
    if isinstance(fmt, ChatLmDatasetFormat):
        return True if fmt.pack is None else fmt.pack
    return False


class LazyAsyncDataset(AsyncDataset[T_co]):
    """Create an AsyncDataset lazily on first access."""

    def __init__(
        self,
        factory: Callable[[], AsyncDataset[T_co]],
        *,
        finite_length: int | None = None,
        assume_finite: bool = False,
    ):
        if finite_length is not None and not assume_finite:
            assume_finite = True
        self._factory = factory
        self._dataset: AsyncDataset[T_co] | None = None
        self._finite_length = finite_length
        self._assume_finite = assume_finite
        self._init_lock = asyncio.Lock()

    async def _dataset_async(self) -> AsyncDataset[T_co]:
        if self._dataset is None:
            async with self._init_lock:
                if self._dataset is None:
                    self._dataset = await asyncio.to_thread(self._factory)
        return self._dataset

    async def async_len(self) -> int:
        if self._finite_length is not None:
            return self._finite_length
        dataset = await self._dataset_async()
        return await dataset.async_len()

    def is_finite(self) -> bool:
        if self._finite_length is not None or self._assume_finite:
            return True
        if self._dataset is not None:
            return self._dataset.is_finite()
        return False

    async def get_batch(self, indices: Sequence[int]) -> Sequence[T_co]:
        dataset = await self._dataset_async()
        return await dataset.get_batch(indices)

    async def getitem_async(self, index: int) -> T_co:
        dataset = await self._dataset_async()
        return await dataset.getitem_async(index)


def _resolve_pack_config(
    pack: bool | int,
    *,
    packed_slice_strategy: Literal["left", "right", "raise", "drop"] = "left",
) -> tuple[int, Literal["left", "right", "raise", "drop"]]:
    """Resolve a ``pack`` value to ``(max_segments_per_example, slice_strategy)``.

    A falsy value (``False``/``0``) selects one document per example, padded to
    ``Pos``, with over-long documents raising instead of being silently truncated.
    ``True`` packs up to 64 documents per example; an integer packs up to that many.
    ``packed_slice_strategy`` applies only to the packing branches -- the
    one-document-per-example case always raises.
    """
    if not pack:
        return 1, "raise"
    if pack is True:
        return 64, packed_slice_strategy
    return int(pack), packed_slice_strategy


class PackedTokenDataset(MappedAsyncDataset[tuple[dict, dict], GrugLmExample]):
    """Packed version of token dataset using GreedyPrepackedDataset."""

    def __init__(
        self,
        cache: TreeCache[dict],
        Pos: Axis,
        max_segments_per_example: int = 64,
        slice_strategy: Literal["left", "right", "raise", "drop"] = "left",
        loss_weights_key: str | None = None,
        block_cross_document_attention: bool = True,
        lookahead_window: int | None = None,
    ):
        self.packed: GreedyPrepackedDataset[dict] = GreedyPrepackedDataset(
            cache.jagged_array_tree(),
            Pos.size,
            max_segments_per_example=max_segments_per_example,
            slice_strategy=slice_strategy,
            lookahead_window=lookahead_window,
        )
        self.Pos = Pos
        self.block_cross_document_attention = block_cross_document_attention
        self.loss_weights_key = loss_weights_key

        sharding = _single_cpu_sharding()

        if loss_weights_key is None:

            @functools.partial(eqx.filter_jit)
            def _create_lm_example(e: tuple[dict, dict]) -> GrugLmExample:
                example, seg_ids = e
                tokens = example["input_ids"]
                loss_weight = jnp.ones_like(tokens, dtype=jnp.float32)
                seg_ids_raw = seg_ids["input_ids"]
                out = GrugLmExample.causal(
                    tokens=tokens,
                    loss_weight=loss_weight,
                    segment_ids=seg_ids_raw,
                    block_cross_document_attention=block_cross_document_attention,
                )
                out = jax.lax.with_sharding_constraint(out, sharding)
                return out

        else:

            @functools.partial(eqx.filter_jit)
            def _create_lm_example(e: tuple[dict, dict]) -> GrugLmExample:
                example, seg_ids = e
                tokens = example["input_ids"]
                loss_weight = example[loss_weights_key]
                seg_ids_raw = seg_ids["input_ids"]
                out = GrugLmExample.causal(
                    tokens=tokens,
                    loss_weight=loss_weight,
                    segment_ids=seg_ids_raw,
                    block_cross_document_attention=block_cross_document_attention,
                )
                out = jax.lax.with_sharding_constraint(out, sharding)
                return out

        super().__init__(self.packed, _create_lm_example)


class ChatDataset(MappedAsyncDataset[tuple[ProcessedChatDict, ProcessedChatDict], GrugLmExample]):
    """
    A dataset that yields multiturn chat examples from a cache of processed chat data.
    """

    def __init__(
        self,
        cache: TreeCache[ProcessedChatDict],
        Pos: Axis,
        max_segments_per_example: int = 64,
        slice_strategy: Literal["left", "right", "raise", "drop"] = "left",
        mask_user_turns: bool = True,
        block_cross_document_attention: bool = True,
        lookahead_window: int | None = None,
    ):
        self.packed: GreedyPrepackedDataset[ProcessedChatDict] = GreedyPrepackedDataset(
            cache.jagged_array_tree(),
            Pos.size,
            max_segments_per_example=max_segments_per_example,
            slice_strategy=slice_strategy,
            lookahead_window=lookahead_window,
        )
        self.Pos = Pos
        self.block_cross_document_attention = block_cross_document_attention

        sharding = _single_cpu_sharding()
        self.mask_user_turns = mask_user_turns

        @functools.partial(eqx.filter_jit)
        def _create_lm_example(e: tuple[ProcessedChatDict, ProcessedChatDict]) -> GrugLmExample:
            example, seg_ids = e
            tokens = example["input_ids"]

            if mask_user_turns:
                mask = example["assistant_masks"]
                mask = jnp.roll(mask, -1, axis=-1)
                loss_weight = mask.astype(jnp.float32)
            else:
                loss_weight = None

            seg_ids_raw = seg_ids["input_ids"]

            out = GrugLmExample.causal(
                tokens=tokens,
                loss_weight=loss_weight,
                segment_ids=seg_ids_raw,
                block_cross_document_attention=block_cross_document_attention,
            )
            out = jax.lax.with_sharding_constraint(out, sharding)
            return out

        super().__init__(self.packed, _create_lm_example)


def dataset_for_component(
    component: DatasetComponent,
    Pos: Axis,
    cache: TreeCache[dict],
    *,
    eos_id: int | None,
    block_cross_document_attention: bool,
    remainder: Literal["drop", "pad"],
) -> AsyncDataset[GrugLmExample]:
    pack = _effective_pack(component)
    if component.pack_lookahead_window is not None and not pack:
        raise ValueError(
            f"Component {component.cache_dir} sets pack_lookahead_window but pack={pack!r} disables packing; "
            "the lookahead window only applies to packed datasets."
        )
    fmt = component.format
    if isinstance(fmt, SerializedChatLmDatasetFormat):
        max_segments, slice_strategy = _resolve_pack_config(pack)
        dataset = PackedTokenDataset(
            cache,
            Pos,
            max_segments_per_example=max_segments,
            slice_strategy=slice_strategy,
            lookahead_window=component.pack_lookahead_window,
        )

        def apply_chat_mask(example: GrugLmExample) -> GrugLmExample:
            masked = mask_serialized_chat(
                example, message_start_id=fmt.message_start_id, assistant_prefix=fmt.assistant_prefix
            )
            # Loss masking needs each document's boundary even with cross-document attention.
            if not block_cross_document_attention:
                masked = dataclasses.replace(masked, attn_mask=GrugAttentionMask.causal())
            return masked

        return dataset.map(apply_chat_mask)
    if isinstance(fmt, TextLmDatasetFormat):
        if pack:
            max_segments, slice_strategy = _resolve_pack_config(pack)
            return PackedTokenDataset(
                cache,
                Pos,
                max_segments_per_example=max_segments,
                slice_strategy=slice_strategy,
                block_cross_document_attention=block_cross_document_attention,
                lookahead_window=component.pack_lookahead_window,
            )
        return CausalLmDataset(
            PaddedTokenSeqDataset(cache, Pos.size) if remainder == "pad" else TokenSeqDataset(cache, Pos.size),
            Pos,
            eos_id=eos_id,
            block_cross_document_attention=block_cross_document_attention,
        )
    elif isinstance(fmt, ChatLmDatasetFormat):
        # Chat has no continuous-stream mode: a falsy pack means one conversation per example.
        max_segments, slice_strategy = _resolve_pack_config(pack, packed_slice_strategy=fmt.slice_strategy)
        return ChatDataset(
            cache,
            Pos,
            max_segments_per_example=max_segments,
            slice_strategy=slice_strategy,
            mask_user_turns=fmt.mask_user_turns,
            block_cross_document_attention=block_cross_document_attention,
            lookahead_window=component.pack_lookahead_window,
        )  # type: ignore
    elif isinstance(fmt, PrebuiltLmDatasetFormat):
        if component.pack_lookahead_window is not None:
            raise ValueError("pack_lookahead_window is not supported for prebuilt datasets.")
        return PrebuiltLmDataset(
            cache,
            Pos,
            input_ids_key=fmt.input_ids_key,
            loss_weights_key=fmt.loss_weights_key,
            loss_weight_transform=fmt.loss_weight_transform,
            eos_id=eos_id,
            block_cross_document_attention=block_cross_document_attention,
        )
    else:
        raise ValueError(f"Unknown format {fmt}")


def _stable_dataset_key(name: str, split: str) -> PRNGKeyArray:
    seed = zlib.crc32(f"{name}:{split}".encode("utf-8")) & 0xFFFFFFFF
    return jax.random.PRNGKey(seed)


def _stable_simulated_epoch_subset_key(name: str, split: str, subset_seed: int) -> PRNGKeyArray:
    base_key = jax.random.PRNGKey(subset_seed)
    fold_value = zlib.crc32(f"simulated_epoch_subset:{name}:{split}".encode("utf-8")) & 0xFFFFFFFF
    return jax.random.fold_in(base_key, fold_value)


def _stable_child_order(name: str, split: str, child_names: Sequence[str]) -> list[str]:
    return sorted(
        child_names,
        key=lambda child_name: zlib.crc32(f"{name}:{split}:{child_name}".encode("utf-8")) & 0xFFFFFFFF,
    )


def _sequence_count_from_token_count(component: DatasetComponent, token_count: int, seq_len: int) -> int | None:
    if not isinstance(component.format, TextLmDatasetFormat):
        return None
    if _effective_pack(component):
        return None
    return token_count // seq_len


def _finite_length_for_hierarchical_component(
    component: HierarchicalMixtureDatasetComponent,
    *,
    seq_len: int,
) -> int | None:
    if component.token_counts is None:
        return None

    total_length = 0
    for child_name, child_component in component.components.items():
        child_length = _sequence_count_from_token_count(child_component, component.token_counts[child_name], seq_len)
        if child_length is None:
            return None
        if component.train_weights.get(child_name, 0.0) > 0:
            total_length += child_length

    return total_length


def _component_cache_dir(name: str, component: DatasetComponent, default_root: str | None) -> str:
    base = component.cache_dir if component.cache_dir is not None else default_root
    if base is None:
        raise ValueError(f"No cache_dir provided for component {name}")
    if component.cache_dir is None:
        return prefix_join(base, name)
    return base


def _component_cache_path(name: str, component: DatasetComponent, default_root: str | None, split: str) -> str | None:
    """Return the split cache path, or None when a flat cache does not provide that split."""
    cache_root = _component_cache_dir(name, component, default_root)
    if component.flat_cache:
        return cache_root if split == "train" else None
    return prefix_join(cache_root, split)


def _split_into_trainval_sets(
    dataset: "AsyncDataset[T_co]", num_validation_sequences: int, *, shuffle: bool = True
) -> tuple["AsyncDataset[T_co]", "AsyncDataset[T_co]"]:
    """Split a dataset into train/val portions, optionally shuffling first.

    When shuffle is True, a deterministic shuffle is applied before
    splitting so that the validation set is a random subset. Uses a fixed key so
    that train_sets() and validation_sets() produce the same permutation,
    guaranteeing disjoint splits even though they are constructed independently.

    When shuffle is False, the split is positional: the last
    num_validation_sequences go to validation and the rest to training.
    """
    logger.info(f"Splitting dataset into train/val sets. Shuffle before split: {shuffle}")
    length = len(dataset.as_sync_dataset())
    if shuffle:
        split_key = jax.random.PRNGKey(0)
        dataset = dataset.shuffle(split_key, perm_type="feistel")
    train_ds = dataset.slice_dataset(start_index=0, end_index=length - num_validation_sequences)
    val_ds = dataset.slice_dataset(start_index=length - num_validation_sequences, end_index=length)
    return train_ds, val_ds


@dataclass(frozen=True)
class BlockShuffleConfig:
    """Configuration for hierarchical block shuffling."""

    io_block_size: int
    window_blocks: int
    perm_type: Literal["feistel", "linear"] = "feistel"


DEFAULT_LM_DATA_SHUFFLE = BlockShuffleConfig(
    io_block_size=256,
    window_blocks=512,
    perm_type="feistel",
)
"""Default hierarchical block-shuffle policy for LM training data."""


@dataclass(frozen=True)
class ContextPhaseConfig:
    """An earlier stretch of a run, trained at another sequence length, that the current config continues.

    The run trained with these settings until ``end_step``. When training resumes at a new sequence length,
    each source skips the unread rest of its current shuffle window and starts the next window, so it repeats
    nothing it already served. This requires the same components, shuffle seed, and token-sized shuffle
    blocks in every phase.
    """

    end_step: int
    seq_len: int
    batch_size: int | IntSchedule
    """Batch size, or a schedule of batch sizes from step 0, as in ``TrainerConfig.train_batch_size``."""
    train_weights: list[tuple[int, dict[str, float]]]
    """Mixture stages in training steps at this phase's batch size."""
    shuffle: BlockShuffleConfig


@dataclass(frozen=True)
class ContextPhase:
    """One context phase of the run, with its batch schedule and stages in sequence indices."""

    start_step: int
    seq_len: int
    batch_schedule: BatchSchedule
    weights: list[tuple[int, dict[str, float]]]


def skip_to_window_offsets(
    *,
    datasets: Mapping[str, AsyncDataset],
    token_counts: Mapping[str, int],
    phases: Sequence[ContextPhase],
    block_size: int,
    window_tokens: int,
    key: PRNGKeyArray,
) -> dict[str, int]:
    """Return per-source start offsets for the last phase in ``phases``.

    At each phase change, every source moves from its true read position (in the previous phase's
    sequences, including that phase's own offsets, rounded up to the end of the partly consumed mixture
    block) to the start of its next shuffle window, or of its next epoch if it was in the last window.
    The offset is that target minus the new phase's own count at the start of its current mixture block,
    which also absorbs differences in stage boundaries.

    ``datasets`` fixes the source order and the set of sources; only the names are used. Every phase must
    give positive weight, in some stage, to exactly these sources.
    ``window_tokens`` is the shuffle window size in tokens, the same in every phase.
    """
    if len(phases) < 2:
        raise ValueError("skip_to_window_offsets needs a prior phase and the current phase")
    # A training config drops sources whose weight is zero in every stage, which changes the shuffle keys of
    # the rest, so ``datasets`` cannot reconstruct a phase that drew from a different set of sources.
    for phase in phases:
        active = {name for _, weights in phase.weights for name, weight in weights.items() if weight > 0}
        if active != set(datasets):
            raise ValueError(
                f"Every context phase must draw from the same sources; {sorted(active)} != {sorted(datasets)}"
            )
    offsets = {name: 0 for name in datasets}
    previous = phases[0]
    for phase in phases[1:]:
        if phase.start_step <= previous.start_step:
            raise ValueError("Context phases must start at increasing steps")
        # The within-window order changes only with the sequence length; at the same length a source could continue
        # in place, and skipping to the next window would discard up to a window per source.
        if phase.seq_len == previous.seq_len:
            raise ValueError(f"Adjacent context phases must differ in sequence length; both use {phase.seq_len}")
        for seq_len in (previous.seq_len, phase.seq_len):
            if window_tokens % seq_len:
                raise ValueError(f"Sequence length {seq_len} must divide the {window_tokens}-token shuffle window")
        previous_mixture = MixtureDataset(datasets=datasets, weights=previous.weights, block_size=block_size, key=key)
        mixture = MixtureDataset(datasets=datasets, weights=phase.weights, block_size=block_size, key=key)
        # A mixture block serves each source's sequences in shuffled order, so a partly consumed block may
        # already have served any of its sequences. Count the old block as fully served and measure the new
        # phase from the start of its current block; every post-switch index is then past the old reads.
        previous_index = previous.batch_schedule.global_data_offset_by_step(phase.start_step)
        served = previous_mixture.sequence_counts_before_block(-(-previous_index // block_size))
        index = phase.batch_schedule.global_data_offset_by_step(phase.start_step)
        replayed = mixture.sequence_counts_before_block(index // block_size)
        offsets = {
            name: _next_window_start(
                position=count + offsets[name],
                tokens=token_counts[name],
                old_seq_len=previous.seq_len,
                new_seq_len=phase.seq_len,
                window_tokens=window_tokens,
            )
            - replayed[name]
            for name, count in served.items()
        }
        previous = phase
    return offsets


def _next_window_start(*, position: int, tokens: int, old_seq_len: int, new_seq_len: int, window_tokens: int) -> int:
    """Map an old-length read position to the next shuffle-window start, in new-length sequences."""
    old_length, new_length = tokens // old_seq_len, tokens // new_seq_len
    if old_length == 0 or new_length == 0:
        raise ValueError(f"A source with {tokens} tokens has no full sequence")
    epoch, position_in_epoch = divmod(position, old_length)
    window_sequences = window_tokens // old_seq_len
    window_start = -(-position_in_epoch // window_sequences) * window_sequences
    if window_start >= old_length:
        epoch, window_start = epoch + 1, 0
    return epoch * new_length + window_start * old_seq_len // new_seq_len


# A classified dataset component from `build_caches`: (name, loaded cache, deferred
# build args). Exactly one of the two trailing fields is non-None.
_ClassifiedComponent: TypeAlias = tuple[
    str, "TreeCache[dict] | None", "tuple[str, ShardedDataSource, LmDatasetFormatBase] | None"
]


@dataclass(frozen=True)
class LmDataConfig:
    """Unified LM data config built from components."""

    tokenizer: str = "gpt2"
    vocab_size: int | None = None  # if using the passthrough tokenizer, this is required

    # config related to caching
    cache_dir: str | None = "cache/"
    cache_catalog: str | None = None
    """Authoritative catalog of cache paths and ledgers. Disables runtime cache discovery and building."""
    cache_options: CacheOptions = field(default_factory=CacheOptions)
    enforce_eos: bool = True  # whether to append eos even if the tokenizer doesn't
    auto_build_caches: bool = True
    """Whether to build dataset caches automatically when they are missing.

    If False, any attempt to access a cache that does not already exist will raise
    a FileNotFoundError instead of building the cache on the fly.
    """

    chat_template: str | None = None  # If set, use this template for chat datasets. Otherwise, use the tokenizer's.

    shuffle: bool | BlockShuffleConfig = DEFAULT_LM_DATA_SHUFFLE
    """Shuffle policy.

    - `True`: full permutation shuffle
    - `False`: no shuffle
    - `BlockShuffleConfig`: hierarchical block shuffle
    """
    permutation_type: Literal["feistel", "linear"] = "feistel"
    """
    Type of permutation to use for full shuffle.
    """
    train_component_shuffle_keys: dict[str, tuple[int, int]] | None = None
    """Raw uint32 JAX keys overriding the run-order shuffle for named training components.

    Overrides preserve a component's order when zero-weight components are removed. They also fix capped support
    in the legacy shuffle-before-slice paths. Explicit subset seeds still control support selection independently.
    Validation shuffles and mixture sampling are unaffected.
    """

    block_cross_document_attention: bool = True
    """Whether to block attention across document boundaries.

    If True (default), attention is blocked across documents using segment ids derived from EOS tokens.
    If False, full causal attention is allowed across packed documents.
    """

    components: dict[str, DatasetComponentBase] = field(default_factory=dict)
    train_weights: dict[str, float] | list[tuple[int, dict[str, float]]] | None = None

    stop_strategy: str = field(default=StopStrategy.RESTART_STRATEGY)
    target_budget: int | None = None
    experiment_budget: int | None = None
    simulated_epoch_subset_seed: int | None = None
    simulated_epoch_pool_fractions: dict[str, float] | None = None
    """Per-component multipliers on the simulated data ratio, in (0, 1]: a component listed at 0.5 keeps half the
    sequences the simulated budget would give it, so its materialized epochs double at fixed mixture weight. Slicing
    uses the same seeded permutation as the unfractioned component, so the fractioned support is a nested subset."""
    mixture_block_size: int = 2048
    max_train_batches: dict[str, int] | None = None
    max_train_batches_subset_seed: int | None = None
    """Select capped component support with a fixed seed before applying the run-specific training shuffle."""
    max_train_batches_start: dict[str, int] | None = None
    """Start offsets, in initial batches, into the fixed component-support permutation."""
    train_holdout_sequences: dict[str, int] | None = None
    """Sequence counts to reserve by seeded random partition before selecting finite support."""
    train_holdout_seed: int | None = None
    """Seed for deterministic sequence-level holdouts shared across paired support regimes."""
    train_holdout_partition: Literal["random_sparse_swap"] | None = None
    """Explicit holdout implementation contract; required when a training holdout is configured."""
    num_validation_sequences: dict[str, int] | None = None
    shuffle_before_trainval_split: bool = True
    """Whether to shuffle the dataset before splitting off validation sequences.

    When True (default), a deterministic shuffle is applied before the train/val
    split so that the validation set is a random subset rather than a positional
    slice (e.g. the last N sequences). Set to False to preserve the original
    dataset ordering for the split. Only relevant when num_validation_sequences
    is set.
    """
    prior_context_phases: list[ContextPhaseConfig] = field(default_factory=list)
    """Earlier context phases of the run, oldest first, each at a different sequence length than the next. When
    set, each source resumes at the start of its next shuffle window after its true position at the last phase's
    ``end_step``. Batch-size changes within one context length belong in the trainer's ``BatchSchedule``, not here.

    The offsets assume what this config cannot check: every phase used the same trainer seed (which keys the shuffle
    and the mixture) and listed its sources in the same order (which assigns each source's shuffle key and mixture
    slots), and the current launch restores the checkpoint at the last ``end_step``. Restoring an earlier step
    re-reads data."""
    mixture_start_step: int | None = None
    """The training step that reads the mixture's first sequence, for a run that continues on a new data store.
    Each source then starts at the beginning of its shuffled order at this step, whatever the batch size, and a
    restore at a later step continues in place. A restore before this step raises. The steps of ``train_weights``
    stages count from this step. Requires the restart stop strategy, and excludes ``prior_context_phases``."""

    def __post_init__(self):
        if self.components and self.train_weights is None:
            object.__setattr__(self, "train_weights", {name: 1.0 for name in self.components})

        weights = self.train_weights
        if weights is not None:
            if isinstance(weights, dict):
                if not all(name in self.components for name in weights):
                    raise ValueError("Weight keys must be subset of component keys.")
            elif isinstance(weights, list):
                for _, w in weights:
                    if not all(name in self.components for name in w):
                        raise ValueError("Weight keys must be subset of component keys.")
            else:
                raise ValueError(f"Invalid train_weights type: {type(weights)}")

        for name, component in self.components.items():
            if not isinstance(component, LengthSkewDatasetComponent):
                continue
            if (
                self.prior_context_phases
                or name in (self.max_train_batches or {})
                or name in (self.num_validation_sequences or {})
                or name in (self.train_holdout_sequences or {})
                or name in (self.simulated_epoch_pool_fractions or {})
            ):
                raise ValueError("Length skew excludes context history and per-component sequence limits")
            if name in (self.train_component_shuffle_keys or {}):
                raise ValueError("Length skew produces multiple buckets and cannot use one component shuffle key")
            for bucket in LengthBucket:
                if f"{name}/{bucket}" in self.components:
                    raise ValueError(f"Component {name}/{bucket} collides with a virtual length bucket")

        if self.max_train_batches is not None or self.num_validation_sequences is not None:
            assert (
                self.experiment_budget is None and self.target_budget is None
            ), "max_train_batches/num_validation_sequences and simulated data budget cannot all be set"
        if self.train_component_shuffle_keys is not None:
            if not self.shuffle:
                raise ValueError("train_component_shuffle_keys requires dataset shuffling")
            unknown = set(self.train_component_shuffle_keys) - set(self.components)
            if unknown:
                raise ValueError(f"train_component_shuffle_keys names unknown components: {sorted(unknown)}")
            for name, raw_key in self.train_component_shuffle_keys.items():
                if len(raw_key) != 2 or any(type(value) is not int or not 0 <= value < 2**32 for value in raw_key):
                    raise ValueError(f"train_component_shuffle_keys[{name!r}] must contain two uint32 integers")
        if self.simulated_epoch_pool_fractions is not None:
            if self.experiment_budget is None or self.target_budget is None:
                raise ValueError("simulated_epoch_pool_fractions requires experiment_budget and target_budget")
            unknown = set(self.simulated_epoch_pool_fractions) - set(self.components)
            if unknown:
                raise ValueError(f"simulated_epoch_pool_fractions names unknown components: {sorted(unknown)}")
            if any(not 0.0 < fraction <= 1.0 for fraction in self.simulated_epoch_pool_fractions.values()):
                raise ValueError("simulated_epoch_pool_fractions values must lie in (0, 1]")
        if self.max_train_batches_subset_seed is not None and self.max_train_batches is None:
            raise ValueError("max_train_batches_subset_seed requires max_train_batches")
        if self.max_train_batches_subset_seed is not None and not self.shuffle:
            raise ValueError("max_train_batches_subset_seed requires dataset shuffling")
        if self.max_train_batches_start is not None:
            if self.max_train_batches is None or self.max_train_batches_subset_seed is None:
                raise ValueError(
                    "max_train_batches_start requires max_train_batches and max_train_batches_subset_seed"
                )
            unknown_components = set(self.max_train_batches_start) - set(self.max_train_batches)
            if unknown_components:
                raise ValueError(
                    f"max_train_batches_start contains components absent from max_train_batches: {sorted(unknown_components)}"
                )
            if any(start < 0 for start in self.max_train_batches_start.values()):
                raise ValueError("max_train_batches_start values must be nonnegative")
        holdout_fields = (
            self.train_holdout_sequences,
            self.train_holdout_seed,
            self.train_holdout_partition,
        )
        if any(value is None for value in holdout_fields) and any(value is not None for value in holdout_fields):
            raise ValueError(
                "train_holdout_sequences, train_holdout_seed, and train_holdout_partition must be specified together"
            )
        if self.train_holdout_sequences is not None:
            if self.train_holdout_partition != "random_sparse_swap":
                raise ValueError(f"Unsupported training holdout partition: {self.train_holdout_partition!r}")
            if self.num_validation_sequences is not None:
                raise ValueError("train_holdout_sequences and num_validation_sequences cannot both be set")
            if any(count <= 0 for count in self.train_holdout_sequences.values()):
                raise ValueError("train_holdout_sequences counts must be positive")

        if self.prior_context_phases:
            if not isinstance(self.shuffle, BlockShuffleConfig):
                raise ValueError("prior_context_phases require a block shuffle")
            if self.stop_strategy != StopStrategy.RESTART_STRATEGY:
                raise ValueError("prior_context_phases require the restart stop strategy")
            if self.max_train_batches is not None or self.num_validation_sequences is not None:
                raise ValueError(
                    "prior_context_phases cannot be combined with max_train_batches or num_validation_sequences"
                )
            if self.train_holdout_sequences is not None:
                raise ValueError("prior_context_phases cannot be combined with train_holdout_sequences")
            if self.experiment_budget != self.target_budget or self.simulated_epoch_pool_fractions is not None:
                raise ValueError("prior_context_phases cannot be combined with simulated epoching")
            end_steps = [phase.end_step for phase in self.prior_context_phases]
            if end_steps != sorted(set(end_steps)) or end_steps[0] <= 0:
                raise ValueError(f"prior_context_phases must end at increasing positive steps, got {end_steps}")

        if self.mixture_start_step is not None:
            if self.prior_context_phases:
                raise ValueError(
                    "mixture_start_step excludes prior_context_phases, which replay this config's sources"
                )

    @cached_property
    def the_tokenizer(self) -> MarinTokenizer:
        if self.tokenizer == "passthrough":
            return PassthroughTokenizer(self.vocab_size)
        else:
            return load_marin_tokenizer(self.tokenizer)

    @cached_property
    def _loaded_cache_catalog(self) -> CacheCatalog | None:
        if self.cache_catalog is None:
            return None
        return CacheCatalog.load(self.cache_catalog)

    def _has_nonzero_weight(self, name: str) -> bool:
        weights = self.train_weights
        if weights is None:
            return True
        if isinstance(weights, dict):
            return weights.get(name, 0) > 0
        return any(w.get(name, 0) > 0 for _, w in weights)

    def _cache_for_component(self, name: str, component: DatasetComponent, split: str) -> TreeCache[dict] | None:
        cache_path = _component_cache_path(name, component, self.cache_dir, split)
        if cache_path is None:
            return None
        source = component.source

        if source is None:
            try:
                return load_lm_dataset_cache(
                    cache_path,
                    component.format,
                    self.the_tokenizer,
                    self.enforce_eos,
                )
            except FileNotFoundError as exc:
                raise ValueError(f"No source and no cache found for component {name} split {split}") from exc

        shard_source = source.get_shard_source(split)
        if shard_source is None:
            if not StoragePath(cache_path).exists():
                logger.warning("No source for %s in %s split and no cache at %s, skipping", name, split, cache_path)
                return None
            return load_lm_dataset_cache(
                cache_path,
                component.format,
                self.the_tokenizer,
                self.enforce_eos,
            )

        if not self.auto_build_caches:
            if not StoragePath(cache_path).exists():
                raise FileNotFoundError(f"Cache not found at {cache_path} and auto_build_caches is disabled")
            return load_lm_dataset_cache(
                cache_path,
                component.format,
                self.the_tokenizer,
                self.enforce_eos,
            )

        return build_lm_dataset_cache(
            cache_path,
            shard_source,
            component.format,
            self.the_tokenizer,
            self.cache_options,
            self.enforce_eos,
        )

    def _build_token_dataset_for_component(
        self,
        name: str,
        component: DatasetComponentBase,
        Pos: Axis,
        *,
        split: str,
        caches: Mapping[str, TreeCache[dict]] | None,
    ) -> AsyncDataset[GrugLmExample] | None:
        if isinstance(component, DirectDatasetComponent):
            direct = component.datasets.get(split)
            if direct is None:
                if split == "train":
                    raise ValueError(f"Direct dataset format missing {split} split for component {name}")
                logger.warning("Direct dataset format missing %s split for component %s", split, name)
                return None
            return direct

        if isinstance(component, ConcatDatasetComponent):
            child_datasets: dict[str, AsyncDataset[GrugLmExample]] = {}
            for child_name, child in component.children.items():
                child_key = f"{name}/{child_name}"
                cache = (
                    caches.get(child_key) if caches is not None else self._cache_for_component(child_key, child, split)
                )
                if cache is None:
                    if split == "train":
                        raise ValueError(f"No cache available for concat child {child_key} in {split} split")
                    continue
                child_datasets[child_name] = dataset_for_component(
                    child,
                    Pos,
                    cache,
                    eos_id=self.the_tokenizer.eos_token_id,
                    block_cross_document_attention=self.block_cross_document_attention,
                    remainder="pad" if split == "validation" else "drop",
                )
            if child_datasets:
                return ConcatDataset(child_datasets)
            return None

        if isinstance(component, DatasetComponent):
            cache = caches.get(name) if caches is not None else self._cache_for_component(name, component, split)
            if cache is None:
                if split == "train":
                    raise ValueError(f"No cache available for component {name} in {split} split")
                return None

            return dataset_for_component(
                component,
                Pos,
                cache,
                eos_id=self.the_tokenizer.eos_token_id,
                block_cross_document_attention=self.block_cross_document_attention,
                remainder="pad" if split == "validation" else "drop",
            )

        if isinstance(component, HierarchicalMixtureDatasetComponent):
            ordered_child_names = _stable_child_order(name, split, list(component.components))

            def build_child_datasets() -> dict[str, AsyncDataset[GrugLmExample]]:
                child_datasets: dict[str, AsyncDataset[GrugLmExample]] = {}
                for child_name in ordered_child_names:
                    child_component = component.components[child_name]
                    dataset = self._build_token_dataset_for_component(
                        f"{name}/{child_name}",
                        child_component,
                        Pos,
                        split=split,
                        caches=None,
                    )
                    if dataset is None:
                        continue
                    child_datasets[child_name] = dataset
                return child_datasets

            def build_lazy_train_child_datasets() -> dict[str, AsyncDataset[GrugLmExample]]:
                child_datasets: dict[str, AsyncDataset[GrugLmExample]] = {}
                for child_name in ordered_child_names:
                    child_component = component.components[child_name]
                    if component.train_weights.get(child_name, 0.0) <= 0:
                        continue

                    child_finite_length = None
                    if component.token_counts is not None:
                        child_finite_length = _sequence_count_from_token_count(
                            child_component,
                            component.token_counts[child_name],
                            Pos.size,
                        )

                    def build_child_dataset(
                        child_name: str = child_name,
                        child_component: DatasetComponentBase = child_component,
                    ) -> AsyncDataset[GrugLmExample]:
                        dataset = self._build_token_dataset_for_component(
                            f"{name}/{child_name}",
                            child_component,
                            Pos,
                            split=split,
                            caches=None,
                        )
                        if dataset is None:
                            raise ValueError(f"No dataset available for hierarchical child {name}/{child_name}")
                        return dataset

                    child_datasets[child_name] = LazyAsyncDataset(
                        build_child_dataset,
                        finite_length=child_finite_length,
                        assume_finite=True,
                    )

                return child_datasets

            def build_hierarchical_mixture(
                child_datasets: Mapping[str, AsyncDataset[GrugLmExample]],
            ) -> AsyncDataset[GrugLmExample]:
                if split == "train" and not child_datasets:
                    raise ValueError(f"No child datasets available for hierarchical component {name}")
                if not child_datasets:
                    raise ValueError(f"No datasets available for hierarchical component {name}")

                child_weights = {
                    child_name: weight
                    for child_name in ordered_child_names
                    for weight in [component.train_weights.get(child_name, 0.0)]
                    if child_name in child_datasets and weight > 0
                }
                # Hierarchical domains use metadata-derived finite lengths, so the
                # runtime child sampler can restart individual children without
                # forcing startup-time length inference over tiny-weight shards.
                return MixtureDataset(
                    datasets=child_datasets,
                    weights=child_weights,
                    stop_strategy=StopStrategy.RESTART_STRATEGY,
                    key=_stable_dataset_key(name, split),
                    block_size=self.mixture_block_size,
                    randomize_blocks=False,
                )

            def build_nested_dataset() -> AsyncDataset[GrugLmExample]:
                return build_hierarchical_mixture(build_lazy_train_child_datasets())

            finite_length = _finite_length_for_hierarchical_component(
                component,
                seq_len=Pos.size,
            )
            if split != "train":
                child_datasets = build_child_datasets()
                if not child_datasets:
                    logger.warning(
                        "No datasets available for hierarchical component %s in %s split, skipping", name, split
                    )
                    return None
                finite_length = sum(len(dataset.as_sync_dataset()) for dataset in child_datasets.values())
                return LazyAsyncDataset(
                    lambda: build_hierarchical_mixture(child_datasets),
                    finite_length=finite_length,
                )
            return LazyAsyncDataset(build_nested_dataset, finite_length=finite_length)

        raise ValueError(f"Unsupported component type for {name}: {type(component)}")

    def _has_hierarchical_components(self) -> bool:
        return any(
            isinstance(component, HierarchicalMixtureDatasetComponent) for component in self.components.values()
        )

    def build_token_datasets(
        self,
        caches: Mapping[str, TreeCache[dict]] | None,
        Pos: Axis,
        *,
        split: str,
    ):
        datasets: dict[str, AsyncDataset[GrugLmExample]] = {}
        for name, component in self.components.items():
            if split == "train" and not self._has_nonzero_weight(name):
                continue
            if isinstance(component, LengthSkewDatasetComponent):
                if split != "train":
                    continue
                cache = (
                    caches.get(name) if caches is not None else self._cache_for_component(name, component.child, split)
                )
                if cache is None:
                    raise ValueError(f"No cache available for length-skew component {name}")
                if not isinstance(component.child.format, TextLmDatasetFormat) or _effective_pack(component.child):
                    raise ValueError("Length skew requires an unpacked text cache")
                stats = load_bucket_length_stats(component.stats_path)
                cell_stats = stats.buckets[component.stats_key]
                index = LengthBucketIndex(
                    cache,
                    component.threshold,
                    statistics=cell_stats,
                    chunk_rows=stats.chunk_rows,
                )
                for bucket in _length_bucket_weights(component, Pos.size):
                    token_dataset = LengthBucketTokenSeqDataset(index, Pos.size, bucket=bucket)
                    datasets[f"{name}/{bucket}"] = CausalLmDataset(
                        token_dataset,
                        Pos,
                        eos_id=self.the_tokenizer.eos_token_id,
                        block_cross_document_attention=self.block_cross_document_attention,
                    )
                continue

            dataset = self._build_token_dataset_for_component(name, component, Pos, split=split, caches=caches)
            if dataset is None:
                continue
            datasets[name] = dataset

        return datasets

    def train_set(
        self,
        Pos: Axis,
        batch_schedule: BatchSchedule,
        *,
        key: PRNGKeyArray,
    ) -> AsyncDataset[LmExample]:
        return NamedLmDataset(self.train_mixture(Pos, batch_schedule, key=key), Pos)

    def train_mixture(
        self,
        Pos: Axis,
        batch_schedule: BatchSchedule,
        *,
        key: PRNGKeyArray,
    ) -> MixtureDataset[GrugLmExample]:
        """Return the training mixture, with each source's start offset when ``prior_context_phases`` is set."""
        mix_key, shuffle_key = jax.random.split(key)
        weights = self._training_weights(Pos.size)
        if isinstance(weights, list):
            weights = rescale_mixture_schedule_for_batch_schedule(
                weights, batch_schedule, start_step=self.mixture_start_step or 0
            )
        initial_batch_size = batch_schedule.batch_size_at_step(0)
        datasets, doc_caches = self._train_sets_and_caches(Pos, key=shuffle_key, initial_batch_size=initial_batch_size)
        start_offsets = (
            self._prior_context_phase_offsets(datasets, doc_caches, Pos.size, batch_schedule, weights, mix_key)
            if self.prior_context_phases
            else None
        )
        if start_offsets is not None:
            logger.info("Context-switch start offsets, in %d-token sequences per source: %s", Pos.size, start_offsets)
        return MixtureDataset(
            datasets=datasets,
            weights=weights,
            stop_strategy=self.stop_strategy,
            key=mix_key,
            block_size=self.mixture_block_size,
            start_offsets=start_offsets,
            first_index=(
                0
                if self.mixture_start_step is None
                else batch_schedule.global_data_offset_by_step(self.mixture_start_step)
            ),
        )

    def _training_weights(self, seq_len: int) -> dict[str, float] | list[tuple[int, dict[str, float]]] | None:
        bucket_weights = {
            name: _length_bucket_weights(component, seq_len)
            for name, component in self.components.items()
            if isinstance(component, LengthSkewDatasetComponent) and self._has_nonzero_weight(name)
        }
        if not bucket_weights:
            return self.train_weights

        def expand(weights: dict[str, float]) -> dict[str, float]:
            expanded: dict[str, float] = {}
            for name, weight in weights.items():
                if name in bucket_weights:
                    expanded.update(
                        {f"{name}/{bucket}": weight * share for bucket, share in bucket_weights[name].items()}
                    )
                else:
                    expanded[name] = weight
            return expanded

        weights = self.train_weights
        if isinstance(weights, list):
            return [(step, expand(stage)) for step, stage in weights]
        assert weights is not None
        return expand(weights)

    def _prior_context_phase_offsets(
        self,
        datasets: Mapping[str, AsyncDataset[GrugLmExample]],
        doc_caches: Mapping[str, TreeCache[dict]],
        seq_len: int,
        batch_schedule: BatchSchedule,
        weights: dict[str, float] | list[tuple[int, dict[str, float]]] | None,
        mix_key: PRNGKeyArray,
    ) -> dict[str, int]:
        window_tokens = self._context_phase_window_tokens(datasets, seq_len)
        token_counts = {
            name: blocking_wait(doc_caches[name].async_flat_field_length("input_ids")) for name in datasets
        }
        if weights is None:
            raise ValueError("prior_context_phases require train_weights")
        current_weights = [(0, weights)] if isinstance(weights, dict) else weights
        phases = [
            ContextPhase(
                start_step=0 if i == 0 else self.prior_context_phases[i - 1].end_step,
                seq_len=phase.seq_len,
                batch_schedule=BatchSchedule(phase.batch_size),
                weights=rescale_mixture_schedule_for_batch_schedule(
                    phase.train_weights, BatchSchedule(phase.batch_size)
                ),
            )
            for i, phase in enumerate(self.prior_context_phases)
        ]
        phases.append(
            ContextPhase(
                start_step=self.prior_context_phases[-1].end_step,
                seq_len=seq_len,
                batch_schedule=batch_schedule,
                weights=current_weights,
            )
        )
        return skip_to_window_offsets(
            datasets=datasets,
            token_counts=token_counts,
            phases=phases,
            block_size=self.mixture_block_size,
            window_tokens=window_tokens,
            key=mix_key,
        )

    def _context_phase_window_tokens(self, datasets: Mapping[str, AsyncDataset[GrugLmExample]], seq_len: int) -> int:
        """Return the shuffle window size in tokens after checking that every phase can continue the reads."""
        shuffle = self.shuffle
        assert isinstance(shuffle, BlockShuffleConfig)
        block_tokens = shuffle.io_block_size * seq_len
        for phase in self.prior_context_phases:
            same_blocks = phase.shuffle.io_block_size * phase.seq_len == block_tokens
            if not same_blocks or (phase.shuffle.window_blocks, phase.shuffle.perm_type) != (
                shuffle.window_blocks,
                shuffle.perm_type,
            ):
                raise ValueError(f"Context phase {phase} must shuffle the same token-sized blocks and windows")
        for name in datasets:
            component = self.components[name]
            if (
                not isinstance(component, DatasetComponent)
                or not isinstance(component.format, TextLmDatasetFormat)
                or _effective_pack(component)
            ):
                raise ValueError(f"prior_context_phases need unpacked text-stream components; {name} is not one")
        return block_tokens * shuffle.window_blocks

    def train_sets(
        self,
        Pos: Axis,
        *,
        initial_batch_size: int | None = None,
        key: PRNGKeyArray,
    ) -> Mapping[str, AsyncDataset[GrugLmExample]]:
        """Return shuffled sources, which can include multiple buckets per component.

        Use ``train_mixture`` to combine these sources with their resolved sampling weights.
        """
        if self.prior_context_phases:
            raise ValueError(
                "prior_context_phases need per-source start offsets; build training data with train_mixture"
            )
        datasets, _ = self._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        return datasets

    def _base_train_sets(self, Pos: Axis) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        doc_caches = None if self._has_hierarchical_components() else self.build_caches("train")
        datasets = self.build_token_datasets(doc_caches, Pos, split="train")

        if self.num_validation_sequences is not None:
            for name, ds in datasets.items():
                if name in self.num_validation_sequences:
                    train_ds, _ = _split_into_trainval_sets(
                        ds, self.num_validation_sequences[name], shuffle=self.shuffle_before_trainval_split
                    )
                    datasets[name] = train_ds
        return datasets, doc_caches or {}

    def _split_train_holdout_sets(
        self,
        datasets: Mapping[str, AsyncDataset[GrugLmExample]],
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, AsyncDataset[GrugLmExample]]]:
        retained = dict(datasets)
        holdouts: dict[str, AsyncDataset[GrugLmExample]] = {}
        if self.train_holdout_sequences is None:
            return retained, holdouts

        assert self.train_holdout_seed is not None
        assert self.train_holdout_partition == "random_sparse_swap"
        unknown_components = set(self.train_holdout_sequences) - set(datasets)
        if unknown_components:
            raise ValueError(f"train_holdout_sequences contains unknown components: {sorted(unknown_components)}")
        for name, num_sequences in self.train_holdout_sequences.items():
            retained[name], holdouts[name] = datasets[name].random_holdout_split(
                num_sequences,
                key=_stable_simulated_epoch_subset_key(name, "train_holdout", self.train_holdout_seed),
                perm_type=self.permutation_type,
            )
        return retained, holdouts

    def holdout_sets(self, Pos: Axis) -> Mapping[str, AsyncDataset[GrugLmExample]]:
        """Return the frozen training holdouts before support selection or run-order shuffling."""
        datasets, _ = self._base_train_sets(Pos)
        _, holdouts = self._split_train_holdout_sets(datasets)
        return holdouts

    def _train_sets_and_caches(
        self,
        Pos: Axis,
        *,
        initial_batch_size: int | None = None,
        key: PRNGKeyArray,
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        datasets, doc_caches = self._base_train_sets(Pos)
        datasets, _ = self._split_train_holdout_sets(datasets)

        if key is None:
            key = jax.random.PRNGKey(0)

        shuffle_cfg = self.shuffle
        perm_type = self.permutation_type

        def shuffle_ds(ds, k):
            if isinstance(shuffle_cfg, BlockShuffleConfig):
                ds = ds.block_shuffle(
                    io_block_size=shuffle_cfg.io_block_size,
                    window_blocks=shuffle_cfg.window_blocks,
                    key=k,
                    perm_type=shuffle_cfg.perm_type,
                )
            elif shuffle_cfg is True:
                ds = ds.shuffle(k, perm_type=perm_type)
            return ds

        def shuffle_train_sets(
            ds_by_name: Mapping[str, AsyncDataset[GrugLmExample]],
        ) -> dict[str, AsyncDataset[GrugLmExample]]:
            key_iter = key_iterator(key)
            shuffled = {}
            overrides = self.train_component_shuffle_keys or {}
            for name, ds in ds_by_name.items():
                # Consume every key so an override leaves later components' default keys unchanged.
                component_key = next(key_iter)
                if name in overrides:
                    component_key = jnp.asarray(overrides[name], dtype=jnp.uint32)
                shuffled[name] = shuffle_ds(ds, component_key)
            return shuffled

        if (
            self.experiment_budget is not None and self.target_budget is not None
        ) and self.experiment_budget > self.target_budget:
            raise ValueError(
                f"Experiment budget should be smaller than target budget, got {self.experiment_budget} > {self.target_budget}"
            )

        def slice_for_simulated_epoching(
            ds_by_name: Mapping[str, AsyncDataset[GrugLmExample]],
            *,
            subset_seed: int | None,
        ) -> dict[str, AsyncDataset[GrugLmExample]]:
            assert self.experiment_budget is not None
            assert self.target_budget is not None

            simulated_data_ratio = self.experiment_budget / self.target_budget
            sliced_datasets: dict[str, AsyncDataset[GrugLmExample]] = {}
            for name, ds in ds_by_name.items():
                subset_dataset = ds
                if subset_seed is not None and shuffle_cfg:
                    subset_dataset = shuffle_ds(
                        ds,
                        _stable_simulated_epoch_subset_key(name, "train", subset_seed),
                    )

                true_length_of_dataset = len(ds.as_sync_dataset())
                pool_fraction = (self.simulated_epoch_pool_fractions or {}).get(name, 1.0)
                simulated_length_of_dataset = int(true_length_of_dataset * simulated_data_ratio * pool_fraction)
                sliced_datasets[name] = subset_dataset.slice_dataset(end_index=simulated_length_of_dataset)

            return sliced_datasets

        if self.experiment_budget is not None and self.target_budget is not None:
            if self.simulated_epoch_subset_seed is None:
                if shuffle_cfg:
                    datasets = shuffle_train_sets(datasets)
                datasets = slice_for_simulated_epoching(datasets, subset_seed=None)
            else:
                datasets = slice_for_simulated_epoching(
                    datasets,
                    subset_seed=self.simulated_epoch_subset_seed,
                )
                if shuffle_cfg:
                    datasets = shuffle_train_sets(datasets)
        elif shuffle_cfg and self.max_train_batches_subset_seed is None:
            datasets = shuffle_train_sets(datasets)

        if self.max_train_batches is not None:
            assert (
                initial_batch_size is not None
            ), "initial_batch_size must be provided if max_train_batches is provided"
            for name, ds in datasets.items():
                if name in self.max_train_batches:
                    if self.max_train_batches_subset_seed is not None:
                        ds = shuffle_ds(
                            ds,
                            _stable_simulated_epoch_subset_key(name, "train", self.max_train_batches_subset_seed),
                        )
                    start_batch = 0
                    if self.max_train_batches_start is not None:
                        start_batch = self.max_train_batches_start.get(name, 0)
                    start_sequence = start_batch * initial_batch_size
                    num_sequences = self.max_train_batches[name] * initial_batch_size
                    end_sequence = start_sequence + num_sequences
                    len_dataset = len(ds.as_sync_dataset())
                    assert (
                        end_sequence <= len_dataset
                    ), f"Capped sequence interval for {name} ({start_sequence}:{end_sequence}) exceeds dataset size ({len_dataset})"
                    datasets[name] = ds.slice_dataset(start_index=start_sequence, end_index=end_sequence)

        if shuffle_cfg and self.max_train_batches_subset_seed is not None:
            datasets = shuffle_train_sets(datasets)

        return datasets, doc_caches

    def _validation_datasets_unwrapped(self, Pos: Axis) -> dict[str, AsyncDataset[GrugLmExample]]:
        doc_caches = None if self._has_hierarchical_components() else self.build_caches("validation")
        validation_datasets = self.build_token_datasets(doc_caches, Pos, split="validation")

        if self.num_validation_sequences is not None:
            train_doc_caches = None if self._has_hierarchical_components() else self.build_caches("train")
            train_datasets = self.build_token_datasets(train_doc_caches, Pos, split="train")

            for name, num_sequences in self.num_validation_sequences.items():
                _, val_ds = _split_into_trainval_sets(
                    train_datasets[name], num_sequences, shuffle=self.shuffle_before_trainval_split
                )
                validation_datasets[name] = val_ds

        return validation_datasets

    def validation_sets(self, Pos: Axis) -> Mapping[str, AsyncDataset[LmExample]]:
        validation_datasets = self._validation_datasets_unwrapped(Pos)
        return {name: NamedLmDataset(ds, Pos) for name, ds in validation_datasets.items()}

    def _cache_items(self, split: str, *, include_zero_weight: bool = False) -> list[tuple[str, DatasetComponent]]:
        items: list[tuple[str, "DatasetComponent"]] = []
        for name, component in self.components.items():
            if split == "train" and not include_zero_weight and not self._has_nonzero_weight(name):
                continue
            if isinstance(component, DirectDatasetComponent):
                continue

            if isinstance(component, ConcatDatasetComponent):
                for child_name, child in component.children.items():
                    items.append((f"{name}/{child_name}", child))
                continue

            if isinstance(component, HierarchicalMixtureDatasetComponent):
                raise ValueError(
                    "HierarchicalMixtureDatasetComponent does not correspond to a single cache. "
                    "Build datasets directly instead of calling build_caches()."
                )

            if isinstance(component, LengthSkewDatasetComponent):
                if split == "train":
                    items.append((name, component.child))
                continue
            if not isinstance(component, DatasetComponent):
                raise ValueError(f"Unsupported component type for {name}: {type(component)}")
            items.append((name, component))
        return items

    def build_cache_catalog(
        self, catalog_path: str, *, splits: Sequence[str] = ("train", "validation")
    ) -> CacheCatalog:
        """Snapshot existing component ledgers into one catalog."""
        candidates: list[tuple[str, str, str]] = []
        for split in splits:
            for name, component in self._cache_items(split, include_zero_weight=True):
                cache_path = _component_cache_path(name, component, self.cache_dir, split)
                if cache_path is not None:
                    candidates.append((split, name, cache_path))

        catalog_splits: dict[str, dict[str, CacheCatalogEntry]] = {split: {} for split in splits}
        if candidates:
            max_workers = min(CACHE_METADATA_WORKERS, len(candidates))
            with (
                log_time(f"build_cache_catalog over {len(candidates)} caches"),
                ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="build_cache_catalog") as pool,
            ):
                pending = {
                    pool.submit(CacheLedger.load, cache_path): (split, name, cache_path)
                    for split, name, cache_path in candidates
                }
                for future in as_completed(pending):
                    split, name, cache_path = pending[future]
                    try:
                        ledger = future.result()
                    except FileNotFoundError:
                        if split == "validation":
                            logger.warning(
                                "No completed cache for %s in %s split; omitting it from %s", name, split, catalog_path
                            )
                            continue
                        raise FileNotFoundError(f"Cannot catalog missing cache for component {name} at {cache_path}")
                    if not ledger.is_finished:
                        raise ValueError(f"Cannot catalog unfinished cache for component {name} at {cache_path}")
                    catalog_splits[split][name] = CacheCatalogEntry(cache_dir=cache_path, ledger=ledger)

        catalog = CacheCatalog(splits=catalog_splits)
        catalog.write(catalog_path)
        return catalog

    def build_caches(self, split: str) -> dict[str, TreeCache[dict]]:
        items = self._cache_items(split)

        if not items:
            return {}

        catalog = self._loaded_cache_catalog
        # Materialize the tokenizer once before concurrent cache reads use it.
        tokenizer = self.the_tokenizer

        # Loads are pure GCS metadata reads and parallelize cleanly. Builds may
        # enter `_distributed_build_cache`, which uses unidentified jax
        # collectives paired across processes by dispatch order — running
        # multiple of those concurrently can cross-wire status broadcasts or
        # hang. Classify each component in the pool, then build any misses
        # serially in the original component order.
        def _load_or_defer(item: tuple[str, "DatasetComponent"]) -> _ClassifiedComponent:
            name, component = item
            if catalog is not None:
                entry = catalog.entry(split, name)
                if entry is None:
                    if split == "train":
                        raise KeyError(f"Cache catalog {self.cache_catalog} has no entry for {split}/{name}")
                    logger.warning(
                        "Cache catalog %s has no entry for %s/%s; skipping", self.cache_catalog, split, name
                    )
                    return name, None, None
                cache = load_lm_dataset_cache_from_ledger(
                    entry.cache_dir,
                    entry.ledger,
                    component.format,
                    tokenizer,
                    self.enforce_eos,
                )
                return name, cache, None

            cache_path = _component_cache_path(name, component, self.cache_dir, split)
            if cache_path is None:
                return name, None, None
            source = component.source

            if source is None:
                try:
                    cache = load_lm_dataset_cache(cache_path, component.format, tokenizer, self.enforce_eos)
                except FileNotFoundError:
                    raise ValueError(f"No source and no cache found for component {name} split {split}")
                return name, cache, None

            shard_source = source.get_shard_source(split)
            cache_exists = StoragePath(cache_path).exists()

            if shard_source is None:
                if not cache_exists:
                    logger.warning(f"No source for {name} in {split} split and no cache at {cache_path}, skipping")
                    return name, None, None
                cache = load_lm_dataset_cache(cache_path, component.format, tokenizer, self.enforce_eos)
                return name, cache, None

            if not self.auto_build_caches:
                if not cache_exists:
                    raise FileNotFoundError(f"Cache not found at {cache_path} and auto_build_caches is disabled")
                cache = load_lm_dataset_cache(cache_path, component.format, tokenizer, self.enforce_eos)
                return name, cache, None

            if cache_exists:
                try:
                    cache = load_lm_dataset_cache(cache_path, component.format, tokenizer, self.enforce_eos)
                    return name, cache, None
                except FileNotFoundError:
                    logger.warning(
                        "Cache dir at %s exists but is unloadable (likely a partial build); rebuilding it.",
                        cache_path,
                    )
            return name, None, (cache_path, shard_source, component.format)

        caches: dict[str, TreeCache[dict]] = {}
        to_build: list[tuple[str, tuple[str, ShardedDataSource, LmDatasetFormatBase]]] = []
        max_workers = min(CACHE_METADATA_WORKERS, len(items))
        classified: dict[int, _ClassifiedComponent] = {}
        with (
            log_time(f"build_caches[{split}] over {len(items)} components"),
            ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="build_caches") as pool,
        ):
            # Consume results as each future completes rather than in submission
            # order (`pool.map`), so a worker that raises — e.g. a tokenizer
            # staging failure — surfaces immediately and aborts the process
            # instead of being stranded behind a slower sibling's still-pending
            # load. Key by submission index so the serial build below runs in the
            # original component order, which must be identical across hosts for
            # `_distributed_build_cache`'s dispatch-order-paired collectives.
            index_of = {pool.submit(_load_or_defer, item): index for index, item in enumerate(items)}
            for future in as_completed(index_of):
                classified[index_of[future]] = future.result()

        for index in range(len(items)):
            name, cache, build_args = classified[index]
            if cache is not None:
                caches[name] = cache
            elif build_args is not None:
                to_build.append((name, build_args))

        for name, (cache_path, shard_source, fmt) in to_build:
            caches[name] = build_lm_dataset_cache(
                cache_path, shard_source, fmt, tokenizer, self.cache_options, self.enforce_eos
            )
        return caches

    @property
    def sources(self) -> Mapping[str, LmDatasetSourceConfigBase]:
        sources: dict[str, LmDatasetSourceConfigBase] = {}
        for name, comp in self.components.items():
            if isinstance(comp, DatasetComponent) and comp.source is not None:
                sources[name] = comp.source
        return sources

    def raw_tagged_eval_sets(self, Pos: Axis) -> list[tuple[AsyncDataset[GrugLmExample], list[str]]]:
        """Return validation examples with component tags and dataset names."""
        eval_sets = self._validation_datasets_unwrapped(Pos)
        tagged = []
        for name, ds in eval_sets.items():
            tags = (self.components[name].tags or []) + [name]
            tagged.append((ds, tags))
        return tagged

    def tagged_eval_sets(self, Pos: Axis) -> list[tuple[AsyncDataset[LmExample], list[str]]]:
        return [(NamedLmDataset(ds, Pos), tags) for ds, tags in self.raw_tagged_eval_sets(Pos)]


LMMixtureDatasetConfig: TypeAlias = LmDataConfig


def _get_token_key_for_component(component: DatasetComponentBase) -> str:
    """Get the appropriate token key based on component format."""
    if isinstance(component, DatasetComponent):
        return component.format.token_data_key
    return "input_ids"


def count_corpus_sizes(
    config: LmDataConfig,
    prefix: str = "data/stats/",
    seq_len: int = 4096,
) -> dict:
    stats: dict[str, int | float] = {}
    train_caches = config.build_caches("train")
    Pos = Axis("position", seq_len)

    weights: dict[str, float]
    if isinstance(config.train_weights, list):
        logger.warning("Stats are computed using the first stage of the mixture schedule.")
        train_weights = config.train_weights[0][1]
    else:
        train_weights = config.train_weights or {name: 1.0 for name in train_caches}
    total_weight = sum(train_weights.values()) if train_weights else 1.0
    weights = {name: weight / total_weight for name, weight in (train_weights or {}).items()}

    for name, cache in train_caches.items():
        metric_prefix = f"{prefix}train/{name}/"
        component = config.components[name]
        token_key = _get_token_key_for_component(component)
        total_tokens = cache.flat_field_length(token_key)
        stats[f"{metric_prefix}total_tokens"] = total_tokens
        stats[f"{metric_prefix}total_docs"] = cache.flat_field_num_rows(token_key)
        train_set = dataset_for_component(
            component,
            Pos,
            cache,
            eos_id=None,
            block_cross_document_attention=config.block_cross_document_attention,
            remainder="drop",
        )
        train_seqs = len(train_set.as_sync_dataset())
        stats[f"{metric_prefix}total_seqs"] = train_seqs
        if train_seqs == 0 or seq_len == 0:
            continue
        padding_fraction = 1 - (total_tokens / (train_seqs * seq_len))
        if padding_fraction < 0:
            stats[f"{metric_prefix}truncation_fraction"] = -padding_fraction
        else:
            stats[f"{metric_prefix}padding_fraction"] = padding_fraction
        if name in weights:
            weight = weights.get(name, 0.0)
            stats[f"{metric_prefix}weight"] = weight
            stats[f"{metric_prefix}normalized_weight"] = weights[name]
            stats[f"{metric_prefix}approx_global_tokens_per_pass"] = train_seqs * seq_len / max(weight, 1e-8)

    validation_caches = config.build_caches("validation")
    for name, cache in validation_caches.items():
        metric_prefix = f"{prefix}validation/{name}/"
        component = config.components[name]
        token_key = _get_token_key_for_component(component)
        stats[f"{metric_prefix}total_tokens"] = cache.flat_field_length(token_key)
        stats[f"{metric_prefix}total_docs"] = cache.flat_field_num_rows(token_key)
        validation_set = dataset_for_component(
            component,
            Pos,
            cache,
            eos_id=None,
            block_cross_document_attention=config.block_cross_document_attention,
            remainder="pad",
        )
        stats[f"{metric_prefix}total_seqs"] = len(validation_set.as_sync_dataset())

    return stats


if __name__ == "__main__":

    @levanter.config.main()
    def main(config: LmDataConfig):
        stats = count_corpus_sizes(config)

        print("TRAIN")
        for key, value in stats.items():
            if key.startswith("data/stats/train/"):
                name = key.split("/")[3]
                metric = key.split("/")[4]
                print(f"{name} {metric}: {value}")

        print("\nVALIDATION")
        for key, value in stats.items():
            if key.startswith("data/stats/validation/"):
                name = key.split("/")[3]
                metric = key.split("/")[4]
                print(f"{name} {metric}: {value}")

    main()  # pyrefly: ignore[missing-argument]  # levanter.config.main injects the parsed config at runtime
