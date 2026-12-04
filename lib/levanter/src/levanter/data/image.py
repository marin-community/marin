# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0


"""Image and conversation sources, preprocessing, batching, and caching."""

import abc
import logging
from dataclasses import asdict, dataclass
from functools import cached_property
from io import BytesIO
from typing import Any, Dict, Literal, Mapping, Optional, Sequence

import jax
import numpy as np
import requests
from datasets.fingerprint import Hasher
from draccus import ChoiceRegistry, field
from jaxtyping import PRNGKeyArray
from PIL import Image
from rigging.filesystem.storage_path import StoragePath, prefix_join
from typing_extensions import TypedDict
from zephyr import counters as zephyr_counters

from levanter.compat.hf_checkpoints import load_processor
from levanter.data._preprocessor import BatchProcessor
from levanter.data.dataset import AsyncDataset
from levanter.data.mixture import MixtureDataset, StopStrategy
from levanter.data.sharded_datasource import (
    ShardedDataSource,
    UrlDataSource,
    datasource_from_hf_or_none,
)
from levanter.data.text.datasets import BlockShuffleConfig
from levanter.store.cache import CacheOptions, TreeCache, build_or_load_cache
from levanter.tokenizers import chat_template_has_generation_block
from levanter.utils.jax_utils import key_iterator
from levanter.utils.logging import silence_transformer_nag

silence_transformer_nag()
from transformers import (  # noqa: E402
    PreTrainedTokenizerBase,
    ProcessorMixin,
)


logger = logging.getLogger(__name__)


class ConversationMessage(TypedDict):
    role: str
    content: list[dict[str, Any]]


class ConversationDict(TypedDict, total=False):
    messages: list[ConversationMessage]
    images: list[Any]
    audio: list[Any]
    videos: list[Any]


class ImageCaptionDict(TypedDict):
    image: Any
    text: str


def image_source_urls(urls: Sequence[str]) -> list[str]:
    """Expand shard patterns and find Parquet files under directories."""
    result: list[str] = []
    for specification in urls:
        for path in StoragePath(specification).expand_glob():
            if path.isdir():
                result.extend(str(match) for match in (path / "**/*.parquet").glob())
            else:
                result.append(str(path))
    return sorted(result)


ImageTextDict = dict[str, np.ndarray]


class _ImageDownloadError(OSError):
    """An HTTP image could not be fetched or decoded."""


def load_image_from_path_or_url(path_or_url: str) -> Image.Image:
    """Read an RGB image from a local path, HTTP URL, or storage URL."""
    if path_or_url.startswith(("http://", "https://")):
        try:
            with requests.get(path_or_url, timeout=30) as response:
                response.raise_for_status()
                with Image.open(BytesIO(response.content)) as image:
                    return image.convert("RGB")
        except OSError as error:
            raise _ImageDownloadError("Could not fetch or decode an HTTP image") from error
    if path_or_url.startswith(("gs://", "s3://", "hf://")):
        with StoragePath(path_or_url).open("rb") as f:
            image = Image.open(f)
            image.load()
    else:
        image = Image.open(path_or_url)

    return image.convert("RGB")


def load_image(image_data: Any) -> Image.Image:
    """Decode an RGB image from a path, array, PIL image, or Hugging Face image record."""
    match image_data:
        case Image.Image():
            return image_data.convert("RGB")
        case str():
            return load_image_from_path_or_url(image_data)
        case np.ndarray():
            return Image.fromarray(image_data).convert("RGB")
        case {"bytes": bytes() as encoded}:
            with Image.open(BytesIO(encoded)) as image:
                return image.convert("RGB")
        case {"path": str() as path}:
            return load_image_from_path_or_url(path)
        case _:
            raise ValueError(f"Unsupported image data: {type(image_data)}")


def _load_images_for_cache(references: Sequence[Any]) -> list[Image.Image] | None:
    try:
        return [load_image(reference) for reference in references]
    except _ImageDownloadError:
        zephyr_counters.pipeline.update_counter("levanter/rows_skipped_failed_image_download", 1)
        return None


def _processor_fields(processor: ProcessorMixin, encoded: Mapping[str, Any]) -> ImageTextDict:
    """Remove the batch axis from text fields while preserving grouped image fields."""
    sequence_keys = {
        *processor.tokenizer.model_input_names,
        "input_ids",
        "attention_mask",
        "token_type_ids",
        "mm_token_type_ids",
    }
    return {key: np.asarray(value[0] if key in sequence_keys else value) for key, value in encoded.items()}


class _Uint8Pixels:
    """Recover RGB bytes from rescaled and normalized processor pixels."""

    def __init__(self, processor: ProcessorMixin):
        image_processor = processor.image_processor
        self.processor_name = type(image_processor).__name__
        self.rescale = image_processor.rescale_factor if getattr(image_processor, "do_rescale", False) else 1.0
        normalize = getattr(image_processor, "do_normalize", False)
        self.mean = np.broadcast_to(np.asarray(image_processor.image_mean if normalize else 0, dtype=np.float32), (3,))
        self.std = np.broadcast_to(np.asarray(image_processor.image_std if normalize else 1, dtype=np.float32), (3,))
        levels = (np.arange(256, dtype=np.float64)[:, None] * self.rescale).astype(np.float32)
        self.levels = (levels - self.mean) / self.std

    def _rgb_view(self, row: ImageTextDict) -> tuple[np.ndarray, int]:
        pixels = row["pixel_values"]
        if pixels.ndim >= 4 and pixels.shape[-3] == 3:
            return np.moveaxis(pixels, -3, -1), -3
        if pixels.ndim >= 2 and pixels.shape[-1] % 3 == 0:
            patch_area = pixels.shape[-1] // 3
            if "pixel_attention_mask" in row:
                # SigLIP2 flattens channels-last patches.
                return pixels.reshape(*pixels.shape[:-1], patch_area, 3), -1
            if "image_grid_thw" in row:
                # Qwen2-VL flattens channels-first patches.
                patches = pixels.reshape(*pixels.shape[:-1], 3, patch_area)
                return np.moveaxis(patches, -2, -1), -2
        raise ValueError(f"{self.processor_name} pixel layout requires pixel_cache_dtype='float32'")

    def encode(self, row: ImageTextDict) -> ImageTextDict:
        pixels, channel_axis = self._rgb_view(row)
        raw = np.rint((pixels * self.std + self.mean) / self.rescale).clip(0, 255).astype(np.uint8)
        restored = self.levels[raw, np.arange(3)]
        # Processors can pad patches with zeros after normalization.
        zero_mask = (pixels == 0) & (restored != 0)
        restored[zero_mask] = 0
        if not np.allclose(restored, pixels, rtol=1e-6, atol=1e-6):
            raise ValueError(
                f"{self.processor_name} pixels do not round-trip through uint8. Set pixel_cache_dtype='float32'."
            )
        stored = np.moveaxis(raw, -1, channel_axis).reshape(row["pixel_values"].shape)
        return {
            **row,
            "pixel_values": stored,
            "_pixel_zero_mask": np.packbits(zero_mask) if zero_mask.any() else np.empty(0, np.uint8),
        }

    def decode(self, row: ImageTextDict) -> ImageTextDict:
        pixels, channel_axis = self._rgb_view(row)
        restored = self.levels[pixels, np.arange(3)]
        zero_mask = row["_pixel_zero_mask"]
        if zero_mask.size:
            restored[np.unpackbits(zero_mask, count=restored.size).reshape(restored.shape).astype(bool)] = 0
        decoded = np.moveaxis(restored, -1, channel_axis).reshape(row["pixel_values"].shape)
        result = dict(row)
        del result["_pixel_zero_mask"]
        result["pixel_values"] = decoded
        return result


@dataclass
class _Uint8ImageCacheProcessor[T](BatchProcessor[T, ImageTextDict]):
    processor: BatchProcessor[T, ImageTextDict]
    pixels: _Uint8Pixels

    def __call__(self, batch: Sequence[T]) -> Sequence[ImageTextDict]:
        return [self.pixels.encode(row) for row in self.processor(batch)]

    @cached_property
    def output_exemplar(self) -> ImageTextDict:
        return self.pixels.encode(self.processor.output_exemplar)

    @property
    def metadata(self) -> dict[str, Any]:
        return {**self.processor.metadata, "pixel_cache_dtype": "uint8"}

    @property
    def num_cpus(self) -> float | int:
        return self.processor.num_cpus


class ImageCaptionProcessor(BatchProcessor[ImageCaptionDict, ImageTextDict]):
    """Prepare contrastive image-caption processor outputs for caching."""

    def __init__(self, processor: ProcessorMixin, *, max_length: int, padding: bool = True):
        self.processor = processor
        self.max_length = max_length
        self.padding = padding

    def _process(self, caption: str, image: Image.Image, *, truncate: bool) -> ImageTextDict:
        options: dict[str, Any] = dict(
            return_tensors="np",
            return_attention_mask=True,
            padding="max_length" if truncate and self.padding else False,
            truncation=truncate,
            max_length=self.max_length if truncate else None,
        )
        encoded = self.processor(text=[caption], images=[image], **options)
        result = _processor_fields(self.processor, encoded)
        result["loss_mask"] = result["attention_mask"].astype(np.float32)
        return result

    @cached_property
    def output_exemplar(self) -> ImageTextDict:
        return self._process("caption", Image.new("RGB", (32, 32)), truncate=False)

    def __call__(self, batch: Sequence[ImageCaptionDict]) -> Sequence[ImageTextDict]:
        results = []
        for item in batch:
            images = _load_images_for_cache([item["image"]])
            if images is not None:
                results.append(self._process(item["text"], images[0], truncate=True))
        return results

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "format": "image-caption",
            "processor": self.processor.to_dict(),
            "tokenizer": self.processor.tokenizer.name_or_path,
            "padding_side": self.processor.tokenizer.padding_side,
            "truncation_side": self.processor.tokenizer.truncation_side,
            "max_length": self.max_length,
            "padding": self.padding,
        }

    @property
    def num_cpus(self) -> int:
        return 2


class ImageTextConversationProcessor(BatchProcessor[ConversationDict, ImageTextDict]):
    """Prepare image-text conversations and assistant loss masks for caching."""

    def __init__(
        self,
        processor: ProcessorMixin,
        *,
        max_length: int,
        padding: bool = True,
        add_generation_prompt: bool = False,
        mask_prompt: bool = True,
    ):
        self.processor = processor
        self.max_length = max_length
        self.padding = padding
        self.add_generation_prompt = add_generation_prompt
        self.mask_prompt = mask_prompt
        self.template = processor.chat_template or processor.tokenizer.chat_template
        if isinstance(self.template, dict):
            self.template = self.template["default"]
        if self.template is None:
            raise ValueError("Conversation preprocessing requires a chat template")
        if mask_prompt and not chat_template_has_generation_block(self.template):
            raise ValueError("Assistant masking requires a chat template with a generation block")

    def _process(
        self, messages: list[ConversationMessage], images: list[Image.Image], *, max_length: int | None
    ) -> ImageTextDict | None:
        tokenizer = self.processor.tokenizer
        template_args = dict(chat_template=self.template, add_generation_prompt=self.add_generation_prompt)
        prompt = self.processor.apply_chat_template(messages, tokenize=False, **template_args)
        pad = self.padding and max_length is not None
        # Keep all images for this prompt in one sample. Truncation could split their expanded tokens.
        text_options: dict[str, Any] = dict(
            return_tensors="np",
            return_attention_mask=True,
            padding="max_length" if pad else False,
            max_length=max_length if pad else None,
            truncation=False,
            add_special_tokens=False,
        )
        encoded = self.processor(text=[prompt], images=[images] if images else None, **text_options)
        result = _processor_fields(self.processor, encoded)
        ids = result["input_ids"]
        if max_length is not None and len(ids) > max_length:
            return None

        active = result["attention_mask"].astype(bool)
        image_ids = self.processor.image_token_ids
        text = active & ~np.isin(ids, image_ids)
        loss = text.astype(np.float32)
        if self.mask_prompt:
            # Image expansion shifts token positions. Match the remaining text to its template mask.
            original = tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True, **template_args
            )
            original_ids = np.asarray(original["input_ids"])
            original_text = ~np.isin(original_ids, image_ids)
            if not np.array_equal(ids[text], original_ids[original_text]):
                raise ValueError(
                    f"Cannot align {type(self.processor).__name__} text tokens with the chat template's assistant mask"
                )
            loss[text] = np.asarray(original["assistant_masks"])[original_text]
        result["loss_mask"] = loss
        return result

    @cached_property
    def output_exemplar(self) -> ImageTextDict:
        image = Image.new("RGB", (32, 32))
        record = image_caption_to_conversation({"image": image, "text": "caption"})
        fields = self._process(record["messages"], [image], max_length=None)
        assert fields is not None
        return fields

    def __call__(self, batch: Sequence[ConversationDict]) -> Sequence[ImageTextDict]:
        results = []
        too_long = 0
        for item in batch:
            if item.get("audio") or item.get("videos"):
                raise ValueError("Image preprocessing accepts image and text content")
            images = _load_images_for_cache(item.get("images", []))
            if images is None:
                continue
            fields = self._process(item["messages"], images, max_length=self.max_length)
            if fields is None:
                too_long += 1
                continue
            if not images:
                # TreeCache requires the same fields and ranks for text-only rows.
                for key, exemplar in self.output_exemplar.items():
                    if key not in fields:
                        fields[key] = exemplar[:0]
            results.append(fields)
        if too_long:
            logger.warning(
                "Dropped %d conversations longer than %d tokens after image expansion", too_long, self.max_length
            )
        return results

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "format": "image-text-conversation",
            "processor": self.processor.to_dict(),
            "tokenizer": self.processor.tokenizer.name_or_path,
            "padding_side": self.processor.tokenizer.padding_side,
            "template": self.template,
            "max_length": self.max_length,
            "padding": self.padding,
            "mask_prompt": self.mask_prompt,
            "add_generation_prompt": self.add_generation_prompt,
        }

    @property
    def num_cpus(self) -> int:
        return 2


def image_caption_to_conversation(record: ImageCaptionDict) -> ConversationDict:
    """Represent an image-caption pair as a user image and assistant caption."""
    return {
        "messages": [
            {"role": "user", "content": [{"type": "image"}]},
            {"role": "assistant", "content": [{"type": "text", "text": record["text"]}]},
        ],
        "images": [record["image"]],
    }


@dataclass
class ImageTextSource(ChoiceRegistry, abc.ABC):
    """Source for image-caption pairs or image-text conversations."""

    id: str | None = None  # Hugging Face dataset ID or path
    name: str | None = None  # Hugging Face dataset configuration
    stream: bool = True

    train_split: str = "train"
    validation_split: str = "validation"
    train_urls: list[str] = field(default_factory=list)
    validation_urls: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.id is not None and (self.train_urls or self.validation_urls):
            raise ValueError("Configure either a Hugging Face dataset ID or split URLs, not both")

    def urls_for_split(self, split: str) -> list[str]:
        split_urls = {self.train_split: self.train_urls, self.validation_split: self.validation_urls}
        if split not in split_urls:
            raise ValueError(f"Unknown split: {split}")
        return image_source_urls(split_urls[split])

    def _raw_source(
        self, split: str, urls: Sequence[str] | None, columns: list[str] | None = None
    ) -> ShardedDataSource[dict] | None:
        if self.id is not None:
            return datasource_from_hf_or_none(self.id, split=split, name=self.name, streaming=self.stream)
        if urls is None:
            urls = self.urls_for_split(split)
        return UrlDataSource(urls, columns=columns) if urls else None

    @abc.abstractmethod
    def get_shard_source(
        self, split: str, *, urls: Sequence[str] | None = None
    ) -> ShardedDataSource[ImageCaptionDict | ConversationDict] | None:
        """Open a split, optionally reusing its resolved shard URLs."""
        raise NotImplementedError


@ImageTextSource.register_subclass("caption")
@dataclass
class ImageCaptionDatasetSourceConfig(ImageTextSource):
    """Read one image and caption per record."""

    image_key: str = "image"
    text_key: str = "text"

    def get_shard_source(
        self, split: str, *, urls: Sequence[str] | None = None
    ) -> ShardedDataSource[ImageCaptionDict] | None:
        source = self._raw_source(split, urls, [self.image_key, self.text_key])
        return None if source is None else source.map(self._caption_fields)

    def _caption_fields(self, record: dict) -> ImageCaptionDict:
        return {"image": record[self.image_key], "text": record[self.text_key]}


@ImageTextSource.register_subclass("conversation")
@dataclass
class ImageTextConversationSourceConfig(ImageTextSource):
    """Read chat turns with one image reference per placeholder, in order."""

    messages_key: str = "messages"
    images_key: str = "images"

    def get_shard_source(
        self, split: str, *, urls: Sequence[str] | None = None
    ) -> ShardedDataSource[ConversationDict] | None:
        source = self._raw_source(split, urls)
        return None if source is None else source.map(self._conversation)

    def _conversation(self, record: dict) -> ConversationDict:
        return {
            "messages": record[self.messages_key],
            "images": record.get(self.images_key, []),
            "audio": record.get("audio", []),
            "videos": record.get("videos", []),
        }


@dataclass
class ImageTextTaskConfig(abc.ABC):
    """Base configuration for image-text tasks."""

    processor: str
    max_length: int = 2048
    padding: bool = True
    mask_prompt: bool = True
    pixel_cache_dtype: Literal["uint8", "float32"] = "uint8"
    """On-disk pixel dtype. Dataset reads return processor-normalized pixels."""

    @cached_property
    def the_processor(self) -> ProcessorMixin:
        return load_processor(self.processor)

    @cached_property
    def the_tokenizer(self) -> PreTrainedTokenizerBase:
        return self.the_processor.tokenizer

    @cached_property
    def _uint8_pixels(self) -> _Uint8Pixels:
        return _Uint8Pixels(self.the_processor)

    def _dataset_from_cache(self, cache: TreeCache[ImageTextDict]) -> AsyncDataset[ImageTextDict]:
        return cache.map(self._uint8_pixels.decode) if self.pixel_cache_dtype == "uint8" else cache

    @abc.abstractmethod
    def train_set(
        self,
        options: CacheOptions = CacheOptions.default(),
    ) -> AsyncDataset[ImageTextDict]:
        pass

    @abc.abstractmethod
    def validation_sets(self) -> Mapping[str, AsyncDataset[ImageTextDict]]:
        pass


@dataclass(kw_only=True)
class ImageTextIODatasetConfig(ImageTextTaskConfig):
    """Preprocess a normalized image source into a persistent cache."""

    source: ImageTextSource
    cache_dir: str

    def train_set(
        self,
        options: CacheOptions = CacheOptions.default(),
    ) -> AsyncDataset[ImageTextDict]:
        cache = self.build_or_load_cache(self.source.train_split, options)
        if cache is None:
            raise ValueError("No training set!")
        return self._dataset_from_cache(cache)

    def validation_sets(self) -> Mapping[str, AsyncDataset[ImageTextDict]]:
        cache = self.build_or_load_cache(self.source.validation_split)
        return {"": self._dataset_from_cache(cache)} if cache is not None else {}

    def build_or_load_cache(
        self,
        split: str,
        cache_options: CacheOptions = CacheOptions.default(),
    ) -> Optional[TreeCache[ImageTextDict]]:
        """Build or open the on-disk cache in its configured storage format."""
        urls = self.source.urls_for_split(split) if self.source.id is None else None
        source = self.source.get_shard_source(split, urls=urls)
        if source is None:
            return None
        match self.source:
            case ImageCaptionDatasetSourceConfig():
                processor = ImageCaptionProcessor(self.the_processor, max_length=self.max_length, padding=self.padding)
            case ImageTextConversationSourceConfig():
                processor = ImageTextConversationProcessor(
                    self.the_processor,
                    max_length=self.max_length,
                    padding=self.padding,
                    mask_prompt=self.mask_prompt,
                )
            case _:
                raise TypeError(f"Unsupported image source: {type(self.source).__name__}")
        cache_processor = (
            _Uint8ImageCacheProcessor(processor, self._uint8_pixels)
            if self.pixel_cache_dtype == "uint8"
            else processor
        )
        source_config = asdict(self.source)
        for key in ("train_urls", "validation_urls", "train_split", "validation_split"):
            del source_config[key]
        fingerprint = Hasher.hash({"source": source_config, "urls": urls, "processor": cache_processor.metadata})
        cache_dir = prefix_join(self.cache_dir, split)
        return build_or_load_cache(
            prefix_join(cache_dir, f"processor-inputs/{fingerprint}"), source, cache_processor, options=cache_options
        )


@dataclass
class ImageTextMixtureDatasetConfig(ImageTextTaskConfig):
    """Mix cached image-caption and conversation datasets by weight."""

    cache_dir: str = "cache/"

    configs: Dict[str, ImageTextSource] = field(default_factory=dict)
    train_weights: Dict[str, float] = field(default_factory=dict)
    """Relative sampling weights, keyed by source name."""
    shuffle: bool | BlockShuffleConfig = False
    """Use a full permutation, source order, or hierarchical block shuffling."""
    stop_strategy: str = field(default=StopStrategy.RESTART_STRATEGY)
    mixture_block_size: int = 2048

    def __post_init__(self) -> None:
        if not isinstance(self.shuffle, (bool, BlockShuffleConfig)):
            raise TypeError("shuffle must be a bool or BlockShuffleConfig")

        if not self.configs:
            raise ValueError("At least one dataset must be provided")

        if self.configs.keys() != self.train_weights.keys():
            raise ValueError(
                f"The keys in configs and weights must be the same; got {self.configs.keys()} and"
                f" {self.train_weights.keys()}"
            )

    def train_set(
        self,
        options: CacheOptions = CacheOptions.default(),
        *,
        key: Optional[PRNGKeyArray] = None,
    ) -> AsyncDataset[ImageTextDict]:
        image_datasets = self.training_sets(options=options)

        if key is None:
            key = jax.random.PRNGKey(0)

        mix_key, shuffle_key = jax.random.split(key)

        if self.shuffle:
            shuffled: dict[str, AsyncDataset[ImageTextDict]] = {}
            for (name, ds), source_key in zip(image_datasets.items(), key_iterator(shuffle_key)):
                if self.shuffle is True:
                    shuffled[name] = ds.shuffle(source_key)
                else:
                    shuffled[name] = ds.block_shuffle(
                        io_block_size=self.shuffle.io_block_size,
                        window_blocks=self.shuffle.window_blocks,
                        perm_type=self.shuffle.perm_type,
                        key=source_key,
                    )
            image_datasets = shuffled

        return MixtureDataset(
            datasets=image_datasets,
            weights={name: self.train_weights[name] for name in image_datasets},
            stop_strategy=self.stop_strategy,
            key=mix_key,
            block_size=self.mixture_block_size,
        )

    def training_sets(
        self, options: CacheOptions = CacheOptions.default()
    ) -> Mapping[str, AsyncDataset[ImageTextDict]]:
        return {name: self._dataset_from_cache(cache) for name, cache in self.build_caches("train", options).items()}

    def validation_sets(self) -> Mapping[str, AsyncDataset[ImageTextDict]]:
        return {name: self._dataset_from_cache(cache) for name, cache in self.build_caches("validation").items()}

    def build_caches(
        self,
        split: str,
        options: CacheOptions = CacheOptions.default(),
    ) -> Dict[str, TreeCache[ImageTextDict]]:
        caches = {}
        for name, source in self.configs.items():
            if self.train_weights[name] == 0 and split == "train":
                continue
            dataset = ImageTextIODatasetConfig(
                processor=self.processor,
                max_length=self.max_length,
                padding=self.padding,
                mask_prompt=self.mask_prompt,
                pixel_cache_dtype=self.pixel_cache_dtype,
                source=source,
                cache_dir=prefix_join(self.cache_dir, name),
            )
            source_split = (
                source.train_split if split == "train" else source.validation_split if split == "validation" else split
            )
            cache = dataset.build_or_load_cache(source_split, options)
            if cache is not None:
                caches[name] = cache
        return caches
