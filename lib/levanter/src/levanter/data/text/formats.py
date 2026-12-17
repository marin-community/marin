# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, TypedDict

import numpy as np
from draccus import PluginRegistry

from levanter.data._preprocessor import BatchProcessor
from levanter.tokenizers import MarinTokenizer, chat_template_has_generation_block

from ._batch_tokenizer import BatchTokenizer, LongStringSplit


class TokenSeqDict(TypedDict):
    input_ids: np.ndarray
    loss_weights: NotRequired[np.ndarray]
    valid_tokens: NotRequired[np.ndarray]


class LmDatasetFormatBase(PluginRegistry, discover_packages_path="levanter.data.text"):
    # PluginRegistry so the format subclasses split across formats.py, preference.py, and
    # trace_chat.py register lazily on first parse -- levanter/data/text/__init__.py no longer
    # imports them eagerly, so draccus discovers them under the package path instead.
    @classmethod
    def default_choice_name(cls) -> str | None:
        return "text"

    @property
    def token_data_key(self) -> str:
        return "input_ids"

    def build_preprocessor(
        self, tokenizer: MarinTokenizer, *, enforce_eos: bool = True, enforce_bos: bool = True
    ) -> BatchProcessor[dict, dict]:
        raise ValueError(f"Unknown format {self}")


@LmDatasetFormatBase.register_subclass("text")
@dataclass(frozen=True)
class TextLmDatasetFormat(LmDatasetFormatBase):
    """Dataset configuration for raw text examples."""

    text_key: str = "text"  # key for the text field in the jsonl file
    # Existing caches were built with WHITESPACE; config fingerprints leave the field out at that value.
    long_string_split: LongStringSplit = field(
        default=LongStringSplit.WHITESPACE, metadata={"fingerprint_omit_value": LongStringSplit.WHITESPACE}
    )

    def build_preprocessor(
        self, tokenizer: MarinTokenizer, *, enforce_eos: bool = True, enforce_bos: bool = True
    ) -> BatchProcessor[dict, dict]:
        return BatchTokenizer(
            tokenizer,
            enforce_bos=enforce_bos,
            enforce_eos=enforce_eos,
            text_field=self.text_key,
            long_string_split=self.long_string_split,
        )


@LmDatasetFormatBase.register_subclass("chat")
@dataclass(frozen=True)
class ChatLmDatasetFormat(LmDatasetFormatBase):
    """Dataset configuration for multi-turn chat transcripts."""

    messages_field: str = "messages"
    chat_template: str | None = None
    system_prompt: str | None = None
    chat_template_kwargs: str | None = "chat_template_kwargs"
    pack: bool | int | None = None  # None => default pack behavior (currently pack)
    mask_user_turns: bool = True
    slice_strategy: Literal["left", "right", "raise", "drop"] = "left"
    # Omitted from step fingerprints while unset, so existing chat caches and recipes keep their identities.
    train_messages_field: str | None = field(default=None, metadata={"fingerprint_omit_value": None})
    """Column holding one boolean per message. Assistant messages flagged False stay in context but get no loss.

    Every row must carry the column when this is set; a missing value is an error, not "train every turn".
    """

    def __post_init__(self):
        # The flags zero the assistant mask, which the chat dataset discards unless user turns are masked.
        if self.train_messages_field is not None and not self.mask_user_turns:
            raise ValueError("train_messages_field requires mask_user_turns=True")

    def build_preprocessor(
        self, tokenizer: MarinTokenizer, *, enforce_eos: bool = True, enforce_bos: bool = True
    ) -> BatchProcessor[dict, dict]:
        return ChatProcessor(
            tokenizer,
            messages_field=self.messages_field,
            chat_template=self.chat_template,
            system_prompt_field=self.system_prompt,
            chat_template_kwargs_field=self.chat_template_kwargs,
            mask_user_turns=self.mask_user_turns,
            train_messages_field=self.train_messages_field,
        )


@LmDatasetFormatBase.register_subclass("serialized_chat")
@dataclass(frozen=True)
class SerializedChatLmDatasetFormat(LmDatasetFormatBase):
    """Assistant-only view of existing rendered-chat token caches.

    The pinned tokenizer must encode the complete assistant header, including its
    trailing delimiter, as ``assistant_prefix``. This view masks the headers and
    all non-assistant messages without retokenizing or rewriting the cache.
    """

    message_start_id: int
    assistant_prefix: tuple[int, ...]
    text_key: str = "text"

    def build_preprocessor(
        self, tokenizer: MarinTokenizer, *, enforce_eos: bool = True, enforce_bos: bool = True
    ) -> BatchProcessor[dict, dict]:
        return BatchTokenizer(tokenizer, enforce_bos=enforce_bos, enforce_eos=enforce_eos, text_field=self.text_key)


@LmDatasetFormatBase.register_subclass("prebuilt")
@dataclass(frozen=True)
class PrebuiltLmDatasetFormat(LmDatasetFormatBase):
    """Dataset configuration for caches that already contain tokenized sequences.

    Attributes:
        input_ids_key: Field name containing token ids.
        loss_weights_key: Optional field name containing loss weights.
        loss_weight_transform: Optional callable to transform loss weights before training.
    """

    input_ids_key: str = "input_ids"
    loss_weights_key: str | None = None
    loss_weight_transform: Callable[[np.ndarray], np.ndarray] | None = None

    @property
    def token_data_key(self) -> str:
        return self.input_ids_key

    def build_preprocessor(
        self, tokenizer: MarinTokenizer, *, enforce_eos: bool = True, enforce_bos: bool = True
    ) -> BatchProcessor[dict, dict]:
        del tokenizer, enforce_eos, enforce_bos
        return PrebuiltCacheProcessor(self.input_ids_key, self.loss_weights_key)


class PrebuiltCacheProcessor(BatchProcessor[dict, dict]):
    """
    Processor that normalizes prebuilt cache records to consistent dtypes.
    """

    def __init__(self, input_ids_key: str, loss_weights_key: str | None):
        self.input_ids_key = input_ids_key
        self.loss_weights_key = loss_weights_key
        self._exemplar: dict[str, np.ndarray] = {input_ids_key: np.zeros((0,), dtype=np.int32)}
        if loss_weights_key is not None:
            self._exemplar[loss_weights_key] = np.zeros((0,), dtype=np.float32)

    def __call__(self, batch: Sequence[dict]) -> Sequence[dict]:
        out = []
        for example in batch:
            if self.input_ids_key not in example:
                raise ValueError(f"Missing required field '{self.input_ids_key}' in prebuilt example.")
            item: dict[str, np.ndarray] = {
                self.input_ids_key: np.asarray(example[self.input_ids_key], dtype=np.int32),
            }
            if self.loss_weights_key is not None:
                if self.loss_weights_key not in example:
                    raise ValueError(f"Missing required field '{self.loss_weights_key}' in prebuilt example.")
                item[self.loss_weights_key] = np.asarray(example[self.loss_weights_key], dtype=np.float32)
            out.append(item)
        return out

    @property
    def output_exemplar(self) -> dict:
        return self._exemplar

    @property
    def num_cpus(self) -> int:
        return 1

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "input_ids_key": self.input_ids_key,
            "loss_weights_key": self.loss_weights_key,
        }


class ProcessedChatDict(TypedDict):
    input_ids: np.ndarray
    assistant_masks: np.ndarray


class ChatProcessor(BatchProcessor[dict, dict]):
    """
    Processor that converts chat data into token ids and assistant masks via chat templates.
    """

    def __init__(
        self,
        tokenizer: MarinTokenizer,
        chat_template: str | None = None,
        messages_field: str = "messages",
        system_prompt_field: str | None = "system",
        chat_template_kwargs_field: str | None = "chat_template_kwargs",
        mask_user_turns: bool = True,
        train_messages_field: str | None = None,
    ):
        if chat_template is None and tokenizer.chat_template is None:
            raise ValueError("No chat template provided and tokenizer has no default chat template")
        self.tokenizer = tokenizer
        self.chat_template = chat_template or tokenizer.chat_template
        self.messages_field = messages_field
        self.system_prompt_field = system_prompt_field
        self.chat_template_kwargs_field = chat_template_kwargs_field
        self.mask_user_turns = mask_user_turns
        self.train_messages_field = train_messages_field

        if self.chat_template is None:
            raise ValueError("No chat template provided and tokenizer has no default chat template")

        if mask_user_turns and not chat_template_has_generation_block(self.chat_template):
            raise ValueError(
                "Chat template must contain {% generation %} to indicate the position of the assistant message "
                "if mask_user_turns is True."
            )

    def _example_train_flags(self, example: dict, num_messages: int) -> list[bool] | None:
        """Per-message training flags for one example, or None when the format does not use them."""
        if self.train_messages_field is None:
            return None
        if example.get(self.train_messages_field) is None:
            raise ValueError(f"Row has no {self.train_messages_field}; it is required when the field is set")
        flags = list(example[self.train_messages_field])
        if any(not isinstance(flag, (bool, np.bool_)) for flag in flags):
            raise ValueError(f"{self.train_messages_field} must contain only booleans")
        if len(flags) != num_messages:
            raise ValueError(f"{self.train_messages_field} must have one flag per message")
        return flags

    def __call__(self, batch: Sequence[dict]) -> Sequence[dict]:
        messages: list[list[dict[str, Any]]] = []
        chat_kwargs_list: list[Mapping[str, Any] | None] = []
        train_flags: list[list[bool] | None] = []
        for example in batch:
            example_messages = example[self.messages_field]
            normalized_messages = list(example_messages)
            flags = self._example_train_flags(example, len(normalized_messages))

            if self.system_prompt_field is not None and self.system_prompt_field in example:
                system_content = example[self.system_prompt_field]
                if system_content is not None:
                    if isinstance(system_content, Mapping):
                        system_message = dict(system_content)
                        system_message["role"] = "system"
                        if "content" not in system_message:
                            raise ValueError("System prompt mapping must include 'content'.")
                    else:
                        system_message = {"role": "system", "content": system_content}
                    normalized_messages = [system_message, *normalized_messages]
                    if flags is not None:
                        flags = [False, *flags]

            messages.append(normalized_messages)
            train_flags.append(flags)

            example_kwargs: Mapping[str, Any] | None = None
            if self.chat_template_kwargs_field is not None and self.chat_template_kwargs_field in example:
                raw_kwargs = example[self.chat_template_kwargs_field]
                if raw_kwargs is not None:
                    if not isinstance(raw_kwargs, Mapping):
                        raise ValueError("chat_template_kwargs must be a mapping when present.")
                    example_kwargs = dict(raw_kwargs)
            chat_kwargs_list.append(example_kwargs)

        tokenized = self._tokenize_messages(messages, chat_kwargs_list)
        masks = [
            mask if flags is None else _mask_untrained_messages(mask, spans, flags)
            for mask, flags, spans in zip(
                tokenized["assistant_masks"],
                train_flags,
                tokenized.get("message_spans", [None] * len(train_flags)),
                strict=True,
            )
        ]
        for seq, mask_for_seq in zip(batch, masks):
            if not np.any(mask_for_seq):
                if self.train_messages_field is not None:
                    raise ValueError("Chat has no assistant tokens eligible for loss after applying training flags")
                raise ValueError(f"Chat did not contain an assistant message for sequence {seq}")

        out: list[dict] = []
        for ids, mask in zip(tokenized["input_ids"], masks):
            out.append(
                {
                    "input_ids": np.array(ids, dtype=np.int32),
                    "assistant_masks": np.array(mask, dtype=np.int32),
                }
            )
        return out

    def _tokenize_messages(
        self,
        messages: list[list[dict[str, Any]]],
        chat_kwargs_list: list[Mapping[str, Any] | None],
    ) -> dict[str, Any]:
        span_kwargs = {"return_message_spans": True} if self.train_messages_field is not None else {}
        if not any(chat_kwargs_list):
            return self.tokenizer.apply_chat_template_with_masks(
                messages,
                chat_template=self.chat_template,
                **span_kwargs,
            )

        input_ids_batches: list[list[int]] = []
        assistant_mask_batches: list[list[int]] = []
        span_batches: list[list[tuple[int, int]]] = []
        for conversation, example_kwargs in zip(messages, chat_kwargs_list, strict=True):
            kwargs_dict = dict(example_kwargs) if example_kwargs is not None else {}
            for forbidden in ("tokenize", "return_assistant_tokens_mask", "return_dict", "return_message_spans"):
                if forbidden in kwargs_dict:
                    raise ValueError(f"chat_template_kwargs may not override '{forbidden}'.")

            chat_template_override = kwargs_dict.pop("chat_template", self.chat_template)
            if chat_template_override is None:
                raise ValueError("Chat template must be provided either in the dataset format or per example.")

            kwargs_dict.pop("add_generation_prompt", None)
            tokenized = self.tokenizer.apply_chat_template_with_masks(
                [conversation],
                chat_template=chat_template_override,
                **span_kwargs,
                **kwargs_dict,
            )
            input_ids_batches.extend(tokenized["input_ids"])
            assistant_mask_batches.extend(tokenized["assistant_masks"])
            if self.train_messages_field is not None:
                span_batches.extend(tokenized["message_spans"])

        result: dict[str, Any] = {"input_ids": input_ids_batches, "assistant_masks": assistant_mask_batches}
        if self.train_messages_field is not None:
            result["message_spans"] = span_batches
        return result

    @property
    def output_exemplar(self):
        return {
            "input_ids": np.zeros((0,), dtype=np.int32),
            "assistant_masks": np.zeros((0,), dtype=np.int32),
        }

    @property
    def num_cpus(self) -> int:
        return 1

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "tokenizer": self.tokenizer.name_or_path,
            "vocab_size": self.tokenizer.vocab_size,
            "chat_template": self.chat_template,
            "messages_field": self.messages_field,
            "system_prompt_field": self.system_prompt_field,
            "chat_template_kwargs_field": self.chat_template_kwargs_field,
            # Only present when set, so caches built without per-message flags keep their metadata.
            **({"train_messages_field": self.train_messages_field} if self.train_messages_field is not None else {}),
        }


def _mask_untrained_messages(
    mask: Sequence[int], spans: Sequence[tuple[int, int]] | None, flags: Sequence[bool]
) -> list[int]:
    """Zero the assistant mask inside every message whose training flag is False."""
    if spans is None or len(spans) != len(flags):
        raise ValueError("Chat template message spans do not match the per-message training flags")
    covered = np.zeros(len(mask), dtype=bool)
    out = np.asarray(mask, dtype=np.int32).copy()
    for (start, end), trained in zip(spans, flags, strict=True):
        covered[start:end] = True
        if not trained:
            out[start:end] = 0
    if np.any(np.asarray(mask)[~covered]):
        raise ValueError("Chat template message spans do not cover every assistant loss token")
    return out.tolist()


def preprocessor_for_format(
    format: LmDatasetFormatBase, tokenizer: MarinTokenizer, *, enforce_eos: bool = True, enforce_bos: bool = True
) -> BatchProcessor[dict, dict]:
    return format.build_preprocessor(tokenizer, enforce_eos=enforce_eos, enforce_bos=enforce_bos)
