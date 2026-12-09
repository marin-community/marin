# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pre-packed SFT caches that supervise only the final assistant message of each conversation.

The chat formats (``ChatLmDatasetFormat``, serialized chat) score every assistant turn. Conversations
whose earlier assistant turns are context, not targets, need per-token loss weights instead. This module
renders such rows, packs them into fixed-length sequences, and writes a Levanter cache that
``PrebuiltLmDatasetFormat(input_ids_key="input_ids", loss_weights_key="loss_weights")`` reads one row per
training sequence.

Row layout (the Llama-3 chat layout of the 09.18 SFT tokenizer):

- a row ends ``<|eot_id|>``, ``Ġ``, ``<|end_of_text|>``;
- ``loss_weights[i]`` weights the prediction of token ``i + 1``. Weight 1 runs from the last generation-prompt
  token through the ``Ġ`` that predicts ``<|end_of_text|>``; everything else is 0;
- sequences are padded with ``<|end_of_text|>`` at weight 0. The model starts a new segment after every
  ``<|end_of_text|>``, so packed documents never attend to each other or supervise across a boundary.
"""

import dataclasses
import json
import logging
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Protocol

import numpy as np
from levanter.data.text.datasets import DatasetComponent
from levanter.data.text.formats import PrebuiltLmDatasetFormat
from levanter.store.cache import write_levanter_cache
from rigging.filesystem.storage_path import prefix_join

from marin.execution.artifact import Artifact

logger = logging.getLogger(__name__)

LOSS_MODE = "final_assistant_only"
# The Levanter cache directory under an artifact's path.
CACHE_DIR = "train"
INPUT_IDS_KEY = "input_ids"
LOSS_WEIGHTS_KEY = "loss_weights"
EOT_TOKEN = "<|eot_id|>"
EOS_TOKEN = "<|end_of_text|>"
# The byte-level space token between a row's final <|eot_id|> and its <|end_of_text|>.
SPACE_TOKEN = "Ġ"


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: list[dict], **kwargs: Any) -> list[int]: ...

    def convert_tokens_to_ids(self, tokens: str) -> int: ...


@dataclasses.dataclass(frozen=True)
class RenderedDocument:
    id: str
    input_ids: np.ndarray
    loss_weights: np.ndarray


def render_final_turn(row: dict, tokenizer: ChatTokenizer) -> RenderedDocument:
    """Render ``row`` with loss weight only on its final assistant message.

    ``row`` holds ``id``, ``messages``, ``supervised_message_index`` (the last message) and optional
    ``chat_template_kwargs``.
    """
    messages = row["messages"]
    if row["supervised_message_index"] != len(messages) - 1 or messages[-1]["role"] != "assistant":
        raise ValueError(f"{row['id']}: only the final assistant message may be supervised")
    options = dict(tokenize=True, return_dict=False, **(row.get("chat_template_kwargs") or {}))
    prefix = list(tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **options))
    full = list(tokenizer.apply_chat_template(messages, add_generation_prompt=False, **options))
    if not prefix or full[: len(prefix)] != prefix:
        raise ValueError(f"{row['id']}: the generation prompt is not a prefix of the rendered row")
    eot = tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    eos = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    if full[-1] != eot or eos in full:
        raise ValueError(f"{row['id']}: unexpected document-boundary tokens")
    full += [tokenizer.convert_tokens_to_ids(SPACE_TOKEN), eos]
    weights = np.zeros(len(full), dtype=np.float32)
    weights[len(prefix) - 1 : -1] = 1.0
    return RenderedDocument(row["id"], np.asarray(full, dtype=np.int32), weights)


def pack_first_fit_decreasing(lengths: Sequence[int], *, seq_len: int, max_docs: int) -> list[list[int]]:
    """Group document indices into bins of at most ``seq_len`` tokens and ``max_docs`` documents.

    Documents are placed longest first (ties in input order) into the first bin with room. Each bin lists
    its documents in input order.
    """
    used: list[int] = []  # tokens in each bin
    bins: list[list[int]] = []  # document indices in each bin
    for index in sorted(range(len(lengths)), key=lambda k: -lengths[k]):
        length = lengths[index]
        if length > seq_len:
            raise ValueError(f"document {index} has {length} tokens, more than seq_len {seq_len}")
        for k, members in enumerate(bins):
            if used[k] + length <= seq_len and len(members) < max_docs:
                used[k] += length
                members.append(index)
                break
        else:
            used.append(length)
            bins.append([index])
    return [sorted(members) for members in bins]


def packed_sequence(documents: Sequence[RenderedDocument], *, seq_len: int, eos_id: int) -> dict[str, np.ndarray]:
    """Concatenate ``documents`` and pad to ``seq_len`` with ``eos_id`` at weight 0."""
    input_ids = np.full(seq_len, eos_id, dtype=np.int32)
    loss_weights = np.zeros(seq_len, dtype=np.float32)
    position = 0
    for document in documents:
        end = position + len(document.input_ids)
        input_ids[position:end] = document.input_ids
        loss_weights[position:end] = document.loss_weights
        position = end
    check_packed_sequence(input_ids, loss_weights, eos_id=eos_id, document_count=len(documents))
    return {INPUT_IDS_KEY: input_ids, LOSS_WEIGHTS_KEY: loss_weights}


def check_packed_sequence(input_ids: np.ndarray, loss_weights: np.ndarray, *, eos_id: int, document_count: int) -> None:
    """Check that no supervised prediction crosses an ``eos_id`` segment boundary.

    A position before a boundary may predict only the ``<|end_of_text|>`` that ends its own document, so
    exactly ``document_count`` supervised targets are ``eos_id``.
    """
    supervised = np.flatnonzero(loss_weights > 0)
    if supervised.size == 0 or supervised[-1] >= len(input_ids) - 1:
        raise ValueError("a packed sequence needs supervised positions that predict a following token")
    segments = np.concatenate([[0], np.cumsum(input_ids[:-1] == eos_id)])
    if not np.array_equal(segments[supervised], segments[supervised + 1]):
        raise ValueError("a supervised position predicts a token in another document")
    if int(np.sum(input_ids[supervised + 1] == eos_id)) != document_count:
        raise ValueError("supervised end-of-text targets do not match the document count")


class FinalTurnCache(Artifact):
    """A pre-packed final-turn SFT cache under ``path``: one Levanter row per training sequence."""

    tokenizer: str
    max_length: int
    packed_sequences: int
    documents: int
    tokens: int
    supervised_tokens: int
    max_docs_per_sequence: int
    eos_id: int

    @property
    def cache_path(self) -> str:
        return prefix_join(self.path, CACHE_DIR)

    def as_component(self) -> DatasetComponent:
        """A Levanter mixture component that reads each cache row as one training sequence."""
        return DatasetComponent(
            cache_dir=self.cache_path,
            format=PrebuiltLmDatasetFormat(input_ids_key=INPUT_IDS_KEY, loss_weights_key=LOSS_WEIGHTS_KEY),
            pack=None,
            flat_cache=True,
        )


def build_final_turn_cache(
    rows: Iterable[dict],
    *,
    tokenizer: ChatTokenizer,
    tokenizer_name: str,
    output_path: str,
    seq_len: int,
    max_docs: int,
) -> FinalTurnCache:
    """Render ``rows``, pack them first-fit decreasing, and write the Levanter cache under ``output_path``."""
    documents = [render_final_turn(row, tokenizer) for row in rows]
    if not documents:
        raise ValueError("no rows to pack")
    if len({document.id for document in documents}) != len(documents):
        raise ValueError("row ids must be unique")
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    bins = pack_first_fit_decreasing([len(d.input_ids) for d in documents], seq_len=seq_len, max_docs=max_docs)

    def sequences() -> Iterator[dict[str, np.ndarray]]:
        for members in bins:
            yield packed_sequence([documents[k] for k in members], seq_len=seq_len, eos_id=eos_id)

    metadata = {"loss": LOSS_MODE, "seq_len": seq_len, "max_docs": max_docs, "eos_id": eos_id}
    cache_path = prefix_join(output_path, CACHE_DIR)
    written = write_levanter_cache(sequences(), cache_path, metadata=metadata, batch_size=8, max_pending_batches=2)
    if written["count"] != len(bins):
        raise RuntimeError(f"wrote {written['count']} sequences, expected {len(bins)}")
    cache = FinalTurnCache(
        path=output_path,
        tokenizer=tokenizer_name,
        max_length=seq_len,
        packed_sequences=len(bins),
        documents=len(documents),
        tokens=sum(len(d.input_ids) for d in documents),
        supervised_tokens=int(sum(d.loss_weights.sum() for d in documents)),
        max_docs_per_sequence=max_docs,
        eos_id=eos_id,
    )
    logger.info("final-turn cache %s: %s", output_path, json.dumps(cache.result_payload()))
    return cache
