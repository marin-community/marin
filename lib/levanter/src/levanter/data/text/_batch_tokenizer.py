# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from enum import StrEnum
from typing import Sequence, Any

import regex

from levanter.data._preprocessor import BatchProcessor
from levanter.tokenizers import MarinTokenizer
from levanter.utils.py_utils import logical_cpu_core_count

LONG_STRING_WORKAROUND = 10_000
ws = regex.compile(r"\s")
# A space between a letter or digit and a letter: GPT-2 and Llama 3 style pre-tokenizers start a word piece
# (" word") there, so encoding the text on either side separately gives the same ids as encoding it whole.
# A whitespace character inside indentation or after punctuation ("):\n") is not such a boundary.
word_boundary = regex.compile(r"(?<=[\p{L}\p{N}]) (?=\p{L})")


class LongStringSplit(StrEnum):
    """Where the long-string workaround cuts a text into pieces."""

    WHITESPACE = "whitespace"
    """The first whitespace character past each piece length; existing caches were built this way."""
    WORD_BOUNDARY = "word_boundary"
    """A word boundary within one more piece length, else the first whitespace.

    Cuts at word boundaries keep the ids of whole-text encoding; whitespace cuts may not.
    """


# When the long-string workaround triggers, encode each over-long text in
# sub-batches of this many pieces. Caps in-flight memory at one sub-batch
# of input strings + their tokenized output, instead of holding all pieces
# from all records simultaneously.
_LONG_STRING_BATCH_SIZE = 256

# Keep ordinary documents together so the Rust tokenizer can spread a batch
# across Rayon threads. Both limits bound the input and output retained by one
# encode_batch call; over-long records are handled alone by the streaming path.
_ENCODE_BATCH_MAX_DOCUMENTS = 64
_ENCODE_BATCH_MAX_CHARS = 400_000


class BatchTokenizer(BatchProcessor[dict, dict]):
    """
    Batch processor that tokenizes raw text, optionally adding BOS/EOS tokens.
    """

    def __init__(
        self,
        tokenizer: MarinTokenizer,
        text_field: str = "text",
        enforce_bos: bool = True,
        enforce_eos: bool = True,
        *,
        override_resources=None,
        _workaround_len: int = LONG_STRING_WORKAROUND,
        long_string_workaround: bool = False,
        long_string_split: LongStringSplit = LongStringSplit.WHITESPACE,
        return_attention_mask: bool = False,
        padding=False,
        max_length: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.text_field = text_field
        self.override_resources = override_resources
        self.return_attention_mask = return_attention_mask
        self.padding = padding
        self.max_length = max_length
        self._long_string_workaround = long_string_workaround
        self._long_string_split = long_string_split

        self._append_bos = enforce_bos and tokenizer.bos_token_id is not None
        self._append_eos = enforce_eos and tokenizer.eos_token_id is not None
        self._workaround_len = _workaround_len

    def __call__(self, batch: Sequence[dict]) -> list[dict]:
        bos_id = self.tokenizer.bos_token_id if self._append_bos else None
        eos_str = self.tokenizer.eos_token if self._append_eos else None
        if self._append_bos:
            assert bos_id is not None
        if self._append_eos:
            assert eos_str is not None

        # Accumulate ordinary records into bounded encode_batch calls so the
        # Rust tokenizer can use Rayon across documents. An outlier flushes the
        # current batch, then streams through _encode_long_string alone so its
        # pieces never coexist with the rest of the batch's encodings.
        encoded: list[list[int]] = []
        pending_texts: list[str] = []
        pending_chars = 0

        def flush_pending() -> None:
            nonlocal pending_chars
            if not pending_texts:
                return
            pending_ids = self.tokenizer.encode_batch(pending_texts, add_special_tokens=False)
            if bos_id is not None:
                for ids in pending_ids:
                    ids.insert(0, bos_id)
            encoded.extend(pending_ids)
            pending_texts.clear()
            pending_chars = 0

        for example in batch:
            text = example[self.text_field]
            if eos_str is not None:
                text = text + " " + eos_str

            if self._long_string_workaround and len(text) > self._workaround_len:
                flush_pending()
                ids = self._encode_long_string(text)
                if bos_id is not None:
                    # In-place prepend: O(n) shift but no extra full-list
                    # allocation, unlike [bos_id, *ids].
                    ids.insert(0, bos_id)
                encoded.append(ids)
                continue

            if pending_texts and (
                len(pending_texts) >= _ENCODE_BATCH_MAX_DOCUMENTS
                or pending_chars + len(text) > _ENCODE_BATCH_MAX_CHARS
            ):
                flush_pending()
            pending_texts.append(text)
            pending_chars += len(text)

        flush_pending()

        encoding: dict[str, list] = {"input_ids": encoded}

        if self.return_attention_mask:
            encoding["attention_mask"] = [[1] * len(ids) for ids in encoded]

        if self.padding is not False and self.max_length is not None:
            encoding = _apply_padding_and_truncation(
                encoding, self.max_length, self.padding, pad_token_id=self.tokenizer.pad_token_id or 0
            )

        unbatched = [dict(zip(encoding, t)) for t in zip(*[encoding[k] for k in encoding])]
        return unbatched

    def _encode_long_string(self, text: str) -> list[int]:
        """Encode one over-long text by splitting at safe whitespace boundaries
        and concatenating ids in-place.

        A cursor walks the original string, slicing only the emitted piece
        (bounded by ``_workaround_len``) so total work stays O(N) in the text
        length. Splits are buffered in groups of ``_LONG_STRING_BATCH_SIZE``
        pieces; each group is passed through ``encode_batch`` and the resulting
        ids are extended into the running ``ids`` list before the next group is
        produced. Peak in-flight memory is one sub-batch's input strings +
        tokens, regardless of how long the original text is.
        """
        ids: list[int] = []
        pieces: list[str] = []
        pos = 0
        n = len(text)
        while pos < n:
            if n - pos > self._workaround_len:
                # ``search`` scans from ``pos`` without copying; only the emitted
                # piece is materialized below.
                start = pos + self._workaround_len
                match = None
                if self._long_string_split == LongStringSplit.WORD_BOUNDARY:
                    # Prefer a word boundary within one more piece length; past that, any whitespace keeps pieces short.
                    match = word_boundary.search(text, start, start + self._workaround_len)
                match = match or ws.search(text, start)
                split = match.start() if match is not None else n
            else:
                split = n
            pieces.append(text[pos:split])
            pos = split

            if len(pieces) >= _LONG_STRING_BATCH_SIZE or pos >= n:
                for encoded_piece in self.tokenizer.encode_batch(pieces, add_special_tokens=False):
                    ids.extend(encoded_piece)
                pieces.clear()

        return ids

    @property
    def metadata(self) -> dict[str, Any]:
        metadata = {
            "tokenizer": self.tokenizer.name_or_path,
            "vocab_size": self.tokenizer.vocab_size,
            "return_attention_mask": self.return_attention_mask,
            "padding": self.padding,
            "max_length": self.max_length,
            "append_bos": self._append_bos,
            "append_eos": self._append_eos,
        }
        # Recorded only when it differs from the split existing caches were built with, so their metadata still matches.
        if self._long_string_split != LongStringSplit.WHITESPACE:
            metadata["long_string_split"] = self._long_string_split.value
        return metadata

    @property
    def output_exemplar(self) -> dict:
        ids = self.tokenizer.encode("hi there")
        result: dict[str, Any] = {"input_ids": ids}
        if self.return_attention_mask:
            result["attention_mask"] = [1] * len(ids)
        return result

    @property
    def name_or_path(self):
        return self.tokenizer.name_or_path

    @property
    def vocab_size(self):
        return self.tokenizer.vocab_size

    @property
    def num_cpus(self) -> int:
        if self.override_resources is not None:
            cpus = self.override_resources.get("num_cpus", None)
            if cpus is not None:
                return cpus
        return min(max(1, logical_cpu_core_count() - 4), 12)

    @property
    def num_gpus(self) -> int:
        if self.override_resources is not None:
            return self.override_resources.get("num_gpus", 0)
        return 0


def _apply_padding_and_truncation(
    encoding: dict[str, list[list[int]]], max_length: int, padding, pad_token_id: int = 0
) -> dict[str, list[list[int]]]:
    """Truncate sequences to max_length and optionally pad to uniform length."""
    for k in encoding:
        encoding[k] = [seq[:max_length] for seq in encoding[k]]

    if padding is False:
        return encoding

    if padding == "max_length":
        target_len = max_length
    else:
        # padding=True means pad to the longest in the batch
        target_len = max(len(seq) for seq in encoding["input_ids"]) if encoding["input_ids"] else 0

    for k in encoding:
        pad_value = pad_token_id if k == "input_ids" else 0
        encoding[k] = [seq + [pad_value] * (target_len - len(seq)) for seq in encoding[k]]

    return encoding
