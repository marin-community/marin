# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenize swe-pretrain sessions and label every token with the harness's scored spans (scratch).

The span regexes and the token-to-span rule (a token belongs to a span by its last character) are the harness's own
functions. Token character offsets come from the tokenizer's ``encode(...).offsets``, as in the harness's released
baseline wrapper (``swe_pretrain/models/baseline.py: token_offsets``).

Copy split: an argument byte is a *copy* when it lies inside a 32-byte window, wholly inside its argument span, whose
bytes already occurred starting at an earlier position of the same session. A token takes the class of its last byte.
"""

import gzip
import json
from dataclasses import dataclass

import fsspec
import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from scratch_bpb import repo

COPY_BYTES = 32
OUTPUT, TOOL_CALL, TOOL_ARGS, COPY = 1, 2, 4, 8
HASH_BASE = np.uint64(1099511628211)


@dataclass(frozen=True)
class Session:
    id: str
    text: str


@dataclass(frozen=True)
class Labels:
    """One session's tokens. ``flags`` is a bit set per token; ``span`` the index of its argument span, or -1."""

    ids: np.ndarray
    flags: np.ndarray
    span: np.ndarray
    roundtrip: bool
    bytes_all: int
    bytes_output: int
    bytes_tool_call: int
    span_bytes: np.ndarray
    span_copy_bytes: np.ndarray


def read_sessions(path: str, limit: int | None = None) -> list[Session]:
    with fsspec.open(path, "rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as handle:
        rows = (json.loads(line) for line in handle if line.strip())
        sessions = [Session(row["id"], row["text"]) for row in rows]
    return sessions[:limit] if limit else sessions


def load_tokenizer(source: str) -> Tokenizer:
    """``source`` is a directory URL holding tokenizer.json, or a Hugging Face ``repo[@revision]``."""
    if "://" in source or source.startswith("/"):
        with fsspec.open(source.rstrip("/") + "/tokenizer.json", "rb") as handle:
            return Tokenizer.from_str(handle.read().decode("utf-8"))
    name, _, revision = source.partition("@")
    return Tokenizer.from_file(hf_hub_download(name, "tokenizer.json", revision=revision or None))


def bos_id(tokenizer: Tokenizer) -> int | None:
    """The id the tokenizer puts in front of a text when asked for special tokens, or None when it adds none."""
    with_special = tokenizer.encode("a", add_special_tokens=True).ids
    plain = tokenizer.encode("a", add_special_tokens=False).ids
    return with_special[0] if len(with_special) > len(plain) and with_special[-len(plain) :] == plain else None


def faithful(tokenizer: Tokenizer, text: str, ids: list[int]) -> bool:
    """Whether ``ids`` decode to ``text``, or to a text the tokenizer encodes to the same ``ids``.

    The second case covers tokenizers that cannot tell two spellings apart: NFC normalization maps a decomposed
    character to the composed one, and SentencePiece vocabularies read a literal U+2581 as a space. The model's input
    is then the same for the session and its decoding.
    """
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    return decoded == text or tokenizer.encode(decoded, add_special_tokens=False).ids == ids


def copy_bytes_mask(data: bytes, spans: list[tuple[int, int]]) -> np.ndarray:
    """Boolean per byte of ``data``: inside a COPY_BYTES window, within one of the byte ``spans``, seen earlier."""
    covered = np.zeros(len(data), bool)
    if len(data) <= COPY_BYTES:
        return covered
    raw = np.frombuffer(data, np.uint8).astype(np.uint64)
    grams = np.zeros(len(data) - COPY_BYTES + 1, np.uint64)
    for k in range(COPY_BYTES):  # wrapping polynomial hash of every 32-byte window
        grams = grams * HASH_BASE + raw[k : k + len(grams)]
    _, first, inverse = np.unique(grams, return_index=True, return_inverse=True)
    repeated = first[inverse] < np.arange(len(grams))
    for a, b in spans:
        starts = a + np.flatnonzero(repeated[a : max(a, b - COPY_BYTES + 1)])
        if len(starts) == 0:
            continue
        delta = np.zeros(b - a + 1, np.int64)
        np.add.at(delta, starts - a, 1)
        np.add.at(delta, starts - a + COPY_BYTES, -1)
        covered[a:b] = np.cumsum(delta[:-1]) > 0
    return covered


def labels(tokenizer: Tokenizer, text: str) -> Labels:
    score = repo.score_module()
    encoding = tokenizer.encode(text, add_special_tokens=False)
    ids = np.asarray(encoding.ids, np.int64)
    offsets = np.asarray(encoding.offsets, np.int64).reshape(-1, 2)
    output_spans = score.assistant_spans(text)
    call_spans = score.tool_call_spans(text, output_spans)
    arg_spans = score.tool_args_spans(text, call_spans)

    n = len(ids)
    output = score.model_output_mask(text, offsets, output_spans) if output_spans else np.zeros(n, bool)
    call = output & score.model_output_mask(text, offsets, call_spans) if call_spans else np.zeros(n, bool)
    args = call & score.model_output_mask(text, offsets, arg_spans) if arg_spans else np.zeros(n, bool)

    # Character -> byte positions, to place argument spans and token ends in the UTF-8 byte string.
    data = text.encode("utf-8")
    widths = np.frombuffer(text.encode("utf-32-le"), np.uint32)
    byte_at = np.concatenate([[0], np.cumsum(1 + (widths > 0x7F) + (widths > 0x7FF) + (widths > 0xFFFF))])
    byte_spans = [(int(byte_at[a]), int(byte_at[b])) for a, b in arg_spans]
    copied = copy_bytes_mask(data, byte_spans)

    span = np.full(n, -1, np.int64)
    copy = np.zeros(n, bool)
    if arg_spans:
        last = np.maximum(offsets[:, 1] - 1, offsets[:, 0])
        starts = np.array([a for a, _ in arg_spans])
        span[args] = np.searchsorted(starts, last[args], side="right") - 1
        copy[args] = copied[byte_at[last[args] + 1] - 1]

    return Labels(
        ids=ids,
        flags=(OUTPUT * output + TOOL_CALL * call + TOOL_ARGS * args + COPY * copy).astype(np.uint8),
        span=span,
        roundtrip=faithful(tokenizer, text, encoding.ids),
        bytes_all=len(data),
        bytes_output=score.span_bytes(text, output_spans),
        bytes_tool_call=score.span_bytes(text, call_spans),
        span_bytes=np.array([b - a for a, b in byte_spans], np.int64),
        span_copy_bytes=np.array([int(copied[a:b].sum()) for a, b in byte_spans], np.int64),
    )
