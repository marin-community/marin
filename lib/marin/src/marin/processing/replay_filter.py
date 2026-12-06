# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify file and token spans for the Snowball replay cleanup policy."""

import codecs
import re
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import Literal

import numpy as np
import regex
from tokenizers import Tokenizer, decoders, models

SEGMENT_TOKENS = 1024
_FILE_SAMPLE_LIMIT = 32
_MIN_HEURISTIC_TOKENS = 256
_DECODE_BLOCK = 1024 * 1024
_REPOSITORY = re.compile(rb"Repository: [^\r\n]+\r?\n(?=\r?\nFile: )")
_FILE = re.compile(rb"\r?\n\r?\nFile: [^\x00-\x1f\x7f]+\r?\n")
_BASE64 = re.compile(r"[A-Za-z0-9+/]{120,}={0,2}")
_HEX = re.compile(r"(?:[0-9a-fA-F]{2}[ ,]?){60,}")
_BAD_CHAR = regex.compile(r"[[\p{Cc}\p{Co}\p{Cs}\ufffd]--[\t\n\r]]++", regex.V1)
_PICKLE = re.compile(r"numpy\.core\.multiarray|_reconstruct\np\d|\(dp\d+\n|ccopy_reg")
_AGENT = re.compile(
    r"This trajectory (?:failed|succeeded)|You are OpenHands agent|"
    r"<tool_call:str_replace_editor>|^# Repository Context$",
    re.M,
)
_SQL = re.compile(r"^\s*(?:INSERT INTO|VALUES\s*\(|CREATE TABLE)", re.I | re.M)
_LOG = re.compile(r"^\s*(?:\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}|\d{2}:\d{2}:\d{2}[.,]\d+)", re.M)
_DIGITS = re.compile(r"\d+")
_NON_LATIN_LETTER = regex.compile(r"[\p{L}&&\P{scx=Latin}]", regex.V1)
_DELIMITERS = ",\t|;"
_UTF8_CONTINUATION = bytes(range(0x80, 0xC0))


class ReplayLabel(StrEnum):
    KEEP = "keep"
    AGENT_TRACE = "agent_trace"
    BINARY = "binary"
    BASE64_HEX = "base64_hex"
    MINIFIED_CODE = "minified_code"
    REPETITIVE = "repetitive"
    STRUCTURED_DUMP = "structured_dump"
    MACHINE_OTHER = "machine_other"

    @property
    def remove(self) -> bool:
        return self not in (ReplayLabel.KEEP, ReplayLabel.AGENT_TRACE)


def classify_replay_text(text: str) -> ReplayLabel:
    """Classify a text excerpt using the thresholds from the Snowball replay audit."""
    if not text.strip():
        return ReplayLabel.KEEP
    if _AGENT.search(text):
        return ReplayLabel.AGENT_TRACE
    size = len(text)
    if _PICKLE.search(text) or sum(len(match.group()) for match in _BAD_CHAR.finditer(text)) > 0.02 * size:
        return ReplayLabel.BINARY
    if any(sum(len(match.group()) for match in pattern.finditer(text)) > 0.2 * size for pattern in (_BASE64, _HEX)):
        return ReplayLabel.BASE64_HEX

    lines = [line for line in text.split("\n") if line.strip()]
    line_count = len(lines)
    if (
        sum(len(line) > 1000 for line in lines) > 0.3 * line_count
        and sum(text.count(char) for char in ";{}()=") > 0.08 * size
    ):
        return ReplayLabel.MINIFIED_CODE
    raw = text.encode("utf-8", errors="surrogatepass")
    compression = len(zlib.compress(raw, 6)) / len(raw)
    if compression < 0.12:
        return ReplayLabel.REPETITIVE
    if compression < 0.25:
        counts: dict[str, int] = {}
        for line in lines:
            key = _DIGITS.sub("0", line.strip())[:80]
            if len(key) >= 8:
                counts[key] = counts.get(key, 0) + 1
        if sum(count for count in counts.values() if count >= 5) > 0.5 * line_count:
            return ReplayLabel.REPETITIVE
    if (
        sum(text.count(char) for char in '{}[]":') > 0.15 * size
        or len(_SQL.findall(text)) > 0.3 * line_count
        or len(_LOG.findall(text)) > 0.3 * line_count
        or sum(_short_delimited_fields(line) for line in lines) > 0.5 * line_count
    ):
        return ReplayLabel.STRUCTURED_DUMP
    # Whitespace scarcity is a weak machine-text signal in scripts that do not separate words with spaces.
    if sum(map(len, lines)) > 400 * line_count and text.count(" ") < 0.08 * size and not _NON_LATIN_LETTER.search(text):
        return ReplayLabel.MACHINE_OTHER
    return ReplayLabel.KEEP


def _short_delimited_fields(line: str) -> bool:
    delimiter = max(_DELIMITERS, key=line.count)
    if line.count(delimiter) < 4:
        return False
    fields = line.split(delimiter)
    return sum(len(field.strip()) for field in fields) <= 25 * len(fields)


class ReplayTokenizer:
    """Read a byte-level BPE vocabulary without losing partial UTF-8 code points."""

    def __init__(self, tokenizer: Tokenizer):
        if not isinstance(tokenizer.model, models.BPE) or not isinstance(tokenizer.decoder, decoders.ByteLevel):
            raise ValueError("Replay cleanup requires a byte-level BPE tokenizer")
        # This is the ByteLevel tokenizer alphabet, ordered by the original byte values.
        visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        alphabet = {value: value for value in visible}
        alphabet.update({256 + i: value for i, value in enumerate(b for b in range(256) if b not in visible)})
        vocab = tokenizer.get_vocab(with_added_tokens=False)
        self._pieces = [b""] * (max(tokenizer.get_vocab().values()) + 1)
        for piece, token_id in vocab.items():
            self._pieces[token_id] = bytes(alphabet[ord(char)] for char in piece)
        added_tokens = tokenizer.get_added_tokens_decoder()
        for token_id, token in added_tokens.items():
            self._pieces[token_id] = token.content.encode("utf-8")
        self.document_markers = frozenset(
            token_id
            for token_id, token in added_tokens.items()
            if token.special and token.content in ("<|begin_of_text|>", "<|end_of_text|>")
        )

    @cached_property
    def _lengths(self) -> np.ndarray:
        return np.array([len(piece) for piece in self._pieces], dtype=np.int32)

    def decode_bytes(self, ids: np.ndarray) -> bytes:
        """Decode original bytes, including UTF-8 sequences that cross token boundaries."""
        return b"".join(map(self._pieces.__getitem__, ids.tolist()))

    def byte_offsets(self, ids: np.ndarray) -> np.ndarray:
        """Return the byte boundaries between consecutive tokens."""
        return np.r_[0, np.cumsum(self._lengths[ids], dtype=np.int64)]

    def _starts_character(self, token_id: int) -> bool:
        """Return whether a token starts on a possible UTF-8 character boundary."""
        piece = self._pieces[token_id]
        return bool(piece and piece[0] not in _UTF8_CONTINUATION)


@dataclass(frozen=True)
class ReplayRemoval:
    """Half-open original-token span to remove."""

    start: int
    stop: int


def _text_label(tokenizer: ReplayTokenizer, ids: np.ndarray) -> ReplayLabel:
    raw = tokenizer.decode_bytes(ids)
    # Excerpt edges can split valid UTF-8. Ignore only edge fragments before
    # checking the remaining bytes for actual invalid sequences.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    return classify_replay_text(decoder.decode(raw.lstrip(_UTF8_CONTINUATION), final=False))


def _drop_file(tokenizer: ReplayTokenizer, ids: np.ndarray) -> bool:
    # Large files get one excerpt per equal-width stratum. Small files are
    # scanned completely. A strict majority protects mixed or tied files.
    size = len(ids)
    if not size:
        return False
    if size < _MIN_HEURISTIC_TOKENS:
        return _text_label(tokenizer, ids) in (ReplayLabel.BINARY, ReplayLabel.BASE64_HEX)
    if size <= SEGMENT_TOKENS * _FILE_SAMPLE_LIMIT:
        starts = range(0, size, SEGMENT_TOKENS)
        return (
            2
            * sum(
                min(SEGMENT_TOKENS, size - start)
                for start in starts
                if _text_label(tokenizer, ids[start : start + SEGMENT_TOKENS]).remove
            )
            > size
        )
    width = size // _FILE_SAMPLE_LIMIT
    return (
        2
        * sum(
            _text_label(tokenizer, ids[start : start + SEGMENT_TOKENS]).remove
            for start in range((width - SEGMENT_TOKENS) // 2, width * _FILE_SAMPLE_LIMIT, width)
        )
        > _FILE_SAMPLE_LIMIT
    )


def _repository_files(tokenizer: ReplayTokenizer, ids: np.ndarray) -> Iterator[tuple[int, int, int]]:
    """Yield file start, body start and end in original token coordinates."""
    blocks = range(0, len(ids), _DECODE_BLOCK)
    decoded = [tokenizer.decode_bytes(ids[start : start + _DECODE_BLOCK]) for start in blocks]
    boundaries = np.r_[0, np.cumsum(list(map(len, decoded)), dtype=np.int64)]
    document = b"".join(decoded)
    del decoded
    # Scan from the initial double newline, including the first separator.
    matches = _FILE.finditer(document)
    previous = next(matches, None)
    if previous is None:
        return
    block = -1
    offsets = np.empty(0, dtype=np.int64)

    def token_at(position: int, side: Literal["left", "right"]) -> int:
        nonlocal block, offsets
        if position == len(document):
            return len(ids)
        index = int(np.searchsorted(boundaries, position, side="right")) - 1
        if index != block:
            block = index
            start = blocks[index]
            offsets = tokenizer.byte_offsets(ids[start : start + _DECODE_BLOCK])
        if side == "left":
            index_in_block = np.searchsorted(offsets, position - boundaries[block], side="left")
        else:
            index_in_block = np.searchsorted(offsets, position - boundaries[block], side="right") - 1
        return blocks[block] + int(index_in_block)

    while previous is not None:
        following = next(matches, None)
        start = token_at(previous.start(), "left")
        body = token_at(previous.end(), "left")
        end = token_at(following.start() if following else len(document), "right")
        yield start, body, end
        previous = following


def _repository_removals(tokenizer: ReplayTokenizer, ids: np.ndarray) -> Iterator[ReplayRemoval]:
    kept_files = 0
    pending: list[ReplayRemoval] = []
    for start, body, end in _repository_files(tokenizer, ids):
        if start < end and _drop_file(tokenizer, ids[body:end]):
            pending.append(ReplayRemoval(start, end))
        else:
            kept_files += 1
    if kept_files:
        yield from pending
    elif pending:
        yield ReplayRemoval(0, len(ids))


def _standalone_removals(tokenizer: ReplayTokenizer, ids: np.ndarray) -> Iterator[ReplayRemoval]:
    start = 0
    for end in range(SEGMENT_TOKENS, len(ids) + SEGMENT_TOKENS, SEGMENT_TOKENS):
        end = min(end, len(ids))
        while end < len(ids) and not tokenizer._starts_character(int(ids[end])):
            end += 1
        if end <= start:
            continue
        label = _text_label(tokenizer, ids[start:end])
        if label in (ReplayLabel.BINARY, ReplayLabel.BASE64_HEX) or (
            end - start >= _MIN_HEURISTIC_TOKENS and label.remove
        ):
            yield ReplayRemoval(start, end)
        start = end


def is_repository_replay(ids: np.ndarray, tokenizer: ReplayTokenizer) -> bool:
    """Identify replay documents in the line-delimited repository format."""
    start = int(bool(len(ids) and ids[0] in tokenizer.document_markers))
    return _REPOSITORY.match(tokenizer.decode_bytes(ids[start : start + SEGMENT_TOKENS])) is not None


def replay_removals(ids: np.ndarray, tokenizer: ReplayTokenizer) -> Iterator[ReplayRemoval]:
    """Yield sorted, disjoint removed ranges for a tokenized replay document.

    Repository files are atomic. The line-delimited serialization has no escaping,
    so a literal double newline followed by a File header is also a boundary.
    Standalone segments end near each 1,024-token boundary, extended as needed
    to avoid splitting UTF-8 characters or shortened at the document end. Only whole tokens
    are removed, so tokens that overlap a kept region survive. Empty documents
    and documents with no changed content retain their existing markers.
    """
    start = int(bool(len(ids) and ids[0] in tokenizer.document_markers))
    stop = len(ids) - int(bool(len(ids) > start and ids[-1] in tokenizer.document_markers))
    body = ids[start:stop]
    if is_repository_replay(ids, tokenizer):
        spans = _repository_removals(tokenizer, body)
    else:
        spans = _standalone_removals(tokenizer, body)
    removed = list(spans)
    if removed and sum(span.stop - span.start for span in removed) == len(body):
        yield ReplayRemoval(0, len(ids))
        return
    for span in removed:
        yield ReplayRemoval(start + span.start, start + span.stop)


def kept_replay_tokens(ids: np.ndarray, removals: Iterable[ReplayRemoval]) -> np.ndarray:
    """Apply the dry-run plan to the same document, preserving every retained token ID."""
    chunks = []
    cursor = 0
    for removal in removals:
        if not cursor <= removal.start < removal.stop <= len(ids):
            raise ValueError(f"Invalid replay removal {removal} after token {cursor}")
        chunks.append(ids[cursor : removal.start])
        cursor = removal.stop
    if not chunks:
        return ids
    return np.concatenate([*chunks, ids[cursor:]])
