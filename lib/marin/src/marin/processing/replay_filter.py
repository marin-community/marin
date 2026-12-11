# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify file and token spans for the Snowball replay cleanup policy."""

import codecs
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import Literal

import numpy as np
import regex
from tokenizers import Tokenizer, decoders, models

from marin.datakit.low_value.features import TRAJECTORY, chunk_features

SEGMENT_TOKENS = 1024
_FILE_SAMPLE_LIMIT = 32
_MIN_HEURISTIC_TOKENS = 256
# A JSON file this small is a config, manifest or schema. Bulk exports and lockfiles are larger.
_MIN_JSON_DUMP_TOKENS = 4096
# One line always agrees with itself on its delimiter count, so a few lines are no evidence of a table.
_MIN_DELIMITED_LINES = 8
_DECODE_BLOCK = 1024 * 1024
_REPOSITORY = re.compile(rb"Repository: [^\r\n]+\r?\n(?=\r?\nFile: )")
_FILE = re.compile(rb"\r?\n\r?\nFile: [^\x00-\x1f\x7f]+\r?\n")
_PICKLE = re.compile(r"numpy\.core\.multiarray|_reconstruct\np\d|\(dp\d+\n|ccopy_reg")
_NON_LATIN_LETTER = regex.compile(r"[\p{L}&&\P{scx=Latin}]", regex.V1)
_JSON_PUNCTUATION = '{}[]":'
_NOTEBOOK = re.compile(rb'"(?:nbformat|cell_type)"\s*:')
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


def classify_replay_text(text: str, *, json_dump: bool = True, notebook: bool = False) -> ReplayLabel:
    """Classify a text excerpt with rules over the shared low-value chunk measurements.

    ``json_dump`` says whether dense JSON punctuation marks a data dump. The caller clears it for
    small files, where the same punctuation is a config or a schema. A ``notebook`` is JSON around
    code and prose, often on one line, so neither its punctuation nor its line length counts.

    The signals are the ones ``marin.datakit.low_value`` measures, so the two filters cannot drift apart.
    The cut-offs are set so that under 1% of 1,024-token excerpts of hand-written source and prose are
    flagged. Precision on replay junk has not been measured for these cut-offs.
    """
    if not text.strip():
        return ReplayLabel.KEEP
    if TRAJECTORY.search(text):
        return ReplayLabel.AGENT_TRACE
    features = chunk_features(text)
    if features.binary_share > 0.02 or _PICKLE.search(text):
        return ReplayLabel.BINARY
    if features.encoded_share > 0.5:
        return ReplayLabel.BASE64_HEX
    if not notebook and features.mean_line_chars > 1000 and features.syntax_share > 0.08:
        return ReplayLabel.MINIFIED_CODE
    if features.compression_ratio < 0.12 or (features.compression_ratio < 0.25 and features.templated_line_share > 0.7):
        return ReplayLabel.REPETITIVE
    if (
        (json_dump and not notebook and sum(text.count(char) for char in _JSON_PUNCTUATION) > 0.15 * len(text))
        or features.sql_line_share > 0.3
        or features.log_line_share > 0.3
        or (features.lines >= _MIN_DELIMITED_LINES and features.delimited_line_share > 0.8)
    ):
        return ReplayLabel.STRUCTURED_DUMP
    # Whitespace scarcity is a weak machine-text signal in scripts that do not separate words with spaces.
    if features.mean_line_chars > 400 and features.space_share < 0.08 and not _NON_LATIN_LETTER.search(text):
        return ReplayLabel.MACHINE_OTHER
    return ReplayLabel.KEEP


class ReplayTokenizer:
    """Read a byte-level BPE vocabulary without losing partial UTF-8 code points."""

    def __init__(self, tokenizer: Tokenizer, *, document_markers: Iterable[str]):
        """``document_markers`` are the tokenizer's BOS and EOS tokens, which wrap each replay document."""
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
        special = {token.content: token_id for token_id, token in added_tokens.items() if token.special}
        markers = tuple(document_markers)
        if missing := [marker for marker in markers if marker not in special]:
            raise ValueError(f"Document markers are not special tokens of this tokenizer: {missing}")
        self.document_markers = frozenset(special[marker] for marker in markers)

    @cached_property
    def _lengths(self) -> np.ndarray:
        return np.array([len(piece) for piece in self._pieces], dtype=np.int32)

    def decode_bytes(self, ids: np.ndarray) -> bytes:
        """Decode original bytes, including UTF-8 sequences that cross token boundaries."""
        return b"".join(map(self._pieces.__getitem__, ids.tolist()))

    def byte_offsets(self, ids: np.ndarray) -> np.ndarray:
        """Return the byte boundaries between consecutive tokens."""
        return np.r_[0, np.cumsum(self._lengths[ids], dtype=np.int64)]


@dataclass(frozen=True)
class ReplayRemoval:
    """Half-open original-token span to remove."""

    start: int
    stop: int


def _text_label(tokenizer: ReplayTokenizer, ids: np.ndarray, **context: bool) -> ReplayLabel:
    raw = tokenizer.decode_bytes(ids)
    # Excerpt edges can split valid UTF-8. Ignore only edge fragments before
    # checking the remaining bytes for actual invalid sequences.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    return classify_replay_text(decoder.decode(raw.lstrip(_UTF8_CONTINUATION), final=False), **context)


def _looks_like_notebook(tokenizer: ReplayTokenizer, ids: np.ndarray) -> bool:
    # Notebook keys can follow a large metadata object. Scan JSON objects in bounded blocks.
    tail = b""
    seen_object = False
    for start in range(0, len(ids), SEGMENT_TOKENS):
        block = tokenizer.decode_bytes(ids[start : start + SEGMENT_TOKENS])
        if not seen_object:
            block = block.lstrip()
            if not block:
                continue
            if not block.startswith(b"{"):
                return False
            seen_object = True
        data = tail + block
        if _NOTEBOOK.search(data):
            return True
        # A key and its colon may be separated by whitespace across block boundaries.
        stripped = data.rstrip()
        if stripped.endswith((b'"cell_type"', b'"nbformat"')):
            tail = stripped[-len(b'"cell_type"') :]
        else:
            tail = data[-len(b'"cell_type"') :]
    return False


def _drop_file(tokenizer: ReplayTokenizer, ids: np.ndarray, *, notebook: bool = False) -> bool:
    # Large files get one excerpt per equal-width stratum. Small files are
    # scanned completely. A strict majority protects mixed or tied files.
    size = len(ids)
    if not size:
        return False
    if size < _MIN_HEURISTIC_TOKENS:
        return _text_label(tokenizer, ids) in (ReplayLabel.BINARY, ReplayLabel.BASE64_HEX)
    context = {
        "json_dump": size > _MIN_JSON_DUMP_TOKENS,
        "notebook": notebook or _looks_like_notebook(tokenizer, ids),
    }

    def remove(start: int) -> bool:
        return _text_label(tokenizer, ids[start : start + SEGMENT_TOKENS], **context).remove

    if size <= SEGMENT_TOKENS * _FILE_SAMPLE_LIMIT:
        starts = range(0, size, SEGMENT_TOKENS)
        return 2 * sum(min(SEGMENT_TOKENS, size - start) for start in starts if remove(start)) > size
    width = size // _FILE_SAMPLE_LIMIT
    starts = range((width - SEGMENT_TOKENS) // 2, width * _FILE_SAMPLE_LIMIT, width)
    return 2 * sum(map(remove, starts)) > _FILE_SAMPLE_LIMIT


def _repository_files(tokenizer: ReplayTokenizer, ids: np.ndarray) -> Iterator[tuple[int, int, int, bool]]:
    """Yield file and body token boundaries and whether the header names a notebook."""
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
        yield start, body, end, previous.group().rstrip(b"\r\n").lower().endswith(b".ipynb")
        previous = following


def _repository_removals(tokenizer: ReplayTokenizer, ids: np.ndarray) -> Iterator[ReplayRemoval]:
    kept_files = 0
    pending: list[ReplayRemoval] = []
    for start, body, end, notebook in _repository_files(tokenizer, ids):
        if start < end and _drop_file(tokenizer, ids[body:end], notebook=notebook):
            pending.append(ReplayRemoval(start, end))
        else:
            kept_files += 1
    if kept_files:
        yield from pending
    elif pending:
        yield ReplayRemoval(0, len(ids))


def is_repository_replay(ids: np.ndarray, tokenizer: ReplayTokenizer) -> bool:
    """Identify replay documents in the line-delimited repository format."""
    start = int(bool(len(ids) and ids[0] in tokenizer.document_markers))
    return _REPOSITORY.match(tokenizer.decode_bytes(ids[start : start + SEGMENT_TOKENS])) is not None


def replay_removals(ids: np.ndarray, tokenizer: ReplayTokenizer) -> Iterator[ReplayRemoval]:
    """Yield sorted, disjoint removed ranges for a tokenized replay document.

    Repository files are atomic. The line-delimited serialization has no escaping,
    so a literal double newline followed by a File header is also a boundary.
    A standalone document is kept or removed whole, by the rule for one file, so no
    kept text is joined across a cut. Only whole tokens are removed, so tokens that
    overlap a kept region survive. A document with every file removed is removed
    with its markers.
    """
    start = int(bool(len(ids) and ids[0] in tokenizer.document_markers))
    stop = len(ids) - int(bool(len(ids) > start and ids[-1] in tokenizer.document_markers))
    body = ids[start:stop]
    if not is_repository_replay(ids, tokenizer):
        if _drop_file(tokenizer, body):
            yield ReplayRemoval(0, len(ids))
        return
    removed = list(_repository_removals(tokenizer, body))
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
