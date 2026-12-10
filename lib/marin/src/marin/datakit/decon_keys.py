# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 candidates for eval decontamination: text streams, rarest keys, spread key sets, and record scanning.

A text is compared as its stream: lowercase letters and digits, after Unicode compatibility folding
(NFKC) and with LaTeX commands removed (their arguments stay). Spacing, punctuation, Markdown and markup
do not change the stream, so a copy keeps the stream of its source whatever its typesetting.

A record can hold a copy inside a JSON string, or inside a JSON string in a JSON string. Its escapes
then break the stream: ``\\n`` followed by a word reads as a LaTeX command and removes the word. A record
is therefore read three ways (``readings``): as it is, with its JSON escapes read once, and read twice.

Each eval item has up to three key streams (``key_streams``): its question; for a question shorter
than a key, the question and its choices without letters; and its passage. Streams whose characters are
at least half CJK (ideographs, kana, or Hangul syllables) use ``CJK_WINDOW`` (10); all other streams use
``WINDOW`` (20). A stream's key is its rarest window in a reference sample (``keys_table``):

- A stream other than the question keeps its key only when no reference record holds it.
- A question key held more than ``QUESTION_DROP_COUNT`` times in the reference is dropped when the item
  already has a count-0 passage or choices key.
- Items without a count-0 passage or choices key (and outside caller-excluded eval families) also get a
  spread key set (``spread_key_sets``): the rarest window in each eighth of the template-stripped question,
  keeping windows held at most ``KEY_SET_CAP`` times in the reference; a record holding at least
  ``KEY_SET_MIN_HITS`` distinct spread windows is a candidate even when an edit or junction breaks key 1.

A record that holds an item's key or spread key set is a candidate for that item; ``record_pairs`` returns
one candidate per item with the record text around the hit (``excerpt``), for the stage-2 classifier.
"""

import bisect
import functools
import itertools
import os
import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import numpy as np
import pyarrow as pa

# Width of a key window in stream characters: 20 for general text, 10 for CJK-majority streams.
WINDOW = 20
CJK_WINDOW = 10
# Drop a question key held more than this many times in the reference when the item has a count-0 passage/choices key.
QUESTION_DROP_COUNT = 10
# Spread key set parameters (validated in marin-logbooks#81).
KEY_SET_SIZE = 8
KEY_SET_CAP = 100
KEY_SET_MIN_HITS = 3
KEY_SET_STRIDE = 5
KEY_SET_MAX_HOLDERS = 20

_TEX_COMMAND = re.compile(r"\\[a-zA-Z]+")
_NOT_STREAM = re.compile(r"[\W_]+")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\U00020000-\U0003134f]")
_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
# Levels of JSON escaping that a record reading undoes.
ESCAPE_DEPTH = 2
# One JSON escape. An escaped backslash is one unit, so a JSON-escaped LaTeX command (two
# backslashes, then "theta") reads as the command, not as a tab.
_JSON_ESCAPE = re.compile(r"\\(\\|[\"/ntr]|u[0-9a-fA-F]{4})")
_ESCAPED_CHARACTER = {"\\": "\\", '"': '"', "/": "/"}
WINDOWS_PER_ITEM = 16
MAX_DOC_CHARS = 5_000_000
# A key table rejects most window hashes with one lookup in a table of 2**FILTER_BITS flags (64 MB),
# indexed by the top bits of the hash, before the binary search; this cuts the lookup time about 14x.
FILTER_BITS = 26
_FILTER_SHIFT = np.uint64(64 - FILTER_BITS)
KEY_COLUMNS = (
    "id",
    "kind",
    "width",
    "first_hash",
    "first_count",
    "key1_hash",
    "key1_count",
    "key1_offset",
    "key2_hash",
    "key2_count",
)
# A chunk of a reading (``Reading``) starts at the first safe character (``_safe_pattern``) after this many
# characters. A chunk longer than LONG_CHUNK_CHARS of plain ASCII text maps positions by counting.
CHUNK_CHARS = 4096
LONG_CHUNK_CHARS = 4 * CHUNK_CHARS
# Places of a question's first window that ``Reading.first`` checks; past them, ``_located`` uses the key.
FIRST_PLACES = 64
_ALNUM = np.zeros(256, dtype=np.int32)
_ALNUM[np.frombuffer(b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", np.uint8)] = 1
BEFORE = 1500
AFTER = 3000
# Pieces of a record over MAX_DOC_CHARS overlap by this much, so a key hit and its excerpt lie in one piece.
PIECE_OVERLAP = 2 * (BEFORE + AFTER)
# A piece edge moves back by at most this much so that it does not cut a LaTeX command or an escape.
EDGE_SHIFT = 16
LOCATOR_COLUMNS = ("item", "kind", "eval", "width", "key1_hash", "key", "offset", "question", "question_chars")
KEY_SET_SCHEMA = pa.schema(
    [
        ("item", pa.string()),
        ("hash", pa.uint64()),
        ("offset", pa.int32()),
        ("width", pa.int32()),
        ("count", pa.int64()),
    ]
)
KEY_SET_COLUMNS = tuple(KEY_SET_SCHEMA.names)


def text_stream(text: str) -> str:
    """The lowercase letters and digits of *text*, after NFKC and without LaTeX commands."""
    folded = unicodedata.normalize("NFKC", text or "")
    return _NOT_STREAM.sub("", _TEX_COMMAND.sub(" ", folded).lower())


def has_cjk(stream: str) -> bool:
    """True when *stream* contains at least one CJK ideograph, kana, or Hangul syllable."""
    return not stream.isascii() and _CJK.search(stream) is not None


def is_cjk_stream(stream: str) -> bool:
    """True when at least half of *stream*'s characters are CJK ideographs, kana, or Hangul syllables."""
    return bool(stream) and not stream.isascii() and len(_CJK.findall(stream)) * 2 >= len(stream)


def stream_width(stream: str, width: int = WINDOW, cjk_width: int = CJK_WINDOW) -> int:
    """Key window width for *stream*: *cjk_width* (capped at *width*) when at least half of it is CJK, else *width*."""
    return min(width, cjk_width) if is_cjk_stream(stream) else width


def item_stream(question: str, choices: list[str], width: int = WINDOW, cjk_width: int = CJK_WINDOW) -> str:
    """The stream that an item's keys come from: its question, or, for a question shorter than its
    window width, the question followed by each choice with its letter (a, b, ...)."""
    stream = text_stream(question)
    effective = stream_width(stream, width, cjk_width)
    if len(stream) < effective and choices:
        stream += "".join(_LETTERS[i % len(_LETTERS)] + text_stream(c) for i, c in enumerate(choices))
    return stream


class KeyStream(StrEnum):
    """A stream (or match rule) that stage 1 takes keys from; an item can have keys from several."""

    QUESTION = "question"
    """The question, or a short question with its lettered choices (``item_stream``)."""
    UNLETTERED = "unlettered"
    """A short question with its choices and no letters, for copies that do not letter the choices."""
    PASSAGE = "passage"
    """The item's passage, so a copy is found when its question alone is common."""
    SPREAD = "spread"
    """Matched through the spread key set (at least ``KEY_SET_MIN_HITS`` of up to ``KEY_SET_SIZE`` windows)."""


def key_streams(
    question: str, choices: list[str], passage: str, width: int = WINDOW, cjk_width: int = CJK_WINDOW
) -> dict[KeyStream, str]:
    """The streams of one item that stage 1 keys, by kind."""
    question_stream = text_stream(question)
    q_width = stream_width(question_stream, width, cjk_width)
    streams = {KeyStream.QUESTION: item_stream(question, choices, width, cjk_width)}
    if len(question_stream) < q_width and choices:
        streams[KeyStream.UNLETTERED] = question_stream + "".join(text_stream(c) for c in choices)
    if passage:
        passage_stream = text_stream(passage)
        if len(passage_stream) >= stream_width(passage_stream, width, cjk_width):
            streams[KeyStream.PASSAGE] = passage_stream
    return streams


def json_unescaped(text: str) -> str:
    """*text* with one level of JSON string escapes read; ``\\n``, ``\\t`` and ``\\r`` become spaces."""

    def read(match: re.Match) -> str:
        escape = match.group(1)
        return chr(int(escape[1:], 16)) if escape[0] == "u" else _ESCAPED_CHARACTER.get(escape, " ")

    decoded = _JSON_ESCAPE.sub(read, text)
    # An escaped surrogate pair decodes to two code points; the round trip joins them.
    return decoded.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def readings(text: str) -> list[str]:
    """*text*, then *text* with its JSON escapes read once and twice, while it has a backslash."""
    found = [text]
    while len(found) <= ESCAPE_DEPTH and "\\" in found[-1]:
        found.append(json_unescaped(found[-1]))
    return found


def window_hashes(stream: str, width: int = WINDOW) -> np.ndarray:
    """A polynomial hash, modulo 2**64, of every *width*-character window of *stream*."""
    codes = np.frombuffer(stream.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
    count = len(codes) - width + 1
    if count <= 0:
        return np.empty(0, dtype=np.uint64)
    hashes = np.zeros(count, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for offset in range(width):
            hashes = hashes * _MULTIPLIER + codes[offset : offset + count]
    return hashes


def record_window_hashes(text: str, width: int = WINDOW) -> np.ndarray:
    """The hashes of every *width*-character window of every reading of the record *text*."""
    return np.concatenate([window_hashes(text_stream(reading), width) for reading in readings(text)])


def is_cjk_only_width(width: int, default_width: int = WINDOW, cjk_width: int = CJK_WINDOW) -> bool:
    """True when *width* indexes only CJK-majority streams, so readings without CJK characters can skip it."""
    return width == cjk_width and width < default_width


def hashes_for_width(readings_of: Sequence["Reading"], width: int, cjk_only: bool) -> np.ndarray:
    """Concatenated window hashes at *width* across *readings_of*, skipping non-CJK readings when *cjk_only*."""
    parts = [reading.hashes_for(width) for reading in readings_of if not cjk_only or has_cjk(reading.stream)]
    if not parts:
        return np.empty(0, dtype=np.uint64)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def template_bounds(
    streams: list[str], groups: list[str], width: int = WINDOW, widths: Sequence[int] | None = None
) -> list[tuple[int, int]]:
    """For each stream, the part outside the prefix and suffix that every stream of its group shares (an eval's
    prompt template: "Question: ... Answer:", a fixed instruction). A copy of an item always holds the item's own
    part, whatever template it was written with; a stream whose own part is shorter than a window keeps all of it.
    """
    members: dict[str, list[int]] = {}
    for number, group in enumerate(groups):
        members.setdefault(group, []).append(number)
    bounds = [(0, len(stream)) for stream in streams]
    for numbers in members.values():
        if len(numbers) < 2:
            continue
        group_streams = [streams[n] for n in numbers]
        prefix = len(os.path.commonprefix(group_streams))
        suffix = len(os.path.commonprefix([stream[::-1] for stream in group_streams]))
        for n in numbers:
            item_width = widths[n] if widths is not None else width
            low, high = prefix, len(streams[n]) - suffix
            if high - low >= item_width:
                bounds[n] = (low, high)
    return bounds


def candidate_windows(
    streams: list[str],
    width: int = WINDOW,
    bounds: list[tuple[int, int]] | None = None,
    widths: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hashes of the candidate windows, the stream index of each, and its offset in the stream. With *bounds*, a
    stream's windows lie inside its (start, end) bound (see ``template_bounds``)."""
    hashes, owners, offsets = [], [], []
    for number, stream in enumerate(streams):
        w = widths[number] if widths is not None else width
        if len(stream) < w:
            continue
        low, high = bounds[number] if bounds is not None else (0, len(stream))
        if not (0 <= low and high - low >= w and high <= len(stream)):
            raise ValueError(f"bound {(low, high)} of a {len(stream)}-character stream must hold a {w}-char window")
        last = high - w - low
        starts = (
            sorted({low + round(k * last / (WINDOWS_PER_ITEM - 1)) for k in range(WINDOWS_PER_ITEM)}) if last else [low]
        )
        window = window_hashes(stream, w)
        hashes.append(window[starts])
        owners.append(np.full(len(starts), number, dtype=np.int32))
        offsets.append(np.array(starts, dtype=np.int32))
    if not hashes:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(hashes), np.concatenate(owners), np.concatenate(offsets)


class Windows(NamedTuple):
    """The candidate windows of all key streams: hash, stream number, and offset in the stream; and the item id,
    stream kind, and window width of each stream."""

    hashes: np.ndarray
    owners: np.ndarray
    offsets: np.ndarray
    ids: np.ndarray
    kinds: np.ndarray
    widths: np.ndarray


def spread_candidate_windows(
    ids: Sequence[str],
    located_streams: Sequence[str],
    widths: Sequence[int],
    *,
    stride: int = KEY_SET_STRIDE,
    max_holders: int = KEY_SET_MAX_HOLDERS,
) -> Windows:
    """Every *stride*-th distinct window of each item's located question stream, dropping windows held by more
    than *max_holders* items (per width)."""
    hash_parts, owner_parts, offset_parts = [], [], []
    for owner, (stream, w) in enumerate(zip(located_streams, widths, strict=True)):
        if len(stream) < w:
            continue
        strided = window_hashes(stream, w)[::stride]
        unique_h, first = np.unique(strided, return_index=True)
        hash_parts.append(unique_h)
        owner_parts.append(np.full(len(unique_h), owner, dtype=np.int32))
        offset_parts.append((first * stride).astype(np.int32))
    id_array = np.array(ids, dtype=object)
    kind_array = np.full(len(ids), KeyStream.SPREAD, dtype=object)
    width_array = np.array(widths, dtype=np.int32)
    if not hash_parts:
        return Windows(
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            id_array,
            kind_array,
            width_array,
        )
    hashes = np.concatenate(hash_parts)
    owners = np.concatenate(owner_parts)
    offsets = np.concatenate(offset_parts)
    row_widths = width_array[owners]
    keep = np.zeros(len(hashes), dtype=bool)
    for w in np.unique(row_widths).tolist():
        mask = row_widths == w
        w_indices = np.nonzero(mask)[0]
        _, inverse, counts = np.unique(hashes[w_indices], return_inverse=True, return_counts=True)
        keep[w_indices] = counts[inverse] <= max_holders
    return Windows(hashes[keep], owners[keep], offsets[keep], id_array, kind_array, width_array)


class KeyTable:
    """Keys of one kind and width: the sorted unique hashes, and the rows behind each hash."""

    def __init__(self, hashes: np.ndarray, items: np.ndarray) -> None:
        self.unique, inverse = np.unique(hashes, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        self.items = items[order]
        self.starts = np.searchsorted(inverse[order], np.arange(len(self.unique) + 1))
        self.present = np.zeros(1 << FILTER_BITS, dtype=bool)
        if len(self.unique):
            self.present[self.unique >> _FILTER_SHIFT] = True

    def found(self, hashes: np.ndarray) -> np.ndarray:
        """Indices into ``unique`` of the keys among *hashes* (window hashes of a record's readings)."""
        if not len(hashes) or not len(self.unique):
            return np.empty(0, dtype=np.int64)
        hashes = hashes[self.present[hashes >> _FILTER_SHIFT]]
        if not len(hashes):
            return np.empty(0, dtype=np.int64)
        slot = np.minimum(np.searchsorted(self.unique, hashes), len(self.unique) - 1)
        return np.unique(slot[self.unique[slot] == hashes])

    def items_of(self, found: np.ndarray) -> list:
        return [item for index in found.tolist() for item in self.items[self.starts[index] : self.starts[index + 1]]]

    def slice_of(self, slot: int) -> np.ndarray:
        return self.items[self.starts[slot] : self.starts[slot + 1]]


def keys_table(
    windows: Windows,
    window_counts: np.ndarray,
    tie: np.ndarray | None = None,
    question_drop_count: int = QUESTION_DROP_COUNT,
) -> pa.Table:
    """One row per key stream: its first window, its rarest window (key 1), and the rarest window that does
    not overlap key 1 (key 2). Hash columns are uint64; 0 means "no such key", and its count is -1. Among equally
    rare windows the lowest *tie* value (one per candidate window) wins, then the earliest.

    A stream other than the question keeps its key only when its rarest window occurs in no reference
    record: an extra key that common text holds (a generic stem taken for a passage) would only add load.
    A question stream whose rarest window occurs more than *question_drop_count* times in the reference is
    dropped when the item already has a count-0 passage or choices key.
    """
    hashes, owners, offsets, ids, kinds, widths = windows
    order = np.lexsort((offsets, window_counts, owners) if tie is None else (offsets, tie, window_counts, owners))
    chosen: dict[int, tuple[int, int | None, int]] = {}
    start = 0
    while start < len(order):
        owner = int(owners[order[start]])
        end = start
        while end < len(order) and owners[order[end]] == owner:
            end += 1
        group = order[start:end]
        first = int(group[0])
        if str(kinds[owner]) != KeyStream.QUESTION and window_counts[first] > 0:
            start = end
            continue
        owner_width = int(widths[owner])
        second = next((int(k) for k in group[1:] if abs(int(offsets[k]) - int(offsets[first])) >= owner_width), None)
        lowest = int(group[int(np.argmin(offsets[group]))])
        chosen[owner] = (first, second, lowest)
        start = end

    rare_other = {str(ids[owner]) for owner in chosen if str(kinds[owner]) != KeyStream.QUESTION}
    columns: dict[str, list] = {name: [] for name in KEY_COLUMNS}
    for owner in range(len(ids)):
        entry = chosen.get(owner)
        if entry is not None:
            first, second, lowest = entry
            if (
                str(kinds[owner]) == KeyStream.QUESTION
                and str(ids[owner]) in rare_other
                and int(window_counts[first]) > question_drop_count
            ):
                entry = None
        if entry is not None:
            first, second, lowest = entry
            values = (
                str(ids[owner]),
                str(kinds[owner]),
                int(widths[owner]),
                int(hashes[lowest]),
                int(window_counts[lowest]),
                int(hashes[first]),
                int(window_counts[first]),
                int(offsets[first]),
                int(hashes[second]) if second is not None else 0,
                int(window_counts[second]) if second is not None else -1,
            )
        else:
            values = (str(ids[owner]), str(kinds[owner]), int(widths[owner]), 0, -1, 0, -1, -1, 0, -1)
        for name, value in zip(columns, values, strict=True):
            columns[name].append(value)
    return pa.table(
        {
            name: (
                pa.array(np.array(values, dtype=np.uint64))
                if name.endswith("_hash")
                else pa.array(np.array(values, dtype=np.int32)) if name == "width" else pa.array(values)
            )
            for name, values in columns.items()
        }
    )


def spread_key_sets(
    windows: Windows,
    window_counts: np.ndarray,
    *,
    excluded_items: set[str] | frozenset[str] = frozenset(),
    tie: np.ndarray | None = None,
    set_size: int = KEY_SET_SIZE,
    cap: int = KEY_SET_CAP,
    min_hits: int = KEY_SET_MIN_HITS,
) -> pa.Table:
    """Choose each eligible item's spread key set: the rarest window in each of *set_size* equal segments of its
    located question stream, dropping windows held more than *cap* times in the reference and items left with
    fewer than *min_hits* windows."""
    hashes, owners, offsets, ids, _, widths = windows
    if not len(hashes):
        return pa.Table.from_pylist([], schema=KEY_SET_SCHEMA)

    if excluded_items:
        eligible = np.array([str(item) not in excluded_items for item in ids], dtype=bool)
        keep_mask = eligible[owners]
        hashes = hashes[keep_mask]
        owners = owners[keep_mask]
        offsets = offsets[keep_mask]
        window_counts = window_counts[keep_mask]
        if tie is not None:
            tie = tie[keep_mask]
    if not len(hashes):
        return pa.Table.from_pylist([], schema=KEY_SET_SCHEMA)

    by_position = np.lexsort((offsets, owners))
    owners_sorted = owners[by_position]
    first = np.searchsorted(owners_sorted, owners_sorted, side="left")
    rows_of = np.bincount(owners, minlength=len(ids))
    rank = np.arange(len(by_position)) - first
    segment = np.empty(len(owners), dtype=np.int64)
    segment[by_position] = rank * set_size // np.maximum(rows_of[owners_sorted], 1)

    sort_keys = (
        (offsets, window_counts, segment, owners) if tie is None else (offsets, tie, window_counts, segment, owners)
    )
    order = np.lexsort(sort_keys)
    group_key = owners[order].astype(np.int64) * (set_size + 1) + segment[order]
    picked = order[np.r_[True, group_key[1:] != group_key[:-1]]]
    picked = picked[window_counts[picked] <= cap]
    if not len(picked):
        return pa.Table.from_pylist([], schema=KEY_SET_SCHEMA)

    kept_counts = np.bincount(owners[picked], minlength=len(ids))
    picked = picked[kept_counts[owners[picked]] >= min_hits]
    if not len(picked):
        return pa.Table.from_pylist([], schema=KEY_SET_SCHEMA)

    # Order output deterministically by (owner, offset).
    picked = picked[np.lexsort((offsets[picked], owners[picked]))]
    picked_owners = owners[picked]
    return pa.table(
        {
            "item": pa.array([str(ids[o]) for o in picked_owners.tolist()], type=pa.string()),
            "hash": pa.array(hashes[picked].astype(np.uint64), type=pa.uint64()),
            "offset": pa.array(offsets[picked].astype(np.int32), type=pa.int32()),
            "width": pa.array(widths[picked_owners].astype(np.int32), type=pa.int32()),
            "count": pa.array(window_counts[picked].astype(np.int64), type=pa.int64()),
        },
        schema=KEY_SET_SCHEMA,
    )


@functools.cache
def _safe_pattern() -> re.Pattern:
    """A pattern of the safe characters: the stream length of a text is additive before each of them.

    A safe character is a starter that no character composes with, whose NFKC form starts with such a starter,
    and whose NFKC form does not start with an ASCII letter or a backslash (which could continue or start a
    LaTeX command across the split). Lowercasing keeps the length of each character, so it never breaks
    additivity. Computed over the Basic Multilingual Plane, plus the CJK ideograph planes.
    """
    # Hangul composes by algorithm, not by the decomposition table: a leading consonant takes a vowel jamo,
    # and a syllable takes a trailing consonant jamo.
    seconds = {*range(0x1161, 0x1176), *range(0x11A8, 0x11C3)}
    for code in range(0x110000):
        parts = unicodedata.decomposition(chr(code)).split()
        if len(parts) == 2 and not parts[0].startswith("<"):
            seconds.add(int(parts[1], 16))

    def safe(code: int) -> bool:
        char = chr(code)
        folded = unicodedata.normalize("NFKC", char)
        if not folded or unicodedata.combining(char) or code in seconds:
            return False
        head = folded[0]
        return not unicodedata.combining(head) and ord(head) not in seconds and not re.match(r"[A-Za-z\\]", head)

    codes = [code for code in range(0x10000) if not 0xD800 <= code <= 0xDFFF and safe(code)]
    ranges, start = [], codes[0]
    for previous, code in itertools.pairwise([*codes, -1]):
        if code != previous + 1:
            ranges.append(f"\\U{start:08x}-\\U{previous:08x}" if previous > start else f"\\U{start:08x}")
            start = code
    return re.compile("[" + "".join(ranges) + "\\U00020000-\\U0003134f]")


class Reading:
    """One reading of a record (``readings``): its text, stream and window hashes, with the lookups that
    ``excerpt`` needs.

    ``first`` finds the first place of a stream piece through a sorted index of the window hashes; it checks
    at most ``FIRST_PLACES`` places where the piece's first window occurs. ``text_offset`` maps a stream
    position to a text offset. A stream's length is additive before a safe character (``_safe_pattern``:
    whitespace, digits, punctuation other than the backslash, and the letters of most scripts other than
    ASCII letters): no LaTeX command or NFKC composition crosses one. So the reading keeps the exact stream
    length before each chunk start (the first safe character after ``CHUNK_CHARS`` characters) and searches
    one chunk; a long chunk of plain ASCII text is mapped by counting its letters and digits.

    Limit: the cost is not linear for every record. In a stretch of length L > ``LONG_CHUNK_CHARS`` with no
    safe character whose body is not plain ASCII without a backslash (fullwidth letters, combining marks, or
    LaTeX commands with nothing between them), H lookups cost O(H * L * log L).
    """

    def __init__(self, text: str, width: int = WINDOW) -> None:
        self.text = text
        self.stream = text_stream(text)
        self.width = width
        self._hashes: dict[int, np.ndarray] = {}
        self._order: np.ndarray | None = None
        self._sorted: np.ndarray | None = None
        self._starts: list[int] = []
        self._before: list[int] = []
        self._counts: dict[int, np.ndarray] = {}

    @property
    def hashes(self) -> np.ndarray:
        return self.hashes_for(self.width)

    def hashes_for(self, width: int) -> np.ndarray:
        cached = self._hashes.get(width)
        if cached is None:
            cached = window_hashes(self.stream, width)
            self._hashes[width] = cached
        return cached

    def first(self, piece: str, width: int | None = None) -> int:
        """The first position of the stream *piece* in the stream (``str.find``), among the first
        ``FIRST_PLACES`` places of its first window; -1 if none of them holds the piece."""
        w = self.width if width is None else width
        if len(piece) < w or w != self.width:
            return self.stream.find(piece)
        if self._order is None or self._sorted is None:
            # A stable sort keeps the places of equal hashes in stream order.
            hashes = self.hashes
            self._order = np.argsort(hashes, kind="stable")
            self._sorted = hashes[self._order]
        head = window_hashes(piece[:w], w)[0]
        low = int(np.searchsorted(self._sorted, head, side="left"))
        high = min(int(np.searchsorted(self._sorted, head, side="right")), low + FIRST_PLACES)
        for position in self._order[low:high].tolist():
            if self.stream.startswith(piece, position):
                return position
        return -1

    def _index(self) -> None:
        starts, position, safe = [0], CHUNK_CHARS, _safe_pattern()

        def split_before_long_stretch(end: int) -> None:
            # A long stretch without a safe character follows: start a chunk at the last safe character before
            # it, so that the stretch is one chunk of its own.
            if end - starts[-1] > LONG_CHUNK_CHARS:
                last = max((m.start() for m in safe.finditer(self.text, starts[-1] + 1, position)), default=None)
                if last is not None:
                    starts.append(last)

        while (match := safe.search(self.text, position)) is not None:
            split_before_long_stretch(match.start())
            starts.append(match.start())
            position = match.start() + CHUNK_CHARS
        split_before_long_stretch(len(self.text))
        before = [0]
        for start, end in itertools.pairwise(starts):
            before.append(before[-1] + len(text_stream(self.text[start:end])))
        self._starts, self._before = starts, before

    def text_offset(self, position: int) -> int:
        """The smallest prefix length of the text whose stream is longer than *position*."""
        if not self._starts:
            self._index()
        chunk = bisect.bisect_right(self._before, position) - 1
        start, base = self._starts[chunk], self._before[chunk]
        low, high = start, self._starts[chunk + 1] if chunk + 1 < len(self._starts) else len(self.text)
        if high - start > LONG_CHUNK_CHARS and chunk not in self._counts:
            head, rest = self.text[start], self.text[start + 1 : high]
            if rest.isascii() and "\\" not in rest and "\\" not in unicodedata.normalize("NFKC", head):
                # A safe character, then plain ASCII without a backslash: NFKC, lowercasing and LaTeX removal
                # leave the rest alone, so its stream is its letters and digits.
                counts = np.cumsum(_ALNUM[np.frombuffer(rest.encode("ascii"), np.uint8)])
                self._counts[chunk] = np.concatenate([[0], counts]) + len(text_stream(head))
        counts = self._counts.get(chunk)
        if counts is not None:
            index = int(np.searchsorted(counts, position - base, side="right"))
            return start + index + 1 if index < len(counts) else high
        while low < high:
            middle = (low + high) // 2
            if base + len(text_stream(self.text[start:middle])) > position:
                high = middle
            else:
                low = middle + 1
        return low


def record_readings(text: str, width: int = WINDOW) -> list[Reading]:
    """The readings of the record *text* (``readings``) with their streams and window hashes."""
    return [Reading(reading, width) for reading in readings(text)]


def _located(
    readings_of: list[Reading], question: str, key: str, offset: int, width: int | None = None
) -> tuple[Reading, int]:
    """The first reading with the question or key, and the estimated item position in its stream (-1 if absent)."""
    w = width if width is not None else (len(key) or readings_of[0].width)
    for reading in readings_of:
        # A question shorter than a window is no place marker: it can occur anywhere. Its key holds the choices.
        at = reading.first(question, w) if len(question) >= w else -1
        if at < 0 and key:
            # The record holds the key (stage 1 found it); the item starts that far before it.
            hit = reading.first(key, w)
            at = max(0, hit - offset) if hit >= 0 else -1
        if at >= 0:
            return reading, at
    return readings_of[0], -1


class Excerpt(NamedTuple):
    """The record text around an item, the stream of the reading it comes from, and the item's position in it."""

    text: str
    stream: str
    at: int


def excerpt(
    readings_of: list[Reading],
    question_chars: int,
    question: str,
    key: str,
    offset: int,
    width: int | None = None,
) -> Excerpt:
    """The record text around the item (``BEFORE`` characters before it, ``AFTER`` after its question), the
    reading's stream, and the item's position in that stream: where its question is, else an estimate from
    the key, or -1 when neither is found (the excerpt then starts at the record's start).

    *readings_of* are the record's readings (``record_readings``), *question* the item's question stream and
    *question_chars* the length of its question text, *key* the matched key window and *offset* its position
    in the keyed stream.
    """
    reading, at = _located(readings_of, question, key, offset, width=width)
    start = reading.text_offset(max(at, 0)) - 1 if at >= 0 else 0
    return Excerpt(reading.text[max(0, start - BEFORE) : start + question_chars + AFTER], reading.stream, at)


@dataclass(frozen=True)
class Candidate:
    """A stage-1 candidate: a record that holds an item's key or spread key set, with the record text around it.

    ``right`` is that excerpt (the right side of the model's (item, excerpt) pair), ``kind`` the key stream that
    matched, ``record_chars`` the record's length, and ``located`` whether the item's position was found (its
    question, or an estimate from the matched window); when it was not, the excerpt starts at the record's start.
    The last three are kept in the pair files for analysis.
    """

    record: str
    item: str
    kind: str
    eval: str
    right: str
    record_chars: int
    located: bool


class ScanIndex:
    """In-memory stage-1 index: per-width key-1 tables, optional per-width spread key-set tables, and locator data."""

    def __init__(
        self,
        locators: pa.Table,
        key_sets: pa.Table | None = None,
        *,
        width: int = WINDOW,
        cjk_width: int = CJK_WINDOW,
        min_spread_hits: int = KEY_SET_MIN_HITS,
    ) -> None:
        self.width = width
        self.cjk_width = cjk_width
        self.min_spread_hits = min_spread_hits
        self.items: list[str] = locators.column("item").to_pylist()
        self.kinds: list[str] = locators.column("kind").to_pylist()
        self.evals: list[str] = locators.column("eval").to_pylist()
        self.widths: list[int] = [int(w) for w in locators.column("width").to_pylist()]
        self.keys: list[str] = locators.column("key").to_pylist()
        self.offsets: list[int] = [int(o) for o in locators.column("offset").to_pylist()]
        self.questions: list[str] = locators.column("question").to_pylist()
        self.question_chars: list[int] = [int(c) for c in locators.column("question_chars").to_pylist()]

        key1_hashes = locators.column("key1_hash").to_numpy().astype(np.uint64, copy=False)
        locator_widths = np.array(self.widths, dtype=np.int32)
        self.key1_tables: dict[int, KeyTable] = {}
        for w in sorted(set(self.widths)):
            rows = np.nonzero(locator_widths == w)[0].astype(np.int32)
            self.key1_tables[w] = KeyTable(key1_hashes[rows], rows)

        self.spread_tables: dict[int, KeyTable] = {}
        self.spread_locators = np.empty(0, dtype=np.int32)
        self.spread_offsets = np.empty(0, dtype=np.int32)
        if key_sets is not None and key_sets.num_rows > 0:
            locator_of: dict[str, int] = {}
            for row, (item, kind) in enumerate(zip(self.items, self.kinds, strict=True)):
                if item not in locator_of or kind == KeyStream.QUESTION:
                    locator_of[item] = row
            key_set_items = key_sets.column("item").to_pylist()
            missing = [item for item in key_set_items if item not in locator_of]
            if missing:
                raise ValueError(f"spread key set references items absent from locators: {missing[:5]}")
            self.spread_locators = np.array([locator_of[item] for item in key_set_items], dtype=np.int32)
            self.spread_offsets = key_sets.column("offset").to_numpy().astype(np.int32, copy=False)
            key_set_hashes = key_sets.column("hash").to_numpy().astype(np.uint64, copy=False)
            key_set_widths = key_sets.column("width").to_numpy().astype(np.int32, copy=False)
            for w in sorted(set(key_set_widths.tolist())):
                rows = np.nonzero(key_set_widths == w)[0].astype(np.int32)
                self.spread_tables[w] = KeyTable(key_set_hashes[rows], rows)

        self.active_widths: tuple[int, ...] = tuple(sorted(set(self.key1_tables) | set(self.spread_tables)))

    def is_cjk_only_width(self, width: int) -> bool:
        return is_cjk_only_width(width, self.width, self.cjk_width)


def pieces(text: str, size: int = MAX_DOC_CHARS, overlap: int = PIECE_OVERLAP, width: int = WINDOW) -> Iterator[str]:
    """Pieces of *text* of at most *size* characters. Consecutive pieces share at least *overlap* characters, so
    every stretch that long lies inside one piece, and the shared part widens (up to half a piece) until its text
    stream holds *width* characters, so a key window whose letters are spread over a long run of spaces or
    punctuation also lies inside one piece. A piece edge does not cut a backslash sequence of up to
    ``EDGE_SHIFT`` characters (a LaTeX command or escape). Each piece starts more than *overlap* characters after
    the one before. Escapes are read before cutting (``long_record_pairs``), so a piece is scanned as it is."""
    if size <= 2 * overlap + 4 * EDGE_SHIFT:
        raise ValueError(f"piece size {size} must exceed twice the overlap {overlap} and four edge shifts")
    start = 0
    while True:
        end = len(text) if start + size >= len(text) else _edge(text, start + size)
        yield text[start:end]
        if end == len(text):
            return
        shared = overlap
        while True:
            start_next = _edge(text, end - shared)
            if len(text_stream(text[start_next:end])) >= width or shared >= size // 2:
                break
            shared = min(2 * shared, size // 2)
        start = start_next


def _edge(text: str, position: int) -> int:
    """*position*, moved back before a LaTeX command or escape that it would cut: to the start of the last
    backslash run within ``EDGE_SHIFT`` characters before it."""
    backslash = text.rfind("\\", max(0, position - EDGE_SHIFT), position)
    if backslash < 0:
        return position
    while backslash > max(0, position - EDGE_SHIFT) and text[backslash - 1] == "\\":
        backslash -= 1
    return backslash


class _PartialSpreadHit(NamedTuple):
    """Sub-threshold spread key-set hits for one locator row, carried across long-record pieces.

    ``tokens`` holds distinct ``(width, table_slot)`` hashes matched so far; ``offset`` and ``width``
    locate the earliest matched spread window in the item's located question stream.
    """

    tokens: set[tuple[int, int]]
    offset: int
    width: int


def _spread_candidate(
    record_id: str,
    readings_of: list[Reading],
    record_chars: int,
    index: ScanIndex,
    locator_row: int,
    offset: int,
    matched_width: int,
) -> Candidate:
    question = index.questions[locator_row]
    matched_key = question[offset : offset + matched_width]
    right, _, at = excerpt(
        readings_of, index.question_chars[locator_row], question, matched_key, offset, width=matched_width
    )
    return Candidate(
        record=record_id,
        item=index.items[locator_row],
        kind=KeyStream.SPREAD,
        eval=index.evals[locator_row],
        right=right,
        record_chars=record_chars,
        located=at >= 0,
    )


def _match_readings(
    record_id: str,
    readings_of: list[Reading],
    record_chars: int,
    index: ScanIndex,
    *,
    collect_partial: bool = False,
) -> tuple[list[Candidate], dict[int, _PartialSpreadHit]]:
    """Return candidates matched in *readings_of* and, when *collect_partial* is true, a map from
    locator row to its sub-threshold :class:`_PartialSpreadHit` for cross-piece accumulation."""
    pairs: dict[str, Candidate] = {}
    spread_hits: dict[int, set[tuple[int, int]]] = {}
    earliest_match: dict[int, tuple[int, int]] = {}

    for w in index.active_widths:
        hashes = hashes_for_width(readings_of, w, index.is_cjk_only_width(w))
        if not len(hashes):
            continue
        key1_table = index.key1_tables.get(w)
        if key1_table is not None:
            for row in key1_table.items_of(key1_table.found(hashes)):
                loc_row = int(row)
                item = index.items[loc_row]
                if item in pairs:
                    continue
                row_width = index.widths[loc_row]
                right, _, at = excerpt(
                    readings_of,
                    index.question_chars[loc_row],
                    index.questions[loc_row],
                    index.keys[loc_row],
                    index.offsets[loc_row],
                    width=row_width,
                )
                pairs[item] = Candidate(
                    record=record_id,
                    item=item,
                    kind=index.kinds[loc_row],
                    eval=index.evals[loc_row],
                    right=right,
                    record_chars=record_chars,
                    located=at >= 0,
                )
        spread_table = index.spread_tables.get(w)
        if spread_table is not None:
            for slot in spread_table.found(hashes).tolist():
                token = (w, slot)
                for spread_row in spread_table.slice_of(slot).tolist():
                    loc_row = int(index.spread_locators[spread_row])
                    if index.items[loc_row] in pairs:
                        continue
                    offset = int(index.spread_offsets[spread_row])
                    spread_hits.setdefault(loc_row, set()).add(token)
                    prev = earliest_match.get(loc_row)
                    if prev is None or offset < prev[0]:
                        earliest_match[loc_row] = (offset, w)

    partial: dict[int, _PartialSpreadHit] = {}
    for loc_row, tokens in spread_hits.items():
        item = index.items[loc_row]
        if item in pairs:
            continue
        offset, matched_width = earliest_match[loc_row]
        if len(tokens) >= index.min_spread_hits:
            pairs[item] = _spread_candidate(record_id, readings_of, record_chars, index, loc_row, offset, matched_width)
        elif collect_partial:
            partial[loc_row] = _PartialSpreadHit(tokens=tokens, offset=offset, width=matched_width)
    return list(pairs.values()), partial


def long_record_pairs(
    record_id: str,
    text: str,
    index: ScanIndex,
    size: int = MAX_DOC_CHARS,
    overlap: int = PIECE_OVERLAP,
) -> list[Candidate]:
    """``record_pairs`` for a long record: each of its ``readings`` (JSON escapes read on the whole record, as for a
    short record) is cut into ``pieces``, and each piece is scanned as that reading. Every distinct excerpt is a
    pair, so a later exact copy is scored even when an earlier piece holds an edited one; a hit near a piece's edge
    also gives a pair with its context cut, which the record's best score makes harmless. Partial spread key-set
    hits are combined by distinct window hash across readings and pieces without double-counting overlaps."""
    found: dict[tuple[str, str], Candidate] = {}
    matched_items: set[str] = set()
    partial_tokens: dict[int, set[tuple[int, int]]] = {}
    partial_candidates: dict[int, Candidate] = {}
    for reading in readings(text):
        for piece in pieces(reading, size, overlap, index.width):
            piece_reading = [Reading(piece, index.width)]
            piece_pairs, piece_partial = _match_readings(
                record_id, piece_reading, len(text), index, collect_partial=bool(index.spread_tables)
            )
            for pair in piece_pairs:
                found.setdefault((pair.item, pair.right), pair)
                matched_items.add(pair.item)
            for loc_row, hit in piece_partial.items():
                item = index.items[loc_row]
                if item in matched_items:
                    partial_tokens.pop(loc_row, None)
                    partial_candidates.pop(loc_row, None)
                    continue
                seen = partial_tokens.setdefault(loc_row, set())
                seen |= hit.tokens
                if loc_row not in partial_candidates:
                    partial_candidates[loc_row] = _spread_candidate(
                        record_id, piece_reading, len(text), index, loc_row, hit.offset, hit.width
                    )
                if len(seen) >= index.min_spread_hits:
                    pair = partial_candidates.pop(loc_row)
                    partial_tokens.pop(loc_row, None)
                    found.setdefault((pair.item, pair.right), pair)
                    matched_items.add(item)
    return list(found.values())


def record_pairs(record_id: str, text: str, index: ScanIndex) -> list[Candidate]:
    """One candidate per item whose key-1 window or spread key set the readings of *text* hold; an item keyed by
    several streams takes the first locator row found, and key-1 hits take precedence over spread hits."""
    pairs, _ = _match_readings(record_id, record_readings(text, index.width), len(text), index)
    return pairs
