# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Flag machine output and data dumps in long pretraining documents.

Long-context training wants documents whose later tokens depend on distant
earlier ones. Length-selected web and code corpora are instead full of text
that is incompressible (binary, base64), trivially repetitive (a column of
zeros) or structured data whose only long-range pattern is its schema. The
quality classifier does not separate these, so this module does it from the
text alone.

A document is judged from windows of its text, so a caller holding a
multi-million-token row can decode a few windows instead of the whole row.
Each window is cut into chunks, each chunk gets at most one
:class:`FlagCategory`, and the document is flagged when enough chunks are.
Chunking and the chunk measurements are shared with the learned scorer in
:mod:`marin.datakit.low_value`; this module is the rule set over them.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from marin.datakit.low_value.features import ChunkFeatures, chunk_features, chunks

# A document is flagged when at least this share of its chunks is flagged for any reason,
# or when this smaller share is machine output: a notebook that is one third
# base64 images is not worth its other two thirds.
FLAGGED_CHUNK_SHARE = 0.6
MACHINE_OUTPUT_CHUNK_SHARE = 0.3


class FlagCategory(StrEnum):
    BINARY = "binary"
    ENCODED_BLOB = "encoded_blob"
    REPETITION = "repetition"
    LOCK_FILE = "lock_file"
    MINIFIED_CODE = "minified_code"
    NUMERIC_TABLE = "numeric_table"
    STRUCTURED_DATA = "structured_data"
    ITEM_LIST = "item_list"


# Nothing here is worth a long-context training position.
MACHINE_OUTPUT = frozenset(
    {
        FlagCategory.BINARY,
        FlagCategory.ENCODED_BLOB,
        FlagCategory.REPETITION,
        FlagCategory.LOCK_FILE,
        FlagCategory.MINIFIED_CODE,
    }
)

BINARY_CHAR_SHARE = 0.03
ENCODED_CHAR_SHARE = 0.4
# zlib output over input. Prose sits near 0.4 and minified code near 0.25.
REPETITION_COMPRESSION_RATIO = 0.08
REPEATED_LINE_SHARE = 0.7
# Records that compress well without repeating verbatim: the same line shape
# with different values, or one long line of fields.
TEMPLATED_COMPRESSION_RATIO = 0.2
TEMPLATED_COMPRESSED_LINE_SHARE = 0.4
# Formatted source code is repetitive too; lines ending a statement or block mark it.
CODE_LINE_SHARE = 0.3
MIN_LINES = 12
MIN_RECORD_LINES = 4
LOCK_MARKERS_PER_CHUNK = 6
# Minified and bundled code: long lines dense with syntax, or source held in escaped strings.
MINIFIED_MEAN_LINE_CHARS = 300
MINIFIED_SYNTAX_SHARE = 0.06
MINIFIED_SPACE_SHARE = 0.12
ESCAPED_NEWLINES_PER_CHAR = 0.004
NUMERIC_DIGIT_SHARE = 0.4
NUMERIC_LETTER_SHARE = 0.25
JSON_KEYS_PER_CHAR = 0.01
MARKUP_CHAR_SHARE = 0.4
DELIMITED_LINE_SHARE = 0.7
URL_CHAR_SHARE = 0.3
# Prose has a comma every 80 characters or so; a record has a separator every 12 or fewer.
SEPARATOR_SHARE = 0.06
KEY_VALUE_LINE_SHARE = 0.6
LOG_LINE_SHARE = 0.5
SQL_LINE_SHARE = 0.2
TEMPLATED_LINE_SHARE = 0.8
# Word lists and label files: many short lines of a few words and almost no syntax.
ITEM_MEAN_LINE_CHARS = 28
ITEM_LINE_SHARE = 0.85
ITEM_SYNTAX_SHARE = 0.03
# Words are counted by spaces, which says nothing about scripts written without them.
ITEM_NON_ASCII_SHARE = 0.3


@dataclass(frozen=True)
class FlagVerdict:
    """What a document's chunks were judged to be.

    Attributes:
        category: ``None`` when the document is kept. Otherwise the most common
            machine-output category when machine output alone flags the document,
            else the most common category.
        flagged_share: Share of judged chunks with any category.
        chunks: Number of chunks judged.
        counts: Chunks per category.
    """

    category: FlagCategory | None
    flagged_share: float
    chunks: int
    counts: dict[FlagCategory, int]


def features_flag_category(f: ChunkFeatures) -> FlagCategory | None:
    """The first matching rule's category, or ``None`` when the chunk looks like text worth keeping."""
    enough_lines = f.lines >= MIN_LINES
    if f.binary_share > BINARY_CHAR_SHARE:
        return FlagCategory.BINARY
    if f.encoded_share > ENCODED_CHAR_SHARE:
        return FlagCategory.ENCODED_BLOB
    if f.compression_ratio < REPETITION_COMPRESSION_RATIO:
        return FlagCategory.REPETITION
    if enough_lines and f.repeated_line_share > REPEATED_LINE_SHARE:
        return FlagCategory.REPETITION
    if f.lock_markers >= LOCK_MARKERS_PER_CHUNK:
        return FlagCategory.LOCK_FILE
    if f.digit_share > NUMERIC_DIGIT_SHARE and f.letter_share < NUMERIC_LETTER_SHARE:
        return FlagCategory.NUMERIC_TABLE
    if f.json_keys_per_char > JSON_KEYS_PER_CHAR:
        return FlagCategory.STRUCTURED_DATA
    if f.mean_line_chars > MINIFIED_MEAN_LINE_CHARS and (
        (f.syntax_share > MINIFIED_SYNTAX_SHARE and f.space_share < MINIFIED_SPACE_SHARE)
        or f.escaped_newlines_per_char > ESCAPED_NEWLINES_PER_CHAR
    ):
        return FlagCategory.MINIFIED_CODE
    if f.markup_share > MARKUP_CHAR_SHARE:
        return FlagCategory.STRUCTURED_DATA
    if f.separator_share > SEPARATOR_SHARE or f.url_share > URL_CHAR_SHARE:
        return FlagCategory.STRUCTURED_DATA
    if f.compression_ratio < TEMPLATED_COMPRESSION_RATIO and (
        f.mean_line_chars > MINIFIED_MEAN_LINE_CHARS
        or (
            enough_lines
            and f.templated_line_share > TEMPLATED_COMPRESSED_LINE_SHARE
            and f.code_line_share < CODE_LINE_SHARE
        )
    ):
        return FlagCategory.STRUCTURED_DATA
    if f.lines >= MIN_RECORD_LINES and (f.log_line_share > LOG_LINE_SHARE or f.sql_line_share > SQL_LINE_SHARE):
        return FlagCategory.STRUCTURED_DATA
    if not enough_lines:
        return None
    if (
        f.delimited_line_share > DELIMITED_LINE_SHARE
        or f.key_value_line_share > KEY_VALUE_LINE_SHARE
        or f.templated_line_share > TEMPLATED_LINE_SHARE
    ):
        return FlagCategory.STRUCTURED_DATA
    if (
        f.mean_line_chars < ITEM_MEAN_LINE_CHARS
        and f.item_line_share > ITEM_LINE_SHARE
        and f.syntax_share < ITEM_SYNTAX_SHARE
        and f.non_ascii_share < ITEM_NON_ASCII_SHARE
    ):
        return FlagCategory.ITEM_LIST
    return None


def flag_verdict(windows: Iterable[str]) -> FlagVerdict:
    """Judge a document from windows of its text.

    Args:
        windows: The whole document as one string, or any sample of its text.
            Sample the interior as well as the ends: a data dump often opens
            with a readable header.
    """
    counts: Counter[FlagCategory] = Counter()
    judged = 0
    for chunk in chunks(windows):
        judged += 1
        category = features_flag_category(chunk_features(chunk))
        if category is not None:
            counts[category] += 1
    if not judged:
        return FlagVerdict(None, 0.0, 0, {})
    flagged_share = sum(counts.values()) / judged
    machine = Counter({category: n for category, n in counts.items() if category in MACHINE_OUTPUT})
    if machine.total() / judged >= MACHINE_OUTPUT_CHUNK_SHARE:
        return FlagVerdict(machine.most_common(1)[0][0], flagged_share, judged, dict(counts))
    category = counts.most_common(1)[0][0] if flagged_share >= FLAGGED_CHUNK_SHARE else None
    return FlagVerdict(category, flagged_share, judged, dict(counts))
