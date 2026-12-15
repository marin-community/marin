# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score post-training text against eval questions by shingle containment, however each source words them.

This is the post-training scoring stage of :mod:`marin.datakit.decon`. Pretraining sources take the rarest-key scan
and a pair scorer; a post-training source takes :func:`score_shingles`, which writes the same scored pairs
(:class:`~marin.datakit.decon.DeconScores`), so :func:`~marin.datakit.decon.mark_source` marks both with one
attributes contract. Mark shingle scores at ``MIN_OVERLAP``.

Each eval question and each training text is reduced to the shingles of its tokens after NFKC normalization,
casefolding, dropping LaTeX layout commands and delimiters, and folding LaTeX synonyms, so a restatement with other
LaTeX or spacing keeps its shingles. Names are numbered inside each shingle, so a restatement with renamed points or
variables keeps its shingles too: a name is a run of letters inside math (``$...$``, ``$$...$$``, ``\\(...\\)``,
``\\[...\\]``) other than a LaTeX command, or a single letter outside math, and in each shingle the names become
``#1``, ``#2``, ... in order of first appearance. ``$x + y = x$`` and ``$p + q = p$`` give the same shingles;
``$x + x$`` and ``$x + y$`` do not.

Template text does not count. A shingle that more than ``TEMPLATE_COUNT`` texts, and more than ``TEMPLATE_SHARE`` of
the texts, of the source hold (a puzzle generator's instructions, a shared system prompt) is dropped from both sides.
A shingle that more than ``TEMPLATE_COUNT`` questions of one eval hold (that eval's prompt) is then dropped from that
eval's questions. A training text poses a question when the two share at least ``MIN_OVERLAP`` of the smaller
remaining shingle set, and both keep at least ``MIN_SHINGLES``. Dividing by the smaller set keeps the score high when
either side adds text: answer options on the eval side, an answer-format sentence on the training side.

Stock phrasing below the template cut ("let x, y and z be positive real numbers", "find the maximum value of") can
still fill half of a short question, so a pair must also share ``MIN_WEIGHTED_OVERLAP`` of the smaller side's weight
when each shingle weighs one over the number of the source's texts that hold it. Phrases that many training texts
share then count little, and the problem's own wording counts in full.

Every text of a source is compared with every question in memory, so the stage suits post-training sources (SFT
conversations, RL tasks), not pretraining corpora.
"""

import os
import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.input_file import InputFileSpec
from zephyr.readers import load_file

from marin.datakit.decon import SCORE_COLUMNS, DeconScores, normalized_shards
from marin.datakit.decon_tables import write_frame
from marin.datakit.normalize import NormalizedData

# Bump when the shingles, the template rule or the overlap rule change; every shingle score re-runs.
SHINGLE_RULE_VERSION = 3
# Five-token shingles with numbered names find 183 of 226 hand-labelled IMO-AnswerBench restatements where eight-token
# shingles without names find 88, at the same overlap and a similar count of hand-labelled false flags (#13095).
SHINGLE_TOKENS = 5
MIN_SHINGLES = 8
MIN_OVERLAP = 0.5
# On the Polaris tasks of the big-mochi mix this condition flags 123 tasks instead of 227 and raises read precision from
# 0.32 to 0.61; it misses 58 of 150 flagged hand-labelled NuminaMath rewrites of SuperGPQA questions, which NuminaMath
# repeats with other numbers (#13172).
MIN_WEIGHTED_OVERLAP = 0.25
TEMPLATE_COUNT = 5
TEMPLATE_SHARE = 0.005
# Item-table questions longer than this (Uncheatable documents, reference files) are read up to it.
MAX_QUESTION_CHARS = 20_000
TOKEN = re.compile(r"\\[a-z]+|[^\W_]+|[=+*/<>^-]")
"""A LaTeX command, a word or number, or an operator; delimiters such as ``$``, braces and ``\\[`` drop out."""
LATEX_LAYOUT = re.compile(
    r"\\(?:left|right|displaystyle|textstyle|quad|qquad|textbf|textit|mathrm|mathbf|textrm|text|operatorname|"
    r"mbox|limits|nolimits|big|bigg)\b"
)
SYNONYMS = {
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
    r"\le": r"\leq",
    r"\ge": r"\geq",
    r"\ne": r"\neq",
    r"\ldots": r"\dots",
    r"\cdots": r"\dots",
    r"\cdot": "*",
    r"\times": "*",
    r"\lt": "<",
    r"\gt": ">",
}
_MATH_BODY = r"(?:(?!\n[ \t]*\n).)+?"
MATH = re.compile(
    rf"\$\${_MATH_BODY}\$\$|(?<!\\)\${_MATH_BODY}(?<!\\)\$|\\\({_MATH_BODY}\\\)|\\\[{_MATH_BODY}\\\]", re.DOTALL
)
"""A math region; it never spans a blank line, so a lone ``$`` (``Answer: $LETTER``) pairs with nothing."""
MATH_WORD = re.compile(r"\\(?:[A-Za-z]+|.)|[A-Za-z]+")
"""Inside math: a LaTeX command or escaped character, kept as is, or a run of letters, which is a name."""
NAME_MARK = "zqxjname"
"""Prefixes a math name so it stays one token through normalization; no word of English or LaTeX starts with it."""


@dataclass(frozen=True)
class Question:
    """One eval question: the eval whose template text is dropped from it, its item ID and its text."""

    eval: str
    item_id: str
    text: str


@dataclass(frozen=True)
class QuestionShingles:
    """The shingles of a set of questions, computed once and compared with many sources."""

    keys: list[tuple[str, str]]
    """``(eval, item ID)`` of each question."""
    shingles: list[np.ndarray]
    by_eval: dict[str, list[int]]
    """The indices of each eval's questions."""


@dataclass(frozen=True)
class Pair:
    """A training text that poses an eval question."""

    text: int
    """The index of the text in the source."""
    eval: str
    item_id: str
    overlap: float


def _mark_math_names(text: str) -> str:
    """*text* with every name inside math written as one ``NAME_MARK`` word."""

    def region(match: re.Match[str]) -> str:
        return MATH_WORD.sub(lambda word: word[0] if word[0][0] == "\\" else f" {NAME_MARK}{word[0]} ", match.group(0))

    return MATH.sub(region, text)


def _name(token: str) -> str | None:
    """The name *token* stands for, or None when it is not a name."""
    if token.startswith(NAME_MARK):
        return token[len(NAME_MARK) :]
    if len(token) == 1 and token.isascii() and token.isalpha():
        return token
    return None


def shingles(text: str) -> np.ndarray:
    """The sorted, distinct hashes of the normalized token shingles of *text*, with names numbered in each."""
    folded = LATEX_LAYOUT.sub(" ", unicodedata.normalize("NFKC", _mark_math_names(text)).casefold())
    tokens = [SYNONYMS.get(token, token) for token in TOKEN.findall(folded)]
    named = [(token, _name(token)) for token in tokens]
    hashes = []
    for start in range(len(named) - SHINGLE_TOKENS + 1):
        numbers: dict[str, str] = {}
        window = tuple(
            token if name is None else numbers.setdefault(name, f"#{len(numbers) + 1}")
            for token, name in named[start : start + SHINGLE_TOKENS]
        )
        hashes.append(hash(window))
    return np.unique(np.array(hashes, dtype=np.int64))


def _common(group: list[np.ndarray], limit: float) -> np.ndarray:
    """The sorted shingles that more than *limit* members of *group* hold."""
    values, counts = np.unique(np.concatenate(group), return_counts=True)
    return values[counts > limit]


def _without(values: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """*values* without the members of the sorted array *removed*."""
    if not len(values) or not len(removed):
        return values
    slot = np.minimum(np.searchsorted(removed, values), len(removed) - 1)
    return values[removed[slot] != values]


def question_shingles(questions: Iterable[Question]) -> QuestionShingles:
    """The shingles of every question in *questions*."""
    keys, values = [], []
    by_eval: dict[str, list[int]] = {}
    for question in questions:
        by_eval.setdefault(question.eval, []).append(len(keys))
        keys.append((question.eval, question.item_id))
        values.append(shingles(question.text))
    return QuestionShingles(keys, values, by_eval)


def posed_pairs(questions: QuestionShingles, texts: Sequence[str]) -> list[Pair]:
    """Every (text, question) pair of one source where the text poses the question (see the module docstring)."""
    if not texts:
        return []
    text_shingles = [shingles(text) for text in texts]
    template = _common(text_shingles, max(TEMPLATE_COUNT, TEMPLATE_SHARE * len(texts)))
    text_shingles = [_without(value, template) for value in text_shingles]
    question_values = [_without(value, template) for value in questions.shingles]
    for members in questions.by_eval.values():
        prompt = _common([question_values[index] for index in members], TEMPLATE_COUNT)
        for index in members:
            question_values[index] = _without(question_values[index], prompt)
    text_sizes = np.array([len(value) for value in text_shingles], dtype=np.int64)
    # Every text shingle with its text, sorted by hash, so that each question finds its holders by search.
    hashes = np.concatenate(text_shingles)
    owners = np.repeat(np.arange(len(texts)), text_sizes)
    order = np.argsort(hashes, kind="stable")
    hashes, owners = hashes[order], owners[order]
    # Each shingle weighs one over the number of texts that hold it.
    _, holder_counts = np.unique(hashes, return_counts=True)
    weights = np.repeat(1.0 / holder_counts, holder_counts)
    text_weights = np.bincount(owners, weights=weights, minlength=len(texts))
    pairs = []
    for (eval_name, item_id), value in zip(questions.keys, question_values, strict=True):
        if len(value) < MIN_SHINGLES:
            continue
        starts, ends = np.searchsorted(hashes, value, "left"), np.searchsorted(hashes, value, "right")
        held = ends > starts
        if not held.any():
            continue
        holders = np.concatenate([owners[start:end] for start, end in zip(starts[held], ends[held], strict=True)])
        holder_weights = np.concatenate(
            [weights[start:end] for start, end in zip(starts[held], ends[held], strict=True)]
        )
        candidates, slots, shared = np.unique(holders, return_inverse=True, return_counts=True)
        overlap = shared / np.minimum(text_sizes[candidates], len(value))
        question_weight = (len(value) - held.sum()) + (1.0 / (ends[held] - starts[held])).sum()
        weighted = np.bincount(slots, weights=holder_weights) / np.minimum(text_weights[candidates], question_weight)
        posed = (text_sizes[candidates] >= MIN_SHINGLES) & (overlap >= MIN_OVERLAP) & (weighted >= MIN_WEIGHTED_OVERLAP)
        pairs.extend(
            Pair(int(index), eval_name, item_id, float(score))
            for index, score in zip(candidates[posed], overlap[posed], strict=True)
        )
    return pairs


def item_questions(items_dir: str) -> Iterator[Question]:
    """The question and choices of every item of the eval item table under *items_dir*."""
    paths = sorted((StoragePath(items_dir) / "*.parquet").glob(), key=str)
    if not paths:
        raise ValueError(f"Eval item table {items_dir} has no parquet shards")
    for path in paths:
        with path.open("rb") as stream:
            table = pq.read_table(stream, columns=["id", "eval", "question", "choices", "reason"])
        for item_id, eval_name, question, choices, reason in zip(
            *(table[name].to_pylist() for name in table.column_names), strict=True
        ):
            if reason:
                continue
            yield Question(eval_name, item_id, "\n".join([question or "", *(choices or ())])[:MAX_QUESTION_CHARS])


def score_shingles(*, normalized: NormalizedData, questions: QuestionShingles, output_path: str) -> DeconScores:
    """Score every record of *normalized* that poses one of *questions*.

    Writes one file of scored pairs per input shard that has one, with the shard's name, as the pair scorer does.
    """
    files = normalized_shards(normalized)
    shards = [
        [(str(row["id"]), row["text"]) for row in load_file(InputFileSpec(path=path, columns=["id", "text"]))]
        for path in files
    ]
    # A record's ID derives from its text, so repeated rows are compared once and share their pairs; counting each
    # repeat would make its text look like a template of the source.
    distinct = list({record_id: text for records in shards for record_id, text in records}.items())
    by_record: dict[str, list[Pair]] = {}
    for pair in posed_pairs(questions, [text for _, text in distinct]):
        by_record.setdefault(distinct[pair.text][0], []).append(pair)
    texts = dict(distinct)
    scores_dir = prefix_join(output_path, "scores")
    scored = 0
    for path, records in zip(files, shards, strict=True):
        held = sorted({record_id for record_id, _ in records if record_id in by_record})
        rows = [
            {
                "record": record_id,
                "item": pair.item_id,
                "eval": pair.eval,
                "right": texts[record_id],
                "score": pair.overlap,
            }
            for record_id in held
            for pair in by_record[record_id]
        ]
        if rows:
            write_frame(pd.DataFrame(rows, columns=SCORE_COLUMNS), prefix_join(scores_dir, os.path.basename(path)))
            scored += len(rows)
    return DeconScores(scores_dir=scores_dir, counters={"decon/scored_pairs": scored})
