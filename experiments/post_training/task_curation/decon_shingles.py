# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Match post-training text against eval questions by shingle containment, however each source words them.

Each eval question and each training text is reduced to the shingles of its tokens after NFKC normalization,
casefolding, dropping LaTeX layout commands and delimiters, and folding LaTeX synonyms, so a restatement with other
LaTeX or spacing keeps its shingles. Names are numbered inside each shingle, so a restatement with renamed points or
variables keeps its shingles too. Each bare ASCII letter inside math is a separate name, so ``$AB$`` and ``$A B$`` agree.
Single ASCII letters outside math also count as names unless the whole shingle is a list of letters. The names become
``#1``, ``#2``, ... in order of first appearance. ``$x + y = x$`` and ``$p + q = p$`` give the same shingles;
``$x + x$`` and ``$x + y$`` do not.

Template text does not count. A shingle that more than ``TEMPLATE_COUNT`` texts, and more than ``TEMPLATE_SHARE`` of
the texts, of the source hold (a puzzle generator's instructions, a shared system prompt) is dropped from both sides.
A shingle that more than ``TEMPLATE_COUNT`` questions of one eval hold (that eval's prompt) is then dropped from that
eval's questions. A training text poses a question when the two share at least ``MIN_OVERLAP`` of the smaller
remaining shingle set, and both keep at least ``MIN_SHINGLES``. When either side loses an Asymptote diagram, the
shared text alone must meet that minimum. Dividing by the smaller set keeps the score high when either side adds
answer options or an answer-format sentence.

Stock phrasing below the template cut ("let x, y and z be positive real numbers", "find the maximum value of") can
still fill half of a short question, so a pair must also share ``MIN_WEIGHTED_OVERLAP`` of the smaller side's weight
when each shingle weighs one over the number of the source's texts that hold it. Phrases that many training texts
share then count little, and the problem's own wording counts in full.

Every text of a source is compared with every question in memory, so this matcher suits post-training sources, not
pretraining corpora.
"""

import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
import regex
from rigging.filesystem.storage_path import StoragePath

# Bump when the shingles, the template rule or the overlap rule change; every decontaminated selection rebuilds.
SHINGLE_RULE_VERSION = 4
# Five-token shingles with numbered names find 183 of 226 hand-labelled IMO-AnswerBench restatements where eight-token
# shingles without names find 88, at the same overlap and a similar count of hand-labelled false flags (#13095).
SHINGLE_TOKENS = 5
MIN_SHINGLES = 8
MIN_OVERLAP = 0.5
# Downweights stock phrasing shared by many training texts; a higher cut misses real competition problems repeated
# across a source with other numbers.
MIN_WEIGHTED_OVERLAP = 0.25
TEMPLATE_COUNT = 5
TEMPLATE_SHARE = 0.005
# Item-table questions longer than this (Uncheatable documents, reference files) are read up to it.
MAX_QUESTION_CHARS = 20_000
_CJK = r"\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}"
TOKEN = regex.compile(rf"\\[a-z]+|[{_CJK}]|[^\W_{_CJK}]+|[=+*/<>^-]")
"""A LaTeX command, a CJK character, a word or number, or an operator."""
ASY = re.compile(r"\[asy\].*?\[/asy\]", re.DOTALL | re.IGNORECASE)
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
# Single-dollar inline math forbids whitespace adjacent to `$`, unescaped `$` inside, and a trailing digit, so
# currency amounts such as `$5 and Bob has $10` or `$5 for $x$` do not pair as a math region.
_INLINE_MATH_BODY = r"(?:(?!\n[ \t]*\n)(?:\\.|[^$\\]))+?"
_MATH_ENV = (
    r"(?:align(?:ed|at|edat)?|gather(?:ed)?|equation|multline|split|cases|array|[pbBvV]?matrix|displaymath|math)\*?"
)
_ENV_TAG = re.compile(r"\\(?:begin|end)\{[A-Za-z]+\*?\}")
MATH = re.compile(
    rf"\$\${_MATH_BODY}\$\$|(?<!\\)\$(?![ \t\r\n]){_INLINE_MATH_BODY}(?<![ \t\r\n\\])\$(?!\d)"
    rf"|\\\({_MATH_BODY}\\\)|\\\[{_MATH_BODY}\\\]"
    rf"|\\begin\{{(?P<env>{_MATH_ENV})\}}{_MATH_BODY}\\end\{{(?P=env)\}}",
    re.DOTALL,
)
"""A math region; it never spans a blank line, so a lone ``$`` (``Answer: $LETTER``) pairs with nothing."""
_MATH_TEXT = r"\\(?:text|textrm|textbf|textit|mathrm|mathbf|mbox|operatorname)\s*\{[^{}]*\}"
MATH_WORD = re.compile(rf"{_MATH_TEXT}|\\(?:[A-Za-z]+|.)|[A-Za-z]")
"""Inside math, preserve LaTeX commands and text arguments and mark each bare ASCII letter separately."""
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
    diagrams: set[int]
    """Indices of questions that lost an Asymptote diagram."""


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
        # Environments may also be nested inside delimited math, as in $\begin{pmatrix}...\end{pmatrix}$.
        body = _ENV_TAG.sub(" ", match[0])
        return MATH_WORD.sub(lambda word: word[0] if word[0][0] == "\\" else f" {NAME_MARK}{word[0]} ", body)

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
    text = ASY.sub(" ", text)
    folded = LATEX_LAYOUT.sub(" ", unicodedata.normalize("NFKC", _mark_math_names(text)).casefold())
    tokens = [SYNONYMS.get(token, token) for token in TOKEN.findall(folded)]
    named = [(token, _name(token)) for token in tokens]
    hashes = []
    for start in range(len(named) - SHINGLE_TOKENS + 1):
        span = named[start : start + SHINGLE_TOKENS]
        # Numbering a list of bare letters leaves only its repetition pattern, so palindrome puzzles
        # can match unrelated answer options. Math names carry NAME_MARK and still fold.
        if all(token == name for token, name in span):
            hashes.append(hash(tuple(token for token, _ in span)))
            continue
        numbers: dict[str, str] = {}
        window = tuple(
            token if name is None else numbers.setdefault(name, f"#{len(numbers) + 1}") for token, name in span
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
    diagrams: set[int] = set()
    for index, question in enumerate(questions):
        by_eval.setdefault(question.eval, []).append(index)
        keys.append((question.eval, question.item_id))
        values.append(shingles(question.text))
        if ASY.search(question.text):
            diagrams.add(index)
    return QuestionShingles(keys, values, by_eval, diagrams)


def posed_pairs(questions: QuestionShingles, texts: Sequence[str]) -> list[Pair]:
    """Every (text, question) pair of one source where the text poses the question (see the module docstring)."""
    if not texts:
        return []
    # Compare each distinct text once so repeated prompts (e.g. shared across different graders) do not inflate
    # template counts or discount shingle weights.
    indices_by_text: dict[str, list[int]] = {}
    for index, text in enumerate(texts):
        indices_by_text.setdefault(text, []).append(index)
    unique_texts = list(indices_by_text)
    text_shingles = [shingles(text) for text in unique_texts]
    template = _common(text_shingles, max(TEMPLATE_COUNT, TEMPLATE_SHARE * len(unique_texts)))
    text_shingles = [_without(value, template) for value in text_shingles]
    question_values = [_without(value, template) for value in questions.shingles]
    for members in questions.by_eval.values():
        prompt = _common([question_values[index] for index in members], TEMPLATE_COUNT)
        for index in members:
            question_values[index] = _without(question_values[index], prompt)
    text_sizes = np.array([len(value) for value in text_shingles], dtype=np.int64)
    # Every text shingle with its text, sorted by hash, so that each question finds its holders by search.
    hashes = np.concatenate(text_shingles)
    owners = np.repeat(np.arange(len(unique_texts)), text_sizes)
    order = np.argsort(hashes, kind="stable")
    hashes, owners = hashes[order], owners[order]
    # Each shingle weighs one over the number of texts that hold it.
    _, holder_counts = np.unique(hashes, return_counts=True)
    weights = np.repeat(1.0 / holder_counts, holder_counts)
    text_weights = np.bincount(owners, weights=weights, minlength=len(unique_texts))
    pairs = []
    for question_index, value in enumerate(question_values):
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
        eval_name, item_id = questions.keys[question_index]
        for slot in np.flatnonzero(posed):
            text = unique_texts[candidates[slot]]
            # Removing the drawing can leave just a common stem such as "the number of square units in the area".
            if shared[slot] < MIN_SHINGLES and (question_index in questions.diagrams or ASY.search(text)):
                continue
            pairs.extend(Pair(index, eval_name, item_id, float(overlap[slot])) for index in indices_by_text[text])
    return pairs


def item_questions(items_dir: str) -> Iterator[Question]:
    """Each active item's question, choices and passage, clipped together at ``MAX_QUESTION_CHARS``."""
    paths = sorted((StoragePath(items_dir) / "*.parquet").glob(), key=str)
    if not paths:
        raise ValueError(f"Eval item table {items_dir} has no parquet shards")
    for path in paths:
        with path.open("rb") as stream:
            table = pq.read_table(stream, columns=["id", "eval", "question", "choices", "passage", "reason"])
        for item_id, eval_name, question, choices, passage, reason in zip(
            *(table[name].to_pylist() for name in table.column_names), strict=True
        ):
            if reason:
                continue
            parts = [question or "", *(choices or ())]
            if passage:
                parts.append(passage)
            yield Question(eval_name, item_id, "\n".join(parts)[:MAX_QUESTION_CHARS])
