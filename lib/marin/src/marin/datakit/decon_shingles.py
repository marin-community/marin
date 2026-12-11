# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decontaminate post-training text against eval questions by shingle containment, however each source words them.

Each eval question and each training text is reduced to the shingles of its tokens after NFKC normalization,
casefolding, dropping LaTeX layout commands and delimiters, and folding LaTeX synonyms, so a restatement with other
LaTeX or spacing keeps its shingles.

Template text does not count. A shingle that more than ``TEMPLATE_COUNT`` questions of one eval hold (that eval's
prompt) is dropped from that eval's questions. A shingle that more than ``TEMPLATE_COUNT`` texts, and more than
``TEMPLATE_SHARE`` of the texts, of one training source hold (a puzzle generator's instructions, a shared system
prompt) is dropped from both sides. A training text poses a question when the two share at least ``MIN_OVERLAP`` of
the smaller remaining shingle set, and both keep at least ``MIN_SHINGLES``. Dividing by the smaller set keeps the score
high when either side adds text: answer options on the eval side, an answer-format sentence on the training side.

Every training text is compared with every question in memory, so the matcher suits post-training sources (SFT
conversations, RL tasks), not pretraining corpora; those use the rarest-key scan of :mod:`marin.datakit.decon`.

:func:`shingle_mark_step` marks one normalized source with the attributes contract of :mod:`marin.datakit.decon`
(``id``, ``partition_id``, ``contaminated``, ``max_score``, ``matched_items``), where ``max_score`` is the record's
highest overlap and ``matched_items`` the eval items it poses.
"""

import os
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.input_file import InputFileSpec
from zephyr.readers import load_file
from zephyr.writers import write_parquet_file

from marin.datakit.decon import (
    ATTRIBUTE_SCHEMA,
    DECON_ATTRIBUTES_VERSION,
    FLAGGED_SCHEMA,
    ITEMS_SUBDIR,
    DeconAttributes,
    _shards,
)
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import read_artifact
from marin.execution.step_spec import StepSpec

# Bump when the shingles, the template rule or the overlap rule change; every shingle mark re-runs.
SHINGLE_RULE_VERSION = 1
SHINGLE_TOKENS = 8
MIN_SHINGLES = 8
MIN_OVERLAP = 0.5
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


@dataclass(frozen=True)
class Question:
    """One eval question: the eval whose template text is dropped from it, its item ID and its text."""

    eval: str
    item_id: str
    text: str


class Text(Protocol):
    """A training record as the matcher sees it."""

    @property
    def text(self) -> str: ...


@dataclass(frozen=True)
class TextRecord:
    """A normalized record: its ID and its text."""

    id: str
    text: str


@dataclass(frozen=True)
class Flag[T: Text]:
    """A training record that poses at least one eval question."""

    source: str
    record: T
    overlap: float
    """The highest overlap of the record with a question it poses."""
    questions: tuple[tuple[str, str], ...]
    """``(eval, item ID)`` of every question the record poses, sorted."""


def shingles(text: str) -> np.ndarray:
    """The sorted, distinct hashes of the normalized token shingles of *text*."""
    folded = LATEX_LAYOUT.sub(" ", unicodedata.normalize("NFKC", text).casefold())
    tokens = [SYNONYMS.get(token, token) for token in TOKEN.findall(folded)]
    hashes = (hash(shingle) for shingle in zip(*(tokens[index:] for index in range(SHINGLE_TOKENS)), strict=False))
    return np.unique(np.fromiter(hashes, dtype=np.int64))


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


def flag_records[T: Text](questions: Iterable[Question], sources: Mapping[str, Sequence[T]]) -> list[Flag[T]]:
    """Flag the training records that pose an eval question (see the module docstring).

    Args:
        questions: Every eval question.
        sources: Training records per source; generator templates are found within each source.

    Returns:
        One flag per posing record, in the order of *sources* and their records.
    """
    question_keys, question_shingles = [], []
    by_eval: dict[str, list[int]] = {}
    for question in questions:
        by_eval.setdefault(question.eval, []).append(len(question_keys))
        question_keys.append((question.eval, question.item_id))
        question_shingles.append(shingles(question.text))
    records = [(source, record) for source, rows in sources.items() for record in rows]
    record_shingles = [shingles(record.text) for _, record in records]
    by_source: dict[str, list[np.ndarray]] = {}
    for (source, _), value in zip(records, record_shingles, strict=True):
        by_source.setdefault(source, []).append(value)
    generated = [
        _common(group, max(TEMPLATE_COUNT, TEMPLATE_SHARE * len(group))) for group in by_source.values() if group
    ]
    template = np.unique(np.concatenate([np.empty(0, dtype=np.int64), *generated]))
    question_shingles = [_without(value, template) for value in question_shingles]
    record_shingles = [_without(value, template) for value in record_shingles]
    for members in by_eval.values():
        prompt = _common([question_shingles[index] for index in members], TEMPLATE_COUNT)
        for index in members:
            question_shingles[index] = _without(question_shingles[index], prompt)
    record_sizes = np.array([len(value) for value in record_shingles], dtype=np.int64)
    if not records:
        return []
    # Every record shingle with its record, sorted by hash, so that each question finds its holders by search.
    hashes = np.concatenate(record_shingles)
    owners = np.repeat(np.arange(len(records)), record_sizes)
    order = np.argsort(hashes, kind="stable")
    hashes, owners = hashes[order], owners[order]
    matches: dict[int, list[tuple[float, tuple[str, str]]]] = {}
    for question, value in zip(question_keys, question_shingles, strict=True):
        if len(value) < MIN_SHINGLES:
            continue
        starts, ends = np.searchsorted(hashes, value, "left"), np.searchsorted(hashes, value, "right")
        held = ends > starts
        if not held.any():
            continue
        holders = np.concatenate([owners[start:end] for start, end in zip(starts[held], ends[held], strict=True)])
        candidates, shared = np.unique(holders, return_counts=True)
        overlap = shared / np.minimum(record_sizes[candidates], len(value))
        posed = (record_sizes[candidates] >= MIN_SHINGLES) & (overlap >= MIN_OVERLAP)
        for index, score in zip(candidates[posed], overlap[posed], strict=True):
            matches.setdefault(int(index), []).append((float(score), question))
    flags = []
    for index in sorted(matches):
        source, record = records[index]
        found = sorted(matches[index], reverse=True)
        flags.append(Flag(source, record, found[0][0], tuple(sorted({question for _, question in found}))))
    return flags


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


def _attribute_rows(records: list[TextRecord], partition: int, flags: Mapping[str, Flag[TextRecord]]) -> Iterator[dict]:
    for record in records:
        flag = flags.get(record.id)
        yield {
            "id": record.id,
            "partition_id": partition,
            "contaminated": flag is not None,
            "max_score": flag.overlap if flag else 0.0,
            "matched_items": [item_id for _, item_id in flag.questions] if flag else [],
        }


def mark_shingles(*, normalized: NormalizedData, items_dir: str, output_path: str) -> DeconAttributes:
    """Mark every record of *normalized* that poses a question of the item table under *items_dir*.

    Writes one attribute file per input shard with the shard's name, in input order, and the flagged records of
    each shard that has one (see the module docstring).
    """
    files = _shards(normalized)
    shards = [
        [TextRecord(str(row["id"]), row["text"]) for row in load_file(InputFileSpec(path=path, columns=["id", "text"]))]
        for path in files
    ]
    population = [record for records in shards for record in records]
    if len({record.id for record in population}) != len(population):
        raise ValueError(f"the records under {normalized.main_output_dir} must have distinct IDs")
    flags = {flag.record.id: flag for flag in flag_records(item_questions(items_dir), {"source": population})}
    for partition, (path, records) in enumerate(zip(files, shards, strict=True)):
        name = os.path.basename(path)
        write_parquet_file(
            _attribute_rows(records, partition, flags),
            output_path=prefix_join(output_path, f"outputs/main/{name}"),
            schema=ATTRIBUTE_SCHEMA,
        )
        flagged = [flags[record.id] for record in records if record.id in flags]
        if flagged:
            write_parquet_file(
                (
                    {
                        "id": flag.record.id,
                        "text": flag.record.text,
                        "max_score": flag.overlap,
                        "matched_items": [item_id for _, item_id in flag.questions],
                        "matched_evals": sorted({eval_name for eval_name, _ in flag.questions}),
                    }
                    for flag in flagged
                ),
                output_path=prefix_join(output_path, f"outputs/flagged_sample/{name}"),
                schema=FLAGGED_SCHEMA,
            )
    return DeconAttributes(
        main_output_dir=prefix_join(output_path, "outputs/main"),
        flagged_output_dir=prefix_join(output_path, "outputs/flagged_sample"),
        num_partitions=len(files),
        counters={"decon/contaminated": len(flags), "decon/clean": len(population) - len(flags)},
    )


def shingle_mark_step(
    *, name: str, normalized: StepSpec, items: StepSpec, output_path_prefix: str | None = None
) -> StepSpec:
    """A StepSpec for :func:`mark_shingles` over the output of *normalized*, against the item table of *items* (a
    step whose output holds ``items/*.parquet``)."""
    return StepSpec(
        name=name,
        fn=lambda output_path: mark_shingles(
            normalized=read_artifact(normalized.output_path, NormalizedData),
            items_dir=prefix_join(items.output_path, ITEMS_SUBDIR),
            output_path=output_path,
        ),
        deps=[normalized, items],
        hash_attrs={"shingle_rule_version": SHINGLE_RULE_VERSION, "attribute_schema_version": DECON_ATTRIBUTES_VERSION},
        output_path_prefix=output_path_prefix,
    )
