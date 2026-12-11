# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Remove training tasks that pose an evaluation question from a selection, however each importer words it.

The evaluation side is the Data Kit eval item table (``experiments.datakit.decontam.items``), pinned by
``ITEMS_VERSION``, plus the recipe's heldout and exclusion panels and its decontamination ``targets``, such as
the converted corpora of an eval policy. Each evaluation question and each training task is reduced to the
shingles of its tokens after NFKC normalization, casefolding, dropping LaTeX layout commands and delimiters,
and folding LaTeX synonyms, so a restatement with other LaTeX or spacing keeps its shingles.

Template text does not count. A shingle that more than ``TEMPLATE_COUNT`` questions of one eval hold (that eval's
prompt) is dropped from that eval's questions. A shingle that more than ``TEMPLATE_COUNT`` tasks, and more than
``TEMPLATE_SHARE`` of the tasks, of one training source hold (a puzzle generator's instructions) is dropped from
both sides. A training task poses a question when the two share at least ``MIN_OVERLAP`` of the smaller remaining
shingle set, and both keep at least ``MIN_SHINGLES``. Dividing by the smaller set keeps the score high when
either side adds text: answer options on the eval side, an answer-format sentence on the training side.

The step writes ``flagged.parquet`` (source, task ID, task digest, overlap, and the evals and item IDs it matched) and
``summary.json``; selection drops the flagged digests before sampling. Only the task-set lock command imports
this module, so RL launch code that imports :mod:`selection` does not load the Data Kit eval code.
"""

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from marin.datakit.decon import ITEMS_SUBDIR
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, TextMessage
from zephyr.writers import write_parquet_file

from experiments.datakit.decontam.items import ITEMS_RELATIVE, ITEMS_VERSION
from experiments.post_training.task_curation.selection import (
    FLAGGED_FILENAME,
    SUMMARY_FILENAME,
    HeldoutSource,
    PanelFormat,
    ReleasedSource,
    SelectionInput,
    SelectionRecipe,
    _admitted_records,
    _grader_environments,
    _panel_source_tasks,
    _pinned_inputs,
    _release_tasks,
    selection_inputs,
    task_selection_step,
)

DECONTAMINATION_PREFIX = "rl-data/decontamination"
# Build date of the item table at ``ITEMS_VERSION``; the adopted step's name carries the table's identity.
ITEMS_BUILT = "2026.11.24"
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
FLAGGED_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("task_id", pa.string(), nullable=False),
        pa.field("task_digest", pa.string(), nullable=False),
        pa.field("overlap", pa.float64(), nullable=False),
        pa.field("evals", pa.list_(pa.string()), nullable=False),
        pa.field("item_ids", pa.list_(pa.string()), nullable=False),
    ]
)


@dataclass(frozen=True)
class Question:
    """One evaluation question: the eval whose template text is dropped from it, its ID and its text."""

    eval: str
    item_id: str
    text: str


@dataclass(frozen=True)
class TrainingText:
    """One training task as decontamination sees it: the digest selection compares and its prompt text."""

    task_id: str
    task_digest: str
    text: str


@dataclass(frozen=True)
class Flag:
    source_id: str
    task: TrainingText
    overlap: float
    questions: tuple[tuple[str, str], ...]
    """``(eval, item ID)`` of every question the task poses."""


def task_text(task: TaskSpec) -> str:
    """The text of every user message of *task*."""
    return "\n".join(
        event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"
    )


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


def flag_tasks(questions: Iterable[Question], sources: Mapping[str, Iterable[TrainingText]]) -> list[Flag]:
    """Flag the training tasks that pose an evaluation question (see the module docstring).

    Args:
        questions: Every evaluation question.
        sources: Training tasks per selection source.
    """
    question_keys, question_shingles = [], []
    by_eval: dict[str, list[int]] = {}
    for question in questions:
        by_eval.setdefault(question.eval, []).append(len(question_keys))
        question_keys.append((question.eval, question.item_id))
        question_shingles.append(shingles(question.text))
    tasks = [(source_id, task) for source_id, rows in sources.items() for task in rows]
    task_shingles = [shingles(task.text) for _, task in tasks]
    by_source: dict[str, list[np.ndarray]] = {}
    for (source_id, _), value in zip(tasks, task_shingles, strict=True):
        by_source.setdefault(source_id, []).append(value)
    generated = [
        _common(group, max(TEMPLATE_COUNT, TEMPLATE_SHARE * len(group))) for group in by_source.values() if group
    ]
    template = np.unique(np.concatenate([np.empty(0, dtype=np.int64), *generated]))
    question_shingles = [_without(value, template) for value in question_shingles]
    task_shingles = [_without(value, template) for value in task_shingles]
    for members in by_eval.values():
        prompt = _common([question_shingles[index] for index in members], TEMPLATE_COUNT)
        for index in members:
            question_shingles[index] = _without(question_shingles[index], prompt)
    task_sizes = np.array([len(value) for value in task_shingles], dtype=np.int64)
    if not tasks:
        return []
    # Every task shingle with its task, sorted by hash, so that each question finds its holders by search.
    hashes = np.concatenate(task_shingles)
    owners = np.repeat(np.arange(len(tasks)), task_sizes)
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
        overlap = shared / np.minimum(task_sizes[candidates], len(value))
        posed = (task_sizes[candidates] >= MIN_SHINGLES) & (overlap >= MIN_OVERLAP)
        for index, score in zip(candidates[posed], overlap[posed], strict=True):
            matches.setdefault(int(index), []).append((float(score), question))
    flags = []
    for index in sorted(matches):
        source_id, task = tasks[index]
        found = sorted(matches[index], reverse=True)
        flags.append(Flag(source_id, task, found[0][0], tuple(sorted({question for _, question in found}))))
    return flags


def item_questions(items_dir: str) -> Iterator[Question]:
    """The question and choices of every item of the Data Kit eval item table under *items_dir*."""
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


def write_flags(flags: list[Flag], sources: Mapping[str, int], panel_questions: int, output_path: str) -> dict:
    """Write ``flagged.parquet`` and ``summary.json`` under *output_path*; return the summary."""
    rows = (
        {
            "source_id": flag.source_id,
            "task_id": flag.task.task_id,
            "task_digest": flag.task.task_digest,
            "overlap": flag.overlap,
            "evals": sorted({eval_name for eval_name, _ in flag.questions}),
            "item_ids": [item_id for _, item_id in flag.questions],
        }
        for flag in flags
    )
    write_parquet_file(rows, prefix_join(output_path, FLAGGED_FILENAME), schema=FLAGGED_SCHEMA)
    evals = Counter(eval_name for flag in flags for eval_name in {eval_name for eval_name, _ in flag.questions})
    summary = {
        "eval_items": ITEMS_VERSION,
        "rule": {
            "shingle_tokens": SHINGLE_TOKENS,
            "min_shingles": MIN_SHINGLES,
            "min_overlap": MIN_OVERLAP,
            "template_count": TEMPLATE_COUNT,
            "template_share": TEMPLATE_SHARE,
        },
        "panel_questions": panel_questions,
        "sources": {
            source_id: {"tasks": count, "flagged": sum(flag.source_id == source_id for flag in flags)}
            for source_id, count in sorted(sources.items())
        },
        "flagged_by_eval": dict(sorted(evals.items())),
    }
    StoragePath(prefix_join(output_path, SUMMARY_FILENAME)).write_text(json.dumps(summary, indent=2))
    return summary


@dataclass(frozen=True)
class DecontaminationConfig:
    sources: tuple[SelectionInput, ...]
    released: tuple[ReleasedSource, ...]
    panels: tuple[tuple[str, HeldoutSource], ...]
    items: str
    output_path: str


def _training_texts(source: SelectionInput, releases: Mapping[str, ReleasedSource]) -> Iterator[TrainingText]:
    release = releases.get(source.source_id)
    rows = _release_tasks(release) if release is not None else _admitted_records(source)
    for task, task_json in rows:
        yield TrainingText(task.id, canonical_sha256(json.loads(task_json)), task_text(task))


def decontaminate(config: DecontaminationConfig) -> None:
    """Flag the selection's training tasks that pose a question of the item table or of its panels."""
    environments = _grader_environments(config.sources)
    panel = [
        Question(label, f"{label}:{task.id}", task_text(task))
        for label, source in config.panels
        for task in _panel_source_tasks(source, environments)
    ]
    releases = {source.uri: source for source in config.released}
    inputs = (*config.sources, *(SelectionInput(uri, source.family, uri) for uri, source in releases.items()))
    training = {source.source_id: list(_training_texts(source, releases)) for source in inputs}
    questions = (*item_questions(prefix_join(config.items, ITEMS_SUBDIR)), *panel)
    flags = flag_tasks(questions, training)
    write_flags(flags, {source_id: len(rows) for source_id, rows in training.items()}, len(panel), config.output_path)


def eval_items_step() -> ArtifactStep[Artifact]:
    """The Data Kit eval item table of the current storage prefix, which every region holds a copy of."""
    return ArtifactStep.adopt(ITEMS_RELATIVE, ITEMS_BUILT, prefix_join(marin_prefix(), ITEMS_RELATIVE), read_only=True)


def decontamination_step(curated: dict[str, ArtifactStep], recipe: SelectionRecipe) -> ArtifactStep[Artifact]:
    """Flag the recipe's training tasks against the eval item table, its panels and its extra targets."""
    if recipe.decontamination is None:
        raise ValueError(f"Selection recipe {recipe.name} does not declare decontamination")
    if recipe.decontamination.eval_items != ITEMS_VERSION:
        raise ValueError(
            f"Decontamination recipe pins eval items {recipe.decontamination.eval_items}, "
            f"but the code reads {ITEMS_VERSION}"
        )
    recipe, inputs = selection_inputs(curated, recipe)
    assert recipe.decontamination is not None
    labelled = (
        ("heldout", recipe.heldout),
        ("exclusion", recipe.exclusions),
        ("target", recipe.decontamination.targets),
    )
    panels = tuple(
        (f"{kind}-{index}", source, step)
        for kind, sources in labelled
        for index, (source, step) in enumerate(
            zip(sources, _pinned_inputs(f"{recipe.name}-decontamination-{kind}", sources), strict=True)
        )
        # Digest exclusions list training tasks, not evaluation text.
        if source.format != PanelFormat.TASK_DIGEST
    )
    items = eval_items_step()

    def build_config(ctx: StepContext) -> DecontaminationConfig:
        return DecontaminationConfig(
            tuple(
                SelectionInput(source_id, recipe.sources[source_id], ctx.artifact_path(step))
                for source_id, step in inputs.items()
            ),
            recipe.released,
            tuple((label, source.model_copy(update={"uri": ctx.artifact_path(step)})) for label, source, step in panels),
            ctx.artifact_path(items),
            ctx.output_path,
        )

    return ArtifactStep(
        name=f"{DECONTAMINATION_PREFIX}/{recipe.name}",
        version=recipe.version,
        artifact_type=Artifact,
        deps=(*inputs.values(), *(step for *_, step in panels), items),
        run=decontaminate,
        build_config=build_config,
    )


def selection_step(curated: dict[str, ArtifactStep], recipe: SelectionRecipe) -> ArtifactStep[Artifact]:
    """Bind a training selection, decontaminated first when its recipe declares it."""
    if recipe.decontamination is None:
        return task_selection_step(curated, recipe)
    return task_selection_step(curated, recipe, decontamination_step(curated, recipe))
