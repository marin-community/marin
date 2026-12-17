# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval contamination of a prepared candidate: the Datakit catalog's decontamination steps
(:mod:`marin.datakit.decon`) over the decoded documents of its train cache, reported by verdict group."""

import dataclasses
from collections.abc import Callable, Iterable, Iterator, Mapping

import numpy as np
import pyarrow as pa
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer
from marin.datakit.decon import DeconAttributes, DeconKeys
from marin.datakit.decon_keys import text_stream
from marin.datakit.decon_tables import parquet_files, read_table, write_table
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import read_artifact
from marin.execution.step_runner import StepRunner, step_is_built
from marin.execution.step_spec import StepSpec
from rigging.filesystem.storage_path import prefix_join

from experiments.data_belay.judge import EXCLUDED_TASKS
from experiments.datakit.decontam.config import (
    CUTOFF,
    GPU_SCORE_WORKERS,
    require_decon_models,
)
from experiments.datakit.decontam.items import prepared_items_step
from experiments.datakit.reference_pipeline import (
    DEFAULT_SCALE,
    MarkStepNames,
    catalog_keys_step,
    catalog_mark_steps,
    require_prebuilt_inputs,
    select_sources,
)
from experiments.datasets.eval_policy_answer_bpb import TASKS, TASKS_BY_NAME, AnswerTask, TaskGroup, sampled_rows
from experiments.datasets.paloma import _PALOMA_SUBSETS
from experiments.datasets.uncheatable import UNCHEATABLE_SUBSETS

# The eval sets behind each verdict group's metrics.
VERDICT_SETS: dict[str, tuple[str, ...]] = {
    "paloma": tuple(_PALOMA_SUBSETS),
    "uncheatable": tuple(UNCHEATABLE_SUBSETS),
    **{
        str(group): tuple(task.name for task in TASKS if task.group is group and task.name not in EXCLUDED_TASKS)
        for group in TaskGroup
    },
}
# The item-table evals that hold each verdict set's records; an item eval belongs to a set when its name is one of
# these or starts with one and an underscore (an lm-eval group's leaves). Sets missing here are not in the item table:
# Paloma, TriviaQA, TruthfulQA, WinoGrande, MBPP+ and CRUXEval (the table holds only 10 Micro210 records of some).
ITEM_EVALS: dict[str, tuple[str, ...]] = {
    "mmlu_pro": ("mmlu_pro", "leaderboard_mmlu_pro"),
    "piqa": ("piqa",),
    "gsm8k": ("gsm8k",),
    # MATH-500 is drawn from the MATH test set.
    "math500": ("hendrycks_math", "minerva_math"),
    "humaneval_plus": ("humaneval",),
    **{subset: (f"uncheatable-{subset}",) for subset in UNCHEATABLE_SUBSETS},
}
# lm-eval renders an item's question with a short label before it and after it ("Question: ... Answer:").
ITEM_PREFIXES = ("", "q", "question", "problem")
ITEM_SUFFIXES = ("", "a", "answer")
OPTION_LETTERS = "abcdefghijklmnopqrstuvwxyz"
DOCUMENTS_PER_SHARD = 20_000
DECON_DIR = "decon"


@dataclasses.dataclass(frozen=True)
class GroupContamination:
    group: str
    covered: tuple[str, ...]
    uncovered: tuple[str, ...]
    marked_documents: int | None
    """Documents that match a scored item of a covered set; ``None`` when the group has no covered set."""
    marked_fraction: float | None


@dataclasses.dataclass(frozen=True)
class ContaminationReport:
    documents: int
    marked_documents: int
    """Documents that match any item of the table, in the verdict's sets or not."""
    cutoff: float
    marks_dir: str
    groups: tuple[GroupContamination, ...]


@dataclasses.dataclass(frozen=True)
class Item:
    """The item-table columns that place an item in a verdict set."""

    id: str
    eval: str
    question: str
    choices: tuple[str, ...]


def verdict_set(item_eval: str) -> str | None:
    """The verdict set whose records the item-table eval ``item_eval`` holds."""
    for name, families in ITEM_EVALS.items():
        if any(item_eval == family or item_eval.startswith(f"{family}_") for family in families):
            return name
    return None


def _cores(question: str) -> set[str]:
    """The text streams of ``question`` without each of lm-eval's labels around it."""
    stream = text_stream(question)
    return {
        stream[len(prefix) : len(stream) - len(suffix)]
        for prefix in ITEM_PREFIXES
        for suffix in ITEM_SUFFIXES
        if stream.startswith(prefix) and stream.endswith(suffix) and len(stream) >= len(prefix) + len(suffix)
    }


def _options(options: Iterable[str]) -> tuple[str, ...]:
    return tuple(text_stream(option) for option in options)


def _scored_mmlu_pro(items: list[Item], rows: list[dict]) -> dict[str, str]:
    """MMLU-Pro items of the scored questions, mapped to their questions' streams. A leaderboard item renders the
    question and its lettered options; an lm-eval leaf item renders the question and keeps the options as choices."""
    question_of: dict[str, str] = {}
    questions_of: dict[tuple[str, ...], set[str]] = {}
    for row in rows:
        question, options = text_stream(row["question"]), _options(row["options"])
        question_of[question + "".join(OPTION_LETTERS[i] + o for i, o in enumerate(options))] = question
        questions_of.setdefault(options, set()).add(question)
    scored = {}
    for item in items:
        for core in _cores(item.question):
            if core in question_of:
                scored[item.id] = question_of[core]
            for question in questions_of.get(item.choices, ()):
                if core.startswith(question):
                    scored[item.id] = question
    return scored


def _scored_math500(items: list[Item], rows: list[dict]) -> dict[str, str]:
    problems = {text_stream(row["problem"]) for row in rows}
    return {item.id: core for item in items for core in _cores(item.question) & problems}


# The answer tasks whose scored rows are a subset of their item evals' records, with the function that maps the items
# of the scored rows to the rows' question streams: Data Belay samples 2,000 MMLU-Pro questions, and MATH-500 is 500
# of MATH's 5,000. Data Belay scores the other covered sets whole: PIQA, GSM8K and HumanEval+ are under the sample cap
# and lm-eval holds the same records, and the Uncheatable dumps are read at the item table's commit.
SAMPLED_SETS: dict[str, Callable[[list[Item], list[dict]], dict[str, str]]] = {
    "mmlu_pro": _scored_mmlu_pro,
    "math500": _scored_math500,
}
_ROW_QUESTION = {"mmlu_pro": "question", "math500": "problem"}


def scored_items(items: Iterable[Item], scored_rows: Mapping[str, list[dict]]) -> dict[str, str]:
    """The verdict set of each item whose record Data Belay scores, by item id.

    ``scored_rows`` holds the rows Data Belay scores of each set in ``SAMPLED_SETS``. Raises when an eval family of
    ``ITEM_EVALS`` matches no item, or a scored row of a sampled set matches no item: the item table has changed, and
    those records would read as clean.
    """
    by_set: dict[str, list[Item]] = {}
    for item in items:
        name = verdict_set(item.eval)
        if name is not None:
            by_set.setdefault(name, []).append(item)
    evals = {item.eval for set_items in by_set.values() for item in set_items}
    absent = sorted(
        family
        for families in ITEM_EVALS.values()
        for family in families
        if not any(name == family or name.startswith(f"{family}_") for name in evals)
    )
    if absent:
        raise ValueError(f"the item table holds no eval of {absent}; update ITEM_EVALS")
    scored = {}
    for name, set_items in by_set.items():
        if name not in SAMPLED_SETS:
            scored.update(dict.fromkeys((item.id for item in set_items), name))
            continue
        question_of = SAMPLED_SETS[name](set_items, scored_rows[name])
        questions = {text_stream(row[_ROW_QUESTION[name]]) for row in scored_rows[name]}
        unmatched = questions - set(question_of.values())
        if unmatched:
            raise ValueError(f"{len(unmatched)} scored {name} questions match no item, e.g. {sorted(unmatched)[0][:80]}")
        scored.update(dict.fromkeys(question_of, name))
    return scored


def report_marks(
    matched_items: Iterable[list[str]], scored: Mapping[str, str], documents: int, marks_dir: str
) -> ContaminationReport:
    """Count the documents whose matched items (one list per document) include a scored item of each verdict group.

    ``scored`` maps the scored items to their verdict sets (:func:`scored_items`); a match on any other item counts
    only in the overall total.
    """
    group_of = {name: group for group, names in VERDICT_SETS.items() for name in names}
    marked = 0
    by_group = dict.fromkeys(VERDICT_SETS, 0)
    for items in matched_items:
        if not items:
            continue
        marked += 1
        for group in {group_of[scored[item]] for item in items if item in scored}:
            by_group[group] += 1
    groups = []
    for group, names in VERDICT_SETS.items():
        covered = tuple(name for name in names if name in ITEM_EVALS)
        count = by_group[group] if covered else None
        groups.append(
            GroupContamination(
                group,
                covered,
                tuple(name for name in names if name not in ITEM_EVALS),
                count,
                count / documents if count is not None and documents else None,
            )
        )
    return ContaminationReport(documents, marked, CUTOFF, marks_dir, tuple(groups))


def _documents(train_cache: str, tokenizer: str) -> Iterator[list[str]]:
    """The train cache's documents, decoded, ``DOCUMENTS_PER_SHARD`` at a time."""
    decoder = load_tokenizer(tokenizer)
    cache = TreeCache.load(train_cache, {"input_ids": np.zeros((0,), dtype=np.int32)})
    for first in range(0, len(cache), DOCUMENTS_PER_SHARD):
        rows = cache.get_batch_sync(slice(first, min(first + DOCUMENTS_PER_SHARD, len(cache))))
        yield [decoder.decode(row["input_ids"].tolist(), skip_special_tokens=True) for row in rows]


def write_documents(train_cache: str, tokenizer: str, output_path: str) -> NormalizedData:
    """Decode the train cache into Parquet shards of ``id`` (the cache index) and ``text``."""
    main = prefix_join(output_path, "outputs/main")
    documents = 0
    for shard, texts in enumerate(_documents(train_cache, tokenizer)):
        ids = [str(documents + offset) for offset in range(len(texts))]
        write_table(pa.table({"id": ids, "text": texts}), prefix_join(main, f"part-{shard:05d}.parquet"))
        documents += len(texts)
    return NormalizedData(
        main_output_dir=main, dup_output_dir=prefix_join(output_path, "outputs/dup"), counters={"documents": documents}
    )


def marked_items(attributes: DeconAttributes, documents: int) -> list[list[str]]:
    """Each document's matched items, read from complete marks: one file per partition and one row per document."""
    paths = parquet_files(attributes.main_output_dir)
    if len(paths) != attributes.num_partitions:
        raise ValueError(
            f"{attributes.main_output_dir} holds {len(paths)} mark files for {attributes.num_partitions} partitions; "
            "delete the marks directory to rebuild it"
        )
    matched = [
        hits for path in paths for hits in read_table(path, ["matched_items"]).column("matched_items").to_pylist()
    ]
    if len(matched) != documents:
        raise ValueError(f"{attributes.main_output_dir} marks {len(matched)} rows for {documents} documents")
    return matched


def scan_cache(cache_path: str, train_cache: str, tokenizer: str, documents: int) -> ContaminationReport:
    """Mark the documents of ``train_cache`` against the catalog's eval keys and report them by verdict group.

    The steps write under ``<cache_path>/decon`` and resume from what they already wrote.
    """
    worker, max_workers = DEFAULT_SCALE.pool.worker, DEFAULT_SCALE.pool.n_workers
    items = prepared_items_step()
    keys = catalog_keys_step(items, select_sources(None), worker_resources=worker, max_workers=max_workers)
    require_prebuilt_inputs([items])
    if not step_is_built(keys):
        raise RuntimeError(f"the catalog's eval keys are not built at {keys.output_path}")
    require_decon_models()
    decon_root = prefix_join(cache_path, DECON_DIR)
    docs = StepSpec(
        name="data_belay/decon-documents",
        fn=lambda output_path: write_documents(train_cache, tokenizer, output_path),
        override_output_path=prefix_join(decon_root, "documents"),
    )
    steps = catalog_mark_steps(
        docs,
        keys,
        MarkStepNames(scan="scan", score="score", marks="marks"),
        worker_resources=worker,
        max_workers=max_workers,
        score_workers=GPU_SCORE_WORKERS,
        output_prefix=decon_root,
    )
    StepRunner().run([steps.marks], max_concurrent=1)

    decoded = read_artifact(docs.output_path, NormalizedData).counters["documents"]
    if decoded != documents:
        raise ValueError(f"decoded {decoded} documents from {train_cache}; its stats record {documents}")
    attributes = read_artifact(steps.marks.output_path, DeconAttributes)
    items_dir = read_artifact(keys.output_path, DeconKeys).items_dir
    items = (
        Item(row["id"], row["eval"], row["question"], _options(row["choices"] or []))
        for path in parquet_files(items_dir)
        for row in read_table(path, ["id", "eval", "question", "choices"]).to_pylist()
    )
    scored_rows = {name: _task_rows(TASKS_BY_NAME[name]) for name in SAMPLED_SETS}
    return report_marks(
        marked_items(attributes, documents), scored_items(items, scored_rows), documents, attributes.main_output_dir
    )


def _task_rows(task: AnswerTask) -> list[dict]:
    return sampled_rows(task.repo, task.config, task.split, task.revision)
