# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval contamination of a prepared candidate: the Datakit catalog's decontamination steps
(:mod:`marin.datakit.decon`) over the decoded documents of its train cache, reported by verdict group."""

import dataclasses
import json
from collections.abc import Iterable, Iterator, Mapping
from functools import cache
from os.path import basename
from string import ascii_uppercase

import numpy as np
from levanter.store.cache import TreeCache
from levanter.tokenizers import MarinTokenizer, load_tokenizer
from marin.datakit.decon import DeconAttributes, DeconKeys, ScoreWorkers
from marin.datakit.decon_tables import parquet_files, read_table
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import read_artifact
from marin.execution.step_runner import StepRunner, step_is_built
from marin.execution.step_spec import StepSpec
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.writers import write_parquet_file

from experiments.data_belay.judge import VERDICT_TASKS
from experiments.datakit.decontam.config import CUTOFF, require_decon_models
from experiments.datakit.decontam.items import ItemTable, prepared_items_step
from experiments.datakit.decontam.pair_text import text_normalize
from experiments.datakit.reference_pipeline import (
    DEFAULT_SCALE,
    MarkStepNames,
    catalog_keys_step,
    catalog_mark_steps,
    require_prebuilt_inputs,
    select_sources,
)
from experiments.datasets.eval_policy_answer_bpb import TASKS_BY_NAME, sampled_rows_by_index
from experiments.datasets.paloma import _PALOMA_SUBSETS
from experiments.datasets.uncheatable import UNCHEATABLE_SUBSETS

# The eval sets behind each verdict group's metrics.
VERDICT_SETS: dict[str, tuple[str, ...]] = {
    "paloma": tuple(_PALOMA_SUBSETS),
    "uncheatable": tuple(UNCHEATABLE_SUBSETS),
    **{group: tuple(task.name for task in tasks) for group, tasks in VERDICT_TASKS.items()},
}
LEADERBOARD_MATH_HARD = "leaderboard_math_hard"
TRIVIA_QA = "trivia_qa"
# Each verdict set maps to the lm-eval families that contain its records.
ITEM_EVALS: dict[str, tuple[str, ...]] = {
    "mmlu_pro": ("mmlu_pro", "leaderboard_mmlu_pro"),
    TRIVIA_QA: ("triviaqa",),
    # The knowledge verdict uses MC1 choice loss.
    "truthful_qa": ("truthfulqa_mc1",),
    "piqa": ("piqa",),
    "winogrande": ("winogrande",),
    "gsm8k": ("gsm8k",),
    # MATH-500 is drawn from the MATH test set.
    "math500": ("hendrycks_math", "minerva_math", LEADERBOARD_MATH_HARD),
    "humaneval_plus": ("humaneval",),
    **{subset: (f"uncheatable-{subset}",) for subset in UNCHEATABLE_SUBSETS},
}
SAMPLED_SETS = ("math500", "mmlu_pro", TRIVIA_QA)
DOCUMENTS_PER_SHARD = 20_000
# One cache row can hold up to 16M int32 tokens. Keep the read batch independent of the output shard.
CACHE_READ_ROWS = 32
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


@cache
def _item_family(item_eval: str) -> str | None:
    # lm-eval puts the subject between "math" and "hard" in leaderboard_math_hard leaf names.
    if item_eval.startswith("leaderboard_math_") and item_eval.endswith("_hard"):
        return LEADERBOARD_MATH_HARD
    for families in ITEM_EVALS.values():
        for family in families:
            if item_eval == family or item_eval.startswith(f"{family}_"):
                return family
    return None


def _rendered_rows(family: str, rows: Iterable[dict]) -> Iterator[tuple[str, str]]:
    """Yield the scored row ID and full lm-eval prompt for one item family."""
    for row in rows:
        if family in ITEM_EVALS["math500"]:
            if family == LEADERBOARD_MATH_HARD and row["level"] != 5:
                continue
            suffix = "Answer:" if family == "hendrycks_math" else "Solution:"
            yield row["unique_id"], f"Problem: {row['problem']} {suffix}"
            continue

        # The item question retains the full prompt, including options that span multiple lines.
        options = "\n".join(f"{ascii_uppercase[i]}. {text}" for i, text in enumerate(row["options"]))
        if family == "leaderboard_mmlu_pro":
            prompt = f"{row['question']}\n{options}\nAnswer:"
        else:
            prompt = f"Question:\n{row['question']}\nOptions:\n{options}\nAnswer: Let's think step by step."
        yield str(row["question_id"]), prompt


def _sampled_item_ids(family: str, items: list[Item], prompts: Iterable[tuple[str, str]]) -> set[str]:
    expected: dict[str, str] = {}
    for row_id, prompt in prompts:
        key = text_normalize(prompt)
        if key in expected:
            raise ValueError(f"{family} rows {expected[key]} and {row_id} have the same prompt")
        expected[key] = row_id

    matched = set()
    missing = set(expected.values())
    for item in items:
        row_id = expected.get(text_normalize(item.question))
        if row_id is None:
            continue
        if row_id not in missing:
            raise ValueError(f"multiple {family} items match row {row_id}")
        missing.remove(row_id)
        matched.add(item.id)
    if missing:
        raise ValueError(f"{family} has no match for scored row {min(missing)} ({len(missing)} missing)")
    return matched


def _triviaqa_item_ids(items: list[Item], rows: Mapping[int, dict]) -> set[str]:
    # A TriviaQA question can occur at several split indices. The prompt check detects
    # a change in the order of the validation split.
    questions = {item.id: item.question for item in items}
    if len(questions) != len(items):
        raise ValueError("Duplicate TriviaQA item ID")
    split = TASKS_BY_NAME[TRIVIA_QA].split
    matched = set()
    for index, row in rows.items():
        item_id = f"triviaqa-{split}-{index}"
        prompt = f"Question: {row['question']}?\nAnswer:"
        if item_id not in questions or text_normalize(questions[item_id]) != text_normalize(prompt):
            raise ValueError(f"No matching TriviaQA prompt for {item_id}")
        matched.add(item_id)
    return matched


def scored_items(items: Iterable[Item], scored_rows: Mapping[str, Mapping[int, dict]]) -> dict[str, str]:
    """Map item IDs to verdict sets. Each prompt format must cover its own scored rows."""
    by_family: dict[str, list[Item]] = {}
    for item in items:
        family = _item_family(item.eval)
        if family is not None:
            by_family.setdefault(family, []).append(item)

    scored = {}
    for name, families in ITEM_EVALS.items():
        for family in families:
            if family not in by_family:
                raise ValueError(f"the item table lacks {family}")
            records = by_family[family]
            ids: Iterable[str]
            if name == TRIVIA_QA:
                ids = _triviaqa_item_ids(records, scored_rows[name])
            elif name in SAMPLED_SETS:
                prompts = _rendered_rows(family, scored_rows[name].values())
                ids = _sampled_item_ids(family, records, prompts)
            else:
                ids = (item.id for item in records)
            scored.update(dict.fromkeys(ids, name))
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


def _documents(cache: TreeCache, decoder: MarinTokenizer, start: int, stop: int) -> Iterator[dict[str, str]]:
    for first in range(start, stop, CACHE_READ_ROWS):
        rows = cache.get_batch_sync(slice(first, min(first + CACHE_READ_ROWS, stop)))
        for index, row in enumerate(rows, first):
            yield {"id": str(index), "text": decoder.decode(row["input_ids"].tolist(), skip_special_tokens=True)}


def _partition_name(index: int) -> str:
    return f"part-{index:05d}.parquet"


def write_documents(train_cache: str, tokenizer: str, output_path: str) -> NormalizedData:
    """Stream the decoded cache into the same partitions on every attempt."""
    main = prefix_join(output_path, "outputs/main")
    decoder = load_tokenizer(tokenizer)
    cache = TreeCache.load(train_cache, {"input_ids": np.zeros((0,), dtype=np.int32)})
    documents = 0
    for shard, start in enumerate(range(0, len(cache), DOCUMENTS_PER_SHARD)):
        records = _documents(cache, decoder, start, min(start + DOCUMENTS_PER_SHARD, len(cache)))
        written = write_parquet_file(records, prefix_join(main, _partition_name(shard)))
        documents += written["count"]
    return NormalizedData(
        main_output_dir=main, dup_output_dir=prefix_join(output_path, "outputs/dup"), counters={"documents": documents}
    )


def marked_items(attributes: DeconAttributes, documents: int, marks_root: str) -> Iterator[list[str]]:
    """Yield matched item IDs for each document. Raise if a partition or row is missing."""
    paths = parquet_files(attributes.main_output_dir)
    recovery = f"Remove the marks step directory {marks_root} and repeat the prepare command."
    if len(paths) != attributes.num_partitions:
        raise ValueError(f"Found {len(paths)} mark files for {attributes.num_partitions} partitions. {recovery}")
    expected = {_partition_name(index) for index in range(attributes.num_partitions)}
    missing = expected - {basename(path) for path in paths}
    if missing:
        raise ValueError(f"Missing mark partition {min(missing)}. {recovery}")
    rows = 0
    for path in paths:
        table = read_table(path, ["matched_items"])
        rows += len(table)
        yield from table.column("matched_items").to_pylist()
    if rows != documents:
        raise ValueError(f"Found {rows} mark rows for {documents} documents. {recovery}")


def catalog_items(table: ItemTable, keys: DeconKeys) -> Iterator[Item]:
    """Read each verdict file from the scorer's item table and verify its sealed count."""
    if keys.items_dir != table.items_dir:
        raise ValueError(f"Catalog keys use {keys.items_dir}, but the item report covers {table.items_dir}")
    report = json.loads(StoragePath(table.report_path).read_text())
    if len(report) != table.counters["evals"]:
        raise ValueError(f"Incomplete item report at {table.report_path}")
    for name, entry in report.items():
        if _item_family(name) is None:
            continue
        path = prefix_join(keys.items_dir, f"{name}.parquet")
        records = read_table(path, ["id", "eval", "question"])
        expected = entry["expected_records"]
        if len(records) != expected:
            raise ValueError(f"{path} has {len(records)} rows, expected {expected}")
        for row in records.to_pylist():
            if row["eval"] != name:
                raise ValueError(f"{path} contains a record for {row['eval']}")
            yield Item(row["id"], name, row["question"])


@dataclasses.dataclass(frozen=True)
class ScanInputs:
    keys: StepSpec
    scored: Mapping[str, str]
    score_workers: ScoreWorkers


def prepare_scan(score_workers: ScoreWorkers) -> ScanInputs:
    """Check the catalog and resolve scored IDs before tokenization or worker allocation."""
    items = prepared_items_step()
    require_prebuilt_inputs([items])
    pool = DEFAULT_SCALE.pool
    keys = catalog_keys_step(items, select_sources(None), worker_resources=pool.worker, max_workers=pool.n_workers)
    rebuild = "uv run python -m experiments.datakit.reference_pipeline --mode full --target decon-keys --sources all"
    if not step_is_built(keys):
        raise RuntimeError(f"Missing catalog keys at {keys.output_path}. Run {rebuild}")
    catalog = read_artifact(keys.output_path, DeconKeys)
    for path in (catalog.keys_path, catalog.locators_path):
        if not StoragePath(path).exists():
            raise RuntimeError(f"Missing {path}. Restore the catalog step at {keys.output_path} before retrying.")
    require_decon_models()
    table = read_artifact(items.output_path, ItemTable)
    scored_rows = {}
    for name in SAMPLED_SETS:
        task = TASKS_BY_NAME[name]
        scored_rows[name] = sampled_rows_by_index(task.repo, task.config, task.split, task.revision)
    return ScanInputs(keys, scored_items(catalog_items(table, catalog), scored_rows), score_workers)


def scan_cache(
    cache_path: str, train_cache: str, tokenizer: str, documents: int, inputs: ScanInputs
) -> ContaminationReport:
    """Mark the training cache with the validated catalog and report matches by verdict group."""
    pool = DEFAULT_SCALE.pool
    decon_root = prefix_join(cache_path, DECON_DIR)
    docs = StepSpec(
        name="data_belay/decon-documents",
        fn=lambda output_path: write_documents(train_cache, tokenizer, output_path),
        override_output_path=prefix_join(decon_root, "documents"),
    )
    steps = catalog_mark_steps(
        docs,
        inputs.keys,
        MarkStepNames(scan="scan", score="score", marks="marks"),
        worker_resources=pool.worker,
        max_workers=pool.n_workers,
        score_workers=inputs.score_workers,
        output_prefix=decon_root,
    )
    StepRunner().run([steps.marks], max_concurrent=1)

    decoded = read_artifact(docs.output_path, NormalizedData).counters["documents"]
    if decoded != documents:
        raise ValueError(f"decoded {decoded} documents from {train_cache}; its stats record {documents}")
    attributes = read_artifact(steps.marks.output_path, DeconAttributes)
    matches = marked_items(attributes, documents, steps.marks.output_path)
    return report_marks(matches, inputs.scored, documents, attributes.main_output_dir)
