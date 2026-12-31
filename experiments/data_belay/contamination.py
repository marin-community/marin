# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval contamination of a prepared candidate: the Datakit catalog's decontamination steps
(:mod:`marin.datakit.decon`) over the decoded documents of its train cache, reported by verdict group."""

import dataclasses
from collections.abc import Iterable, Iterator, Mapping
from functools import cache
from string import ascii_uppercase

import numpy as np
import pyarrow as pa
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer
from marin.datakit.decon import DeconAttributes, DeconKeys
from marin.datakit.decon_tables import parquet_files, read_table, write_table
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import read_artifact
from marin.execution.step_runner import StepRunner, step_is_built
from marin.execution.step_spec import StepSpec
from rigging.filesystem.storage_path import prefix_join

from experiments.data_belay.judge import VERDICT_TASKS
from experiments.datakit.decontam.config import (
    CUTOFF,
    GPU_SCORE_WORKERS,
    require_decon_models,
)
from experiments.datakit.decontam.items import prepared_items_step
from experiments.datakit.decontam.pair_text import text_normalize
from experiments.datakit.reference_pipeline import (
    DEFAULT_SCALE,
    MarkStepNames,
    catalog_keys_step,
    catalog_mark_steps,
    require_prebuilt_inputs,
    select_sources,
)
from experiments.datasets.eval_policy_answer_bpb import TASKS_BY_NAME, sampled_rows
from experiments.datasets.paloma import _PALOMA_SUBSETS
from experiments.datasets.uncheatable import UNCHEATABLE_SUBSETS

# The eval sets behind each verdict group's metrics.
VERDICT_SETS: dict[str, tuple[str, ...]] = {
    "paloma": tuple(_PALOMA_SUBSETS),
    "uncheatable": tuple(UNCHEATABLE_SUBSETS),
    **{group: tuple(task.name for task in tasks) for group, tasks in VERDICT_TASKS.items()},
}
LEADERBOARD_MATH_HARD = "leaderboard_math_hard"
# Each verdict set maps to the lm-eval families that contain its records.
ITEM_EVALS: dict[str, tuple[str, ...]] = {
    "mmlu_pro": ("mmlu_pro", "leaderboard_mmlu_pro"),
    "piqa": ("piqa",),
    "gsm8k": ("gsm8k",),
    # MATH-500 is drawn from the MATH test set.
    "math500": ("hendrycks_math", "minerva_math", LEADERBOARD_MATH_HARD),
    "humaneval_plus": ("humaneval",),
    **{subset: (f"uncheatable-{subset}",) for subset in UNCHEATABLE_SUBSETS},
}
SAMPLED_SETS = ("math500", "mmlu_pro")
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


def _rendered_rows(family: str, rows: list[dict]) -> Iterator[tuple[str, str]]:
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


def scored_items(items: Iterable[Item], scored_rows: Mapping[str, list[dict]]) -> dict[str, str]:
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
            if name in SAMPLED_SETS:
                prompts = _rendered_rows(family, scored_rows[name])
                scored.update(dict.fromkeys(_sampled_item_ids(family, records, prompts), name))
            else:
                scored.update(dict.fromkeys((item.id for item in records), name))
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
        Item(row["id"], row["eval"], row["question"])
        for path in parquet_files(items_dir)
        for row in read_table(path, ["id", "eval", "question"]).to_pylist()
    )
    scored_rows = {}
    for name in SAMPLED_SETS:
        task = TASKS_BY_NAME[name]
        scored_rows[name] = sampled_rows(task.repo, task.config, task.split, task.revision)
    return report_marks(
        marked_items(attributes, documents), scored_items(items, scored_rows), documents, attributes.main_output_dir
    )
