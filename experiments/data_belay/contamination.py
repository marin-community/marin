# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval contamination of a prepared candidate: Datakit decontamination over the documents of its train cache.

The train cache is decoded back into documents, the documents the runs train on, and marked with the steps that mark
the Datakit catalog (:mod:`marin.datakit.decon`): a scan for the catalog's eval keys, encoder scoring of the candidate
pairs on GPU workers, and marks at the catalog's cutoff. Each marked document's matched items name their evals; the
report counts the documents that match a set of each verdict group, and names the verdict sets the item table lacks.
"""

import dataclasses
from collections.abc import Iterable, Iterator, Mapping

import numpy as np
import pyarrow as pa
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer
from marin.datakit.decon import (
    DeconAttributes,
    DeconKeys,
    decon_keys_step,
    decon_mark_step,
    decon_scan_step,
    decon_score_step,
)
from marin.datakit.decon_tables import parquet_files, read_table, write_table
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import read_artifact
from marin.execution.step_runner import StepRunner, step_is_built
from marin.execution.step_spec import StepSpec
from rigging.filesystem.storage_path import prefix_join

from experiments.data_belay.judge import EXCLUDED_TASKS
from experiments.datakit.decontam.config import (
    CUTOFF,
    FLAGGED_SAMPLE_SIZE,
    GPU_SCORE_WORKERS,
    REFERENCE_SEED,
    REFERENCE_SHARDS_PER_SOURCE,
    decon_models,
    require_decon_models,
)
from experiments.datakit.decontam.items import prepared_items_step
from experiments.datakit.reference_pipeline import DEFAULT_SCALE, require_prebuilt_inputs, select_sources
from experiments.datasets.eval_policy_answer_bpb import TASKS, TaskGroup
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
DOCUMENTS_PER_SHARD = 20_000
DECON_DIR = "decon"


@dataclasses.dataclass(frozen=True)
class GroupContamination:
    group: str
    covered: tuple[str, ...]
    uncovered: tuple[str, ...]
    marked_documents: int | None
    """Documents that match an item of a covered set; ``None`` when the group has no covered set."""
    marked_fraction: float | None


@dataclasses.dataclass(frozen=True)
class ContaminationReport:
    documents: int
    marked_documents: int
    """Documents that match any item of the table, in the verdict's sets or not."""
    cutoff: float
    marks_dir: str
    groups: tuple[GroupContamination, ...]


def verdict_set(item_eval: str) -> str | None:
    """The verdict set whose records the item-table eval ``item_eval`` holds."""
    for name, families in ITEM_EVALS.items():
        if any(item_eval == family or item_eval.startswith(f"{family}_") for family in families):
            return name
    return None


def report_marks(
    matched_items: Iterable[list[str]], item_evals: Mapping[str, str], documents: int, marks_dir: str
) -> ContaminationReport:
    """Count the documents whose matched items (one list per document) fall in each verdict group.

    Raises when an eval family of ``ITEM_EVALS`` has no eval among ``item_evals``, since its sets would then read as
    clean.
    """
    present = {verdict_set(item_eval) for item_eval in item_evals.values()}
    absent = sorted(name for name in ITEM_EVALS if name not in present)
    if absent:
        raise ValueError(f"the item table holds no eval for verdict sets {absent}; update ITEM_EVALS")
    group_of = {name: group for group, names in VERDICT_SETS.items() for name in names}
    marked = 0
    by_group = dict.fromkeys(VERDICT_SETS, 0)
    for items in matched_items:
        if not items:
            continue
        marked += 1
        hit_sets = {verdict_set(item_evals[item]) for item in items}
        for group in {group_of[name] for name in hit_sets if name is not None}:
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


def _catalog_keys_step(items: StepSpec) -> StepSpec:
    """The eval keys of the Datakit catalog, the step that marked its sources; it must already be built."""
    return decon_keys_step(
        name="datakit/decontam/_keys",
        items=items,
        sources=select_sources(None),
        shards_per_source=REFERENCE_SHARDS_PER_SOURCE,
        seed=REFERENCE_SEED,
        worker_resources=DEFAULT_SCALE.pool.worker,
        max_workers=DEFAULT_SCALE.pool.n_workers,
    )


def scan_cache(cache_path: str, train_cache: str, tokenizer: str, documents: int) -> ContaminationReport:
    """Mark the documents of ``train_cache`` against the catalog's eval keys and report them by verdict group.

    The steps write under ``<cache_path>/decon`` and resume from what they already wrote.
    """
    items = prepared_items_step()
    keys = _catalog_keys_step(items)
    require_prebuilt_inputs([items])
    if not step_is_built(keys):
        raise RuntimeError(f"the catalog's eval keys are not built at {keys.output_path}")
    require_decon_models()
    decon_root = prefix_join(cache_path, DECON_DIR)
    worker, max_workers = DEFAULT_SCALE.pool.worker, DEFAULT_SCALE.pool.n_workers
    docs = StepSpec(
        name="data_belay/decon-documents",
        fn=lambda output_path: write_documents(train_cache, tokenizer, output_path),
        override_output_path=prefix_join(decon_root, "documents"),
    )
    scan = decon_scan_step(
        name="scan",
        normalized=docs,
        keys=keys,
        worker_resources=worker,
        max_workers=max_workers,
        output_path_prefix=decon_root,
    )
    scores = decon_score_step(
        name="score",
        scan=scan,
        keys=keys,
        scorer=decon_models(),
        score_workers=GPU_SCORE_WORKERS,
        output_path_prefix=decon_root,
    )
    marks = decon_mark_step(
        name="marks",
        normalized=docs,
        scores=scores,
        cutoff=CUTOFF,
        flagged_sample_size=FLAGGED_SAMPLE_SIZE,
        worker_resources=worker,
        max_workers=max_workers,
        output_path_prefix=decon_root,
    )
    StepRunner().run([marks], max_concurrent=1)

    decoded = read_artifact(docs.output_path, NormalizedData).counters["documents"]
    if decoded != documents:
        raise ValueError(f"decoded {decoded} documents from {train_cache}; its stats record {documents}")
    attributes = read_artifact(marks.output_path, DeconAttributes)
    locators = read_table(read_artifact(keys.output_path, DeconKeys).locators_path, ["item", "eval"]).to_pydict()
    item_evals = dict(zip(locators["item"], locators["eval"], strict=True))
    matched = (
        hits
        for path in parquet_files(attributes.main_output_dir)
        for hits in read_table(path, ["matched_items"]).column("matched_items").to_pylist()
    )
    return report_marks(matched, item_evals, documents, attributes.main_output_dir)
