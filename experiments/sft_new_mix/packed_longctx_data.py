# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a deduplicated, decontaminated Snowball replay cache from public-domain books."""

import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial

import click
import numpy as np
from fray.types import ResourceConfig
from marin.datakit.decon import DeconAttributes
from marin.datakit.decon_tables import read_table
from marin.datakit.download.common_pile import common_pile_normalize_steps
from marin.execution.artifact import read_artifact
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from marin.processing.classification.deduplication.cluster_verify import (
    ClusterVerifiedFuzzyDupsAttrData,
    cluster_verify_step,
)
from marin.processing.classification.deduplication.large_clusters import large_clusters_step
from marin.processing.classification.deduplication.materialize_cluster_text import cluster_text_step
from marin.processing.tokenize.attributes import TokenizedAttrData, iter_tokenized_documents, tokenize_attributes_step
from marin.processing.tokenize.store_builder import build_from_datasets, write_stats_json
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.datakit.decontam.config import CPU_SCORE_WORKERS, require_decon_models
from experiments.datakit.global_exact_dedup import GlobalExactDedupData
from experiments.datakit.reference_pipeline import (
    DEFAULT_SCALE,
    decontamination_steps,
    require_prebuilt_inputs,
    zephyr_datakit_steps,
)
from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER

SOURCES = ("cp/pre_1929_books", "cp/library_of_congress")
OUTPUT_RELATIVE = "experiments/sftscale134/packed-longctx-swap/v1"
MIN_TOKENS = 32_768
CONTEXT = 262_144
BOS_ID = 128000
EOS_ID = 128001
REPEAT_MIN_PERIOD = 20
REPEAT_MAX_PERIOD = 4_000
WORKERS = 48
WORKER = ResourceConfig(cpu=2, ram="16g", disk="24g")


@dataclass(frozen=True)
class ReplayShard:
    tokens: str
    exact_duplicates: str
    fuzzy_duplicates: str
    contamination: str


def has_audited_repeat(ids: np.ndarray) -> bool:
    """Detect three consecutive verbatim copies in the Packed audit's period range."""
    if len(ids) < 3 * REPEAT_MIN_PERIOD:
        return False
    window_count = len(ids) - REPEAT_MIN_PERIOD + 1
    fingerprints = np.zeros(window_count, dtype=np.uint64)
    for offset in range(REPEAT_MIN_PERIOD):
        fingerprints *= np.uint64(1315423911)
        fingerprints += ids[offset : offset + window_count].astype(np.uint64, copy=False)

    order = np.argsort(fingerprints, kind="stable")
    sorted_values = fingerprints[order]
    boundaries = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1, len(order)]
    for group in np.flatnonzero(np.diff(boundaries) >= 3):
        positions = order[boundaries[group] : boundaries[group + 1]]
        for left in positions[:-2]:
            lower = np.searchsorted(positions, left + REPEAT_MIN_PERIOD)
            upper = np.searchsorted(positions, left + REPEAT_MAX_PERIOD, side="right")
            for middle in positions[lower:upper]:
                period = middle - left
                right = middle + period
                if right + period > len(ids):
                    break
                third = np.searchsorted(positions, right)
                if third == len(positions) or positions[third] != right:
                    continue
                block = ids[left:middle]
                if np.array_equal(block, ids[middle:right]) and np.array_equal(block, ids[right : right + period]):
                    return True
    return False


def sparse_ids(path: str) -> set[str]:
    """Read the Datakit marker IDs when this shard has any duplicates."""
    return set(read_table(path, ["id"])["id"].to_pylist()) if StoragePath(path).exists() else set()


def replay_documents(shard: ReplayShard) -> Iterator[dict[str, np.ndarray]]:
    """Join the standard Datakit filters, then apply replay-specific eligibility."""
    exact = sparse_ids(shard.exact_duplicates)
    fuzzy = sparse_ids(shard.fuzzy_duplicates)
    marks = read_table(shard.contamination, ["id", "contaminated"])
    if marks["contaminated"].null_count:
        raise ValueError(f"Missing decontamination verdict in {shard.contamination}")
    documents = iter_tokenized_documents(shard.tokens)
    attributes = zip(marks["id"].to_pylist(), marks["contaminated"].to_pylist(), strict=True)
    for (doc_id, ids), (mark_id, contaminated) in zip(documents, attributes, strict=True):
        if doc_id != mark_id:
            raise ValueError(f"Misaligned decontamination attributes for {shard.tokens}")
        if contaminated or doc_id in exact or doc_id in fuzzy:
            reason = "datakit_filtered"
        elif not MIN_TOKENS <= len(ids) <= CONTEXT:
            reason = "out_of_context_range"
        elif ids[-1] != EOS_ID or np.any(ids[1:-1] >= BOS_ID) or ids[0] > BOS_ID:
            reason = "invalid_boundary_tokens"
        elif has_audited_repeat(ids):
            reason = "verbatim_repeat"
        else:
            yield {"input_ids": ids}
            reason = "retained"
        counters.pipeline.update_counter(f"replay/{reason}", 1)
        counters.pipeline.update_counter(f"replay/{reason}_tokens", len(ids))


def write_replay_store(
    output_path: str,
    tokenized_steps: dict[str, StepSpec],
    marks: dict[str, StepSpec],
    exact_step: StepSpec,
    fuzzy_step: StepSpec,
) -> None:
    """Write the released document rows using Datakit's Levanter store builder."""
    exact = read_artifact(exact_step.output_path, GlobalExactDedupData)
    fuzzy = read_artifact(fuzzy_step.output_path, ClusterVerifiedFuzzyDupsAttrData)
    shards = []
    for source, step in tokenized_steps.items():
        tokenized = read_artifact(step.output_path, TokenizedAttrData)
        source_key = tokenized.source_keys["train"]
        decon = read_artifact(marks[source].output_path, DeconAttributes)
        for tokens in tokenized.shard_paths("train"):
            basename = StoragePath(tokens).name
            shards.append(
                ReplayShard(
                    tokens,
                    prefix_join(exact.sources[source_key].attr_dir, basename),
                    prefix_join(fuzzy.sources[source_key].attr_dir, basename),
                    prefix_join(decon.main_output_dir, basename),
                )
            )
    dataset = Dataset.from_list(shards).flat_map(replay_documents)
    context = ZephyrContext(name="packed-longctx-replay-store", resources=WORKER, max_workers=WORKERS)
    ledger = build_from_datasets(ctx=context, dataset=dataset, output_path=output_path, batch_size=32)
    _, stats = write_stats_json(output_path, ledger)
    logging.info("Packed long-context replay store: %s", stats)


def replay_steps(output_prefix: str) -> tuple[StepSpec, list[StepSpec]]:
    """Bind the source subset to the same Datakit dedup and decontamination stages."""
    registry = common_pile_normalize_steps()
    sources = {name: registry[name][-1] for name in SOURCES}
    scale = replace(
        DEFAULT_SCALE,
        pool=replace(DEFAULT_SCALE.pool, n_workers=WORKERS, worker=WORKER),
        fuzzy=replace(
            DEFAULT_SCALE.fuzzy,
            text=DEFAULT_SCALE.fuzzy.text.model_copy(update={"output_shards": 256}),
            worker=ResourceConfig(cpu=4, ram="32g", disk="56g"),
            max_workers=WORKERS,
        ),
        dedup_max_parallelism=256,
        decon_score=CPU_SCORE_WORKERS,
    )
    zephyr = zephyr_datakit_steps(sources, scale=scale, output_prefix=output_prefix)
    decon = decontamination_steps(sources, scale=scale, output_prefix=output_prefix)
    fuzzy = scale.fuzzy
    plan = large_clusters_step(
        name="datakit/large_fuzzy_clusters",
        candidates=zephyr.fuzzy_dedup,
        params=fuzzy.plan,
        max_workers=fuzzy.max_workers,
        output_path_prefix=output_prefix,
    )
    text = cluster_text_step(
        name="datakit/fuzzy_cluster_text",
        plan=plan,
        params=fuzzy.text,
        max_workers=fuzzy.max_workers,
        worker_resources=fuzzy.worker,
        map_task_resources=fuzzy.map_task,
        reduce_task_resources=fuzzy.reduce_task,
        output_path_prefix=output_prefix,
    )
    verification = cluster_verify_step(
        name="datakit/verify_fuzzy_clusters",
        cluster_text=text,
        params=fuzzy.rule,
        limits=fuzzy.limits,
        max_workers=fuzzy.max_workers,
        worker_resources=fuzzy.worker,
        map_task_resources=fuzzy.map_task,
        reduce_task_resources=fuzzy.reduce_task,
        output_path_prefix=output_prefix,
    )
    tokenized = {
        name: tokenize_attributes_step(
            name=f"datakit/tokenize-snowball/{name}",
            train_normalize=step,
            tokenizer=SFT_MIX_TOKENIZER,
            max_workers=WORKERS,
            worker_resources=WORKER,
            output_path_prefix=output_prefix,
        )
        for name, step in sources.items()
    }
    store = StepSpec(
        name="packed-longctx-replay",
        output_path_prefix=output_prefix,
        deps=[*tokenized.values(), *decon.marks.values(), zephyr.exact_dedup, verification],
        hash_attrs={"min_tokens": MIN_TOKENS, "context": CONTEXT, "filter_revision": 1},
        fn=partial(
            write_replay_store,
            tokenized_steps=tokenized,
            marks=decon.marks,
            exact_step=zephyr.exact_dedup,
            fuzzy_step=verification,
        ),
    )
    return store, [decon.items]


@click.command()
@click.option("--run", is_flag=True, help="Run the Datakit stages and release the replay store.")
def main(run: bool) -> None:
    """Plan or build the Packed Snowball replacement replay store."""
    store, prerequisites = replay_steps(prefix_join(marin_prefix(), OUTPUT_RELATIVE))
    if run:
        require_prebuilt_inputs(prerequisites)
        require_decon_models()
    StepRunner().run([store], dry_run=not run, max_concurrent=4)


if __name__ == "__main__":
    main()
