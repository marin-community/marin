# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in SFT sources without looping chain-of-thought rows.

The CoT looping audit (https://github.com/marin-community/marin/issues/12846) chose to drop looping rows from
four leaves and lower their weights instead of repairing them. Each filtered source appends one CPU step to
the source's normalized output. The step keeps every row whose final assistant turn does not loop and
leaves the unfiltered sources and their step hashes unchanged.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import pyarrow.parquet as pq
from fray.types import ResourceConfig
from marin.datakit.cot_looping import CotLoopingRule, detect_cot_looping
from marin.datakit.normalize import NormalizedData
from marin.datakit.sft_sources import DatakitChatSource
from marin.datakit.sources import DatakitSource
from marin.execution.artifact import read_artifact
from marin.execution.step_spec import StepSpec
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

COT_LOOPING_FILTER_VERSION = "v1"
_COUNTER = "cot_looping"


@dataclass(frozen=True)
class LeafFilter:
    rule: CotLoopingRule
    kept_token_fraction: float
    """Share of the leaf's tokens the rule keeps, measured on seeded V10.2 cache draws in the audit. It scales
    the rough mixing weight, so the short surviving vendor rows are not repeated about 18 times."""


COT_LOOPING_FILTERS: Mapping[str, LeafFilter] = MappingProxyType(
    {
        # No independent answer key, so the prose screen alone decides.
        "nemotron_sft_v3/science_v2/vendor": LeafFilter(CotLoopingRule.PROSE, 0.056),
        "nemotron_sft_v3/math_v3/train": LeafFilter(CotLoopingRule.PROSE_AND_ANSWER_RESTATED, 0.892),
        "nemotron_sft_v3/math_v4/train": LeafFilter(CotLoopingRule.PROSE_AND_ANSWER_RESTATED, 0.881),
        "nemotron_sft_v3/math_v2/high": LeafFilter(CotLoopingRule.PROSE_AND_ANSWER_RESTATED, 0.896),
    }
)


def _keep(row: dict, rule: CotLoopingRule) -> bool:
    result = detect_cot_looping(row["text"], rule)
    if result.skipped_reason is not None:
        counters.pipeline.update_counter(f"{_COUNTER}/skipped/{result.skipped_reason}", 1)
    if result.looping:
        counters.pipeline.update_counter(f"{_COUNTER}/dropped", 1)
        return False
    counters.pipeline.update_counter(f"{_COUNTER}/kept", 1)
    return True


def drop_cot_looping_rows(*, normalized_path: str, output_path: str, rule: CotLoopingRule) -> NormalizedData:
    """Copy a normalized source's main output without its looping rows, one output shard per input shard."""
    source = read_artifact(normalized_path, NormalizedData)
    main_output_dir = str(source.main_output_dir)
    shard_pattern = prefix_join(main_output_dir, "*.parquet")
    shards = sorted(StoragePath(shard_pattern).glob(), key=str)
    if not shards:
        raise FileNotFoundError(f"No normalized shards under {main_output_dir}")
    with shards[0].open() as stream:
        schema = pq.read_schema(stream)

    pipeline = (
        Dataset.from_files(shard_pattern)
        .load_parquet()
        .filter(lambda row: _keep(row, rule))
        .write_parquet(
            prefix_join(output_path, "outputs/main/part-{shard:05d}-of-{total:05d}.parquet"),
            schema=schema,
            skip_existing=True,
        )
    )
    context = ZephyrContext(name="sft-cot-looping-filter", resources=ResourceConfig(cpu=1, ram="8g"))
    outcome = context.execute(pipeline)
    return NormalizedData(
        main_output_dir=prefix_join(output_path, "outputs/main"),
        dup_output_dir=source.dup_output_dir,
        counters=dict(outcome.counters),
    )


def without_cot_looping(source: DatakitSource | DatakitChatSource, leaf: LeafFilter) -> DatakitSource:
    """Append the looping filter to a source's normalized rendered text."""
    rule = leaf.rule
    normalized = source.normalized
    filtered = StepSpec(
        name=f"normalized/sft-without-cot-looping/{source.name}",
        deps=[normalized],
        fn=lambda output_path: drop_cot_looping_rows(
            normalized_path=normalized.output_path, output_path=output_path, rule=rule
        ),
        hash_attrs={"rule": str(rule), "version": COT_LOOPING_FILTER_VERSION},
    )
    return DatakitSource(
        name=source.name,
        normalize_steps=(*source.normalize_steps, filtered),
        rough_token_count_b=source.rough_token_count_b * leaf.kept_token_fraction,
    )


def with_cot_looping_filter(
    sources: Mapping[str, DatakitSource | DatakitChatSource],
) -> dict[str, DatakitSource | DatakitChatSource]:
    """Return the source map with the four audited leaves replaced by their filtered versions."""
    filtered: dict[str, DatakitSource | DatakitChatSource] = dict(sources)
    for name, leaf in COT_LOOPING_FILTERS.items():
        filtered[name] = without_cot_looping(sources[name], leaf)
    return filtered
