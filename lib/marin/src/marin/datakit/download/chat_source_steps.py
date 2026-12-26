# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared download-step and chat-normalization builders for SFT chat sources."""

from collections.abc import Callable

from fray.types import ResourceConfig
from rigging.filesystem.storage_path import prefix_join
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from marin.datakit.chat_normalize import (
    CHAT_NORMALIZE_VERSION,
    CHAT_SCHEMA,
    ConvertedChatData,
    normalize_chat_source,
)
from marin.execution.artifact import read_artifact
from marin.execution.step_spec import StepSpec


def write_converted_chat_rows(
    rows: Dataset[dict], output_path: str, *, context_name: str, resources: ResourceConfig
) -> ConvertedChatData:
    """Write converted chat rows to Parquet and return the artifact with conversion counters."""
    pipeline = rows.write_parquet(
        prefix_join(output_path, "data-{shard:05d}-of-{total:05d}.parquet"),
        schema=CHAT_SCHEMA,
        skip_existing=True,
    )
    outcome = ZephyrContext(name=context_name, resources=resources).execute(pipeline)
    return ConvertedChatData(output_dir=output_path, counters=dict(outcome.counters))


def chat_source_steps(
    *,
    source_name: str,
    download: StepSpec,
    transform: Callable[[str, str], ConvertedChatData],
    transform_version: str,
) -> tuple[StepSpec, ...]:
    """Return the conversion and normalization steps for a source with a pinned download."""
    processed = StepSpec(
        name=f"processed-chat/{source_name}",
        deps=[download],
        fn=lambda output_path: transform(download.output_path, output_path),
        hash_attrs={"version": transform_version},
    )
    normalized = StepSpec(
        name=f"normalized-chat/{source_name}",
        deps=[processed],
        fn=lambda output_path: normalize_chat_source(
            source=read_artifact(processed.output_path, ConvertedChatData),
            output_path=output_path,
        ),
        hash_attrs={"version": CHAT_NORMALIZE_VERSION, "output_schema": str(CHAT_SCHEMA)},
    )
    return processed, normalized
