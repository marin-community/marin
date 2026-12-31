# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ling-Coder-SFT English-clean conversations for R and Julia.

The uploader split its English-cleaned copy of Ling-Coder-SFT into one folder per
language. This source pins the R and Julia folders, which hold recorded
human/assistant turns and language tags.
"""

from fray.types import ResourceConfig
from rigging.filesystem.storage_path import prefix_join
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.readers import load_parquet

from marin.datakit.chat_normalize import (
    CHAT_NORMALIZE_VERSION,
    CHAT_SCHEMA,
    ConvertedChatData,
    normalize_chat_source,
)
from marin.datakit.download.huggingface import download_hf_step
from marin.datakit.download.rollout_transforms import checked_openai_chat_document
from marin.execution.artifact import read_artifact
from marin.execution.step_spec import StepSpec

SOURCE_NAME = "ling-coder-sft-r-julia"
HF_DATASET_ID = "MnemicAI/Ling-Coder-SFT-English-Clean"
HF_REVISION = "b2ce7ec4a63f0ef3985793a0e62ecdaa0f1d158c"
STAGES = ["r/train-00000-of-00001.parquet", "julia/train-00000-of-00001.parquet"]
COUNTER_PREFIX = f"{SOURCE_NAME}/chat"
TRANSFORM_VERSION = "2026.12.26.1"


def row_to_chat_doc(row: dict) -> list[dict]:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_messages_filtered", 1)
        return []
    for language in row.get("languages") or []:
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/language/{language}", 1)
    return checked_openai_chat_document(messages, HF_DATASET_ID, counter_prefix=COUNTER_PREFIX)


def transform_chat(input_path: str, output_path: str) -> ConvertedChatData:
    files = [prefix_join(input_path, stage) for stage in STAGES]
    pipeline = (
        Dataset.from_list(files)
        .flat_map(load_parquet)
        .flat_map(row_to_chat_doc)
        .write_parquet(
            prefix_join(output_path, "data-{shard:05d}-of-{total:05d}.parquet"),
            schema=CHAT_SCHEMA,
            skip_existing=True,
        )
    )
    outcome = ZephyrContext(
        name=f"{SOURCE_NAME}-chat-transform",
        resources=ResourceConfig(cpu=2, ram="8g"),
    ).execute(pipeline)
    return ConvertedChatData(output_dir=output_path, counters=dict(outcome.counters))


def ling_coder_sft_chat_normalize_steps() -> tuple[StepSpec, ...]:
    download = download_hf_step(
        f"raw/{SOURCE_NAME}",
        hf_dataset_id=HF_DATASET_ID,
        revision=HF_REVISION,
        hf_urls_glob=STAGES,
    )
    processed = StepSpec(
        name=f"processed-chat/{SOURCE_NAME}",
        deps=[download],
        fn=lambda output_path: transform_chat(download.output_path, output_path),
        hash_attrs={"version": TRANSFORM_VERSION},
    )
    normalized = StepSpec(
        name=f"normalized-chat/{SOURCE_NAME}",
        deps=[processed],
        fn=lambda output_path: normalize_chat_source(
            source=read_artifact(processed.output_path, ConvertedChatData),
            output_path=output_path,
        ),
        hash_attrs={"version": CHAT_NORMALIZE_VERSION, "output_schema": str(CHAT_SCHEMA)},
    )
    return processed, normalized
