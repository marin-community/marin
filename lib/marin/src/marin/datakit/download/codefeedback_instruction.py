# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CodeFeedback Filtered Instruction code question/answer pairs.

Each row is one natural-language programming query and the model answer that was
kept after execution-feedback filtering, so the conversation is a single user
turn and the recorded answer.
"""

from fray.types import ResourceConfig
from rigging.filesystem.storage_path import prefix_join
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.readers import load_jsonl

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

SOURCE_NAME = "codefeedback-filtered-instruction"
HF_DATASET_ID = "m-a-p/CodeFeedback-Filtered-Instruction"
HF_REVISION = "a08c213a9748c66c15d0225814be80a2e77adf4a"
STAGES = ["CodeFeedback-Filtered-Instruction.jsonl"]
COUNTER_PREFIX = f"{SOURCE_NAME}/chat"
TRANSFORM_VERSION = "2026.12.26.1"


def row_to_chat_doc(row: dict) -> list[dict]:
    query = row.get("query")
    answer = row.get("answer")
    if not isinstance(query, str) or not query.strip() or not isinstance(answer, str) or not answer.strip():
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_text_filtered", 1)
        return []
    return checked_openai_chat_document(
        [{"role": "user", "content": query}, {"role": "assistant", "content": answer}],
        HF_DATASET_ID,
        counter_prefix=COUNTER_PREFIX,
    )


def transform_chat(input_path: str, output_path: str) -> ConvertedChatData:
    files = [prefix_join(input_path, stage) for stage in STAGES]
    pipeline = (
        Dataset.from_list(files)
        .flat_map(load_jsonl)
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


def codefeedback_instruction_chat_normalize_steps() -> tuple[StepSpec, ...]:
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
