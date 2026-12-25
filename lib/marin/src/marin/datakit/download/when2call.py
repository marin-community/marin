# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA When2Call tool-calling decision SFT conversations.

Each training row supplies JSON-encoded tool definitions and a single user turn
with the assistant's recorded tool-use decision as the target reply.
"""

import json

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
    validate_tool_definitions,
)
from marin.datakit.download.huggingface import download_hf_step
from marin.datakit.download.rollout_transforms import checked_openai_chat_document
from marin.execution.artifact import read_artifact
from marin.execution.step_spec import StepSpec

SOURCE_NAME = "when2call"
HF_DATASET_ID = "nvidia/When2Call"
HF_REVISION = "0582f7749df63a96fdc3070932e83e72396ace53"
DATA_FILE = "train/when2call_train_sft.jsonl"
COUNTER_PREFIX = "when2call/chat"
TRANSFORM_VERSION = "2026.12.25.1"


def _parse_tool_definitions(raw_tools: object) -> list[dict]:
    if raw_tools is None:
        return []
    tools = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
    if not isinstance(tools, list):
        raise ValueError("When2Call tools must be a list")
    definitions: list[dict] = []
    for item in tools:
        definition = json.loads(item) if isinstance(item, str) else item
        if not isinstance(definition, dict):
            raise ValueError("Each When2Call tool definition must be a JSON object")
        definitions.append(definition)
    validate_tool_definitions(definitions, [])
    return definitions


def row_to_chat_doc(row: dict) -> list[dict]:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_messages_filtered", 1)
        return []
    try:
        tools = _parse_tool_definitions(row.get("tools"))
    except (UnicodeError, ValueError) as error:
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/invalid_tools_filtered", 1)
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/invalid_tools_filtered/{type(error).__name__}", 1)
        return []
    return checked_openai_chat_document(
        messages,
        HF_DATASET_ID,
        counter_prefix=COUNTER_PREFIX,
        chat_template_kwargs={"tools": tools},
    )


def transform_chat(input_path: str, output_path: str) -> ConvertedChatData:
    input_files = [prefix_join(input_path, DATA_FILE)]
    pipeline = (
        Dataset.from_list(input_files)
        .flat_map(load_jsonl)
        .flat_map(row_to_chat_doc)
        .write_parquet(
            prefix_join(output_path, "data-{shard:05d}-of-{total:05d}.parquet"),
            schema=CHAT_SCHEMA,
            skip_existing=True,
        )
    )
    outcome = ZephyrContext(
        name="when2call-chat-transform",
        resources=ResourceConfig(cpu=1, ram="4g"),
    ).execute(pipeline)
    return ConvertedChatData(output_dir=output_path, counters=dict(outcome.counters))


def when2call_chat_normalize_steps() -> tuple[StepSpec, ...]:
    download = download_hf_step(
        f"raw/{SOURCE_NAME}",
        hf_dataset_id=HF_DATASET_ID,
        revision=HF_REVISION,
        hf_urls_glob=[DATA_FILE],
    )
    processed = StepSpec(
        name=f"processed-chat/{SOURCE_NAME}",
        deps=[download],
        fn=lambda output_path: transform_chat(download.output_path, output_path),
        hash_attrs={"version": TRANSFORM_VERSION},
    )
    return processed, StepSpec(
        name=f"normalized-chat/{SOURCE_NAME}",
        deps=[processed],
        fn=lambda output_path: normalize_chat_source(
            source=read_artifact(processed.output_path, ConvertedChatData),
            output_path=output_path,
        ),
        hash_attrs={"version": CHAT_NORMALIZE_VERSION, "output_schema": str(CHAT_SCHEMA)},
    )
