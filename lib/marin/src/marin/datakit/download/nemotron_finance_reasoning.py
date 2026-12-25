# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA Nemotron document-grounded financial reasoning SFT conversations.

Each row asks a finance question grounded in an SEC filing excerpt. The assistant
reply keeps its separately recorded reasoning trace alongside the final answer.
"""

from fray.types import ResourceConfig
from rigging.filesystem.storage_path import prefix_join
from zephyr import counters
from zephyr.dataset import Dataset
from zephyr.readers import load_jsonl

from marin.datakit.chat_normalize import ConvertedChatData
from marin.datakit.download.chat_source_steps import chat_source_steps, write_converted_chat_rows
from marin.datakit.download.huggingface import download_hf_step
from marin.datakit.download.rollout_transforms import checked_openai_chat_document
from marin.execution.step_spec import StepSpec

SOURCE_NAME = "nemotron-finance-reasoning"
HF_DATASET_ID = "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1"
HF_REVISION = "292812d664c918bcd2e9103a4b17ed6883ae8458"
DATA_FILE = "final_result_sft_kept.jsonl"
COUNTER_PREFIX = "nemotron_finance_reasoning/chat"
TRANSFORM_VERSION = "2026.12.25.1"


def row_to_chat_doc(row: dict) -> list[dict]:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_messages_filtered", 1)
        return []
    metadata = row.get("metadata")
    source_id = metadata.get("uuid") if isinstance(metadata, dict) else None
    if not isinstance(source_id, str) or not source_id:
        source_id = None
    return checked_openai_chat_document(
        messages,
        HF_DATASET_ID,
        counter_prefix=COUNTER_PREFIX,
        source_id=source_id,
    )


def transform_chat(input_path: str, output_path: str) -> ConvertedChatData:
    rows = Dataset.from_list([prefix_join(input_path, DATA_FILE)]).flat_map(load_jsonl).flat_map(row_to_chat_doc)
    return write_converted_chat_rows(
        rows,
        output_path,
        context_name="nemotron-finance-chat-transform",
        resources=ResourceConfig(cpu=1, ram="8g"),
    )


def nemotron_finance_reasoning_chat_normalize_steps() -> tuple[StepSpec, ...]:
    download = download_hf_step(
        f"raw/{SOURCE_NAME}",
        hf_dataset_id=HF_DATASET_ID,
        revision=HF_REVISION,
        hf_urls_glob=[DATA_FILE],
    )
    return chat_source_steps(
        source_name=SOURCE_NAME,
        download=download,
        transform=transform_chat,
        transform_version=TRANSFORM_VERSION,
    )
