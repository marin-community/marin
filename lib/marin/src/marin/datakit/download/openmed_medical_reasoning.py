# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenMed medical reasoning SFT conversations with recorded Qwen thinking traces."""

from fray.types import ResourceConfig
from rigging.filesystem.storage_path import prefix_join
from zephyr import counters
from zephyr.dataset import Dataset

from marin.datakit.chat_normalize import ConvertedChatData
from marin.datakit.download.chat_source_steps import chat_source_steps, write_converted_chat_rows
from marin.datakit.download.huggingface import download_hf_step
from marin.datakit.download.rollout_transforms import (
    checked_openai_chat_document,
    load_parquet_batched,
)
from marin.execution.step_spec import StepSpec

SOURCE_NAME = "openmed-medical-reasoning"
HF_DATASET_ID = "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B"
HF_REVISION = "db51f6732de971c551ce6235a2c617ed8bc91a47"
DATA_GLOB = "data/train-*.parquet"
COUNTER_PREFIX = "openmed_medical_reasoning/chat"
TRANSFORM_VERSION = "2026.12.25.1"


def row_to_chat_doc(row: dict) -> list[dict]:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_messages_filtered", 1)
        return []
    return checked_openai_chat_document(
        messages,
        HF_DATASET_ID,
        counter_prefix=COUNTER_PREFIX,
    )


def transform_chat(input_path: str, output_path: str) -> ConvertedChatData:
    rows = (
        Dataset.from_files(prefix_join(input_path, DATA_GLOB)).flat_map(load_parquet_batched).flat_map(row_to_chat_doc)
    )
    return write_converted_chat_rows(
        rows,
        output_path,
        context_name="openmed-medical-reasoning-chat-transform",
        resources=ResourceConfig(cpu=1, ram="8g"),
    )


def openmed_medical_reasoning_chat_normalize_steps() -> tuple[StepSpec, ...]:
    download = download_hf_step(
        f"raw/{SOURCE_NAME}",
        hf_dataset_id=HF_DATASET_ID,
        revision=HF_REVISION,
        hf_urls_glob=[DATA_GLOB],
    )
    return chat_source_steps(
        source_name=SOURCE_NAME,
        download=download,
        transform=transform_chat,
        transform_version=TRANSFORM_VERSION,
    )
