# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""McEval-Instruct multilingual instruction/solution pairs.

One JSON array holds the whole corpus; each record names its language and
records one instruction and the solution written for it. The language field is
counted per row so the mixture can be audited even though every language is
converted.
"""

import json

from fray.types import ResourceConfig
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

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

SOURCE_NAME = "mceval-instruct"
HF_DATASET_ID = "Multilingual-Multimodal-NLP/McEval-Instruct"
HF_REVISION = "57bd46727e49ac3e2890218a146d35c2454a8496"
STAGES = ["McEval-Instruct.json"]
COUNTER_PREFIX = f"{SOURCE_NAME}/chat"
TRANSFORM_VERSION = "2026.12.26.1"


def read_records(path: str):
    """Yield each record of the single JSON array in the pinned download."""
    with StoragePath(path).open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError("McEval-Instruct payload must be one JSON array of records")
    yield from records


def row_to_chat_doc(row: dict) -> list[dict]:
    instruction = row.get("instruction")
    output = row.get("output")
    if not isinstance(instruction, str) or not instruction.strip() or not isinstance(output, str) or not output.strip():
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_text_filtered", 1)
        return []
    language = row.get("language") or "unknown"
    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/language/{language}", 1)
    return checked_openai_chat_document(
        [{"role": "user", "content": instruction.strip()}, {"role": "assistant", "content": output.strip()}],
        HF_DATASET_ID,
        counter_prefix=COUNTER_PREFIX,
    )


def transform_chat(input_path: str, output_path: str) -> ConvertedChatData:
    files = [prefix_join(input_path, stage) for stage in STAGES]
    pipeline = (
        Dataset.from_list(files)
        .flat_map(read_records)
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


def mceval_instruct_chat_normalize_steps() -> tuple[StepSpec, ...]:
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
