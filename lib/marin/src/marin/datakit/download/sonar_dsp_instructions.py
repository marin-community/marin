# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sonar DSP instructions whose recorded answers contain MATLAB code.

The uploader records an enhanced prompt and an enhanced completion per row. Only
rows whose completion holds a fenced MATLAB block are converted; the rest are
JSON theory text or Python programs.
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

SOURCE_NAME = "sonar-dsp-instructions"
HF_DATASET_ID = "ALEXJMATHEW/adaption-sonar-dsp-instructions"
HF_REVISION = "d92c5f558957f70eac117da541c3fbd4f57bafce"
STAGES = ["data/train_0.jsonl"]
COUNTER_PREFIX = f"{SOURCE_NAME}/chat"
TRANSFORM_VERSION = "2026.12.26.1"


def row_to_chat_doc(row: dict) -> list[dict]:
    prompt = row.get("enhanced_prompt")
    completion = row.get("enhanced_completion")
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(completion, str):
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_text_filtered", 1)
        return []
    if "```matlab" not in completion.lower():
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/no_matlab_code_filtered", 1)
        return []
    return checked_openai_chat_document(
        [{"role": "user", "content": prompt.strip()}, {"role": "assistant", "content": completion.strip()}],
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
        resources=ResourceConfig(cpu=1, ram="4g"),
    ).execute(pipeline)
    return ConvertedChatData(output_dir=output_path, counters=dict(outcome.counters))


def sonar_dsp_instructions_chat_normalize_steps() -> tuple[StepSpec, ...]:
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
