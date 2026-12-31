# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Magicoder OSS-Instruct self-instruct programming problems.

Each row pairs a problem generated from a real open-source seed snippet with its
recorded solution. The row's language tag is counted so drops stay auditable.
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

SOURCE_NAME = "magicoder-oss-instruct"
HF_DATASET_ID = "ise-uiuc/Magicoder-OSS-Instruct-75K"
HF_REVISION = "5f839b1f368a76b161028bb9edff055db34022b2"
STAGES = ["data-oss_instruct-decontaminated.jsonl"]
COUNTER_PREFIX = f"{SOURCE_NAME}/chat"
TRANSFORM_VERSION = "2026.12.26.1"


def row_to_chat_doc(row: dict) -> list[dict]:
    language = row.get("lang") or "unknown"
    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/language/{language}", 1)
    problem = row.get("problem")
    solution = row.get("solution")
    if not isinstance(problem, str) or not problem.strip() or not isinstance(solution, str) or not solution.strip():
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_text_filtered", 1)
        return []
    seed = row.get("seed")
    prompt = problem
    if isinstance(seed, str) and seed.strip():
        prompt = f"{problem}\n\nCode context:\n```{language}\n{seed}\n```"
    return checked_openai_chat_document(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": solution}],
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


def magicoder_oss_instruct_chat_normalize_steps() -> tuple[StepSpec, ...]:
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
