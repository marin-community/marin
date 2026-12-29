# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""McEval C programs paired with Clang 17 assembly for four CPU targets.

Every row holds one C function and its assembly at one optimization level for
x86-64, ARM Linux, RISC-V and ARM Apple. Each target becomes its own
translation conversation so the recorded assembly for each architecture is kept.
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

SOURCE_NAME = "mceval-asm"
HF_DATASET_ID = "murodbek/mceval_asm"
HF_REVISION = "9e8d0e485f672cfab902a47f11c7c53950d6d40a"
STAGES = [f"data/{level}-00000-of-00001.parquet" for level in ("O0", "O2", "O3", "Ofast", "Os", "Oz", "Og")]
TARGETS = (
    ("x86", "x86-64 assembly in Intel syntax"),
    ("arm_linux", "AArch64 assembly for Linux"),
    ("riscv", "RISC-V assembly"),
    ("arm_apple", "AArch64 assembly for Apple platforms"),
)
COUNTER_PREFIX = f"{SOURCE_NAME}/chat"
TRANSFORM_VERSION = "2026.12.26.1"


def row_to_chat_docs(row: dict) -> list[dict]:
    source = row.get("source_code")
    if not isinstance(source, str) or not source.strip():
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_source_filtered", 1)
        return []
    documents: list[dict] = []
    for column, description in TARGETS:
        assembly = row.get(column)
        if not isinstance(assembly, str) or not assembly.strip():
            counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_target/{column}", 1)
            continue
        prompt = f"Translate the following C function to {description}.\n\n" f"```c\n{source.strip()}\n```"
        documents.extend(
            checked_openai_chat_document(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": assembly.strip()}],
                HF_DATASET_ID,
                counter_prefix=COUNTER_PREFIX,
            )
        )
    return documents


def transform_chat(input_path: str, output_path: str) -> ConvertedChatData:
    files = sorted(prefix_join(input_path, stage) for stage in STAGES)
    pipeline = (
        Dataset.from_list(files)
        .flat_map(load_parquet)
        .flat_map(row_to_chat_docs)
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


def mceval_asm_chat_normalize_steps() -> tuple[StepSpec, ...]:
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
