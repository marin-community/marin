# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Strandset-Rust-v1 synthetic Rust tasks over real crates.

Each training row names one task category and records a structured input that
holds the crate code context plus the task's own fields, and a structured output
that holds the recorded answer. The converter renders both records as labeled text
so the conversation keeps the crate context, the request and the answer.
"""

import ast
import json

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

SOURCE_NAME = "strandset-rust"
HF_DATASET_ID = "Fortytwo-Network/Strandset-Rust-v1"
HF_REVISION = "0a8d223302712a2b34a6ad4ce1fd679031894b3d"
STAGES = ["data/train-00000-of-00001.parquet"]
COUNTER_PREFIX = f"{SOURCE_NAME}/chat"
TRANSFORM_VERSION = "2026.12.26.1"
CODE_KEYS = frozenset({"code", "code_before", "buggy_code"})


def _record(value: object) -> dict:
    """Decode one structured field.

    The uploader writes some categories as JSON objects and others as Python
    mapping reprs, so a JSON failure falls back to the literal evaluator. The
    fallback is counted so a format change in the source stays visible.
    """
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Strandset fields must hold one structured record")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/parsed_by_literal_eval", 1)
        parsed = ast.literal_eval(value)
    if not isinstance(parsed, dict):
        raise ValueError("Strandset fields must decode to a mapping")
    return parsed


def _labeled(key: str, value: object) -> str:
    label = key.replace("_", " ").capitalize()
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    if key in CODE_KEYS or "\n" in text:
        return f"{label}:\n```rust\n{text}\n```"
    return f"{label}: {text}"


def _render(fields: dict) -> str:
    return "\n\n".join(_labeled(key, value) for key, value in fields.items())


def row_to_chat_doc(row: dict) -> list[dict]:
    category = row.get("task_category") or "unknown"
    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/category/{category}", 1)
    try:
        inputs = _record(row.get("input_data"))
        outputs = _record(row.get("output_data"))
    except (TypeError, ValueError, SyntaxError):
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/unparsed_filtered", 1)
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/unparsed_filtered/{category}", 1)
        return []
    context = inputs.pop("code_context", None)
    prompt = f"Rust task: {category.replace('_', ' ')}."
    if inputs:
        prompt = f"{prompt}\n\n{_render(inputs)}"
    if isinstance(context, str) and context.strip():
        prompt = f"{prompt}\n\nCode context:\n```rust\n{context.strip()}\n```"
    if not outputs:
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/missing_answer_filtered", 1)
        return []
    answer = _render(outputs)
    return checked_openai_chat_document(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        HF_DATASET_ID,
        counter_prefix=COUNTER_PREFIX,
    )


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


def strandset_rust_chat_normalize_steps() -> tuple[StepSpec, ...]:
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
