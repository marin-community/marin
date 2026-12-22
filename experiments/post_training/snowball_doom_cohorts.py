# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build frozen Arm A Dr. Doom FTPO training pools and disjoint evaluation cohorts.

Publishes two native task selections under ``s3://marin-us-east-02a/marin/rl-data/task-selection/``:

* ``arm-a-doom-math@<version>`` — Stage 1 math-only training pool (POLARIS) plus frozen
  ``validation.parquet`` (``math16k``, 512 math prompts) and ``panel32k.parquet`` (384 prompts
  across Arm A's five looping domains: math, science, instruction, reasoning, coding).
* ``arm-a-doom-mixed@<version>`` — Stage 2/3 five-domain training pool (math, science,
  instruction, reasoning, coding) plus the exact same frozen ``validation.parquet`` and
  ``panel32k.parquet``.

All prompts are filtered to <= 2,048 tokens under the Snowball tokenizer, deduplicated by
``_panel_keys`` (task id, canonical context, normalized final user message), and strictly
disjoint from ``eval-lite@2026.11.25.1`` and from each other across train / math16k / panel32k.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow.parquet as pq
from finestore.rl.strata import MembershipState, SelectionDefinition, TaskStrata
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.sampling import seeded_order
from transformers import AutoTokenizer
from zephyr.writers import write_parquet_file

from experiments.post_training.snowball_rl import MODEL_ID, MODEL_REVISION
from experiments.post_training.task_curation.selection import (
    PARQUET_BATCH_ROWS,
    TASK_MANIFEST_FILENAME,
    TASK_MANIFEST_SCHEMA,
    TASK_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    _panel_keys,
    _publish_selection,
    _selection_row,
)

BIG_MOCHI_TRAIN = "s3://marin-us-east-02a/marin/rl-data/task-selection/big-mochi/2026.12.15.2459309/train.parquet"
SNOWBALL_100K_TRAIN = "s3://marin-us-east-02a/marin/rl-data/task-selection/snowball-100k/2026.11.25.1/train.parquet"
EVAL_LITE_FULL = "s3://marin-us-east-02a/marin/rl-data/task-selection/eval-lite/2026.11.25.1/full_validation.parquet"
SELECTION_BASE = "s3://marin-us-east-02a/marin/rl-data/task-selection"

PANEL32K_FILENAME = "panel32k.parquet"
DEFAULT_VERSION = "2026.12.22.1"
DEFAULT_SEED = 42
MAX_PROMPT_TOKENS = 2048

MATH16K_COUNT = 512
PANEL32K_COUNTS: dict[str, int] = {
    "math": 64,
    "science": 128,
    "instruction": 64,
    "reasoning": 64,
    "coding": 64,
}

# Map source parquet families onto Arm A's five looping domains.
SOURCE_FAMILY_MAPS: tuple[tuple[str, dict[str, str]], ...] = (
    (
        BIG_MOCHI_TRAIN,
        {
            "polaris": "math",
            "stem_mcqa_rima": "science",
            "ifeval": "instruction",
            "if_calendar": "instruction",
            "reasoning_gym": "reasoning",
        },
    ),
    (
        SNOWBALL_100K_TRAIN,
        {
            "stem": "science",
            "reasoning_gym": "reasoning",
            "competitive_coding": "coding",
        },
    ),
)

DOMAIN_CATEGORIES: dict[str, str] = {
    "math": "scientific_reasoning",
    "science": "scientific_reasoning",
    "instruction": "format",
    "reasoning": "scientific_reasoning",
    "coding": "coding",
}


def _iter_parquet_rows(uri: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with StoragePath(uri).open("rb") as handle:
        pf = pq.ParquetFile(handle)
        for batch in pf.iter_batches(batch_size=PARQUET_BATCH_ROWS):
            rows.extend(batch.to_pylist())
    return rows


def _prompt_token_count(task: TaskSpec, tokenizer: Any) -> int:
    messages = [
        {"role": event.role, "content": event.content} for event in task.context.events if isinstance(event, TextMessage)
    ]
    if not messages:
        return 0
    if getattr(tokenizer, "chat_template", None):
        encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        return len(encoded)
    joined = "\n".join(m["content"] for m in messages)
    return len(tokenizer.encode(joined, add_special_tokens=True)) + 64


def _load_excluded_keys(uri: str) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for row in _iter_parquet_rows(uri):
        task = TaskSpec.model_validate_json(row[TASK_SPEC_COLUMN])
        keys.update(_panel_keys(task).exclusion)
    return keys


def _row_to_record(
    raw_json: str, task: TaskSpec, domain: str, row: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    strata = TaskStrata(
        family=domain,
        aai_category=DOMAIN_CATEGORIES[domain],
        source=str(row.get("source") or task.source.dataset),
        topic=row.get("topic"),
        difficulty=row.get("difficulty"),
        agentic="agentic" in task.tags,
    )
    manifest_row = _selection_row(task, strata, state=MembershipState.ACTIVE).model_copy(
        update={"task_digest": canonical_sha256(json.loads(raw_json))}
    )
    task_row = {TASK_SPEC_COLUMN: raw_json, **manifest_row.strata.model_dump()}
    return task_row, manifest_row.model_dump(mode="json")


def _publish_bundle(
    *,
    name: str,
    version: str,
    train_items: list[tuple[dict[str, Any], dict[str, Any]]],
    math16k_items: list[tuple[dict[str, Any], dict[str, Any]]],
    panel32k_items: list[tuple[dict[str, Any], dict[str, Any]]],
    output_root: str,
    stats: dict[str, Any],
) -> None:
    task_files = (TRAIN_FILENAME, VALIDATION_FILENAME, PANEL32K_FILENAME)
    with TemporaryDirectory(prefix=f"{name}-") as temporary:
        directory = Path(temporary)
        write_parquet_file((item[0] for item in train_items), str(directory / TRAIN_FILENAME), schema=TASK_SCHEMA)
        write_parquet_file((item[0] for item in math16k_items), str(directory / VALIDATION_FILENAME), schema=TASK_SCHEMA)
        write_parquet_file((item[0] for item in panel32k_items), str(directory / PANEL32K_FILENAME), schema=TASK_SCHEMA)
        all_manifest = [item[1] for item in (*train_items, *math16k_items, *panel32k_items)]
        write_parquet_file(all_manifest, str(directory / TASK_MANIFEST_FILENAME), schema=TASK_MANIFEST_SCHEMA)
        definition = SelectionDefinition(
            name=name,
            version=version,
            sampling="Arm A Dr. Doom FTPO decontaminated split (<=2048 prompt tokens, disjoint math16k/panel32k)",
            task_files=task_files,
            active_files=task_files,
        )
        summary = {
            "selection_strata": definition.model_dump(mode="json"),
            "training_rows": len(train_items),
            "training_family_counts": dict(Counter(item[0]["family"] for item in train_items)),
            "validation_rows": len(math16k_items),
            "validation_family_counts": dict(Counter(item[0]["family"] for item in math16k_items)),
            "panel32k_rows": len(panel32k_items),
            "panel32k_family_counts": dict(Counter(item[0]["family"] for item in panel32k_items)),
            "build_stats": stats,
        }
        _publish_selection(directory, output_root, task_files, summary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--selection-base", default=SELECTION_BASE)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    excluded_keys = _load_excluded_keys(EVAL_LITE_FULL)
    print(f"Loaded {len(excluded_keys)} exclusion keys from {EVAL_LITE_FULL}", flush=True)

    seen_keys: set[tuple[str, str]] = set(excluded_keys)
    by_domain: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = {domain: [] for domain in PANEL32K_COUNTS}
    stats: dict[str, int] = Counter()

    for uri, family_map in SOURCE_FAMILY_MAPS:
        rows = _iter_parquet_rows(uri)
        print(f"Scanning {len(rows)} rows from {uri}", flush=True)
        for row in rows:
            domain = family_map.get(str(row.get("family", "")))
            if domain is None:
                stats["skipped_family"] += 1
                continue
            raw_json = row[TASK_SPEC_COLUMN]
            task = TaskSpec.model_validate_json(raw_json)
            keys = _panel_keys(task).exclusion
            if not seen_keys.isdisjoint(keys):
                stats["skipped_overlap_or_dup"] += 1
                continue
            if _prompt_token_count(task, tokenizer) > MAX_PROMPT_TOKENS:
                stats["skipped_over_2048_tokens"] += 1
                continue
            seen_keys.update(keys)
            task_row, manifest_row = _row_to_record(raw_json, task, domain, row)
            by_domain[domain].append((task.id, task_row, manifest_row))
            stats[f"admitted_{domain}"] += 1

    math16k_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    panel32k_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    train_by_domain: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}

    for domain, panel_count in PANEL32K_COUNTS.items():
        ordered = sorted(by_domain[domain], key=lambda item: seeded_order(item[0], args.seed))
        need = panel_count + (MATH16K_COUNT if domain == "math" else 0)
        if len(ordered) <= need:
            raise ValueError(f"Domain {domain} has only {len(ordered)} eligible tasks; need > {need}")
        cursor = 0
        if domain == "math":
            math16k_items = [(t, m) for _, t, m in ordered[:MATH16K_COUNT]]
            cursor = MATH16K_COUNT
        panel32k_items.extend((t, m) for _, t, m in ordered[cursor : cursor + panel_count])
        cursor += panel_count
        train_by_domain[domain] = [(t, m) for _, t, m in ordered[cursor:]]

    math_train = train_by_domain["math"]
    mixed_train = [item for domain in PANEL32K_COUNTS for item in train_by_domain[domain]]

    math_root = f"{args.selection_base.rstrip('/')}/arm-a-doom-math/{args.version}"
    mixed_root = f"{args.selection_base.rstrip('/')}/arm-a-doom-mixed/{args.version}"

    _publish_bundle(
        name="arm-a-doom-math",
        version=args.version,
        train_items=math_train,
        math16k_items=math16k_items,
        panel32k_items=panel32k_items,
        output_root=math_root,
        stats=dict(stats),
    )
    print(
        f"Published {math_root} (train={len(math_train)}, math16k={len(math16k_items)}, panel32k={len(panel32k_items)})",
        flush=True,
    )

    _publish_bundle(
        name="arm-a-doom-mixed",
        version=args.version,
        train_items=mixed_train,
        math16k_items=math16k_items,
        panel32k_items=panel32k_items,
        output_root=mixed_root,
        stats=dict(stats),
    )
    print(
        f"Published {mixed_root} "
        f"(train={len(mixed_train)}, math16k={len(math16k_items)}, panel32k={len(panel32k_items)})",
        flush=True,
    )
    print(
        json.dumps({"stats": dict(stats), "train_by_domain": {k: len(v) for k, v in train_by_domain.items()}}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
