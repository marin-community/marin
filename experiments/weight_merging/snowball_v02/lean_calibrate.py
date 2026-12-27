# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Capture expert counts on pinned Goedel training-trace prefixes."""

import logging
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    EVAL_OVERLAP,
    EVAL_OVERLAP_FILE,
    ITERATIONS,
    REPO,
    REVISION,
)
from experiments.weight_merging.snowball_v02.calibrate import Prompt, capture_routes, digest
from experiments.weight_merging.snowball_v02.lean_merge import LEAN_ROUTING
from experiments.weight_merging.snowball_v02.merge import PROMPTS_PER_DOMAIN

TRACES_PER_ITERATION = PROMPTS_PER_DOMAIN // len(ITERATIONS)
MAX_TURNS = 8
MAX_CHARS = 24_000
TRACE_COLUMNS = ("key", "segment", "messages")


def trace_text(messages: list[dict]) -> str:
    turns = []
    for message in messages[:MAX_TURNS]:
        role = message["role"]
        content = message.get("reasoning_content") or message.get("content")
        if role != "system" and content:
            turns.append(f"{role}\n{content}")
    return "\n\n".join(turns)[:MAX_CHARS]


def training_trace_prompts() -> tuple[list[Prompt], dict]:
    hub = HfFileSystem()
    selected = []
    seen = set()
    for iteration in ITERATIONS:
        path = f"{iteration}/train.parquet"
        with hub.open(f"datasets/{REPO}@{REVISION}/{path}", "rb", block_size=4 * 1024 * 1024) as stream:
            rows = pq.ParquetFile(stream).iter_batches(batch_size=8, columns=TRACE_COLUMNS)
            count = 0
            offset = 0
            for batch in rows:
                for row in batch.to_pylist():
                    source_row = offset
                    offset += 1
                    key = row["key"]
                    if not key or key in EVAL_OVERLAP or key in seen or row["segment"] != 0:
                        continue
                    prefix = trace_text(row["messages"])
                    if not prefix or "\n\nassistant\n" not in prefix:
                        continue
                    selected.append(
                        Prompt(f"{path}:{key}", source_row, digest(prefix), [{"role": "user", "content": prefix}])
                    )
                    seen.add(key)
                    count += 1
                    if count == TRACES_PER_ITERATION:
                        break
                if count == TRACES_PER_ITERATION:
                    break
            if count != TRACES_PER_ITERATION:
                raise ValueError(f"Only {count} eligible calibration traces found in {path}")
    return selected, {
        "repo": REPO,
        "revision": REVISION,
        "overlap_manifest": Path(EVAL_OVERLAP_FILE).name,
        "filter": "Unique segment-zero training traces outside the frozen Lean evaluation overlap inventory",
        "max_turns": MAX_TURNS,
        "max_characters": MAX_CHARS,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    prompts, source = training_trace_prompts()
    capture_routes({"lean": prompts}, {"lean": source}, LEAN_ROUTING, "sv02m-lean-calibration")


if __name__ == "__main__":
    main()
