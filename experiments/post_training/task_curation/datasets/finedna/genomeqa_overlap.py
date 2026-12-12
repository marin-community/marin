# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild genomeqa_holdouts.json from the pinned FineDNA and GenomeQA shards.

Run `uv run python -m experiments.post_training.task_curation.datasets.finedna.genomeqa_overlap`.
The audit reads three public shards through the Hugging Face cache and checks
their contents before writing the matches and revision pins.

Review the changes and bump the recipe version when updating a pin.
"""

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256, parquet_rows
from taskcompendium.importers.genomeqa import FORMAT_BY_SHA256
from taskcompendium.pipeline.sources import raw_input_sha256

TASK_GROUP = "genomeqa"
HOLDOUT_FILE = Path(__file__).with_name("genomeqa_holdouts.json")
FINEDNA_REPO = "HuggingFaceBio/FineDNA"
SHARD = "rl/mix/train-00000-of-00001.parquet"
RELEASE = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"
MIX_SHA256 = "0ca179bd7e0d03f33f870a522a2bc94f78784bff114a6e8d3e85366e67167b45"
EVAL_REPO = "HuggingFaceBio/genomeqa"
EVAL_REVISION = "e655e415fa30681dddbaf4acc182bcbd8ac41943"
MIN_BASES = 50
EVAL_SPAN = re.compile(rf"[ACGTN]{{{MIN_BASES},}}")
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


class EvaluationInput(NamedTuple):
    sequence: str
    split: str
    row: int


def evaluation_index(evaluation: Mapping[str, Iterable[dict]]) -> dict[str, list[EvaluationInput]]:
    """Index both orientations by prefix, retaining full spans and all matching row numbers."""
    prefixes: dict[str, list[EvaluationInput]] = defaultdict(list)
    for split, rows in evaluation.items():
        for index, row in enumerate(rows):
            text = "\n".join((row["question"], *row["options"])).upper()
            for span in EVAL_SPAN.findall(text):
                for sequence in (span, span.translate(COMPLEMENT)[::-1]):
                    prefixes[sequence[:MIN_BASES]].append(EvaluationInput(sequence, split, index))
    return prefixes


def holdouts(training: Iterable[dict], evaluation: Mapping[str, Iterable[dict]]) -> dict[str, list[int]]:
    """Find complete evaluation inputs anywhere in a training prompt, including its options."""
    prefixes = evaluation_index(evaluation)
    result = {}
    for row in training:
        if row["task_group"] != TASK_GROUP:
            continue
        text = "\n".join(turn["content"] for turn in row["prompt"]).upper()
        matches = set()
        for start in range(len(text) - MIN_BASES + 1):
            for candidate in prefixes.get(text[start : start + MIN_BASES], ()):
                if not text.startswith(candidate.sequence, start):
                    continue
                if candidate.split != "binary":
                    raise ValueError(f"Extend the holdout format to record {candidate.split}/train:{candidate.row}")
                matches.add(candidate.row)
        if matches:
            result[raw_input_sha256({"prompt": row["prompt"]})] = sorted(matches)
    return result


def training_rows(path: str) -> Iterator[dict]:
    """Yield the task group and prompt of each FineDNA row in shard order."""
    with pq.ParquetFile(path) as shard:
        for batch in shard.iter_batches(columns=["task_group", "prompt"], batch_size=64, use_threads=False):
            yield from batch.to_pylist()


def main() -> None:
    mix = hf_hub_download(FINEDNA_REPO, SHARD, repo_type="dataset", revision=RELEASE)
    if file_sha256(StoragePath(mix)) != MIX_SHA256:
        raise ValueError("Expected the pinned FineDNA RL mix")
    evaluation = {}
    for split in ("binary", "mcq"):
        filename = f"{split}/train-00000-of-00001.parquet"
        path = StoragePath(hf_hub_download(EVAL_REPO, filename, repo_type="dataset", revision=EVAL_REVISION))
        if FORMAT_BY_SHA256.get(file_sha256(path)) != split:
            raise ValueError(f"Expected the pinned GenomeQA {split} evaluation shard")
        evaluation[split] = parquet_rows(path, columns=("question", "options"))
    entries = holdouts(training_rows(mix), evaluation)
    # Keep one prompt per line so changes to a match are easy to review.
    lines = (f'    "{digest}": {json.dumps(indices)}' for digest, indices in sorted(entries.items()))
    HOLDOUT_FILE.write_text(
        f'{{\n  "finedna_revision": "{RELEASE}",\n  "genomeqa_revision": "{EVAL_REVISION}",\n'
        '  "binary_rows_by_prompt": {\n' + ",\n".join(lines) + "\n  }\n}\n"
    )


if __name__ == "__main__":
    main()
