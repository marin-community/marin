# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-render pinned closure semantics with Mochi tokens in the target region."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for
from skyrl_gym.closure_task import ClosurePrompt
from skyrl_gym.rollout_specs import rollout_spec
from skyrl_gym.source_task import source_task
from skyrl_train.dataset.tasks import TASK_ROLLOUT_COLUMN
from skyrl_train.inference_engines.chat_template import assistant_prefix_token_ids
from taskcompendium.models import Source
from transformers import AutoTokenizer, PreTrainedTokenizerBase

SOURCE_REPOSITORY = "open-athena/Complex-Closure-RLVR-Snowball-67B-A2B-Artifacts"
SOURCE_REVISION = "d62ce3939fa900b2dad9344428bb7ac16917127a"
SOURCE_DIRECTORY = "artifacts/data/closure-native-tool-tokens-v6"
TOKENIZER_REPOSITORY = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
EXPECTED_CASES = {"train": 59_094, "validation": 14_784}
EXPECTED_SOURCE_TASKS = {"train": 2_814, "validation": 704}
MAX_WRITTEN_BYTES = 2**30
SESSION = {
    "task_session": "structure_closure",
    "max_turns": 1,
    "max_total_tokens": 32_768,
    "model_turn_timeout": 180.0,
    "tool_turn_timeout": 30.0,
    "total_turn_timeout": 240.0,
    "attempt_timeout": 300.0,
    "verifier_timeout": 30.0,
    "cleanup_timeout": 30.0,
}


def rendered_case(row: dict, tokenizer: PreTrainedTokenizerBase) -> dict:
    """Preserve case semantics and replace every historical model-token field."""
    messages = [{"role": "user", "content": row["instruction"]}, {"role": "assistant", "content": row["prefix"]}]
    tokens = assistant_prefix_token_ids(
        tokenizer,
        messages,
        {
            "extra_body": {"continue_final_message": True, "add_generation_prompt": False},
            "chat_template_kwargs": {"enable_thinking": True},
        },
    )
    if len(tokens) + 1024 > 32_768:
        raise ValueError(f"Closure case exceeds the registered context budget: {row["case_id"]}")
    contract = ClosurePrompt(
        prompt_token_ids=tuple(tokens),
        prefix=row["prefix"],
        expected=row["expected"],
        format=row["format"],
        family=row["family"],
        control=row["control"],
    )
    # No historical token IDs or Snowball responses enter the new private contract.
    source = Source(
        dataset="mochi-structure-closure",
        revision=SOURCE_REVISION,
        row=row["case_id"],
        importer_revision="mochi-native-v1",
    )
    task = source_task(messages[:-1], contract.model_dump(mode="json"), {}, source)
    lowered = rollout_spec(task, SESSION)
    return {
        "case_id": row["case_id"],
        "source_task_id": row["task_id"],
        "family": row["family"],
        "control": row["control"],
        "split": row["split"],
        "prompt_token_sha256": hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
        TASK_ROLLOUT_COLUMN: lowered.model_dump_json(),
    }


def render(output: str) -> dict:
    """Render the pinned source splits; never select examples by model outcome."""
    filesystem, key = filesystem_for(output)
    if filesystem.exists(key):
        raise FileExistsError(f"Refuse to overwrite a closure dataset: {output}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPOSITORY, revision=TOKENIZER_REVISION)
    if not tokenizer.chat_template:
        raise ValueError("Pinned Mochi tokenizer lacks its training chat template")
    manifest = {
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "tokenizer_repository": TOKENIZER_REPOSITORY,
        "tokenizer_revision": TOKENIZER_REVISION,
        "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "counts": {},
        "families": {},
        "files": {},
    }
    task_ids = {}
    written = 0
    with TemporaryDirectory(prefix="mochi-closure-render-") as directory:
        for split in ("train", "validation"):
            source_path = hf_hub_download(
                SOURCE_REPOSITORY,
                f"{SOURCE_DIRECTORY}/{split}.jsonl",
                revision=SOURCE_REVISION,
                repo_type="dataset",
            )
            families = Counter()
            case_ids = set()
            task_ids[split] = set()
            destination = Path(directory) / f"{split}.parquet"
            batch = []
            writer = None
            try:
                with open(source_path) as source:
                    for line in source:
                        row = json.loads(line)
                        if row["split"] != split or row["case_id"] in case_ids:
                            raise ValueError("Source split or case identity is inconsistent")
                        case_ids.add(row["case_id"])
                        task_ids[split].add(row["task_id"])
                        families[row["family"]] += 1
                        batch.append(rendered_case(row, tokenizer))
                        if len(batch) == 128:
                            table = pa.Table.from_pylist(batch)
                            if writer is None:
                                writer = pq.ParquetWriter(destination, table.schema)
                            writer.write_table(table)
                            batch.clear()
                    if batch:
                        table = pa.Table.from_pylist(batch)
                        if writer is None:
                            writer = pq.ParquetWriter(destination, table.schema)
                        writer.write_table(table)
            finally:
                if writer is not None:
                    writer.close()
            if len(case_ids) != EXPECTED_CASES[split] or len(task_ids[split]) != EXPECTED_SOURCE_TASKS[split]:
                raise ValueError(
                    f"Pinned source counts changed: {split}, cases={len(case_ids)}, tasks={len(task_ids[split])}"
                )
            size = destination.stat().st_size
            written += size
            if written > MAX_WRITTEN_BYTES:
                raise RuntimeError("Rendered data exceeded the1GiB preparation bound")
            manifest["counts"][split] = {"cases": len(case_ids), "source_tasks": len(task_ids[split])}
            manifest["families"][split] = dict(families)
            with destination.open("rb") as stored:
                digest = hashlib.file_digest(stored, "sha256").hexdigest()
            manifest["files"][split] = {"bytes": size, "sha256": digest}
            with (
                destination.open("rb") as source,
                filesystem.open(key.rstrip("/") + f"/{split}.parquet", "wb") as target,
            ):
                while chunk := source.read(2**20):
                    target.write(chunk)
    overlap = task_ids["train"] & task_ids["validation"]
    if overlap:
        raise ValueError(f"Train/validation source-task overlap: {len(overlap)}")
    manifest["source_task_overlap"] = 0
    manifest["source_task_ids_sha256"] = {
        split: hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() for split, ids in task_ids.items()
    }
    with filesystem.open(key.rstrip("/") + "/manifest.json", "w") as target:
        json.dump(manifest, target, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    print(json.dumps(render(parser.parse_args().output), indent=2))


if __name__ == "__main__":
    main()
