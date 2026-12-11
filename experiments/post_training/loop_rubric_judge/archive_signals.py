# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reuse #105 verdicts only when task identity and sampled response text match."""

import json
from collections import defaultdict
from dataclasses import dataclass

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from experiments.post_training.loop_rubric_judge.judge import BASE_CATEGORIES, Category, SignalSource, parse_categories
from experiments.post_training.loop_rubric_judge.sources import REPOSITORIES
from experiments.post_training.loop_rubric_judge.trace_input import TraceInput


@dataclass(frozen=True)
class ArchivedVerdict:
    source: str
    context: str
    categories: dict[str, Category]


ArchiveKey = tuple[str, str, int | None, str]


def archived_verdicts(token: str) -> dict[ArchiveKey, list[ArchivedVerdict]]:
    """Index valid archived verdicts, retaining the exact HF file and row pointer."""
    repo, revision = REPOSITORIES["105"]
    result = defaultdict(list)
    for name in HfApi(token=token).list_repo_files(repo, repo_type="dataset", revision=revision):
        if "/judge-traces/" not in name or not name.endswith(".parquet"):
            continue
        path = hf_hub_download(repo, name, repo_type="dataset", revision=revision, token=token)
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                payload = json.loads(row["payload_json"])
                saved = payload.get("result") or {}
                verdict = saved.get("verdict")
                if not saved.get("error") and verdict:
                    categories = parse_categories(json.dumps(verdict), BASE_CATEGORIES, SignalSource.ARCHIVED_105)
                    key = (
                        name.split("/judge-traces/")[0],
                        payload["phase"],
                        payload.get("global_step"),
                        payload["trajectory_id"],
                    )
                    context = "\n".join(message["content"] for message in payload["messages"])
                    if "[... middle elided for length ...]" not in context:
                        result[key].append(
                            ArchivedVerdict(f"hf://datasets/{repo}@{revision}/{name}#row={offset}", context, categories)
                        )
                offset += 1
    return dict(result)


def matching_verdict(
    index: dict[ArchiveKey, list[ArchivedVerdict]],
    run: str,
    attempt: dict,
    trace: TraceInput,
) -> ArchivedVerdict | None:
    """Match every sampled assistant turn; pick the first archived call deterministically."""
    step = attempt["policy_step"] if attempt["phase"] == "train" else attempt["evaluation_step"]
    identity = f"{attempt['native_uid']}_{attempt['repetition_index']}"
    if attempt["phase"] == "eval":
        evaluation = attempt["evaluation"] or ""
        original_step = None if step == -1 else step
        identity = f"eval-{original_step}-{len(evaluation)}-{evaluation}-{identity}"
        step = original_step
    candidates = index.get((run, attempt["phase"], step, identity), [])
    matches = [
        candidate
        for candidate in candidates
        if trace.assistant_texts and all(text and text in candidate.context for text in trace.assistant_texts)
    ]
    return min(matches, key=lambda candidate: candidate.source) if matches else None
