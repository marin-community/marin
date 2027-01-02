# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Census the stochastic-ML instances in fineenvs_v2 for the #12725 repair.

The run graded stochastic answers (model-training and split-dependent statistics) against one
undisclosed reference pipeline, so the same prompt scores differently across repetitions. This
one-off script downloads the pinned upstream tasks, flags every stochastic instance, and matches
the retained instance ids by question text so the repaired release can drop the right rows.
It reads no retained rollout text beyond the compact question index.
"""

import argparse
import hashlib
import json
import os
import re
import urllib.request
from collections import Counter

import fsspec
import pyarrow.parquet as pq

STOCHASTIC = re.compile(
    r"\b(train a|train the|train your|train_test_split|random_state|train/test split|"
    r"train-train split|machine learning|neural network|\bANN\b|decision tree|k-?means|"
    r"random forest|linear regression|logistic regression|classification report|"
    r"confusion matrix|precision|recall|f1[- ]?score|gradient descent|epoch|"
    r"cross[- ]?validation|k-?fold|clustering|PCA)\b",
    re.IGNORECASE,
)


def question(text: str) -> str | None:
    match = re.search(r"Question:\s*\n(.*?)\n\s*Work it out", text, re.DOTALL)
    return match.group(1).strip() if match else None


def download(url: str, dest: str) -> None:
    request = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request) as response, open(dest, "wb") as stream:
        stream.write(response.read())


def row_text(row: dict) -> str:
    """The prompt-bearing field of one upstream task row, however the release nests it."""
    if isinstance(row, str):
        return row
    parts = []
    for value in row.values():
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict | list):
            parts.append(json.dumps(value, default=str))
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, help="URI of the retained-questions JSONL index")
    parser.add_argument("--output", required=True, help="Local or object URI for the census report")
    parser.add_argument("--upstream-revision", default="main", help="FWeindel/validated-tasks revision")
    args = parser.parse_args()

    with fsspec.open(args.index, "rt") as stream:
        retained = [json.loads(line) for line in stream]
    by_question = {entry["question"]: entry for entry in retained}

    api = "https://huggingface.co/api/datasets/FWeindel/validated-tasks/tree"
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = urllib.request.Request(
        f"{api}/{args.upstream_revision}/old_pipeline/fineenvs_v2?recursive=true", headers=headers
    )
    with urllib.request.urlopen(request) as response:
        entries = json.loads(response.read())
    parquet = next(entry["path"] for entry in entries if entry["path"].endswith("tasks.parquet"))
    url = f"https://huggingface.co/datasets/FWeindel/validated-tasks/resolve/{args.upstream_revision}/{parquet}"
    download(url, "/tmp/fineenvs_tasks.parquet")

    parquet_file = pq.ParquetFile("/tmp/fineenvs_tasks.parquet")
    print("columns:", parquet_file.schema_arrow.names)
    total = parquet_file.metadata.num_rows
    print("upstream rows:", total)

    flagged = []
    counts: Counter = Counter()
    matched: set[str] = set()
    row_digests = []
    position = 0
    first_row = None
    for batch in parquet_file.iter_batches(batch_size=200):
        records = batch.to_pylist()
        if first_row is None and records:
            first_row = json.dumps(records[0], default=str)[:2000]
            print("first row (truncated):", first_row)
        for row in records:
            text = row_text(row)
            prompt_question = question(text)
            digest = hashlib.sha256((prompt_question or text).encode()).hexdigest()[:16]
            task_id = str(row.get("id") or row.get("task_id") or row.get("uuid") or digest)
            row_digests.append({"row": position, "task_id": task_id, "question_sha": digest})
            if prompt_question is not None:
                if prompt_question in by_question:
                    matched.add(prompt_question)
                if STOCHASTIC.search(prompt_question):
                    counts["stochastic_ml_prompt"] += 1
                    flagged.append(
                        {
                            "row": position,
                            "task_id": task_id,
                            "question": prompt_question[:300],
                            "matched_instance": by_question.get(prompt_question, {}).get("instance_id"),
                        }
                    )
            position += 1
    report = {
        "upstream_tasks": total,
        "retained_instances": len(retained),
        "matched_instances": len(matched),
        "unmatched_retained": sorted(entry["instance_id"] for entry in retained if entry["question"] not in matched),
        "counts": dict(counts),
        "flagged": flagged,
        "row_digests": row_digests,
    }
    with fsspec.open(args.output, "w") as stream:
        stream.write(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("flagged", "row_digests")}, indent=1))
    print("flagged rows:", len(flagged))


if __name__ == "__main__":
    main()
