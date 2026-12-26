#!/usr/bin/env python3
"""Measure the two SWE-smith releases in-region: row counts, images, and rows the converter rejects."""

from __future__ import annotations

import json
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from experiments.post_training.task_curation.datasets.swesmith_languages import (
    GO_COUNT,
    GO_REPO,
    GO_REVISION,
    JAVA_COUNT,
    JAVA_REPO,
    JAVA_REVISION,
    PROFILES,
    _find_rejection,
    _repository_key,
)

RELEASES = (
    ("java", JAVA_REPO, JAVA_REVISION, JAVA_COUNT, ("data/train-00000-of-00003.parquet", "data/train-00001-of-00003.parquet", "data/train-00002-of-00003.parquet")),
    ("go", GO_REPO, GO_REVISION, GO_COUNT, ("data/train-00000-of-00001.parquet",)),
)


def measure(language: str, repo: str, revision: str, expected: int, files: tuple[str, ...]) -> dict:
    images: Counter[str] = Counter()
    repositories: Counter[str] = Counter()
    rejections: Counter[str] = Counter()
    empty_issue = 0
    rows = 0
    for name in files:
        path = hf_hub_download(repo_id=repo, filename=name, revision=revision, repo_type="dataset")
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512, columns=["instance_id", "repo", "image_name", "FAIL_TO_PASS", "PASS_TO_PASS", "patch", "problem_statement"]
        ):
            for row in batch.to_pylist():
                rows += 1
                images[row["image_name"]] += 1
                repositories[row["repo"]] += 1
                if not str(row.get("problem_statement") or "").strip():
                    empty_issue += 1
                defect = _find_rejection(row, language)
                if defect is not None:
                    rejections[defect] += 1
    listed = sum(1 for repo_id in repositories if _repository_key(repo_id) in PROFILES[language])
    return {
        "language": language,
        "repo": repo,
        "revision": revision,
        "rows": rows,
        "expected_rows": expected,
        "distinct_images": len(images),
        "distinct_repositories": len(repositories),
        "repositories_listed_by_release": listed,
        "rows_without_issue_text": empty_issue,
        "rejections": dict(rejections),
        "largest_images": images.most_common(3),
    }


def main() -> None:
    results = [measure(*release) for release in RELEASES]
    print(json.dumps(results, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
