# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify a pushed Praha TikZ repaired release against its receipt and its base release.

Reads the published revision back through the Hugging Face login and asserts the receipt's row count
and file digests, that every row is a valid TaskSpec carrying the repaired grader source, that the
release is private, and that its task ids are a subset of the base release's.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.datasets import seed155_latex_figure
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, canonical_cohort
from experiments.post_training.task_curation.scripts.repair_datikz_toolchain import hugging_face_token

GRADER_SOURCE = Path(seed155_latex_figure.__file__).read_text()
BATCH_ROWS = 20_000


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def task_ids(repo: str, revision: str, token: str) -> set[str]:
    path = hf_hub_download(repo_id=repo, filename="tasks.parquet", revision=revision, repo_type="dataset", token=token)
    ids: set[str] = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=["task_id"]):
        ids.update(batch.column("task_id").to_pylist())
    return ids


def verify(args: argparse.Namespace, token: str) -> dict[str, Any]:
    receipt = json.loads(StoragePath(args.receipt).read_text())
    api = HfApi(token=token)
    info = api.repo_info(repo_id=receipt["repo"], revision=args.revision, repo_type="dataset")
    assert info.private, "the release must be private"
    readme = hf_hub_download(
        repo_id=receipt["repo"], filename="README.md", revision=args.revision, repo_type="dataset", token=token
    )
    tasks = hf_hub_download(
        repo_id=receipt["repo"], filename="tasks.parquet", revision=args.revision, repo_type="dataset", token=token
    )
    readme_sha256 = file_sha256(readme)
    parquet_sha256 = file_sha256(tasks)
    assert readme_sha256 == receipt["readme_sha256"], (readme_sha256, receipt["readme_sha256"])
    assert parquet_sha256 == receipt["parquet_sha256"], (parquet_sha256, receipt["parquet_sha256"])

    parquet = pq.ParquetFile(tasks)
    rows = 0
    batches = parquet.iter_batches(batch_size=BATCH_ROWS, columns=["task_id", "task_spec", "task_sha256"])
    for batch in batches:
        for identifier, text, digest in zip(
            batch.column("task_id").to_pylist(),
            batch.column("task_spec").to_pylist(),
            batch.column("task_sha256").to_pylist(),
            strict=True,
        ):
            spec = TaskSpec.model_validate_json(text)
            assert spec.id == identifier, (spec.id, identifier)
            assert spec.grader.argv[2] == GRADER_SOURCE, identifier
            assert hashlib.sha256(text.encode()).hexdigest() == digest, identifier
            rows += 1
    assert rows == receipt["rows"], (rows, receipt["rows"])
    # Read the cohort the way the declaration admits it, so a published row the pipeline cannot
    # read, or a size that differs from the declaration, fails here instead of at training time.
    admitted = canonical_cohort(PrebuiltCohort("verify", "verify", receipt["repo"], args.revision, rows))

    published = task_ids(receipt["repo"], args.revision, token)
    base = task_ids(args.base_repo, args.base_revision, token)
    withheld = set(receipt["withheld_ids"])
    reintroduced = sorted(published - base)
    assert not reintroduced, f"{len(reintroduced)} published ids are not in the base release"
    assert not published & withheld, "a withheld id was published"
    assert len(published) == rows, (len(published), rows)

    verified = {
        "repo": receipt["repo"],
        "revision": info.sha,
        "private": info.private,
        "rows": rows,
        "parquet_sha256": parquet_sha256,
        "readme_sha256": readme_sha256,
        "base_repo": args.base_repo,
        "base_revision": args.base_revision,
        "base_ids": len(base),
        "reintroduced_ids": reintroduced,
        "withheld_ids": sorted(withheld),
        "readable_cohort": admitted.endswith("tasks.parquet"),
    }
    print(json.dumps({"event": "verified", **verified}, indent=2), flush=True)
    return verified


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--base-repo", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    verified = verify(args, hugging_face_token())
    if args.output:
        StoragePath(args.output).write_text(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()
