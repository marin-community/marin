# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the Praha TikZ cohort with the repaired LaTeX/TikZ grader as a private release.

The base release is the full-size #155 repin. Every row keeps its id, prompt, environment and
reference and gets the repaired grader source in place of the one that exited nonzero; a row whose
reference the audit found ungradeable is withheld. Every exported row is re-serialized in the base's
own form and validated as a TaskSpec before it is written, and the pushed revision is checked against
the base and the receipt by ``repair_datikz_verify_release``.
"""

import argparse
import hashlib
import json
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.datasets import seed155_latex_figure
from experiments.post_training.task_curation.scripts.repair_datikz_toolchain import (
    BASE_REPO,
    BASE_REVISION,
    hugging_face_token,
)

NEW_REPO = "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k-repaired-20261226-v1"
UPSTREAM_PIN = "Praha-Labs/tikz-qwen4-datikz-422k@e28d09cbdd717dfc0cb3e7b219135132fd446bf3"
REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
ROW_GROUP_ROWS = 5_000
OUTPUT_COLUMNS = (
    "task_id",
    "task_spec",
    "task_sha256",
    "source_id",
    "upstream_repo",
    "upstream_revision",
    "upstream_license",
    "repair_commit",
)
GRADER_SOURCE = Path(seed155_latex_figure.__file__).read_text()


def load_withheld(path: str) -> frozenset[str]:
    """The task ids the audit found ungradeable, so they are withheld from the export."""
    if not path:
        return frozenset()
    report = json.loads(StoragePath(path).read_text())
    return frozenset(row["task_id"] for row in report["failures"])


def serializer(sample: str) -> Callable[[dict[str, Any]], str]:
    """The text serializer the base release uses, proven on its own first spec."""
    for ensure_ascii in (False, True):
        options: dict[str, Any] = {"separators": (",", ":"), "ensure_ascii": ensure_ascii}
        if json.dumps(json.loads(sample), **options) == sample:
            return lambda spec: json.dumps(spec, **options)
    raise ValueError("the base release serializes specs in a form this build does not mirror")


def repaired_spec(text: str, serialize: Callable[[dict[str, Any]], str]) -> str:
    """One base row's spec with the repaired grader source, in the base release's serialization."""
    spec = json.loads(text)
    grader = spec["grader"]
    assert grader["kind"] == "script", grader
    assert tuple(grader["argv"][:2]) == ("python3", "-c"), grader["argv"]
    grader["argv"][2] = GRADER_SOURCE
    repaired = serialize(spec)
    assert TaskSpec.model_validate_json(repaired).grader.argv[2] == GRADER_SOURCE
    return repaired


def batches(parquet: pq.ParquetFile) -> Iterator[dict[str, list[Any]]]:
    for batch in parquet.iter_batches(batch_size=ROW_GROUP_ROWS):
        yield {name: batch.column(name).to_pylist() for name in batch.schema.names}


def readme(rows: int, parquet_sha256: str, withheld: int) -> str:
    upstream, revision = UPSTREAM_PIN.split("@")
    return (
        "---\nlicense: apache-2.0\n---\n\n"
        "# tikz qwen4 datikz 422k (repaired grader)\n\n"
        "Full upstream training split of Praha-Labs/tikz-qwen4-datikz-422k converted to canonical\n"
        "TaskSpec with the #155 repair, and the LaTeX/TikZ grader repaired so that every answer scores\n"
        "0.0 or 1.0 instead of the grader exiting nonzero.\n\n"
        f"Upstream source and pinned revision: https://huggingface.co/datasets/{upstream}/tree/{revision}\n"
        f"Repair commit: {REPAIR_COMMIT}\n"
        f"Base release: {BASE_REPO}@{BASE_REVISION}\n\n"
        f"Published tasks: {rows:,}.\n"
        f"Rows withheld from the base release: {withheld} (references the repaired grader cannot compile).\n"
        "Grader repair: an authored LaTeX preamble is compiled as written instead of being discarded for a\n"
        "fixed one, so a reference that needs its own packages compiles; a reference that cannot compile, an\n"
        "answer that cannot compile, a compile that exceeds its time limit, and an answer with no TikZ figure\n"
        "all score 0.0 with a reason on stdout instead of raising.\n"
        f"Exported tasks.parquet SHA-256: {parquet_sha256}\n\n"
        "Upstream source license: apache-2.0\n"
    )


def build(audit: str, limit: int | None, token: str) -> dict[str, Any]:
    withheld = load_withheld(audit)
    base_path = hf_hub_download(
        repo_id=BASE_REPO, filename="tasks.parquet", revision=BASE_REVISION, repo_type="dataset", token=token
    )
    base = pq.ParquetFile(base_path)
    scratch = Path(tempfile.mkdtemp(prefix="datikz-release-"))
    target = scratch / "tasks.parquet"
    rows = 0
    dropped = 0
    serialize: Callable[[dict[str, Any]], str] | None = None
    schema = pa.schema([(column, pa.string()) for column in OUTPUT_COLUMNS])
    compression = base.metadata.row_group(0).column(0).compression
    with pq.ParquetWriter(target, schema, compression=compression) as writer:
        for columns in batches(base):
            if serialize is None:
                serialize = serializer(columns["task_spec"][0])
            keep = []
            for index, identifier in enumerate(columns["task_id"]):
                if identifier in withheld:
                    dropped += 1
                    continue
                if limit is not None and rows + len(keep) >= limit:
                    break
                keep.append(index)
            specs = [repaired_spec(columns["task_spec"][index], serialize) for index in keep]
            fields = {
                "task_id": [columns["task_id"][index] for index in keep],
                "task_spec": specs,
                "task_sha256": [hashlib.sha256(spec.encode()).hexdigest() for spec in specs],
                **{
                    name: [values[index] for index in keep]
                    for name, values in columns.items()
                    if name not in ("task_id", "task_spec")
                },
            }
            writer.write_table(pa.table(fields, schema=schema))
            rows += len(keep)
            print(json.dumps({"event": "progress", "rows": rows, "dropped": dropped}), flush=True)
            if limit is not None and rows >= limit:
                break
    parquet_sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    readme_text = readme(rows, parquet_sha256, dropped)
    (scratch / "README.md").write_text(readme_text)
    receipt = {
        "repo": NEW_REPO,
        "rows": rows,
        "parquet_sha256": parquet_sha256,
        "readme_sha256": hashlib.sha256(readme_text.encode()).hexdigest(),
        "base_repo": BASE_REPO,
        "base_revision": BASE_REVISION,
        "withheld_rows": dropped,
        "withheld_ids": sorted(withheld),
        "grader_source_sha256": hashlib.sha256(GRADER_SOURCE.encode()).hexdigest(),
        "scratch": str(scratch),
    }
    print(json.dumps({"event": "built", **receipt}), flush=True)
    return receipt


def upload(receipt: dict[str, Any], token: str) -> dict[str, Any]:
    api = HfApi(token=token)
    api.create_repo(repo_id=NEW_REPO, repo_type="dataset", private=True, exist_ok=True)
    scratch = Path(receipt["scratch"])
    gitattributes = hf_hub_download(
        repo_id=BASE_REPO, filename=".gitattributes", revision=BASE_REVISION, repo_type="dataset", token=token
    )
    api.create_commit(
        repo_id=NEW_REPO,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo=".gitattributes", path_or_fileobj=gitattributes),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(scratch / "README.md")),
        ],
        commit_message="Publish the Praha TikZ cohort card with the repaired LaTeX/TikZ grader",
    )
    api.create_commit(
        repo_id=NEW_REPO,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo="tasks.parquet", path_or_fileobj=str(scratch / "tasks.parquet")),
        ],
        commit_message="Publish the repaired Praha TikZ TaskSpecs",
    )
    info = api.repo_info(repo_id=NEW_REPO, repo_type="dataset", revision="main")
    published = {**receipt, "revision": info.sha, "private": info.private}
    print(json.dumps({"event": "uploaded", **published}), flush=True)
    return published


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", default="", help="S3 URL of the audit report whose failures are withheld")
    parser.add_argument("--receipt", required=True, help="S3 URL the receipt JSON is written to")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Build only the first rows, for a dry run")
    args = parser.parse_args()
    token = hugging_face_token()
    receipt = build(args.audit, args.limit, token)
    if args.upload:
        receipt = upload(receipt, token)
    StoragePath(args.receipt).write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
