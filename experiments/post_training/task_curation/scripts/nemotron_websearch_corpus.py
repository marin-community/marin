# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the frozen offline evidence snapshot for the web-search MCQA repair.

The pinned population carries each task's complete question and labeled options, so the offline
evidence every task needs is its own row. This job stages the pinned file verbatim beside one
normalized evidence record per task, and refuses to claim coverage for a row the source declaration
cannot convert. Version folders are immutable: the job refuses to write into one that exists.

Run it on CoreWeave, where the snapshot lives, as an Iris CPU job:

    python -m experiments.post_training.task_curation.scripts.nemotron_websearch_corpus \
        --version 2026.12.22.1 --write
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.conversion import row_source, row_task_id
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow
from verifyit.spec import McqSpec

from experiments.post_training.task_curation.datasets import nemotron_websearch_mcqa as declaration
from experiments.post_training.task_curation.pipeline import source_recipe

PINNED_SOURCE_SHA256 = "a2709c01ca6ef854cb9ecc5a3c888758f6dd60e789ef2a65ae5b719d064f2131"
"""SHA-256 of the pinned ``mcqa_search.jsonl`` bytes this snapshot is built from."""


@dataclass(frozen=True)
class EvidenceRecord:
    """One task's offline evidence: the graded prompt, its keyed letter and the row it came from."""

    task_id: str
    row: str
    row_sha256: str
    options: int
    expected: str
    difficulty: float | None
    prompt: str


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def corpus_sha256(files: list[dict[str, Any]]) -> str:
    """Seal the snapshot: the digest over its file inventory in path order."""
    inventory = json.dumps([(item["path"], item["sha256"]) for item in files], separators=(",", ":"))
    return file_sha256(inventory.encode())


def evidence_records(data: bytes) -> tuple[list[EvidenceRecord], Counter]:
    """One record per converting row, plus the typed rejection reasons of the rows that do not convert."""
    recipe = source_recipe(declaration.source().config, {}, None)
    context = ConversionContext({}, None)
    records: list[EvidenceRecord] = []
    rejected: Counter = Counter()
    for index, line in enumerate(data.decode().splitlines()):
        raw = json.loads(line)
        source = row_source(recipe, f"{declaration.FILE}:{index}")
        row = RawRow(id=row_task_id(recipe, source), source=source, data=raw)
        result = declaration.convert(row, context)
        if isinstance(result, ImportRejection):
            rejected[result.reason] += 1
            continue
        task = result.task if isinstance(result, NormalizedTask) else result
        grader = task.grader
        if not isinstance(grader, VerifyitGrader):
            raise ValueError(f"{row.source.row}: the converted task has no in-process grader")
        spec = verifyit_spec(grader)
        if not isinstance(spec, McqSpec):
            raise ValueError(f"{row.source.row}: the converted task is not graded by an option letter")
        requirements = task.environment_requirements
        if requirements.tool_providers or requirements.docker_image or requirements.capabilities:
            raise ValueError(f"{row.source.row}: the converted task declares execution requirements")
        records.append(
            EvidenceRecord(
                task_id=task.id,
                row=row.source.row,
                row_sha256=file_sha256(line.encode()),
                options=spec.options,
                expected=spec.expected,
                difficulty=raw.get("task_difficulty_qwen3_32b_avg_8"),
                prompt=task.context.events[0].content,
            )
        )
    return records, rejected


def snapshot(source_bytes: bytes, version: str) -> tuple[dict[str, bytes], dict[str, Any]]:
    """The snapshot's files and its manifest, sealed over the inventory it writes."""
    records, rejected = evidence_records(source_bytes)
    total = len(records) + sum(rejected.values())
    option_counts = Counter(str(record.options) for record in records)
    files = {
        f"source/{declaration.FILE}": source_bytes,
        "evidence/tasks.jsonl": b"".join(
            json.dumps(asdict(record), ensure_ascii=False, sort_keys=True).encode() + b"\n" for record in records
        ),
    }
    inventory = [{"path": path, "sha256": file_sha256(data), "bytes": len(data)} for path, data in files.items()]
    manifest = {
        "source_id": declaration.SOURCE_ID,
        "dataset": declaration.DATASET,
        "revision": declaration.REVISION,
        "version": version,
        "builder": "experiments/post_training/task_curation/scripts/nemotron_websearch_corpus.py",
        "files": inventory,
        "corpus_sha256": corpus_sha256(inventory),
        "tasks": {
            "total": total,
            "covered": len(records),
            "coverage": round(len(records) / total, 6) if total else 0.0,
            "option_counts": dict(sorted(option_counts.items())),
            "rejected": dict(sorted(rejected.items())),
        },
        "evidence": (
            "Each task's offline evidence is its own pinned row: the complete question, its labeled options and "
            "the keyed letter. The pinned population ships no retrieved pages, so no retrieval index is built "
            "and no tool provider is bound."
        ),
    }
    return files, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", help="repository commit that built the snapshot, recorded in the manifest")
    parser.add_argument("--write", action="store_true", help="publish the snapshot; without it, only report")
    args = parser.parse_args()

    source_uri = f"hf://datasets/{declaration.DATASET}@{declaration.REVISION}/{declaration.FILE}"
    source_bytes = StoragePath(source_uri).read_bytes()
    if (digest := file_sha256(source_bytes)) != PINNED_SOURCE_SHA256:
        raise ValueError(f"{source_uri}: SHA-256 {digest} is not the pinned {PINNED_SOURCE_SHA256}")
    files, manifest = snapshot(source_bytes, args.version)
    manifest = {**manifest, "commit": args.commit, "iris_task_id": os.environ.get("IRIS_TASK_ID")}
    tasks = manifest["tasks"]
    print(f"pin {declaration.REVISION} verified at {digest} ({len(source_bytes)} bytes)")
    print(f"tasks {tasks['covered']} / {tasks['total']} = {tasks['coverage']:.2%}, options {tasks['option_counts']}")
    for path, data in files.items():
        print(f"  {path}: {len(data)} bytes")
    output = StoragePath(declaration.CORPUS_ROOT) / args.version
    print(f"snapshot {output} corpus_sha256 {manifest['corpus_sha256']}")
    if not args.write:
        return

    if str(output).startswith("s3://") and not os.environ.get("IRIS_TASK_ID"):
        raise RuntimeError("Publish the snapshot from an Iris job in the region that holds it")
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    for path, data in files.items():
        (output / path).write_bytes(data)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
