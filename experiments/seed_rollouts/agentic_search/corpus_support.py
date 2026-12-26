# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure how much of each web-search source the pinned offline corpus can support.

The job runs in-region on ``cw-us-east-02a`` where the 29.4 GB BM25 index lives. It stages the sealed index,
its tokenizer and the Pyserini runtime into local scratch, answers one batched retrieval probe per unique
upstream question or research request, and records each row's support bucket. The snapshot is published with
its own SHA-256 and manifest so the pool rebuild can pin the exact measurement it labels rows with.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.openresearcher.environment import RETRIEVAL
from experiments.post_training.task_curation.datasets.openresearcher.index import manifest_sha256
from experiments.post_training.task_curation.datasets.openresearcher.retrieval import INDEX_DIRECTORY, STATE_NAME
from experiments.post_training.task_curation.datasets.openresearcher.runtime import ensure_runtime, java_home
from experiments.seed_rollouts.agentic_search.sources import (
    DEEP_RESEARCH_9K_FILE,
    DEEP_RESEARCH_HARD_FILE,
    DEEP_RESEARCH_REVISION,
    DEEP_RESEARCH_SOURCE,
    OPEN_DEEP_RESEARCH_FILE,
    OPEN_DEEP_RESEARCH_REVISION,
    OPEN_DEEP_RESEARCH_SOURCE,
    SUPPORT_THRESHOLD,
    deep_research_task_id,
    distinctive_terms,
    is_cjk_request,
    open_deep_research_task_id,
    support_bucket,
)

CORPUS_ROOT = "s3://marin-us-east-02a/marin/rl-data/atlas/offline-search/nemotron-web-search-mcqa"
INDEX_ROOT = f"{CORPUS_ROOT}/bm25-index/2026.12.23.1"
INDEX_DOCUMENTS = 8_407_300
DEFAULT_OUTPUT = "s3://marin-us-east-02a/marin/rl-data/atlas/offline-search/agentic-search/2026.12.23.1"
TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
TOKENIZER_FILES = ("config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
QUERY_BATCH = 64
SUPPORT_THRESHOLDS = (0.4, 0.6, 0.8)

DATASETS_ROOT = Path(__file__).resolve().parents[2] / "post_training" / "task_curation" / "datasets"


class SupportTarget(StrEnum):
    """Which row text the support metric checks against the retrieved evidence."""

    ANSWER = "answer_terms"
    REQUEST = "request_terms"


@dataclass(frozen=True)
class Row:
    """One upstream row of either source, in the order the pool stores it."""

    index: int
    task_id: str
    source: str
    upstream_row: str
    question: str
    reference: str | None


@dataclass(frozen=True)
class SupportRecord:
    """The measured retrieval support and bucket of one row."""

    source: str
    task_id: str
    upstream_row: str
    probe: str
    support_kind: str
    support_terms: int
    support: float
    question_terms: int
    question_support: float
    bucket: str
    docids: tuple[str, ...]
    scores: tuple[float, ...]
    with_hits: bool
    language: str

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "SupportRecord":
        return cls(**{**data, "docids": tuple(data["docids"]), "scores": tuple(data["scores"])})


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_upstream() -> tuple[list[Row], list[Row]]:
    """The pinned upstream rows in the exact pool position order of each source."""
    deep_research: list[Row] = []
    for filename in (DEEP_RESEARCH_9K_FILE, DEEP_RESEARCH_HARD_FILE):
        local = hf_hub_download(
            repo_id=DEEP_RESEARCH_SOURCE, filename=filename, repo_type="dataset", revision=DEEP_RESEARCH_REVISION
        )
        rows = pq.read_table(local, columns=["question", "final answer"]).to_pylist()
        offset = len(deep_research)
        for local_index, row in enumerate(rows):
            index = offset + local_index
            deep_research.append(
                Row(
                    index=index,
                    task_id=deep_research_task_id(index),
                    source=DEEP_RESEARCH_SOURCE,
                    upstream_row=f"{filename}:{local_index}",
                    question=str(row["question"]),
                    reference=str(row["final answer"]),
                )
            )
    open_path = hf_hub_download(
        repo_id=OPEN_DEEP_RESEARCH_SOURCE,
        filename=OPEN_DEEP_RESEARCH_FILE,
        repo_type="dataset",
        revision=OPEN_DEEP_RESEARCH_REVISION,
    )
    open_deep_research = []
    with open(open_path) as handle:
        lines = handle.read().splitlines()
    for index, line in enumerate(lines):
        row = json.loads(line)
        open_deep_research.append(
            Row(
                index=index,
                task_id=open_deep_research_task_id(index),
                source=OPEN_DEEP_RESEARCH_SOURCE,
                upstream_row=f"{OPEN_DEEP_RESEARCH_FILE}:{index}",
                question=str(row["query"]),
                reference=None,
            )
        )
    if len(deep_research) != 12_974 or len(open_deep_research) != 2_216:
        raise ValueError(
            f"Unexpected upstream counts: DeepResearch {len(deep_research)}, "
            f"Open-DeepResearch {len(open_deep_research)}"
        )
    return deep_research, open_deep_research


def download_index(index_root: str, root: Path, workers: int) -> None:
    """Stage the sealed index files under ``root/index/bm25`` unless every file is already there."""
    target = root / INDEX_DIRECTORY
    manifest = json.loads(StoragePath(f"{index_root}/index-manifest.json").read_bytes())
    filesystem, listing = filesystem_for(str(StoragePath(index_root) / "bm25"))
    staged = {entry["path"].rsplit("/", 1)[-1]: entry for entry in manifest}
    fetched = 0

    def fetch(item: dict[str, Any]) -> int:
        entry = staged.get(item["name"].rsplit("/", 1)[1])
        if entry is None:
            return 0
        local = target / entry["path"]
        if local.is_file() and local.stat().st_size == entry["bytes"]:
            return 0
        local.parent.mkdir(parents=True, exist_ok=True)
        filesystem.get_file(item["name"], str(local))
        return 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for count in pool.map(fetch, filesystem.ls(listing, detail=True)):
            fetched += count
            if fetched and fetched % 10 == 0:
                print(f"staged {fetched} index files", flush=True)


def stage(root: Path, runtime: Path, workers: int) -> dict[str, Any]:
    """Stage the index, tokenizer, verification record and runtime, and return the pinned state."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(StoragePath(f"{INDEX_ROOT}/index-manifest.json").read_bytes())
    digest = manifest_sha256(manifest)
    expected = RETRIEVAL.model_dump(mode="json")
    if digest != expected["index_manifest_sha256"]:
        raise ValueError(f"Index manifest {digest} does not match the pinned {expected['index_manifest_sha256']}")
    if expected["corpus_revision"] != "0573db0c46e42f9272a3d0fd468003bd0292e785e1d00fe2036fa4a8d4649293":
        raise ValueError("The environment pins a different corpus revision than this measurement")
    state = RETRIEVAL.model_dump(mode="json")
    (root / STATE_NAME).write_text(json.dumps(state, indent=2) + "\n")
    (root / "verification.json").write_bytes(StoragePath(f"{INDEX_ROOT}/verification.json").read_bytes())
    tokenizer = root / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    revision = expected["tokenizer_revision"]
    for name in TOKENIZER_FILES:
        target = tokenizer / name
        if not target.is_file():
            local = hf_hub_download(repo_id=TOKENIZER_REPO, filename=name, revision=revision)
            target.write_bytes(Path(local).read_bytes())
    print(f"staged tokenizer at {tokenizer}", flush=True)
    print(f"downloading index into {root / INDEX_DIRECTORY}", flush=True)
    download_index(INDEX_ROOT, root, workers)
    ensure_runtime(runtime)
    print("staged runtime and index", flush=True)
    return state


def start_server(runtime: Path, root: Path) -> subprocess.Popen[str]:
    documents = json.loads((root / "verification.json").read_text())["documents"]
    if documents != INDEX_DOCUMENTS:
        raise ValueError(f"Index verification reports {documents} documents, expected {INDEX_DOCUMENTS}")
    env = {**os.environ, "PYTHONPATH": str(DATASETS_ROOT), "JAVA_HOME": str(java_home(runtime))}
    return subprocess.Popen(
        [
            str(runtime / "bin/python"),
            "-m",
            "openresearcher.search_server",
            "--root",
            str(root),
            "--documents",
            str(documents),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )


def ask(server: subprocess.Popen[str], request: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    assert server.stdin is not None and server.stdout is not None
    server.stdin.write(json.dumps({**request, "state": state}) + "\n")
    server.stdin.flush()
    line = server.stdout.readline()
    if not line:
        raise RuntimeError("Retrieval server closed stdout before answering")
    return json.loads(line)


def _probe_chunk(
    batches: list[list[str]], runtime: Path, root: Path, state: dict[str, Any], worker: int
) -> dict[str, list[dict[str, Any]]]:
    server = start_server(runtime, root)
    answers: dict[str, list[dict[str, Any]]] = {}
    try:
        for position, batch in enumerate(batches, 1):
            results = ask(server, {"queries": batch}, state)["results"]
            if len(results) != len(batch):
                raise RuntimeError(f"Retrieval server returned {len(results)} hit lists for {len(batch)} probes")
            answers.update(zip(batch, results, strict=True))
            if position % 10 == 0:
                print(f"worker {worker}: probed {position * QUERY_BATCH} queries", flush=True)
    finally:
        if server.stdin is not None:
            server.stdin.close()
        server.wait(timeout=300)
    if server.returncode != 0:
        raise RuntimeError(f"The retrieval server worker {worker} failed with {server.returncode}")
    return answers


def probe_corpus(
    probes: list[str], runtime: Path, root: Path, state: dict[str, Any], search_workers: int
) -> dict[str, list[dict[str, Any]]]:
    """Retrieve one hit list per probe, deduplicating identical probes and batching requests."""
    unique = list(dict.fromkeys(probes))
    batches = [unique[start : start + QUERY_BATCH] for start in range(0, len(unique), QUERY_BATCH)]
    count = max(1, min(search_workers, len(batches)))
    chunks = [batches[index::count] for index in range(count)]
    answers: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        futures = [
            pool.submit(_probe_chunk, chunk, runtime, root, state, index) for index, chunk in enumerate(chunks) if chunk
        ]
        for future in concurrent.futures.as_completed(futures):
            answers.update(future.result())
    return answers


def collapse(text: str) -> str:
    return " ".join(text.split())


def measure_rows(
    rows: list[Row], answers: dict[str, list[dict[str, Any]]], *, target: SupportTarget
) -> list[SupportRecord]:
    records = []
    for row in rows:
        probe = collapse(row.question)
        hits = answers.get(probe, [])
        evidence = "\n".join(hit["snippet"] for hit in hits)
        evidence_terms = distinctive_terms(evidence)
        target_text = row.reference if target is SupportTarget.ANSWER else row.question
        if target_text is None:
            raise ValueError(f"{row.task_id}: missing reference text")
        target_terms = distinctive_terms(target_text)
        target_support = round(len(target_terms & evidence_terms) / len(target_terms), 6) if target_terms else 0.0
        question_terms = distinctive_terms(row.question)
        question_support = (
            round(len(question_terms & evidence_terms) / len(question_terms), 6) if question_terms else 0.0
        )
        records.append(
            SupportRecord(
                source=row.source,
                task_id=row.task_id,
                upstream_row=row.upstream_row,
                probe=probe,
                support_kind=target.value,
                support_terms=len(target_terms),
                support=target_support,
                question_terms=len(question_terms),
                question_support=question_support,
                bucket=support_bucket(len(target_terms), target_support),
                docids=tuple(hit["docid"] for hit in hits),
                scores=tuple(round(float(hit["score"]), 6) for hit in hits),
                with_hits=bool(hits),
                language="zh" if is_cjk_request(row.question) else "en",
            )
        )
    return records


def summarize(records: list[SupportRecord]) -> dict[str, Any]:
    by_source: dict[str, Any] = {}
    for source in (DEEP_RESEARCH_SOURCE, OPEN_DEEP_RESEARCH_SOURCE):
        selected = [record for record in records if record.source == source]
        total = len(selected)
        buckets = Counter(record.bucket for record in selected)
        by_source[source] = {
            "rows": total,
            "with_hits": sum(record.with_hits for record in selected),
            "documents": len({docid for record in selected for docid in record.docids}),
            "buckets": dict(sorted(buckets.items())),
            "supported_fraction": round(buckets["supported"] / total, 6) if total else 0.0,
            "mean_support": round(sum(record.support for record in selected) / total, 6) if total else 0.0,
            "mean_question_support": (
                round(sum(record.question_support for record in selected) / total, 6) if total else 0.0
            ),
            "support_by_threshold": {
                str(threshold): sum(record.support >= threshold for record in selected)
                for threshold in SUPPORT_THRESHOLDS
            },
            "by_language": dict(sorted(Counter(record.language for record in selected).items())),
            "supported_by_language": {
                language: {
                    "rows": count,
                    "supported": sum(
                        1 for record in selected if record.language == language and record.bucket == "supported"
                    ),
                }
                for language, count in sorted(Counter(record.language for record in selected).items())
            },
        }
    return {"sources": by_source, "support_threshold": SUPPORT_THRESHOLD, "rows": len(records)}


def load_support(root: str) -> tuple[dict[str, SupportRecord], dict[str, Any]]:
    """Read a published support snapshot and refuse bytes that differ from its manifest."""
    base = StoragePath(root)
    manifest = json.loads((base / "manifest.json").read_text())
    snapshot = (base / "support.jsonl").read_bytes()
    expected = manifest["retrieval"]["snapshot_sha256"]
    if bytes_sha256(snapshot) != expected:
        raise ValueError(f"{root}/support.jsonl: SHA-256 does not match the pinned {expected}")
    records = [SupportRecord.from_json(json.loads(line)) for line in snapshot.splitlines()]
    if len(records) != manifest["summary"]["rows"]:
        raise ValueError(f"{root}: manifest says {manifest['summary']['rows']} rows, snapshot has {len(records)}")
    return {record.task_id: record for record in records}, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="Local scratch root for index and tokenizer.")
    parser.add_argument("--runtime", type=Path, required=True, help="Local scratch directory for Pyserini and the JVM.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--search-workers", type=int, default=4)
    arguments = parser.parse_args()

    state = stage(arguments.root, arguments.runtime, arguments.workers)
    deep_research, open_deep_research = load_upstream()
    all_rows = [*deep_research, *open_deep_research]
    probes = [collapse(row.question) for row in all_rows]
    answers = probe_corpus(probes, arguments.runtime, arguments.root, state, arguments.search_workers)
    deep_records = measure_rows(deep_research, answers, target=SupportTarget.ANSWER)
    open_records = measure_rows(open_deep_research, answers, target=SupportTarget.REQUEST)
    records = [*deep_records, *open_records]
    summary = summarize(records)
    snapshot = "".join(
        json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n" for record in records
    ).encode()
    manifest = {
        "version": arguments.output.rsplit("/", 1)[-1],
        "builder": "experiments/seed_rollouts/agentic_search/corpus_support.py",
        "source_revisions": {
            DEEP_RESEARCH_SOURCE: DEEP_RESEARCH_REVISION,
            OPEN_DEEP_RESEARCH_SOURCE: OPEN_DEEP_RESEARCH_REVISION,
        },
        "retrieval": {
            "state": state,
            "index_root": INDEX_ROOT,
            "index_documents": INDEX_DOCUMENTS,
            "tokenizer_repo": TOKENIZER_REPO,
            "query_batch": QUERY_BATCH,
            "snapshot_bytes": len(snapshot),
            "snapshot_sha256": bytes_sha256(snapshot),
            "probe_rule": "the upstream question/request, whitespace collapsed, top-5 snippets of 512 tokens",
        },
        "summary": summary,
    }
    target = StoragePath(arguments.output)
    if target.exists():
        raise FileExistsError(f"{arguments.output} already exists")
    (target / "support.jsonl").write_bytes(snapshot)
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
