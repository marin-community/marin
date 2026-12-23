# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the frozen offline-search evidence of the web-search MCQA population.

The repaired tasks keep the source's search-and-browse shape and bind it to the pinned offline
OpenResearcher corpus, so this job stages the pinned rows beside one retrieval record per task and the
coverage the corpus actually supports. Nothing is fetched from the live web: the corpus, its BM25
index and the tokenizer are the artifacts the retrieval image already serves, and a task's evidence
record names the documents its question retrieves.

Coverage is a retrieval measurement, not an answer verification. Each task probes the corpus with its
question and no options, and each option's support is the share of that option's distinctive terms
that appear in the retrieved snippets. ``supported`` reports whether the keyed option clears the
support threshold, and ``distinctive`` whether it clears every offered alternative, so a reader can
tell a corpus that contains the answer from one that retrieves the same words for every option.

Two stages run in one regional Iris CPU job on ``cw-us-east-02a``, where the corpus lives:

    python -m experiments.post_training.task_curation.scripts.nemotron_websearch_corpus bootstrap \
        --root /tmp/openresearcher --runtime /tmp/pyserini
    python -m experiments.post_training.task_curation.scripts.nemotron_websearch_corpus snapshot \
        --version 2026.12.22.1 --root /tmp/openresearcher --runtime /tmp/pyserini --commit <sha> --write

``bootstrap`` reads the sealed index manifest, stages every index file the job does not already hold,
fetches the pinned Qwen3 tokenizer, and, when ``--runtime`` names a directory, builds the Pyserini
runtime and JVM there; it is idempotent, so a retried task reuses what it already staged.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.openresearcher import OPENRESEARCHER_ACTION_INTERFACE
from taskcompendium.pipeline.conversion import row_source, row_task_id
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import nemotron_websearch_mcqa as declaration
from experiments.post_training.task_curation.datasets.openresearcher import index as corpus_index
from experiments.post_training.task_curation.datasets.openresearcher.retrieval import (
    INDEX_DIRECTORY,
    INDEX_SUBDIRECTORY,
    STATE_NAME,
    TOKENIZER_DIRECTORY,
)
from experiments.post_training.task_curation.pipeline import source_recipe

PINNED_SOURCE_SHA256 = "a2709c01ca6ef854cb9ecc5a3c888758f6dd60e789ef2a65ae5b719d064f2131"
"""SHA-256 of the pinned ``mcqa_search.jsonl`` bytes this snapshot is built from."""

TOKENIZER_FILES = ("config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
RUNTIME_REQUIREMENTS = ("pyserini==1.2.0", "torch==2.7.0+cpu", "transformers==4.53.2", "openai==1.97.0")
"""The retrieval runtime the pinned image was built with.

pyserini's Lucene searcher imports its OpenAI encoder module, which builds a client at import;
that version tolerates an unset key, and this job never asks it for an embedding.
"""
CPU_WHEEL_INDEX = "https://download.pytorch.org/whl/cpu"
JAVA_ARCHIVE = (
    "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.9%2B10/"
    "OpenJDK21U-jre_x64_linux_hotspot_21.0.9_10.tar.gz"
)
SUPPORT_THRESHOLD = 0.6
SUPPORT_THRESHOLDS = (0.4, 0.6, 0.8)
QUERY_BATCH = 64
DISTINCTIVE_TERM_LENGTH = 5
"""The shortest term an option's support counts; shorter words carry no discriminating content."""
STOPWORDS = frozenset(
    """
    about above after again against along among another because before being below between both cannot could
    during either every their there these they this those through under until where which while with would
    without other should still such than that them then when what whose will your
    """.split()
)
NON_WORD = re.compile(r"[^a-z0-9]+")
DATASETS_ROOT = Path(__file__).resolve().parents[1] / "datasets"
"""The package root the retrieval runtime imports ``openresearcher`` from, as the image does."""


@dataclass(frozen=True)
class StagedRow:
    """One converting row: its task identity, its source row and the contract it states."""

    task_id: str
    row: str
    row_sha256: str
    contract: declaration.McqaContract


@dataclass(frozen=True)
class RetrievalRecord:
    """One task's probe, the documents it retrieved, and the support each option received."""

    task_id: str
    row: str
    row_sha256: str
    options: int
    expected: str
    probe: str
    docids: tuple[str, ...]
    scores: tuple[float, ...]
    support: dict[str, float]
    supported: bool
    distinctive: bool


@dataclass(frozen=True)
class Measurement:
    """What one coverage run measured over the pinned population."""

    source: bytes
    records: list[RetrievalRecord]
    rejected: Counter
    document_check: dict[str, Any] | None


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize(text: str) -> str:
    """Lowercase words, space separated, so a term is found as a word rather than a substring."""
    return " " + NON_WORD.sub(" ", text.lower()).strip() + " "


def distinctive_terms(option: str) -> frozenset[str]:
    """An option's content words, which are what a supporting document must mention."""
    words = normalize(option).split()
    return frozenset(word for word in words if len(word) >= DISTINCTIVE_TERM_LENGTH and word not in STOPWORDS)


def support(evidence: str, terms: frozenset[str]) -> float:
    """The share of ``terms`` present in ``evidence``."""
    if not terms:
        return 0.0
    haystack = normalize(evidence)
    return round(sum(term in haystack for term in terms) / len(terms), 6)


def evidence_text(hits: Sequence[dict[str, Any]]) -> str:
    """What the model would read after one search: every returned snippet."""
    return "\n".join(hit["snippet"] for hit in hits)


def retrieval_record(
    task_id: str, row: str, row_sha256: str, contract: declaration.McqaContract, hits: Sequence[dict[str, Any]]
) -> RetrievalRecord:
    """The per-task record of one probe and the support it gives each option."""
    evidence = evidence_text(hits)
    support_by_letter = {label: support(evidence, distinctive_terms(text)) for label, text in contract.options}
    keyed = support_by_letter[contract.expected]
    return RetrievalRecord(
        task_id=task_id,
        row=row,
        row_sha256=row_sha256,
        options=len(contract.options),
        expected=contract.expected,
        probe=declaration.question_stem(contract.question),
        docids=tuple(hit["docid"] for hit in hits),
        scores=tuple(hit["score"] for hit in hits),
        support=support_by_letter,
        supported=keyed >= SUPPORT_THRESHOLD,
        distinctive=all(keyed > value for label, value in support_by_letter.items() if label != contract.expected),
    )


def coverage(records: Sequence[RetrievalRecord]) -> dict[str, Any]:
    """The population's coverage: how many tasks retrieve anything, keyed support, and discrimination."""
    total = len(records)
    distractors = [value for record in records for label, value in record.support.items() if label != record.expected]
    return {
        "tasks": total,
        "with_hits": sum(1 for record in records if record.docids),
        "documents": len({docid for record in records for docid in record.docids}),
        "supported": sum(record.supported for record in records),
        "distinctive": sum(record.distinctive for record in records),
        "supported_by_threshold": {
            str(threshold): sum(record.support[record.expected] >= threshold for record in records)
            for threshold in SUPPORT_THRESHOLDS
        },
        "mean_keyed_support": (
            round(sum(record.support[record.expected] for record in records) / total, 6) if total else 0.0
        ),
        "mean_distractor_support": round(sum(distractors) / len(distractors), 6) if distractors else 0.0,
        "support_threshold": SUPPORT_THRESHOLD,
    }


def pinned_source(uri: str) -> bytes:
    """The pinned population's bytes, refusing a file that is not the revision the tasks were built on."""
    data = StoragePath(uri).read_bytes()
    if (digest := bytes_sha256(data)) != PINNED_SOURCE_SHA256:
        raise ValueError(f"{uri}: SHA-256 {digest} is not the pinned {PINNED_SOURCE_SHA256}")
    return data


def download_index(manifest_uri: str, root: Path, workers: int) -> Path:
    """Download the pinned index and its sealed manifest, unless the job already has every file."""
    target = root / INDEX_DIRECTORY
    manifest = json.loads(StoragePath(manifest_uri).read_bytes())
    filesystem, listing = filesystem_for(str(StoragePath(manifest_uri).parent / INDEX_SUBDIRECTORY))
    staged = {entry["path"]: entry for entry in manifest}

    def fetch(item: dict[str, Any]) -> Path | None:
        entry = staged.get(item["name"].rsplit("/", 1)[1])
        if entry is None:
            return None
        local = target / entry["path"]
        if local.is_file() and local.stat().st_size == entry["bytes"]:
            return None
        local.parent.mkdir(parents=True, exist_ok=True)
        filesystem.get_file(item["name"], str(local))
        return local

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for path in pool.map(fetch, filesystem.ls(listing, detail=True)):
            if path is not None:
                print(f"  staged {path}", flush=True)
    return target


def bootstrap(root: Path, workers: int, runtime: Path | None) -> None:
    """Stage the pinned state, tokenizer and index, and build the Pyserini runtime when asked."""
    root.mkdir(parents=True, exist_ok=True)
    (root / STATE_NAME).write_text(json.dumps(declaration.RETRIEVAL.model_dump(mode="json"), indent=2) + "\n")
    tokenizer = root / TOKENIZER_DIRECTORY
    tokenizer.mkdir(exist_ok=True)
    source = StoragePath(f"hf://Qwen/Qwen3-0.6B@{declaration.RETRIEVAL.tokenizer_revision}")
    for name in TOKENIZER_FILES:
        target = tokenizer / name
        if not target.is_file():
            target.write_bytes((source / name).read_bytes())
    print(f"staged tokenizer at {tokenizer}", flush=True)
    print(f"downloading index into {root / INDEX_DIRECTORY}", flush=True)
    download_index(str(StoragePath(corpus_index.DEFAULT_INDEX_ROOT) / corpus_index.MANIFEST_NAME), root, workers)
    if runtime is not None:
        install_runtime(runtime)


def install_runtime(runtime: Path) -> None:
    """A Pyserini venv and a JVM, which the index and the tokenizer work needs."""
    if (runtime / "bin/python").is_file():
        return
    subprocess.run(["uv", "venv", "--python", "3.12", str(runtime)], check=True)
    env = {**os.environ, "UV_EXTRA_INDEX_URL": CPU_WHEEL_INDEX, "UV_INDEX_STRATEGY": "unsafe-best-match"}
    subprocess.run(
        ["uv", "pip", "install", "--python", str(runtime / "bin/python"), *RUNTIME_REQUIREMENTS], check=True, env=env
    )
    java = runtime / "java21"
    java.parent.mkdir(parents=True, exist_ok=True)
    archive = runtime / "java21.tar.gz"
    subprocess.run(["curl", "-fsSL", "-o", str(archive), JAVA_ARCHIVE], check=True)
    java.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(java), "--strip-components=1"], check=True)
    archive.unlink()


def ask(server: subprocess.Popen[str], request: dict[str, Any]) -> dict[str, Any]:
    """One request and one answer over the retrieval server's line protocol."""
    assert server.stdin is not None and server.stdout is not None
    server.stdin.write(json.dumps({**request, "state": declaration.RETRIEVAL.model_dump(mode="json")}) + "\n")
    server.stdin.flush()
    return json.loads(server.stdout.readline())


def probe_batches(probes: list[str], server: subprocess.Popen[str]) -> Iterable[list[dict[str, Any]]]:
    """Send the probes to the retrieval server and yield one hit list per probe."""
    for start in range(0, len(probes), QUERY_BATCH):
        yield ask(server, {"queries": probes[start : start + QUERY_BATCH]})["results"]


def read_document(server: subprocess.Popen[str], docid: str) -> dict[str, Any]:
    """Read one complete document the way ``get_document`` does, which the snippets never exercise."""
    found = ask(server, {"docid": docid})["document"]
    if found is None:
        return {"docid": docid, "found": False}
    text = found["text"].encode()
    return {"docid": docid, "found": True, "bytes": len(text), "sha256": bytes_sha256(text)}


def start_server(runtime: Path, root: Path) -> subprocess.Popen[str]:
    env = {**os.environ, "PYTHONPATH": str(DATASETS_ROOT), "JAVA_HOME": str(runtime / "java21")}
    return subprocess.Popen(
        [
            str(runtime / "bin/python"),
            "-m",
            "openresearcher.search_server",
            "--root",
            str(root),
            "--documents",
            str(corpus_index.DEFAULT_DOCUMENTS),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        env=env,
    )


def rows(source: bytes) -> tuple[list[StagedRow], Counter]:
    """Each converting row with its contract, and the rejection counts."""
    recipe = source_recipe(declaration.source().config, {}, None)
    context = ConversionContext({}, None)
    staged: list[StagedRow] = []
    rejected: Counter = Counter()
    for position, line in enumerate(source.splitlines()):
        raw = json.loads(line)
        origin = row_source(recipe, f"{declaration.FILE}:{position}")
        row = RawRow(id=row_task_id(recipe, origin), source=origin, data=raw)
        result = declaration.convert(row, context)
        if isinstance(result, ImportRejection):
            rejected[result.reason] += 1
            continue
        contract = declaration.mcqa_contract(raw)
        if isinstance(contract, ImportRejection):
            raise ValueError(f"{origin.row}: the converting row has no contract")
        staged.append(StagedRow(task_id=row.id, row=origin.row, row_sha256=bytes_sha256(line), contract=contract))
    return staged, rejected


def measure(root: Path, runtime: Path) -> Measurement:
    """Probe the corpus once per converting row and record what each probe retrieved."""
    source = pinned_source(f"hf://datasets/{declaration.DATASET}@{declaration.REVISION}/{declaration.FILE}")
    staged, rejected = rows(source)
    server = start_server(runtime, root)
    try:
        probes = [declaration.question_stem(staged_row.contract.question) for staged_row in staged]
        hits = (hit_list for batch in probe_batches(probes, server) for hit_list in batch)
        records = [
            retrieval_record(staged_row.task_id, staged_row.row, staged_row.row_sha256, staged_row.contract, hit_list)
            for staged_row, hit_list in zip(staged, hits, strict=True)
        ]
        retrieved = next((docid for record in records for docid in record.docids), None)
        check = read_document(server, retrieved) if retrieved is not None else None
    finally:
        if server.stdin is not None:
            server.stdin.close()
        server.wait(timeout=120)
    if server.returncode != 0:
        raise RuntimeError(f"The retrieval server failed with {server.returncode}")
    return Measurement(source=source, records=records, rejected=rejected, document_check=check)


def snapshot_files(
    source: bytes,
    records: Sequence[RetrievalRecord],
    rejected: Counter,
    version: str,
    document_check: dict[str, Any] | None = None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """The pinned rows, their retrieval records and the manifest, sealed over what is written."""
    measured = coverage(records)
    files = {
        f"source/{declaration.FILE}": source,
        "evidence/tasks.jsonl": b"".join(
            json.dumps(asdict(record), ensure_ascii=False, sort_keys=True).encode() + b"\n" for record in records
        ),
    }
    inventory = [{"path": path, "sha256": bytes_sha256(data), "bytes": len(data)} for path, data in files.items()]
    total = len(records) + sum(rejected.values())
    manifest = {
        "source_id": declaration.SOURCE_ID,
        "dataset": declaration.DATASET,
        "revision": declaration.REVISION,
        "version": version,
        "builder": "experiments/post_training/task_curation/scripts/nemotron_websearch_corpus.py",
        "files": inventory,
        "corpus_sha256": bytes_sha256(json.dumps([(item["path"], item["sha256"]) for item in inventory]).encode()),
        "tasks": {
            "total": total,
            "converted": len(records),
            "rejected": dict(sorted(rejected.items())),
            "option_counts": dict(sorted(Counter(str(record.options) for record in records).items())),
        },
        "retrieval": {
            "action_interface": OPENRESEARCHER_ACTION_INTERFACE,
            "actor_image": declaration.ACTOR_IMAGE,
            "corpus_revision": declaration.RETRIEVAL.corpus_revision,
            "index_manifest_sha256": declaration.RETRIEVAL.index_manifest_sha256,
            "documents": corpus_index.DEFAULT_DOCUMENTS,
            "index_root": corpus_index.DEFAULT_INDEX_ROOT,
            "tokenizer_revision": declaration.RETRIEVAL.tokenizer_revision,
            "top_k": declaration.RETRIEVAL.top_k,
            "snippet_max_tokens": declaration.RETRIEVAL.snippet_max_tokens,
            "probe": "the question before its first option line, with no option text",
            "distinctive_term_length": DISTINCTIVE_TERM_LENGTH,
            "document_check": document_check,
            **measured,
        },
    }
    return files, manifest


def publish(files: dict[str, bytes], manifest: dict[str, Any], output: str) -> None:
    target = StoragePath(output)
    if target.exists():
        raise FileExistsError(f"{output} already exists")
    for path, data in files.items():
        (target / path).write_bytes(data)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def report(files: dict[str, bytes], manifest: dict[str, Any], output: str) -> None:
    """Print the counts, coverage and snapshot identity a reader needs to judge the run."""
    tasks, retrieval = manifest["tasks"], manifest["retrieval"]
    print(f"tasks {tasks['converted']} / {tasks['total']}, rejected {tasks['rejected']}", flush=True)
    print(
        f"coverage {retrieval['supported']} / {retrieval['tasks']} keyed support >= "
        f"{retrieval['support_threshold']}; distinctive {retrieval['distinctive']}; "
        f"any hit {retrieval['with_hits']}; documents {retrieval['documents']}",
        flush=True,
    )
    print(f"mean keyed support {retrieval['mean_keyed_support']} vs distractor {retrieval['mean_distractor_support']}")
    for path, data in files.items():
        print(f"  {path}: {len(data)} bytes", flush=True)
    print(f"snapshot {output} corpus_sha256 {manifest['corpus_sha256']}", flush=True)


def snapshot(args: argparse.Namespace) -> None:
    """Measure the pinned rows against the staged index, then publish unless the run only reports."""
    digest = corpus_index.verify_files(
        args.root / INDEX_DIRECTORY, str(StoragePath(corpus_index.DEFAULT_INDEX_ROOT) / corpus_index.MANIFEST_NAME)
    )
    print(f"index files match manifest {digest}", flush=True)
    run = measure(args.root, args.runtime)
    files, manifest = snapshot_files(run.source, run.records, run.rejected, args.version, run.document_check)
    manifest = {**manifest, "commit": args.commit, "iris_task_id": os.environ.get("IRIS_TASK_ID")}
    output = str(StoragePath(declaration.CORPUS_ROOT) / args.version)
    report(files, manifest, output)
    if not args.write:
        return
    if not os.environ.get("IRIS_TASK_ID"):
        raise RuntimeError("Publish the snapshot from an Iris job in the region that holds it")
    publish(files, manifest, output)
    print(f"wrote {output}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    bootstrap_parser = commands.add_parser("bootstrap", help="stage the pinned corpus, tokenizer and runtime")
    bootstrap_parser.add_argument("--root", type=Path, required=True)
    bootstrap_parser.add_argument("--workers", type=int, default=8)
    bootstrap_parser.add_argument("--runtime", type=Path)
    snapshot_parser = commands.add_parser("snapshot", help="measure coverage and publish the snapshot")
    snapshot_parser.add_argument("--version", required=True)
    snapshot_parser.add_argument("--root", type=Path, required=True)
    snapshot_parser.add_argument("--runtime", type=Path, required=True)
    snapshot_parser.add_argument("--commit")
    snapshot_parser.add_argument("--write", action="store_true", help="publish the snapshot; without it, only report")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.command == "bootstrap":
        bootstrap(args.root, args.workers, args.runtime)
        return
    snapshot(args)


if __name__ == "__main__":
    main()
