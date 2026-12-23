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
from experiments.post_training.task_curation.datasets.openresearcher.runtime import ensure_runtime, java_home
from experiments.post_training.task_curation.pipeline import source_recipe

PINNED_SOURCE_SHA256 = "a2709c01ca6ef854cb9ecc5a3c888758f6dd60e789ef2a65ae5b719d064f2131"
"""SHA-256 of the pinned ``mcqa_search.jsonl`` bytes this snapshot is built from."""

TOKENIZER_FILES = ("config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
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
    keyed_terms: int
    best_option: str
    best_support: float
    phrase: dict[str, float]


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


def distinctive_phrases(option: str) -> frozenset[str]:
    """An option's adjacent content-word pairs, which a document that states it carries verbatim."""
    words = [word for word in normalize(option).split() if word not in STOPWORDS]
    return frozenset(f"{first} {second}" for first, second in zip(words, words[1:], strict=False))


def support(evidence: str, terms: frozenset[str]) -> float:
    """The share of ``terms`` present in ``evidence``."""
    if not terms:
        return 0.0
    haystack = normalize(evidence)
    return round(sum(term in haystack for term in terms) / len(terms), 6)


def phrase_support(evidence: str, phrases: frozenset[str]) -> float:
    """The share of ``phrases`` present verbatim in ``evidence``.

    A document collection can carry an option's words without ever stating the option; adjacent
    content-word pairs are the cheapest test of whether it states it.
    """
    if not phrases:
        return 0.0
    haystack = normalize(evidence)
    return round(sum(phrase in haystack for phrase in phrases) / len(phrases), 6)


def evidence_text(hits: Sequence[dict[str, Any]]) -> str:
    """What the model would read after one search: every returned snippet."""
    return "\n".join(hit["snippet"] for hit in hits)


def retrieval_record(
    task_id: str, row: str, row_sha256: str, contract: declaration.McqaContract, hits: Sequence[dict[str, Any]]
) -> RetrievalRecord:
    """The per-task record of one probe and the support it gives each option."""
    evidence = evidence_text(hits)
    terms_by_letter = {label: distinctive_terms(text) for label, text in contract.options}
    support_by_letter = {label: support(evidence, terms) for label, terms in terms_by_letter.items()}
    phrase_by_letter = {label: phrase_support(evidence, distinctive_phrases(text)) for label, text in contract.options}
    keyed = support_by_letter[contract.expected]
    best_option, best_support = max(
        ((label, value) for label, value in support_by_letter.items() if label != contract.expected),
        key=lambda item: item[1],
    )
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
        keyed_terms=len(terms_by_letter[contract.expected]),
        best_option=best_option,
        best_support=best_support,
        phrase=phrase_by_letter,
    )


@dataclass(frozen=True)
class ProposedDrop:
    """One task the corpus does not carry, with the measurement that says so."""

    task_id: str
    row: str
    reason: str
    keyed_terms: int
    keyed_support: float
    best_option: str
    best_support: float


NO_DISTINCTIVE_TERM = "no-distinctive-term"
UNSUPPORTED_KEY = "unsupported-key"
"""The two ways a task stays unsupportable: its options carry nothing a document could name, or the
corpus's retrieved documents do not name the keyed option."""


def proposed_drops(records: Sequence[RetrievalRecord]) -> list[ProposedDrop]:
    """The tasks the corpus cannot support, each with the reason the measurement reports.

    A task whose every option has no distinctive term cannot be measured at all, because the support
    of an empty term set is zero for every option. A task whose keyed option falls below the support
    threshold retrieves documents that do not carry it, and no reading of those documents would
    distinguish it. This is a proposal beside the population, not a filter applied to it.
    """
    drops = []
    for record in records:
        if record.keyed_terms == 0 and record.support[record.expected] == 0.0:
            reason = NO_DISTINCTIVE_TERM
        elif not record.supported:
            reason = UNSUPPORTED_KEY
        else:
            continue
        drops.append(
            ProposedDrop(
                task_id=record.task_id,
                row=record.row,
                reason=reason,
                keyed_terms=record.keyed_terms,
                keyed_support=record.support[record.expected],
                best_option=record.best_option,
                best_support=record.best_support,
            )
        )
    return drops


def coverage(records: Sequence[RetrievalRecord]) -> dict[str, Any]:
    """The population's coverage: how many tasks retrieve anything, keyed support, and discrimination."""
    total = len(records)
    distractors = [value for record in records for label, value in record.support.items() if label != record.expected]
    best = [max(value for label, value in record.support.items() if label != record.expected) for record in records]
    margins = [record.support[record.expected] - other for record, other in zip(records, best, strict=True)]
    return {
        "tasks": total,
        "with_hits": sum(1 for record in records if record.docids),
        "documents": len({docid for record in records for docid in record.docids}),
        "supported": sum(record.supported for record in records),
        "distinctive": sum(record.distinctive for record in records),
        "keyed_best": sum(record.support[record.expected] > other for record, other in zip(records, best, strict=True)),
        "ties": sum(record.support[record.expected] == other for record, other in zip(records, best, strict=True)),
        "distractor_best": sum(
            record.support[record.expected] < other for record, other in zip(records, best, strict=True)
        ),
        "mean_margin": round(sum(margins) / total, 6) if total else 0.0,
        "phrase": {
            "keyed_best": sum(
                record.phrase[record.expected] > max(value for label, value in record.phrase.items() if label != record.expected)
                for record in records
            ),
            "mean_keyed": round(sum(record.phrase[record.expected] for record in records) / total, 6) if total else 0.0,
            "mean_distractor": round(
                sum(
                    value
                    for record in records
                    for label, value in record.phrase.items()
                    if label != record.expected
                )
                / sum(len(record.phrase) - 1 for record in records),
                6,
            )
            if records
            else 0.0,
        },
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


def index_state(index_root: str, corpus_revision: str) -> dict[str, Any]:
    """The retrieval state a staged index serves, keyed by the digest of its sealed manifest."""
    manifest = json.loads(StoragePath(str(StoragePath(index_root) / corpus_index.MANIFEST_NAME)).read_bytes())
    state = declaration.RETRIEVAL.model_copy(
        update={"index_manifest_sha256": corpus_index.manifest_sha256(manifest), "corpus_revision": corpus_revision}
    )
    return state.model_dump(mode="json")


def bootstrap(root: Path, workers: int, runtime: Path | None, index_root: str, corpus_revision: str) -> None:
    """Stage the state of the index to measure, its tokenizer and the index, and build the runtime when asked."""
    root.mkdir(parents=True, exist_ok=True)
    state = index_state(index_root, corpus_revision)
    (root / STATE_NAME).write_text(json.dumps(state, indent=2) + "\n")
    tokenizer = root / TOKENIZER_DIRECTORY
    tokenizer.mkdir(exist_ok=True)
    source = StoragePath(f"hf://Qwen/Qwen3-0.6B@{declaration.RETRIEVAL.tokenizer_revision}")
    for name in TOKENIZER_FILES:
        target = tokenizer / name
        if not target.is_file():
            target.write_bytes((source / name).read_bytes())
    print(f"staged tokenizer at {tokenizer}", flush=True)
    (root / corpus_index.VERIFICATION_NAME).write_bytes(
        StoragePath(str(StoragePath(index_root) / corpus_index.VERIFICATION_NAME)).read_bytes()
    )
    print(f"downloading index into {root / INDEX_DIRECTORY}", flush=True)
    download_index(str(StoragePath(index_root) / corpus_index.MANIFEST_NAME), root, workers)
    if runtime is not None:
        ensure_runtime(runtime)


def ask(server: subprocess.Popen[str], request: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """One request and one answer over the retrieval server's line protocol."""
    assert server.stdin is not None and server.stdout is not None
    server.stdin.write(json.dumps({**request, "state": state}) + "\n")
    server.stdin.flush()
    return json.loads(server.stdout.readline())


def probe_batches(
    probes: list[str], server: subprocess.Popen[str], state: dict[str, Any]
) -> Iterable[list[dict[str, Any]]]:
    """Send the probes to the retrieval server and yield one hit list per probe."""
    for start in range(0, len(probes), QUERY_BATCH):
        yield ask(server, {"queries": probes[start : start + QUERY_BATCH]}, state)["results"]


def read_document(server: subprocess.Popen[str], docid: str, state: dict[str, Any]) -> dict[str, Any]:
    """Read one complete document the way ``get_document`` does, which the snippets never exercise."""
    found = ask(server, {"docid": docid}, state)["document"]
    if found is None:
        return {"docid": docid, "found": False}
    text = found["text"].encode()
    return {"docid": docid, "found": True, "bytes": len(text), "sha256": bytes_sha256(text)}


def start_server(runtime: Path, root: Path) -> subprocess.Popen[str]:
    documents = json.loads((root / corpus_index.VERIFICATION_NAME).read_text())["documents"]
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


def measure(root: Path, runtime: Path, state: dict[str, Any]) -> Measurement:
    """Probe the corpus once per converting row and record what each probe retrieved."""
    source = pinned_source(f"hf://datasets/{declaration.DATASET}@{declaration.REVISION}/{declaration.FILE}")
    staged, rejected = rows(source)
    server = start_server(runtime, root)
    try:
        probes = [declaration.question_stem(staged_row.contract.question) for staged_row in staged]
        hits = (hit_list for batch in probe_batches(probes, server, state) for hit_list in batch)
        records = [
            retrieval_record(staged_row.task_id, staged_row.row, staged_row.row_sha256, staged_row.contract, hit_list)
            for staged_row, hit_list in zip(staged, hits, strict=True)
        ]
        retrieved = next((docid for record in records for docid in record.docids), None)
        check = read_document(server, retrieved, state) if retrieved is not None else None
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
    state: dict[str, Any],
    index_documents: int,
    document_check: dict[str, Any] | None = None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """The pinned rows, their retrieval records and the manifest, sealed over what is written."""
    measured = coverage(records)
    drops = proposed_drops(records)
    files = {
        f"source/{declaration.FILE}": source,
        "evidence/tasks.jsonl": b"".join(
            json.dumps(asdict(record), ensure_ascii=False, sort_keys=True).encode() + b"\n" for record in records
        ),
        "evidence/proposed-drops.jsonl": b"".join(
            json.dumps(asdict(drop), ensure_ascii=False, sort_keys=True).encode() + b"\n" for drop in drops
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
        "screening": {
            "proposal": "evidence/proposed-drops.jsonl",
            "proposed_drops": len(drops),
            "by_reason": dict(sorted(Counter(drop.reason for drop in drops).items())),
            "kept": len(records) - len(drops),
        },
        "retrieval": {
            "action_interface": OPENRESEARCHER_ACTION_INTERFACE,
            "actor_image": declaration.ACTOR_IMAGE,
            "state": state,
            "index_documents": index_documents,
            "corpus_revision": state["corpus_revision"],
            "index_manifest_sha256": state["index_manifest_sha256"],
            "tokenizer_revision": state["tokenizer_revision"],
            "top_k": state["top_k"],
            "snippet_max_tokens": state["snippet_max_tokens"],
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
    print(
        f"keyed best {retrieval['keyed_best']}, tied {retrieval['ties']}, distractor best {retrieval['distractor_best']}, "
        f"mean margin {retrieval['mean_margin']}",
        flush=True,
    )
    screening = manifest["screening"]
    print(
        f"proposed drops {screening['proposed_drops']} {screening['by_reason']}; kept {screening['kept']}",
        flush=True,
    )
    for path, data in files.items():
        print(f"  {path}: {len(data)} bytes", flush=True)
    print(f"snapshot {output} corpus_sha256 {manifest['corpus_sha256']}", flush=True)


def snapshot(args: argparse.Namespace) -> None:
    """Measure the pinned rows against the staged index, then publish unless the run only reports."""
    state = json.loads((args.root / STATE_NAME).read_text())
    digest = corpus_index.verify_files(
        args.root / INDEX_DIRECTORY, str(StoragePath(args.index_root) / corpus_index.MANIFEST_NAME)
    )
    print(f"index files match manifest {digest}", flush=True)
    if digest != state["index_manifest_sha256"]:
        raise ValueError("The staged index is not the manifest the staged state pins")
    index_documents = json.loads((args.root / corpus_index.VERIFICATION_NAME).read_text())["documents"]
    run = measure(args.root, args.runtime, state)
    files, manifest = snapshot_files(
        run.source, run.records, run.rejected, args.version, state, index_documents, run.document_check
    )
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
    bootstrap_parser.add_argument("--index-root", default=corpus_index.DEFAULT_INDEX_ROOT)
    bootstrap_parser.add_argument("--corpus-revision", default=declaration.RETRIEVAL.corpus_revision)
    snapshot_parser = commands.add_parser("snapshot", help="measure coverage and publish the snapshot")
    snapshot_parser.add_argument("--version", required=True)
    snapshot_parser.add_argument("--root", type=Path, required=True)
    snapshot_parser.add_argument("--runtime", type=Path, required=True)
    snapshot_parser.add_argument("--index-root", default=corpus_index.DEFAULT_INDEX_ROOT)
    snapshot_parser.add_argument("--commit")
    snapshot_parser.add_argument("--write", action="store_true", help="publish the snapshot; without it, only report")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.command == "bootstrap":
        bootstrap(args.root, args.workers, args.runtime, args.index_root, args.corpus_revision)
        return
    snapshot(args)


if __name__ == "__main__":
    main()
