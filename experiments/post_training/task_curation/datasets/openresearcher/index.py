# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and verify a Lucene BM25 index over a pinned parquet corpus.

The published index this environment serves already exists (``DEFAULT_INDEX_ROOT``), with its file
manifest and its document count verified at build time; rebuilding it would duplicate a 61.5 GB
artifact. The entrypoint exists so any corpus revision can be indexed and verified the same way, and
``verify`` checks a downloaded copy against the sealed manifest and document count.

The Lucene toolchain is image-only: run this inside the retrieval image, which provides Pyserini and
the JVM at ``JAVA_HOME``.

    python -m experiments.post_training.task_curation.datasets.openresearcher.index build \
        --corpus s3://marin-us-east-02a/marin/task-curation/download/c24918a0eb6d5916/2026.10.07.1 \
        --output s3://marin-us-east-02a/marin/rl-data/openresearcher/bm25-index/NEW_VERSION \
        --workdir /scratch --documents 14878084

    python -m experiments.post_training.task_curation.datasets.openresearcher.index verify \
        --index /scratch/bm25 --manifest s3://.../index-manifest.json
"""

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256

from experiments.post_training.task_curation.datasets.openresearcher.retrieval import INDEX_SUBDIRECTORY

DEFAULT_INDEX_ROOT = "s3://marin-us-east-02a/marin/rl-data/openresearcher/bm25-index/2026.11.15.1"
DEFAULT_DOCUMENTS = 14_878_084
CORPUS_SHARDS = "data/*.parquet"
MANIFEST_NAME = "index-manifest.json"
VERIFICATION_NAME = "verification.json"
PYTHON = "python3"
logger = logging.getLogger(__name__)


def corpus_collection(corpus_root: str, collection: Path) -> int:
    """Write the corpus as the ``JsonCollection`` Pyserini's document generator reads."""
    collection.mkdir(parents=True)
    count = 0
    for source in sorted(StoragePath(corpus_root).glob(CORPUS_SHARDS), key=str):
        target = collection / (Path(str(source)).stem + ".jsonl")
        with source.open("rb") as stream, target.open("w") as writer:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=256, columns=["docid", "text"]):
                for row in batch.to_pylist():
                    docid, text = row["docid"], row["text"]
                    if not isinstance(docid, str) or not docid or not isinstance(text, str) or not text.strip():
                        raise ValueError("Corpus document requires a nonempty string identifier and body")
                    writer.write(json.dumps({"id": docid, "contents": text}, ensure_ascii=False) + "\n")
                    count += 1
        logger.info("Prepared corpus shard %s, cumulative documents=%d", target.name, count)
    return count


def index_documents(collection: Path, index: Path, threads: int) -> None:
    """Run Pyserini's Lucene indexer over an already written collection."""
    subprocess.run(
        [
            PYTHON,
            "-m",
            "pyserini.index.lucene",
            "--collection",
            "JsonCollection",
            "--input",
            str(collection),
            "--index",
            str(index),
            "--generator",
            "DefaultLuceneDocumentGenerator",
            "--threads",
            str(threads),
            "--storePositions",
            "--storeDocvectors",
            "--storeRaw",
        ],
        check=True,
    )


def index_document_count(index: Path) -> int:
    """The number of documents the built index holds."""
    from pyserini.search.lucene import LuceneSearcher  # noqa: PLC0415 - image-only dependency

    searcher = LuceneSearcher(str(index))
    try:
        return searcher.num_docs
    finally:
        searcher.close()


def inventory(directory: Path) -> list[dict[str, object]]:
    """Each index file with its digest and size, in path order."""
    files: list[dict[str, object]] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            files.append(
                {
                    "path": path.relative_to(directory).as_posix(),
                    "sha256": file_sha256(StoragePath(str(path))),
                    "bytes": path.stat().st_size,
                }
            )
    return files


def manifest_bytes(files: list[dict[str, object]]) -> bytes:
    """The published manifest bytes; the digest and the published file share one encoding."""
    return (json.dumps(files, indent=2) + "\n").encode()


def manifest_sha256(files: list[dict[str, object]]) -> str:
    """The digest over the file inventory, which is what a task's state pins."""
    return hashlib.sha256(manifest_bytes(files)).hexdigest()


def build(corpus_root: str, output: str, workdir: Path, expected_documents: int, threads: int) -> dict[str, object]:
    """Index the corpus, verify its document count, and publish the index with its sealed manifest."""
    collection, index = workdir / "collection", workdir / "bm25"
    if index.exists() or collection.exists():
        raise ValueError(f"The work directory already holds a collection or index: {workdir}")
    count = corpus_collection(corpus_root, collection)
    if count != expected_documents:
        raise ValueError(f"Corpus contains {count} documents; expected {expected_documents}")
    index_documents(collection, index, threads)
    if (count := index_document_count(index)) != expected_documents:
        raise ValueError(f"Index contains {count} documents; corpus contains {expected_documents}")
    target = StoragePath(output)
    for path in sorted(index.rglob("*")):
        if not path.is_file():
            continue
        destination = target / INDEX_SUBDIRECTORY / path.relative_to(index).as_posix()
        with path.open("rb") as reader, destination.open("wb", auto_mkdir=True) as writer:
            shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
        if file_sha256(destination) != file_sha256(StoragePath(str(path))):
            raise ValueError(f"Published index file differs from the built one: {path.name}")
    files = inventory(index)
    (target / MANIFEST_NAME).write_bytes(manifest_bytes(files))
    result = {
        "documents": expected_documents,
        "corpus_root": corpus_root,
        "index_manifest_sha256": manifest_sha256(files),
    }
    (target / VERIFICATION_NAME).write_text(json.dumps(result, indent=2) + "\n")
    return result


def verify_files(index: Path, manifest: str) -> str:
    """Require every index file to match its sealed digest, and return the manifest's own digest."""
    files = json.loads(StoragePath(manifest).read_bytes())
    mismatched = [
        entry["path"] for entry in files if file_sha256(StoragePath(str(index / entry["path"]))) != entry["sha256"]
    ]
    if mismatched:
        raise ValueError(f"Index files differ from their manifest: {mismatched}")
    return manifest_sha256(files)


def verify(index: Path, manifest: str, expected_documents: int) -> dict[str, object]:
    """Check a downloaded index against its sealed manifest and its document count."""
    digest = verify_files(index, manifest)
    count = index_document_count(index)
    if count != expected_documents:
        raise ValueError(f"Index contains {count} documents; its manifest records {expected_documents}")
    return {"documents": count, "index_manifest_sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build", help="index a corpus and publish it with its manifest")
    build_parser.add_argument("--corpus", required=True)
    build_parser.add_argument("--output", required=True)
    build_parser.add_argument("--workdir", type=Path, required=True)
    build_parser.add_argument("--documents", type=int, default=DEFAULT_DOCUMENTS)
    build_parser.add_argument("--threads", type=int, default=16)
    verify_parser = commands.add_parser("verify", help="check an index against its sealed manifest")
    verify_parser.add_argument("--index", type=Path, required=True)
    verify_parser.add_argument("--manifest", default=f"{DEFAULT_INDEX_ROOT}/{MANIFEST_NAME}")
    verify_parser.add_argument("--documents", type=int, default=DEFAULT_DOCUMENTS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "build":
        result = build(args.corpus, args.output, args.workdir, args.documents, args.threads)
    else:
        result = verify(args.index, args.manifest, args.documents)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
