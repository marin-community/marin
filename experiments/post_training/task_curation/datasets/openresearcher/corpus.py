# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize the license-checked text corpus the BM25 index build reads.

The retrieval image serves one frozen corpus; the corpus this population searches is built from
open releases whose licenses permit redistribution, in the region that holds the index. Each source
contributes ``docid``/``text`` rows to parquet shards under ``data/``, which is the layout
[``index.py``](index.py) already consumes, and the build seals a manifest that records every source,
its pinned revision, its license and the digest of the shards it wrote.

    python -m experiments.post_training.task_curation.datasets.openresearcher.corpus \
        --output s3://marin-us-east-02a/marin/rl-data/atlas/offline-search/corpus/2026.12.23.1

Nothing here fetches a question, an option or an answer: a document enters the corpus because its
upstream release contains it.
"""

import argparse
import gzip
import hashlib
import io
import json
import logging
import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.licenses import LicenseVerdict, license_verdict
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.openresearcher.index import CORPUS_SHARDS

DATA_DIRECTORY = "data"
SHARD_DOCUMENTS = 100_000
PARQUET_SCHEMA = pa.schema([("docid", pa.string()), ("text", pa.string())])
MANIFEST_VERSION = 1


@dataclass(frozen=True)
class CorpusSource:
    """One open release, pinned by revision, and the license that allows serving it."""

    name: str
    dataset: str
    revision: str
    pattern: str
    license: str
    license_url: str
    document_id: str
    fields: tuple[str, ...]
    compressed: bool = False

    @property
    def uri(self) -> str:
        return f"hf://datasets/{self.dataset}@{self.revision}"


WIKIPEDIA = CorpusSource(
    name="wikipedia-en",
    dataset="wikimedia/wikipedia",
    revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
    pattern="20231101.en/*.parquet",
    license="cc-by-sa-4.0",
    license_url="https://en.wikipedia.org/wiki/Wikipedia:Copyrights",
    document_id="id",
    fields=("title", "text"),
)
"""English Wikipedia, the encyclopedic coverage of every scientific field these questions name."""

ARXIV = CorpusSource(
    name="arxiv-abstracts",
    dataset="gfissore/arxiv-abstracts-2021",
    revision="e4c5fbd4dec8e46a5dc869216fe1c94cc585757a",
    pattern="arxiv-abstracts.jsonl.gz",
    license="cc0-1.0",
    license_url="https://info.arxiv.org/help/api/tou.html",
    document_id="id",
    fields=("title", "abstract"),
    compressed=True,
)
"""arXiv metadata: title and abstract per submission, the primary record of the physics, mathematics,
computer-science and quantitative-biology literature."""

SOURCES = (WIKIPEDIA, ARXIV)


def source_files(source: CorpusSource) -> list[StoragePath]:
    return sorted((StoragePath(source.uri) / source.pattern).glob(), key=str)


def document_text(row: dict, fields: tuple[str, ...]) -> str:
    """The stored body of one source row: its named fields, in order, as one document."""
    return "\n".join(str(row[field]).strip() for field in fields if row.get(field) and str(row[field]).strip())


def source_rows(source: CorpusSource, skipped: Counter) -> Iterator[tuple[str, str]]:
    """Every ``(docid, text)`` document of one pinned source, counting the rows that carry none."""
    for path in source_files(source):
        with path.open("rb") as stream:
            if source.compressed:
                rows = (json.loads(line) for line in io.TextIOWrapper(gzip.GzipFile(fileobj=stream), encoding="utf-8"))
            else:
                rows = (
                    row for batch in pq.ParquetFile(stream).iter_batches(batch_size=1024) for row in batch.to_pylist()
                )
            for row in rows:
                identity = row.get(source.document_id)
                text = document_text(row, source.fields)
                if not identity or not text:
                    skipped[f"{source.name}:no-document"] += 1
                    continue
                yield f"{source.name}:{identity}", text


def write_shard(rows: list[tuple[str, str]], output: StoragePath, position: int) -> dict[str, object]:
    """Write one parquet shard locally, then copy it into the corpus and report its digest."""
    name = f"shard-{position:05d}.parquet"
    docids, texts = zip(*rows, strict=True)
    with tempfile.TemporaryDirectory() as scratch:
        local = Path(scratch) / name
        table = pa.Table.from_pydict({"docid": list(docids), "text": list(texts)}, schema=PARQUET_SCHEMA)
        pq.write_table(table, local)
        data = local.read_bytes()
    (output / DATA_DIRECTORY / name).write_bytes(data)
    return {"path": f"{DATA_DIRECTORY}/{name}", "documents": len(rows), "sha256": hashlib.sha256(data).hexdigest()}


def require_allowed_license(source: CorpusSource) -> None:
    """Refuse a source whose declared license this repository's policy does not allow."""
    if license_verdict((source.license,)) is not LicenseVerdict.ALLOWED:
        raise ValueError(f"{source.name}: {source.license} is not an allowed corpus license")


def build(sources: tuple[CorpusSource, ...], output: str, limit: int | None) -> dict[str, object]:
    """Stage every source into parquet shards and seal the manifest that names them."""
    for source in sources:
        require_allowed_license(source)
    target = StoragePath(output)
    if target.exists():
        raise FileExistsError(f"{output} already exists")
    if limit is not None and len(sources) != 1:
        raise ValueError("A limited build stages exactly one source, so the limit names one population")
    shards: list[dict[str, object]] = []
    inventory: list[dict[str, object]] = []
    skipped: Counter = Counter()
    buffered: list[tuple[str, str]] = []
    for source in sources:
        documents = 0
        for row in source_rows(source, skipped):
            buffered.append(row)
            documents += 1
            if len(buffered) >= SHARD_DOCUMENTS:
                shards.append(write_shard(buffered, target, len(shards)))
                buffered = []
                logging.info("staged %s documents of %s", documents, source.name)
            if limit is not None and documents >= limit:
                break
        inventory.append(
            {
                "name": source.name,
                "dataset": source.dataset,
                "revision": source.revision,
                "pattern": source.pattern,
                "license": source.license,
                "license_url": source.license_url,
                "fields": list(source.fields),
                "documents": documents,
                "skipped": {
                    entry: count for entry, count in sorted(skipped.items()) if entry.startswith(f"{source.name}:")
                },
            }
        )
    if buffered:
        shards.append(write_shard(buffered, target, len(shards)))
    manifest = {
        "version": MANIFEST_VERSION,
        "sources": inventory,
        "documents": sum(entry["documents"] for entry in inventory),
        "skipped": dict(sorted(skipped.items())),
        "shards": shards,
    }
    manifest["corpus_sha256"] = hashlib.sha256(
        json.dumps([(entry["path"], entry["sha256"]) for entry in shards]).encode()
    ).hexdigest()
    (target / "corpus-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (target / "ATTRIBUTION.txt").write_text(attribution(sources))
    return manifest


def attribution(sources: tuple[CorpusSource, ...]) -> str:
    """The notice the corpus publishes beside its text, naming each source and its license."""
    lines = ["The offline search corpus is assembled from these releases:", ""]
    for source in sources:
        lines.append(f"{source.name}\t{source.dataset}@{source.revision}\t{source.license}\t{source.license_url}")
    return "\n".join(lines) + "\n"


def document_count(corpus_root: str) -> int:
    """The documents a staged corpus holds, which the index build must reproduce."""
    total = 0
    for path in sorted((StoragePath(corpus_root) / CORPUS_SHARDS).glob(), key=str):
        with path.open("rb") as stream:
            total += pq.ParquetFile(stream).metadata.num_rows
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="corpus root to stage the shards into")
    parser.add_argument("--source", action="append", choices=[source.name for source in SOURCES])
    parser.add_argument("--limit", type=int, help="stage at most this many documents of one source")
    parser.add_argument("--count", action="store_true", help="report the documents of an existing corpus")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.count:
        print(json.dumps({"documents": document_count(args.output)}, indent=2))
        return
    names = args.source or [source.name for source in SOURCES]
    chosen = tuple(source for source in SOURCES if source.name in names)
    print(json.dumps(build(chosen, args.output, args.limit), indent=2))


if __name__ == "__main__":
    main()
