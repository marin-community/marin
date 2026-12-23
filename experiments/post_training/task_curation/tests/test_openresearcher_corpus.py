# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A staged corpus is the parquet the index build reads, sealed with its sources and licenses."""

import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.openresearcher import corpus


def fake_source(*, compressed: bool) -> corpus.CorpusSource:
    """A source declaration shaped like the pinned ones, over a fixture file."""
    return corpus.CorpusSource(
        name="fixture",
        dataset="fixture/records",
        revision="0" * 40,
        pattern="records",
        license="cc0-1.0",
        license_url="https://example.com/cc0",
        document_id="id",
        fields=("title", "text"),
        compressed=compressed,
    )


def fixture_parquet(path: Path) -> Path:
    table = pa.Table.from_pydict(
        {"id": ["one", "two"], "title": ["First", ""], "text": ["first body", "  "]},
        schema=pa.schema([("id", pa.string()), ("title", pa.string()), ("text", pa.string())]),
    )
    pq.write_table(table, path)
    return path


def fixture_archive(path: Path) -> Path:
    rows = [{"id": "0704.0001", "title": "A title", "text": "An abstract body"}]
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return path


def staged(tmp_path: Path, monkeypatch, source: corpus.CorpusSource, files: list[Path]) -> dict:
    monkeypatch.setattr(corpus, "source_files", lambda _source: [StoragePath(str(path)) for path in files])
    return corpus.build((source,), str(tmp_path / "corpus"), None)


def test_a_parquet_source_stages_the_documents_the_index_build_reads(tmp_path, monkeypatch) -> None:
    source = fake_source(compressed=False)
    manifest = staged(tmp_path, monkeypatch, source, [fixture_parquet(tmp_path / "records.parquet")])
    assert manifest["documents"] == 1
    assert manifest["sources"] == [
        {
            "name": "fixture",
            "dataset": "fixture/records",
            "revision": "0" * 40,
            "pattern": "records",
            "license": "cc0-1.0",
            "license_url": "https://example.com/cc0",
            "fields": ["title", "text"],
            "documents": 1,
            "skipped": {"fixture:no-document": 1},
        }
    ]
    assert manifest["skipped"] == {"fixture:no-document": 1}
    shard = StoragePath(str(tmp_path / "corpus" / "data" / "shard-00000.parquet"))
    rows = pq.read_table(str(shard)).to_pylist()
    assert rows == [{"docid": "fixture:one", "text": "First\nfirst body"}]
    assert corpus.document_count(str(tmp_path / "corpus")) == 1


def test_a_compressed_source_reads_one_document_per_line(tmp_path, monkeypatch) -> None:
    source = fake_source(compressed=True)
    manifest = staged(tmp_path, monkeypatch, source, [fixture_archive(tmp_path / "records.jsonl.gz")])
    assert manifest["documents"] == 1
    shard = tmp_path / "corpus" / "data" / "shard-00000.parquet"
    rows = pq.read_table(str(shard)).to_pylist()
    assert rows == [{"docid": "fixture:0704.0001", "text": "A title\nAn abstract body"}]


def test_the_manifest_records_a_license_for_every_source(tmp_path, monkeypatch) -> None:
    source = fake_source(compressed=False)
    staged(tmp_path, monkeypatch, source, [fixture_parquet(tmp_path / "records.parquet")])
    notice = (tmp_path / "corpus" / "ATTRIBUTION.txt").read_text()
    assert "fixture/records" in notice and "cc0-1.0" in notice
    manifest = json.loads((tmp_path / "corpus" / "corpus-manifest.json").read_text())
    inventory = json.dumps([(entry["path"], entry["sha256"]) for entry in manifest["shards"]]).encode()
    assert manifest["corpus_sha256"] == hashlib.sha256(inventory).hexdigest()


def test_a_row_without_a_body_is_counted_rather_than_staged(tmp_path, monkeypatch) -> None:
    source = fake_source(compressed=False)
    manifest = staged(tmp_path, monkeypatch, source, [fixture_parquet(tmp_path / "records.parquet")])
    assert manifest["skipped"] == {"fixture:no-document": 1} and manifest["documents"] == 1


def test_a_source_whose_license_the_policy_does_not_allow_is_refused(tmp_path, monkeypatch) -> None:
    source = replace(fake_source(compressed=False), license="cc-by-nc-4.0")
    with pytest.raises(ValueError, match="not an allowed corpus license"):
        staged(tmp_path, monkeypatch, source, [fixture_parquet(tmp_path / "records.parquet")])


def test_an_existing_corpus_root_is_not_overwritten(tmp_path, monkeypatch) -> None:
    source = fake_source(compressed=False)
    staged(tmp_path, monkeypatch, source, [fixture_parquet(tmp_path / "records.parquet")])
    with pytest.raises(FileExistsError):
        staged(tmp_path, monkeypatch, source, [fixture_parquet(tmp_path / "records.parquet")])
