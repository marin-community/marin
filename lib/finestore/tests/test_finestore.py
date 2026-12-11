# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behaviour tests for the finestore archive: round-trip, dedup, schema evolution, blobs, compaction."""

from __future__ import annotations

import fcntl
import gc
import hashlib
import itertools
import json
import random
import threading
import tracemalloc
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from botocore.exceptions import ClientError
from finestore import reader as reader_module
from finestore import shard_writer
from finestore import store as store_module
from finestore.admin import drop_table
from finestore.commit import ArchiveSnapshot, CommitConflict, CommitCoordinator, CommitDelta, read_snapshot
from finestore.compaction import COMPACTION_TARGET_BYTES, CompactionResult, _compact_shards, compact_table
from finestore.layout import (
    CHUNKED_BLOBS_FEATURE,
    FORMAT_VERSION,
    INITIAL_TABLE_INCARNATION,
    RESERVED_COLUMNS,
    TABLE_INCARNATIONS_FEATURE,
    ArchiveMetadata,
    BlobColumns,
    BlobTables,
    FineStoreLayout,
    FormatVersionError,
    HeadMetadata,
    KeyRange,
    Manifest,
    OnConflict,
    TableMetadata,
    TableNameConflict,
)
from finestore.migrations import LegacyReadView, migrate
from finestore.reader import BlobCorruptionError, FilterClause, ReadView, shard_may_contain
from finestore.store import (
    INLINE_BLOB_BYTES,
    OBJECT_PART_BYTES,
    DataStore,
    DataTable,
    PrimaryKeyConflict,
    TransactionTooLarge,
)
from finestore.testing.simulated_s3 import simulated_s3
from fsspec.core import OpenFile
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem
from rigging import timing
from rigging.filesystem import factory
from rigging.filesystem.conditional_object import ConditionalWriteError
from rigging.filesystem.storage_path import StoragePath
from rigging.provenance import LAUNCH_PROVENANCE_ENV


def _parquet_metadata(path: str) -> pq.FileMetaData:
    with StoragePath(path).open("rb") as handle:
        return pq.ParquetFile(handle).metadata


def _read_parquet(path: str, **kwargs) -> pa.Table:
    with StoragePath(path).open("rb") as handle:
        return pq.read_table(handle, **kwargs)


def _rows(reader: ReadView, table: str, **kwargs) -> list[dict]:
    result = reader.scan(table, **kwargs)
    return [] if result is None else result.to_pylist()


def test_s3_shard_write_succeeds_without_bucket_creation(monkeypatch):
    filesystem = MemoryFileSystem()

    def reject_makedirs(_path, **_kwargs):
        raise OSError("InvalidRegion: Region does not match")

    monkeypatch.setattr(filesystem, "makedirs", reject_makedirs)
    monkeypatch.setattr(factory, "url_to_fs", lambda url: (filesystem, url))
    monkeypatch.setattr(factory, "open_url", lambda url, mode, **kwargs: OpenFile(filesystem, url, mode))
    path = "s3://shard-mkdir-regression/nested/shard.parquet"
    table = pa.table({"score": [1, 2]})

    with shard_writer.ShardWriter(path, table.schema) as writer:
        writer.write_table(table)

    with filesystem.open(path, "rb") as handle:
        assert pq.read_table(handle).to_pylist() == [{"score": 1}, {"score": 2}]


@pytest.mark.parametrize("prefix", ["", "file://"])
def test_local_shard_write_creates_parent_directories(tmp_path, prefix):
    path = tmp_path / "nested" / "shard.parquet"
    table = pa.table({"score": [1, 2]})

    with shard_writer.ShardWriter(f"{prefix}{path}", table.schema) as writer:
        writer.write_table(table)

    assert pq.read_table(path).to_pylist() == [{"score": 1}, {"score": 2}]


def test_round_trip_and_projection(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        samples = store.table("samples", primary_key=("task", "doc_id"))
        samples.append({"task": "arc", "doc_id": "1", "correct": True, "logprobs": [0.1, 0.2]})
        samples.append({"task": "arc", "doc_id": "2", "correct": False, "logprobs": [0.3]})
        store.flush()

    reader = ReadView(root)
    rows = _rows(reader, "samples")
    assert {(r["task"], r["doc_id"]) for r in rows} == {("arc", "1"), ("arc", "2")}

    # Projection returns only the requested columns; the fat column is absent from the result.
    projected = reader.scan("samples", columns=["task", "doc_id", "correct"])
    assert set(projected.column_names) == {"task", "doc_id", "correct"}


def test_point_lookup(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.extend([{"task": "arc", "doc_id": str(i), "score": float(i)} for i in range(5)])
        store.flush()

    row = ReadView(root).point("samples", task="arc", doc_id="3")
    assert row is not None
    assert row["score"] == 3.0
    assert ReadView(root).point("samples", task="arc", doc_id="99") is None


def test_iter_rows_streams_latest_values_in_primary_key_order(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("doc_id",), on_conflict=OnConflict.SUPERSEDE)
        table.extend([{"doc_id": "b", "score": 1}, {"doc_id": "a", "score": 2}])
        store.flush()
        table.append({"doc_id": "a", "score": 3})
        store.flush()

    assert list(ReadView(root).iter_rows("samples", columns=["doc_id", "score"])) == [
        {"doc_id": "a", "score": 3},
        {"doc_id": "b", "score": 1},
    ]


@pytest.mark.parametrize("cache_bytes", [0, 1024 * 1024])
def test_read_view_uses_supplied_filesystem_for_metadata_and_rows(archive_root, monkeypatch, cache_bytes):
    with DataStore.open(archive_root) as store:
        store.table("samples", primary_key=("id",)).append({"id": "a", "score": 3})
    filesystem, _ = factory.url_to_fs(archive_root)

    def unavailable(url, *args, **kwargs):
        raise PermissionError(f"No default filesystem access to {url}")

    monkeypatch.setattr(factory, "open_url", unavailable)
    monkeypatch.setattr(factory, "url_to_fs", unavailable)
    view = ReadView(archive_root, cache_bytes=cache_bytes, filesystem=filesystem)
    assert view.token is not None
    historical = ReadView.at(archive_root, view.token.commit_id, cache_bytes=cache_bytes, filesystem=filesystem)
    for snapshot in (view, historical):
        row = snapshot.point("samples", id="a")
        assert row is not None and row["score"] == 3


def test_scoped_local_read_waits_for_head_publication(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    with DataStore.open(str(root)) as store:
        store.table("samples", primary_key=("id",)).append({"id": "a"})

    head_path = Path(FineStoreLayout(str(root)).head_path)
    shared_lock = Future()
    flock = fcntl.flock

    def notify_reader(fd, operation):
        if operation == fcntl.LOCK_SH:
            shared_lock.set_result(None)
        flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", notify_reader)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with head_path.open("r+b") as writer:
            flock(writer.fileno(), fcntl.LOCK_EX)
            head = writer.read()
            # Pause the writer between truncating HEAD and publishing its full contents.
            writer.truncate(1)
            writer.flush()
            read = executor.submit(ReadView, root.as_uri(), filesystem=LocalFileSystem())
            try:
                wait((shared_lock, read), return_when=FIRST_COMPLETED)
            finally:
                writer.seek(0)
                writer.write(head)

        row = read.result().point("samples", id="a")
        assert row is not None and row["id"] == "a"


@pytest.mark.parametrize("reference", ["manifest", "metadata"])
def test_read_view_checks_scoped_archive_references(archive_root, reference):
    with DataStore.open(archive_root) as store:
        store.table("samples", primary_key=("id",)).append({"id": "a"})
    head_path = StoragePath(FineStoreLayout(archive_root).head_path)
    head = HeadMetadata.model_validate_json(head_path.read_bytes())
    manifest_path = StoragePath(head.manifest_path)
    outside = StoragePath(archive_root).parent / "outside.json"
    if reference == "manifest":
        outside.write_bytes(manifest_path.read_bytes())
        head_path.write_text(head.model_copy(update={"manifest_path": str(outside)}).model_dump_json())
    else:
        manifest = Manifest.model_validate_json(manifest_path.read_bytes())
        table = manifest.tables["samples"]
        outside.write_bytes(StoragePath(table.metadata_path).read_bytes())
        manifest_path.write_text(
            manifest.model_copy(
                update={"tables": {"samples": table.model_copy(update={"metadata_path": str(outside)})}}
            ).model_dump_json()
        )

    filesystem, _ = factory.url_to_fs(archive_root)
    with pytest.raises(ValueError):
        ReadView(archive_root, filesystem=filesystem)


def test_scoped_remote_read_rejects_noncanonical_manifest_key():
    root = "s3://finestore-tests/run"
    with simulated_s3(latency=0.0):
        with DataStore.open(root) as store:
            store.table("samples", primary_key=("id",)).append({"id": "a"})
        head_path = StoragePath(FineStoreLayout(root).head_path)
        head = HeadMetadata.model_validate_json(head_path.read_bytes())
        manifest = StoragePath(head.manifest_path)
        noncanonical_uri = f"s3://{manifest.bucket}//{manifest.key}"
        filesystem, _ = factory.url_to_fs(root)
        with filesystem.open(noncanonical_uri, "wb") as handle:
            handle.write(manifest.read_bytes())
        head_path.write_text(head.model_copy(update={"manifest_path": noncanonical_uri}).model_dump_json())

        with pytest.raises(ValueError):
            ReadView(root, filesystem=filesystem)


def test_supersede_keeps_latest_seq(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"), on_conflict=OnConflict.SUPERSEDE)
        table.append({"task": "arc", "doc_id": "1", "score": 1.0})
        store.flush()
        # A retried trial re-delivers the same primary key with a fresh score in a later shard.
        table.append({"task": "arc", "doc_id": "1", "score": 2.0})
        store.flush()

    rows = _rows(ReadView(root), "samples")
    assert len(rows) == 1
    assert rows[0]["score"] == 2.0


def test_filter_applies_to_latest_row_after_supersede(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("doc_id",), on_conflict=OnConflict.SUPERSEDE)
        table.append({"doc_id": "1", "status": "pending"})
        store.flush()
        table.append({"doc_id": "1", "status": "done"})
        store.flush()

    view = ReadView(root)
    where = [("status", "==", "pending")]
    assert _rows(view, "samples", where=where) == []
    assert list(view.iter_rows("samples", where=where)) == []


@pytest.mark.parametrize("column", sorted(RESERVED_COLUMNS))
def test_append_rejects_reserved_stamp_columns(column, archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("doc_id",))
        with pytest.raises(ValueError, match="reserved FineStore column"):
            table.append({"doc_id": "1", column: 999})


def test_conflicting_primary_key_raises(archive_root):
    """A key repeat that would silently discard a differing row is rejected, not folded."""
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.append({"task": "gsm8k", "doc_id": "0", "score": 0.0})
        with pytest.raises(PrimaryKeyConflict, match="gsm8k"):
            table.append({"task": "gsm8k", "doc_id": "0", "score": 1.0})
        # The rejected row never entered the buffer, so the accepted one is intact.
        store.flush()

    rows = _rows(ReadView(root), "samples")
    assert [row["score"] for row in rows] == [0.0]


def test_identical_redelivery_is_not_a_conflict(archive_root):
    """At-least-once delivery of the same row loses nothing, so it collapses without raising."""
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.append({"task": "arc", "doc_id": "1", "score": 1.0})
        store.flush()
        table.append({"task": "arc", "doc_id": "1", "score": 1.0})
        store.flush()

    rows = _rows(ReadView(root), "samples")
    assert len(rows) == 1


def test_conflict_detected_across_flushes(archive_root):
    """The earlier row already being durable does not hide the conflict."""
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.append({"task": "gsm8k", "doc_id": "0", "score": 0.0})
        store.flush()
        with pytest.raises(PrimaryKeyConflict):
            table.append({"task": "gsm8k", "doc_id": "0", "score": 1.0})


def test_seal_records_superseded_rows(archive_root):
    """Supersession is legal but never silent: the seal marker carries the count."""
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"), on_conflict=OnConflict.SUPERSEDE)
        table.append({"task": "arc", "doc_id": "1", "score": 1.0})
        store.flush()
        table.append({"task": "arc", "doc_id": "1", "score": 2.0})
        store.seal()

    marker = ReadView(root).seal_marker()
    assert marker is not None
    assert marker.superseded["samples"] == 1


def test_drop_clears_current_seal_and_preserves_pinned_snapshot(archive_root):
    with DataStore.open(archive_root) as store:
        store.table("items", primary_key=("id",)).append({"id": 1})
        store.seal()
    pinned = ReadView(archive_root)

    drop_table(archive_root, "items")

    current = ReadView(archive_root)
    assert current.point("items", id=1) is None
    assert not current.is_sealed()
    assert current.token is not None
    manifest = json.loads(StoragePath(current.token.manifest_path).read_text())
    assert TABLE_INCARNATIONS_FEATURE in manifest["required_features"]
    assert pinned.point("items", id=1)["id"] == 1
    assert pinned.is_sealed()


def test_drop_fences_buffered_writes_even_after_same_schema_recreation(archive_root):
    with pytest.raises(CommitConflict):
        with DataStore.open(archive_root, flush_interval=3600) as stale:
            table = stale.table("items", primary_key=("id",))
            table.append({"id": 1})
            stale.flush()
            table.append({"id": 2})

            with DataStore.open(archive_root) as fresh:
                drop_table(archive_root, "items")
                with pytest.raises(CommitConflict):
                    stale.flush()
                assert ReadView(archive_root).table_names() == ()

                fresh.table("items", primary_key=("id",)).append({"id": 3})
                fresh.flush()
                with pytest.raises(CommitConflict):
                    stale.flush()
                assert ReadView(archive_root).keys("items") == {(3,)}


def test_private_table_rename_publishes_all_staged_shards_with_transaction_objects(archive_root):
    with DataStore.open(archive_root, flush_interval=3600) as store:
        store.table("items", primary_key=("id",)).append({"id": 0})
        store.write_object("completion", b"old")
        store.flush()
        pinned = store.read_view()

        with store.transaction(max_bytes=256) as transaction:
            staged = transaction.create_table("scratch", metadata=TableMetadata(primary_key=("id",)))
            staged.extend({"id": key, "payload": "p" * 128} for key in range(1, 4))
            assert "scratch" not in store.read_view().table_names()
            transaction.rename_table("scratch", "items", on_conflict=TableNameConflict.REPLACE)
            transaction.write_object("completion", b"new")
            assert store.read_view().token == pinned.token

        current = store.read_view()
        assert current.token == transaction.token
        assert len(current.list_shards("items")) > 1
        assert current.keys("items") == {(1,), (2,), (3,)}
        assert current.read_blob("completion") == b"new"
        assert "scratch" not in current.table_names()
        assert pinned.keys("items") == {(0,)}
        assert pinned.read_blob("completion") == b"old"


def test_ddl_keeps_buffered_appends_and_retires_the_store_handle_on_success(archive_root):
    with DataStore.open(archive_root, flush_interval=3600) as store:
        table = store.table("items", primary_key=("id",))
        table.append({"id": 1})
        store.flush()
        stale = store.transaction()
        stale.table("items").add({"id": 2})

        table.append({"id": 3})
        with pytest.raises(CommitConflict, match="flush buffered appends"):
            with store.transaction() as transaction:
                transaction.drop_table("items")
        store.flush()
        assert store.read_view().keys("items") == {(1,), (3,)}

        with store.transaction() as transaction:
            staged = transaction.create_table("scratch", metadata=TableMetadata(primary_key=("id",)))
            staged.add({"id": 10})
            transaction.rename_table("scratch", "items", on_conflict=TableNameConflict.REPLACE)

        with pytest.raises(CommitConflict):
            table.append({"id": 4})
        store.table("items", primary_key=("id",)).append({"id": 11})
        with pytest.raises(CommitConflict):
            stale.commit()
        with store.transaction() as transaction:
            transaction.table("items").add({"id": 12})
        store.flush()
        assert store.read_view().keys("items") == {(10,), (11,), (12,)}


def test_guard_only_transaction_checks_pinned_base_without_publishing(archive_root):
    with DataStore.open(archive_root, flush_interval=3600) as store:
        table = store.table("source", primary_key=("id",))
        table.append({"id": 1})
        store.flush()
        before = store.read_view()
        table.append({"id": 2})
        current = store.flush()

        with pytest.raises(CommitConflict, match="table 'source' changed"):
            with store.transaction(base=before) as transaction:
                transaction.require_unchanged("source")

        with store.transaction(author="schema-admin", message="check source") as transaction:
            transaction.require_unchanged("source")
            transaction.drop_table("missing")
        assert transaction.token == current == store.read_view().token


def test_private_table_rename_rebases_over_source_and_target_compaction(archive_root):
    with DataStore.open(archive_root, flush_interval=3600) as store:
        store.table("derived", primary_key=("id",)).append({"id": 0})
        store.table("source", primary_key=("id",)).append({"id": 1})
        store.flush()
        before = store.read_view()

        with store.transaction(base=before) as transaction:
            transaction.require_unchanged("source")
            staged = transaction.create_table("scratch", metadata=TableMetadata(primary_key=("id",)))
            staged.extend({"id": row["id"]} for row in before.iter_rows("source"))
            transaction.rename_table("scratch", "derived", on_conflict=TableNameConflict.REPLACE)
            compact_table(archive_root, "source")
            compact_table(archive_root, "derived")
            compacted = store.read_view()
            for name in ("source", "derived"):
                assert compacted.list_shards(name) != before.list_shards(name)

        current = store.read_view()
        assert current.list_shards("source") == compacted.list_shards("source")
        assert current.keys("derived") == {(1,)}


def test_private_table_rename_rejects_a_concurrent_source_append(archive_root):
    with DataStore.open(archive_root, flush_interval=3600) as store:
        store.table("derived", primary_key=("id",)).append({"id": 0})
        source = store.table("source", primary_key=("id",))
        source.append({"id": 1})
        store.flush()

        with pytest.raises(CommitConflict):
            with store.transaction() as transaction:
                transaction.require_unchanged("source")
                staged = transaction.create_table("scratch", metadata=TableMetadata(primary_key=("id",)))
                staged.add({"id": 1})
                transaction.rename_table("scratch", "derived", on_conflict=TableNameConflict.REPLACE)
                with DataStore.open(archive_root) as other:
                    other.table("source", primary_key=("id",)).append({"id": 2})

        reader = store.read_view()
        assert reader.keys("source") == {(1,), (2,)}
        assert reader.keys("derived") == {(0,)}
        assert "scratch" not in reader.table_names()


def test_rename_published_table_moves_existing_shards_and_appends(archive_root):
    with DataStore.open(archive_root, flush_interval=3600) as store:
        store.table("source", primary_key=("id",)).append({"id": 1})
        store.table("destination", primary_key=("id",)).append({"id": 0})
        store.flush()
        pinned = store.read_view()

        with store.transaction() as transaction:
            transaction.table("source").add({"id": 2})
            with pytest.raises(ValueError):
                transaction.rename_table("source", "destination")
            transaction.rename_table("source", "destination", on_conflict=TableNameConflict.REPLACE)
            transaction.table("destination").add({"id": 3})

        current = store.read_view()
        assert current.table_names() == ("destination",)
        assert current.keys("destination") == {(1,), (2,), (3,)}
        assert pinned.keys("source") == {(1,)}
        assert pinned.keys("destination") == {(0,)}
        assert pinned.list_shards("source")[0] in current.list_shards("destination")


def test_transaction_can_publish_empty_tables_and_drop_existing_tables(archive_root):
    with DataStore.open(archive_root, flush_interval=3600) as store:
        store.table("old", primary_key=("id",)).append({"id": 1})
        store.flush()

        with store.transaction(author="schema-admin", message="reset items") as transaction:
            transaction.create_table("empty", metadata=TableMetadata(primary_key=("id",)))
            transaction.drop_table("old")
            assert store.read_view().table_names() == ("old",)

        current = store.read_view()
        assert current.table_names() == ("empty",)
        assert current.table_metadata("empty").primary_key == ("id",)
        assert current.schema_version("empty") == 1
        info = current.commit_info
        assert info is not None
        assert (info.author, info.message) == ("schema-admin", "reset items")


def test_multi_writer_compose(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="worker-a") as a:
        ta = a.table("samples", primary_key=("task", "doc_id"))
        ta.append({"task": "arc", "doc_id": "a", "score": 1.0})
        a.flush()
    with DataStore.open(root, writer_id="worker-b") as b:
        tb = b.table("samples", primary_key=("task", "doc_id"))
        tb.append({"task": "arc", "doc_id": "b", "score": 2.0})
        b.flush()

    rows = _rows(ReadView(root), "samples")
    assert {r["doc_id"] for r in rows} == {"a", "b"}


def test_later_commit_prevents_compaction_shadowing(archive_root):
    # A key compacted into a higher generation must still be overwritten by a later low-generation
    # append. The user commit sequence ranks before compaction generation.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.append({"task": "arc", "doc_id": "1", "score": 1.0})
        store.flush()
        table.append({"task": "arc", "doc_id": "2", "score": 1.0})
        store.flush()
    compact_table(root, "samples")
    assert ReadView(root).list_shards("samples")[0].generation == 1

    with DataStore.open(root, writer_id="w2") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "1", "score": 2.0})
    rows = _rows(ReadView(root), "samples")
    assert {row["doc_id"]: row["score"] for row in rows} == {"1": 2.0, "2": 1.0}


def test_keys_lists_deduped_primary_keys(archive_root):
    # keys() is the resume primitive: the deduplicated set of primary-key tuples already committed, so a
    # writer can skip finished work. A re-delivered key appears once; an absent table is the empty set.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.extend([{"task": "arc", "doc_id": "1"}, {"task": "arc", "doc_id": "2"}])
        store.flush()
        table.append({"task": "arc", "doc_id": "1"})
        store.flush()
    reader = ReadView(root)
    assert reader.keys("samples") == {("arc", "1"), ("arc", "2")}
    assert reader.keys("does-not-exist") == set()


def test_arrow_byte_cap_requests_an_early_flush(tmp_path):
    # Each stamped row occupies 76 Arrow bytes. A 160-byte cap holds two retained row tables and asks
    # the scheduler to flush when the third arrives.
    class RecordingScheduler:
        def __init__(self):
            self.flushes = 0

        def request_flush(self):
            self.flushes += 1

        def raise_if_failed(self):
            pass

        def flush_table(self, _table):
            raise AssertionError("flush_table is not used by this test")

    scheduler = RecordingScheduler()
    table = DataTable(
        "samples",
        writer_id="w1",
        layout=FineStoreLayout(str(tmp_path / "run")),
        metadata_path=str(tmp_path / "schema.json"),
        incarnation=INITIAL_TABLE_INCARNATION,
        max_buffer_bytes=160,
        scheduler=scheduler,
        primary_key=("id",),
        schema=pa.schema([("id", pa.int64()), ("payload", pa.binary())]),
        schema_version=1,
    )
    table.append({"id": 0, "payload": b"x" * 50})
    assert scheduler.flushes == 0
    table.append({"id": 1, "payload": b"y" * 50})
    assert scheduler.flushes == 0
    table.append({"id": 2, "payload": b"z" * 50})
    assert scheduler.flushes == 1


def test_large_flush_splits_into_prunable_row_groups(monkeypatch, archive_root):
    # A flush larger than the row-group cap writes several row groups, not one, so a reader can prune
    # to the groups a filter needs. Shrink the cap so a handful of rows spans several groups.
    monkeypatch.setattr(shard_writer, "ROW_GROUP_ROWS", 2)
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.extend([{"task": "arc", "doc_id": f"{i:03d}"} for i in range(7)])
        store.flush()
    shard = ReadView(root).list_shards("samples")[0].path
    metadata = _parquet_metadata(shard)
    assert metadata.num_rows == 7
    assert metadata.num_row_groups == 4  # ceil(7 / 2)


@pytest.mark.parametrize("explicit_schema", [False, True])
def test_row_groups_use_arrow_buffer_bytes(monkeypatch, explicit_schema, archive_root):
    # Each stamped row occupies 76 Arrow bytes, so the target fits two rows per group.
    monkeypatch.setattr(shard_writer, "ROW_GROUP_TARGET_BYTES", 160)
    root = archive_root
    schema = pa.schema([("id", pa.int64()), ("payload", pa.binary())]) if explicit_schema else None
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("id",), schema=schema)
        table.extend([{"id": index, "payload": bytes([index]) * 50} for index in range(3)])
        store.flush()

    shard = ReadView(root).list_shards("samples")[0].path
    metadata = _parquet_metadata(shard)
    assert metadata.num_rows == 3
    assert metadata.num_row_groups == 2


def test_full_read_of_overlapping_shards_holds_a_few_row_groups_per_shard(monkeypatch, archive_root):
    # Every shard spans the whole key range, so the ordered read keeps all of them open together.
    # Shrink the row groups, read-ahead and merge slices so each shard has about 30 groups.
    monkeypatch.setattr(shard_writer, "ROW_GROUP_TARGET_BYTES", 64 * 1024)
    monkeypatch.setattr(reader_module, "_ROW_GROUP_PREFETCH_BYTES", 64 * 1024)
    monkeypatch.setattr(reader_module, "_MERGE_BATCH_BYTES", 16 * 1024)
    shards, rows_per_shard, payload_bytes = 8, 2_000, 1_000
    rng = random.Random(0)
    with DataStore.open(archive_root, writer_id="w", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("id",), on_conflict=OnConflict.SUPERSEDE)
        for shard in range(shards):
            table.extend(
                {"id": index * shards + shard, "payload": rng.randbytes(payload_bytes)}
                for index in range(rows_per_shard)
            )
            store.flush()

    baseline = pa.total_allocated_bytes()
    peak = rows = 0
    for _ in ReadView(archive_root).iter_rows("samples"):
        rows += 1
        if rows % 50 == 0:
            peak = max(peak, pa.total_allocated_bytes() - baseline)

    assert rows == shards * rows_per_shard
    # A shard decodes to about 2 MB; holding each one whole would take about 16 MB.
    assert peak < 4 * 1024 * 1024


class _CountingExecutor(ThreadPoolExecutor):
    def __init__(self) -> None:
        super().__init__(max_workers=2)
        self.submitted = 0

    def submit(self, fn, /, *args, **kwargs):
        self.submitted += 1
        return super().submit(fn, *args, **kwargs)


@pytest.mark.parametrize(("budget", "reads_before_first_group"), [(64 * 1024, 2), (16 * 1024, 1)])
def test_row_groups_far_above_the_read_ahead_budget_get_no_read_ahead(
    monkeypatch, archive_root, budget, reads_before_first_group
):
    # Groups of about 60 KB: one budget's worth reads one group ahead, a quarter of it reads none,
    # so a shard written with large row groups holds one decoded group, not two.
    monkeypatch.setattr(shard_writer, "ROW_GROUP_TARGET_BYTES", 64 * 1024)
    monkeypatch.setattr(reader_module, "_ROW_GROUP_PREFETCH_BYTES", budget)
    with DataStore.open(archive_root, writer_id="w", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("id",), on_conflict=OnConflict.SUPERSEDE)
        table.extend({"id": index, "payload": bytes(1_000)} for index in range(500))
        store.flush()
    view = ReadView(archive_root)
    plan = view._read_plan("samples", None, None)
    assert plan is not None
    with _CountingExecutor() as executor:
        groups = reader_module.iter_shard_row_groups(plan.shards[0], plan.schema, plan.filesystem, executor)
        with closing(groups):
            next(groups)
            assert executor.submitted == reads_before_first_group


def test_schema_evolution_null_promotes_missing_column(archive_root):
    root = archive_root
    # An "old" writer without the difficulty column.
    with DataStore.open(root, writer_id="old") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "1"})
        store.flush()
    # A "new" writer that added a column.
    with DataStore.open(root, writer_id="new") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "2", "difficulty": 3})
        store.flush()

    result = ReadView(root).scan("samples")
    assert "difficulty" in result.column_names
    by_doc = {r["doc_id"]: r["difficulty"] for r in result.to_pylist()}
    assert by_doc == {"1": None, "2": 3}


def test_point_lookup_preserves_schema_from_older_versions(archive_root):
    with DataStore.open(archive_root, flush_interval=600) as store:
        table = store.table("samples", primary_key=("id",), on_conflict=OnConflict.SUPERSEDE)
        table.append({"id": 1, "before": 10})
        store.flush()
        table.append({"id": 1, "after": 20})
        store.flush()

        row = ReadView(archive_root).point("samples", id=1)
        assert row["before"] is None
        assert row["after"] == 20


def test_empty_dict_column_is_writable(archive_root):
    # Every row's metrics is empty: the column would be a zero-field parquet struct, so it is dropped
    # at write time and reads back as absent rather than failing the flush.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.append({"task": "arc", "doc_id": "1", "metrics": {}})
        store.flush()
    rows = _rows(ReadView(root), "samples")
    assert rows[0]["doc_id"] == "1"


def test_blob_write_and_resolve(archive_root):
    root = archive_root
    payload = b'{"steps": [1, 2, 3]}'
    with DataStore.open(root, writer_id="w1") as store:
        uri = store.write_object("traj/t1.json", payload, {"task": "arc"})
        store.flush()
    assert uri == "finestore://blobs/traj/t1.json"
    assert ReadView(root).resolve(uri) == payload
    assert ReadView(root).read_blob("missing") is None


def test_large_blob_uses_bounded_parts_without_migrating_inline_blobs(tmp_path):
    root = str(tmp_path / "run")
    inline = b"legacy"
    with DataStore.open(root, writer_id="old") as store:
        store.write_object("old", inline)
        inline_token = store.flush()
    assert inline_token is not None
    inline_manifest = json.loads(StoragePath(inline_token.manifest_path).read_text())
    assert inline_manifest["required_features"] == []

    payload = b"x" * (OBJECT_PART_BYTES + 1)
    with DataStore.open(root, writer_id="new") as store:
        store.write_object("large", payload)
        token = store.flush()
    assert token is not None

    view = ReadView(root)
    assert view.read_blob("old") == inline
    assert view.read_blob("large") == payload
    assert view.read_blobs(["old", "large", "absent", "old"]) == {"old": inline, "large": payload}
    parts = view.scan(
        BlobTables.PARTS,
        columns=[BlobColumns.NAME, BlobColumns.PART, BlobColumns.DATA],
    )
    assert parts is not None
    assert [(row["name"], row["part"], len(row["data"])) for row in parts.to_pylist()] == [
        ("large", 0, OBJECT_PART_BYTES),
        ("large", 1, 1),
    ]
    part_shards = view.list_shards(BlobTables.PARTS)
    assert len(part_shards) == 1
    assert _parquet_metadata(part_shards[0].path).num_row_groups == 2

    manifest = json.loads(StoragePath(token.manifest_path).read_text())
    assert manifest["required_features"] == [CHUNKED_BLOBS_FEATURE]


def _commit_object(store: DataStore, name: str, data: bytes) -> None:
    with store.unbounded_transaction() as transaction:
        transaction.write_object(name, data)


def test_written_objects_are_released_once_committed(tmp_path):
    root = str(tmp_path / "run")
    size = 1024 * 1024
    count = 8
    with DataStore.open(root, flush_interval=3600) as store:
        # The first writes register the blob tables, which stay for the life of the store.
        _commit_object(store, "warm-up", b"w" * size)
        store.write_object("warm-up-buffered", b"w" * size)
        store.flush()
        gc.collect()
        tracemalloc.start()
        try:
            for index in range(count):
                _commit_object(store, f"committed-{index}", bytes([index]) * size)
                store.write_object(f"buffered-{index}", bytes([index]) * size)
                store.flush()
            gc.collect()
            retained, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    assert retained < size
    view = ReadView(root)
    assert view.read_blob(f"committed-{count - 1}") == bytes([count - 1]) * size
    assert view.read_blob(f"buffered-{count - 1}") == bytes([count - 1]) * size


def test_blob_inline_boundary_and_batch_parts_survive_rewrites(monkeypatch, archive_root):
    root = archive_root
    monkeypatch.setattr(store_module, "OBJECT_PART_BYTES", 64 * 1024)
    inline = b"a" * INLINE_BLOB_BYTES
    first = b"b" * (INLINE_BLOB_BYTES + 1)
    second = b"c" * (INLINE_BLOB_BYTES + 2)
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        store.write_object("inline", inline)
        store.write_object("first", first)
        store.write_object("second", second)
        store.flush()
        store.write_object("first", b"d" * (INLINE_BLOB_BYTES + 3))
        store.flush()
        for index in range(6):
            store.write_object("inline", f"replacement-{index}".encode())
            store.flush()

    view = ReadView(root)
    assert view.read_blobs(["missing", "first", "inline", "second", "first"]) == {
        "first": b"d" * (INLINE_BLOB_BYTES + 3),
        "inline": b"replacement-5",
        "second": second,
    }
    descriptors = view.scan(BlobTables.DESCRIPTORS, columns=[BlobColumns.NAME, BlobColumns.PART_COUNT])
    assert descriptors is not None
    assert {row["name"]: row["part_count"] for row in descriptors.to_pylist()} == {
        "first": 3,
        "inline": None,
        "second": 3,
    }


def test_blob_descriptor_row_groups_remain_bounded_after_compaction(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        for index in range(513):
            store.write_object(f"{index:04d}", b"value")
        store.flush()
        for index in range(513, 1025):
            store.write_object(f"{index:04d}", b"value")
        store.flush()

    compact_table(root, BlobTables.DESCRIPTORS)
    shard = ReadView(root).list_shards(BlobTables.DESCRIPTORS)[0].path
    metadata = _parquet_metadata(shard)
    assert metadata.num_rows == 1025
    assert metadata.num_row_groups == 2
    assert all(metadata.row_group(index).num_rows <= 1024 for index in range(metadata.num_row_groups))


def test_open_blob_reads_incrementally_across_parts(archive_root):
    root = archive_root
    payload = b"a" * (OBJECT_PART_BYTES - 2) + b"bcdef"
    with DataStore.open(root, writer_id="w1") as store:
        store.write_object("large", payload)
        store.flush()

    view = ReadView(root)
    stream = view.open_blob("large")
    assert stream is not None
    assert not stream.seekable()
    with stream:
        assert stream.read(OBJECT_PART_BYTES - 1) == payload[: OBJECT_PART_BYTES - 1]
        assert stream.read(4) == payload[OBJECT_PART_BYTES - 1 :]
        assert stream.read() == b""
    assert stream.closed
    assert view.open_blob("missing") is None


def test_chunked_blob_stream_detects_missing_parts_at_eof(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        store.write_object("large", b"x" * (OBJECT_PART_BYTES + 1))
        token = store.flush()
    assert token is not None

    manifest_path = StoragePath(token.manifest_path)
    manifest = json.loads(manifest_path.read_text())
    del manifest["tables"][BlobTables.PARTS]
    manifest_path.write_text(json.dumps(manifest))

    stream = ReadView(root).open_blob("large")
    assert stream is not None
    with stream:
        with pytest.raises(BlobCorruptionError):
            stream.read()
    with pytest.raises(BlobCorruptionError):
        ReadView(root).read_blobs(["large"])


def test_chunked_blob_rewrite_ignores_stale_tail_parts(archive_root):
    root = archive_root
    first = b"a" * (2 * OBJECT_PART_BYTES + 1)
    second = b"b" * (OBJECT_PART_BYTES + 1)
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        store.write_object("archive.log", first)
        store.flush()
        store.write_object("archive.log", second)
        store.seal()

    view = ReadView(root)
    assert view.read_blob("archive.log") == second
    assert view.read_blobs(["archive.log"]) == {"archive.log": second}

    with DataStore.open(root, writer_id="w2") as store:
        store.write_object("archive.log", b"inline")
        store.flush()
    assert ReadView(root).read_blob("archive.log") == b"inline"


def test_later_writer_chunked_blob_supersedes_descriptor_and_parts(archive_root):
    root = archive_root
    first_payload = b"a" * (OBJECT_PART_BYTES + 1)
    second_payload = b"b" * (OBJECT_PART_BYTES + 1)
    with DataStore.open(root, writer_id="first", flush_interval=3600) as first:
        with DataStore.open(root, writer_id="second", flush_interval=3600) as second:
            first.write_object("shared", first_payload)
            second.write_object("shared", second_payload)
            first.flush()
            second.flush()

    assert ReadView(root).read_blob("shared") == second_payload


def test_blob_rewrite_supersedes_by_name(archive_root):
    # Blobs are a table keyed by name, so re-writing a name buffers a higher-_seq row that the reader's
    # dedup keeps -- the latest payload wins, like any other primary-key collision.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        uri = store.write_object("t1.json", b"first")
        store.write_object("t1.json", b"second")
        store.flush()
    assert ReadView(root).resolve(uri) == b"second"


def test_compaction_replaces_sources_logically_and_retains_objects(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        for i in range(3):
            table.append({"task": "arc", "doc_id": str(i)})
            store.flush()  # three separate level-0 shards

        before = ReadView(root).list_shards("samples")
        assert len(before) == 3

        assert compact_table(root, "samples").written == 3

    after = ReadView(root).list_shards("samples")
    assert len(after) == 1
    assert after[0].generation == 1
    assert all(StoragePath(shard.path).exists() for shard in before)
    rows = _rows(ReadView(root), "samples")
    assert {r["doc_id"] for r in rows} == {"0", "1", "2"}


def test_manifest_binds_flush_and_compaction_shard_bytes(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("doc_id",))
        table.append({"doc_id": "1"})
        store.flush()
        table.append({"doc_id": "2"})
        store.flush()

        level_zero = ReadView(root).list_shards("samples")[0]
        level_zero_bytes = StoragePath(level_zero.path).read_bytes()
        assert level_zero.size_bytes == len(level_zero_bytes)
        assert level_zero.content_sha256 == hashlib.sha256(level_zero_bytes).hexdigest()

        compact_table(root, "samples")
    compacted = ReadView(root).list_shards("samples")[0]
    compacted_bytes = StoragePath(compacted.path).read_bytes()
    assert compacted.size_bytes == len(compacted_bytes)
    assert compacted.content_sha256 == hashlib.sha256(compacted_bytes).hexdigest()


def test_read_view_remains_valid_after_compaction(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.extend([{"task": "arc", "doc_id": str(i)} for i in range(2)])
        store.flush()
        table.extend([{"task": "arc", "doc_id": str(i)} for i in range(2, 4)])
        store.flush()

        pinned = ReadView(root)
        compact_table(root, "samples")
    assert {s.generation for s in pinned.list_shards("samples")} == {0}
    assert {s.generation for s in ReadView(root).list_shards("samples")} == {1}
    assert {row["doc_id"] for row in _rows(pinned, "samples")} == {"0", "1", "2", "3"}


def test_read_view_at_a_past_commit_ignores_later_commits_and_compaction(archive_root):
    with DataStore.open(archive_root, writer_id="w1") as store:
        store.table("tasks", primary_key=("task_id",), on_conflict=OnConflict.SUPERSEDE)
        with store.transaction(author="alice", message="add a and b") as transaction:
            transaction.table("tasks").extend([{"task_id": "a", "rev": 1}, {"task_id": "b", "rev": 1}])
        first = transaction.token
        with store.transaction(author="alice", message="fix a, add c") as transaction:
            transaction.table("tasks").extend([{"task_id": "a", "rev": 2}, {"task_id": "c", "rev": 1}])
    compact_table(archive_root, "tasks")

    assert first is not None
    past = ReadView.at(archive_root, first.commit_id)
    assert past.commit_info is not None and past.commit_info.message == "add a and b"
    assert {row["task_id"]: row["rev"] for row in _rows(past, "tasks")} == {"a": 1, "b": 1}
    assert {row["task_id"]: row["rev"] for row in _rows(ReadView(archive_root), "tasks")} == {"a": 2, "b": 1, "c": 1}


def test_recompaction_merges_all_generations(archive_root):
    # Recompaction must merge an already compacted shard with a later level-zero shard.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.extend([{"task": "arc", "doc_id": str(i), "score": float(i)} for i in range(2)])
        store.flush()
        table.extend([{"task": "arc", "doc_id": str(i), "score": float(i)} for i in range(2, 4)])
        store.flush()
    compact_table(root, "samples")
    assert {s.generation for s in ReadView(root).list_shards("samples")} == {1}

    with DataStore.open(root, writer_id="w2") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "4", "score": 4.0})
        store.flush()

    assert compact_table(root, "samples").written == 5
    assert {s.generation for s in ReadView(root).list_shards("samples")} == {2}
    rows = {r["doc_id"]: r["score"] for r in _rows(ReadView(root), "samples")}
    assert rows == {"0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0}


def test_compaction_deduplicates_one_level_zero_shard_then_becomes_stable(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("doc_id",), on_conflict=OnConflict.SUPERSEDE)
        table.append({"doc_id": "1", "score": 1})
        table.append({"doc_id": "1", "score": 2})
        store.flush()

    result = compact_table(root, "samples")
    assert result == CompactionResult(written=1, superseded=1)
    stable = ReadView(root)
    stable_token = stable.token
    stable_shards = stable.list_shards("samples")
    assert stable.scan("samples", columns=["doc_id", "score"]).to_pylist() == [{"doc_id": "1", "score": 2}]

    assert compact_table(root, "samples").written == 0
    unchanged = ReadView(root)
    assert unchanged.token == stable_token
    assert unchanged.list_shards("samples") == stable_shards


def test_compaction_unifies_evolved_schema(archive_root):
    # Two writers wrote different columns; the compacted shard carries both columns,
    # null where a source lacked one.
    root = archive_root
    with DataStore.open(root, writer_id="old") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "1", "a": 1})
        store.flush()
    with DataStore.open(root, writer_id="new") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "2", "b": 2})
        store.flush()

    compact_table(root, "samples")
    rows = {r["doc_id"]: (r.get("a"), r.get("b")) for r in _rows(ReadView(root), "samples")}
    assert rows == {"1": (1, None), "2": (None, 2)}


def test_compaction_streams_multiple_row_groups(monkeypatch, archive_root):
    # A tiny output row group forces a compacted shard to span several groups; re-compacting it with a
    # fresh level-0 shard must read those groups and preserve every value.
    monkeypatch.setattr(shard_writer, "ROW_GROUP_ROWS", 2)
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"))
        table.extend([{"task": "arc", "doc_id": f"{i:03d}", "score": float(i)} for i in range(4)])
        store.flush()
        table.extend([{"task": "arc", "doc_id": f"{i:03d}", "score": float(i)} for i in range(4, 7)])
        store.flush()
    compact_table(root, "samples")  # g1 spanning ceil(7/2) row groups

    with DataStore.open(root, writer_id="w2") as store:
        store.table("samples", primary_key=("task", "doc_id")).extend(
            [{"task": "arc", "doc_id": f"{i:03d}", "score": float(i)} for i in range(7, 10)]
        )
        store.flush()

    assert compact_table(root, "samples").written == 10
    assert {s.generation for s in ReadView(root).list_shards("samples")} == {2}
    rows = {r["doc_id"]: r["score"] for r in _rows(ReadView(root), "samples")}
    assert rows == {f"{i:03d}": float(i) for i in range(10)}


def test_compaction_splits_output_into_disjoint_ascending_key_ranges(monkeypatch, archive_root):
    # Overlapping flushes merge into several output shards; each key lands in exactly one, newest first.
    monkeypatch.setattr(shard_writer, "ROW_GROUP_ROWS", 8)
    root = archive_root
    store = DataStore.open(root, writer_id="w1", flush_interval=3600)
    table = store.table("samples", primary_key=("id",), on_conflict=OnConflict.SUPERSEDE)
    for revision in range(4):
        table.extend({"id": index, "revision": revision, "pad": "x" * 256} for index in range(revision, 120, 2))
        store.flush()
    store.request_stop()

    compact_table(root, "samples", target_bytes=8 * 1024)

    view = ReadView(root)
    shards = sorted(view.list_shards("samples"), key=lambda shard: shard.min_key or ())
    assert len(shards) > 1
    assert all(earlier.max_key < later.min_key for earlier, later in itertools.pairwise(shards))
    assert sum(shard.rows for shard in shards) == 120
    revisions = {row["id"]: row["revision"] for row in _rows(view, "samples", columns=["id", "revision"])}
    assert revisions == {index: index if index < 2 else 2 + index % 2 for index in range(120)}


def test_rows_without_every_key_column_merge_in_key_order_before_and_after_compaction(monkeypatch, archive_root):
    # A row missing a key column leaves its flush unsorted, so both the reader and compaction must sort it
    # before merging; one-row row groups make the unsorted shard arrive in several pieces.
    monkeypatch.setattr(shard_writer, "ROW_GROUP_ROWS", 1)
    root = archive_root
    store = DataStore.open(root, writer_id="w1", flush_interval=3600)
    table = store.table("samples", primary_key=("task", "doc"), on_conflict=OnConflict.SUPERSEDE)
    table.extend([{"task": "b", "doc": 1, "value": 1}, {"task": "a", "doc": 2, "value": 1}])
    store.flush()
    table.extend([{"task": "b", "doc": 1, "value": 2}, {"task": "a", "value": 2}, {"task": "a", "doc": 2, "value": 3}])
    store.flush()
    store.request_stop()
    expected = [
        {"task": "a", "doc": 2, "value": 3},
        {"task": "a", "doc": None, "value": 2},
        {"task": "b", "doc": 1, "value": 2},
    ]

    assert list(ReadView(root).iter_rows("samples", columns=["task", "doc", "value"])) == expected
    assert compact_table(root, "samples") == CompactionResult(written=3, superseded=2)
    assert list(ReadView(root).iter_rows("samples", columns=["task", "doc", "value"])) == expected


def test_a_key_column_no_row_sets_is_null_for_every_row(archive_root):
    # No row carries "doc", so the column is absent from every shard and versions resolve on "task" alone.
    root = archive_root
    store = DataStore.open(root, writer_id="w1", flush_interval=3600)
    table = store.table("samples", primary_key=("task", "doc"), on_conflict=OnConflict.SUPERSEDE)
    table.extend([{"task": "b", "value": 1}, {"task": "a", "value": 1}])
    store.flush()
    table.append({"task": "b", "value": 2})
    store.flush()
    store.request_stop()
    expected = [{"task": "a", "value": 1}, {"task": "b", "value": 2}]

    view = ReadView(root)
    assert list(view.iter_rows("samples", columns=["task", "value"])) == expected
    assert sorted(_rows(view, "samples", columns=["task", "value"]), key=lambda row: row["task"]) == expected
    assert compact_table(root, "samples") == CompactionResult(written=2, superseded=1)
    assert list(ReadView(root).iter_rows("samples", columns=["task", "value"])) == expected


def test_compaction_bounds_oversized_row_read_ahead_and_preserves_latest_values(tmp_path, monkeypatch):
    row_bytes = 1024 * 1024
    monkeypatch.setattr(shard_writer, "ROW_GROUP_TARGET_BYTES", row_bytes // 2)
    measurements = []
    for rows_per_shard in (16, 32):
        root = str(tmp_path / f"run-{rows_per_shard}")
        with DataStore.open(
            root,
            flush_interval=3600,
            max_buffer_bytes=2**40,
            compaction_levels=(1000,),
            compaction_target_bytes=4 * row_bytes,
        ) as store:
            table = store.table("samples", primary_key=("id",), on_conflict=OnConflict.SUPERSEDE)
            for revision in range(4):
                for index in range(rows_per_shard):
                    table.append({"id": index, "revision": revision, "doc": f"{revision}:{index}:" + "x" * row_bytes})
                store.flush()
            pinned = ReadView(root)
            assert len(pinned.list_shards("samples")) == 4

            default_pool = pa.default_memory_pool()
            pool = pa.proxy_memory_pool(default_pool)
            pa.set_memory_pool(pool)
            try:
                result = store.compact("samples")
                measurements.append(pool.max_memory())
            finally:
                pa.set_memory_pool(default_pool)
            gc.collect()

            assert rows_per_shard <= result.written <= 4 * rows_per_shard
            assert result.written + result.superseded == 4 * rows_per_shard
            observed = 0
            for row in ReadView(root).iter_rows("samples"):
                assert (row["id"], row["revision"], row["doc"]) == (
                    observed,
                    3,
                    f"3:{observed}:" + "x" * row_bytes,
                )
                observed += 1
            assert observed == rows_per_shard
            assert all(StoragePath(shard.path).exists() for shard in pinned.list_shards("samples"))

    # More row groups must not grow decoded input memory with total file size.
    assert measurements[1] <= measurements[0] + 4 * row_bytes, measurements


def test_typed_on_disk_metadata(archive_root):
    # The three on-disk contracts are typed pydantic objects with clear owners: the store stamps the
    # archive-wide metadata at open, the per-table metadata at registration, and the seal marker at
    # seal. Each round-trips through its model.
    root = archive_root
    layout = FineStoreLayout(root)
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"), schema_version=3)
        table.append({"task": "arc", "doc_id": "1"})
        store.seal()

    archive = ArchiveMetadata.model_validate_json(StoragePath(layout.archive_path).read_text())
    assert archive.format_version == FORMAT_VERSION

    table_meta = ReadView(root).table_metadata("samples")
    assert table_meta.primary_key == ("task", "doc_id")
    assert table_meta.schema_version == 3

    seal = ReadView(root).seal_marker()
    assert seal is not None
    assert seal.writer == "w1"


def test_reader_refuses_a_future_format(archive_root):
    # A reader must not silently misread an archive a newer finestore wrote; the archive metadata
    # records the format version and scan refuses one it does not understand.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "1"})
        store.flush()
    # A newer build's migration advances the marker and republishes HEAD with its format.
    layout = FineStoreLayout(root)
    StoragePath(layout.archive_path).write_text(ArchiveMetadata(format_version=FORMAT_VERSION + 1).model_dump_json())
    head = HeadMetadata.model_validate_json(StoragePath(layout.head_path).read_bytes())
    StoragePath(layout.head_path).write_text(
        head.model_copy(update={"format_version": FORMAT_VERSION + 1}).model_dump_json()
    )
    with pytest.raises(FormatVersionError, match="upgrade marin-finestore"):
        ReadView(root).scan("samples")
    with pytest.raises(FormatVersionError, match="upgrade marin-finestore"):
        DataStore.open(root)


def test_reader_refuses_unknown_required_manifest_feature(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        store.table("samples", primary_key=("doc_id",)).append({"doc_id": "1"})
        token = store.flush()
    assert token is not None

    manifest_path = StoragePath(token.manifest_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["required_features"] = ["deletion-vectors"]
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="deletion-vectors"):
        ReadView(root)


def test_required_feature_survives_commit_rebase(archive_root):
    root = archive_root
    coordinator = CommitCoordinator(FineStoreLayout(root))
    with DataStore.open(root, writer_id="initializer", flush_interval=3600):
        stale = coordinator.snapshot()
        with DataStore.open(root, writer_id="writer") as store:
            store.table("samples", primary_key=("doc_id",)).append({"doc_id": "1"})
            store.flush()

        coordinator.commit(
            CommitDelta(required_features=frozenset({CHUNKED_BLOBS_FEATURE})),
            base=stale,
        )

    view = ReadView(root)
    assert view.point("samples", doc_id="1") is not None
    assert view.token is not None
    manifest = json.loads(StoragePath(view.token.manifest_path).read_text())
    assert manifest["required_features"] == [CHUNKED_BLOBS_FEATURE]


def test_commit_refreshes_head_after_conflict_backoff(monkeypatch, archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="initializer", flush_interval=3600):
        pass

    layout = FineStoreLayout(root)
    coordinator = CommitCoordinator(layout)
    competitor = CommitCoordinator(layout)
    real_head = coordinator._head
    head_type = type(real_head)
    real_write = head_type.write
    first_write = True

    def first_write_conflicts(head, data, *, expected_version):
        nonlocal first_write
        if head is real_head and first_write:
            first_write = False
            raise ConditionalWriteError("injected conflict")
        return real_write(head, data, expected_version=expected_version)

    monkeypatch.setattr(head_type, "write", first_write_conflicts)
    sleeps = 0

    def advance_head(_delay):
        nonlocal sleeps
        sleeps += 1
        if sleeps == 1:
            competitor.commit(CommitDelta())

    monkeypatch.setattr(timing.time, "sleep", advance_head)

    token = coordinator.commit(CommitDelta())

    assert sleeps == 1
    assert token.sequence == 2


def test_commit_preserves_unknown_optional_manifest_fields(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="first") as store:
        store.table("samples", primary_key=("doc_id",)).append({"doc_id": "1"})
        token = store.flush()
    assert token is not None

    manifest_path = StoragePath(token.manifest_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["future_manifest"] = {"retention": "keep"}
    manifest["tables"]["samples"]["future_table"] = "keep"
    manifest["tables"]["samples"]["shards"][0]["future_shard"] = 17
    manifest_path.write_text(json.dumps(manifest))

    with DataStore.open(root, writer_id="second") as store:
        store.table("samples", primary_key=("doc_id",)).append({"doc_id": "2"})
        next_token = store.flush()
    assert next_token is not None

    committed = json.loads(StoragePath(next_token.manifest_path).read_text())
    assert committed["future_manifest"] == {"retention": "keep"}
    assert committed["tables"]["samples"]["future_table"] == "keep"
    assert committed["tables"]["samples"]["shards"][0]["future_shard"] == 17


def test_read_view_reads_a_populated_archive_without_its_format_marker(archive_root):
    # Bucket lifecycle rules expire each object on its own clock. The write-once marker expires
    # while HEAD, rewritten by every commit, remains. HEAD carries the format version, so the
    # archive stays readable and the next writer open recreates the marker.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        store.table("samples", primary_key=("doc_id",)).append({"doc_id": "1"})
        store.flush()
    StoragePath(FineStoreLayout(root).archive_path).rm()

    assert [row["doc_id"] for row in _rows(ReadView(root), "samples")] == ["1"]

    with DataStore.open(root, writer_id="w2"):
        pass
    assert StoragePath(FineStoreLayout(root).archive_path).exists()


def test_read_view_refuses_an_older_format_with_migration_instructions(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "_archive.json").write_text('{"format_version": 1}')

    with pytest.raises(FormatVersionError, match="migrate it explicitly"):
        ReadView(str(root))


def test_seal_marker(archive_root):
    root = archive_root
    reader = ReadView(root)
    with DataStore.open(root, writer_id="w1") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "1"})
        assert not reader.is_sealed()
        store.seal()
    assert not reader.is_sealed()
    assert ReadView(root).is_sealed()


def test_seal_compacts_each_table_to_one_generation(archive_root):
    # seal is the materialize contract: it flushes then compacts every table, so a sealed archive is
    # one deduplicated Parquet shard per table. Two flushes of the same key collapse to a single
    # generation-1 shard holding the latest row -- readable without applying finestore's dedup rule.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        table = store.table("samples", primary_key=("task", "doc_id"), on_conflict=OnConflict.SUPERSEDE)
        table.append({"task": "arc", "doc_id": "1", "score": 1.0})
        store.flush()
        table.append({"task": "arc", "doc_id": "1", "score": 2.0})
        store.seal()
    shards = ReadView(root).list_shards("samples")
    assert len(shards) == 1
    assert shards[0].generation == 1
    assert ReadView(root).scan("samples", columns=["doc_id", "score"]).to_pylist() == [{"doc_id": "1", "score": 2.0}]


def test_seal_compacts_tables_not_registered_by_the_sealing_writer(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="first", flush_interval=3600) as store:
        table = store.table("history", primary_key=("id",))
        table.append({"id": "1"})
        store.flush()
        table.append({"id": "2"})
        store.flush()

    with DataStore.open(root, writer_id="sealer", flush_interval=3600) as store:
        store.seal()

    view = ReadView(root)
    assert view.table_names() == ("history",)
    assert len(view.list_shards("history")) == 1


def test_reader_none_for_absent_table(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        store.table("samples", primary_key=("task", "doc_id")).append({"task": "arc", "doc_id": "1"})
        store.flush()
    assert ReadView(root).scan("does-not-exist") is None


def test_single_table_flush_is_independent(archive_root):
    # DataTable.flush() persists just its own buffer; a sibling table's rows stay buffered. A long
    # flush interval keeps the background thread from flushing the sibling during the test.
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        samples = store.table("samples", primary_key=("task", "doc_id"))
        steps = store.table("steps", primary_key=("task", "step_id"))
        samples.append({"task": "arc", "doc_id": "1"})
        steps.append({"task": "arc", "step_id": 0})
        samples.flush()
        assert len(ReadView(root).list_shards("samples")) == 1
        assert ReadView(root).scan("steps") is None


def test_table_returns_shared_handle(archive_root):
    # Re-registering a table returns the same handle, so two appenders share one buffer and one
    # sequence counter rather than splitting rows across two.
    root = archive_root
    with DataStore.open(root, writer_id="w1") as store:
        first = store.table("samples", primary_key=("task", "doc_id"))
        second = store.table("samples", primary_key=("task", "doc_id"))
        assert first is second
        first.append({"task": "arc", "doc_id": "1"})
        second.append({"task": "arc", "doc_id": "2"})
        store.flush()
    rows = _rows(ReadView(root), "samples")
    assert {r["doc_id"] for r in rows} == {"1", "2"}


def test_explicit_schema_pins_types_and_rejects_mismatch(archive_root):
    # An explicit schema pins each column's type. A row that violates it fails the flush loudly rather
    # than silently writing an inferred type a later reader would see drift from; a conforming row
    # persists with exactly the declared types.
    root = archive_root
    schema = pa.schema(
        [
            ("task", pa.string()),
            ("doc_id", pa.string()),
            ("count", pa.int64()),
        ]
    )
    with pytest.raises(pa.ArrowInvalid):
        with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
            store.table("samples", primary_key=("task", "doc_id"), schema=schema).append(
                {"task": "arc", "doc_id": "1", "count": "not-an-int"}
            )
            store.flush()

    with DataStore.open(root, writer_id="w2", flush_interval=3600) as store:
        store.table("samples", primary_key=("task", "doc_id"), schema=schema).append(
            {"task": "arc", "doc_id": "2", "count": 5}
        )
        store.flush()
    result = ReadView(root).scan("samples", columns=["task", "doc_id", "count"])
    assert result.schema.field("count").type == pa.int64()
    assert result.to_pylist() == [{"task": "arc", "doc_id": "2", "count": 5}]


def test_transaction_publishes_tables_and_objects_with_one_token(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        store.table("purchases", primary_key=("order_id",))
        before = store.read_view()
        with store.transaction() as transaction:
            transaction.table("purchases").add({"order_id": "o1", "amount": 12})
            uri = transaction.write_object("receipts/o1", b"paid")
            assert transaction.lookup("receipts/o1") == b"paid"
            assert ReadView(root).scan("purchases") is None

        assert transaction.token is not None
        assert before.scan("purchases") is None
        assert before.resolve(uri) is None
        after = ReadView(root)
        assert after.token == transaction.token
        assert after.point("purchases", order_id="o1")["amount"] == 12
        assert after.resolve(uri) == b"paid"


def test_transaction_publishes_chunked_object_with_related_table(archive_root):
    root = archive_root
    payload = b"x" * (OBJECT_PART_BYTES + 1)
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        store.table("purchases", primary_key=("order_id",))
        with store.transaction() as transaction:
            transaction.table("purchases").add({"order_id": "o1"})
            uri = transaction.write_object("receipts/o1", payload)

        view = ReadView(root)
        assert view.token == transaction.token
        assert view.point("purchases", order_id="o1") is not None
        assert view.resolve(uri) == payload
        parts = view.scan(BlobTables.PARTS)
        assert parts is not None
        assert parts.num_rows == 2


def test_transaction_exception_publishes_nothing(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        store.table("purchases", primary_key=("order_id",))
        with pytest.raises(RuntimeError, match="abort"):
            with store.transaction() as transaction:
                transaction.table("purchases").add({"order_id": "o1"})
                staged = transaction.create_table("scratch", metadata=TableMetadata(primary_key=("id",)))
                staged.add({"id": 1})
                transaction.rename_table("scratch", "items")
                transaction.write_object("receipts/o1", b"paid")
                raise RuntimeError("abort")

        view = ReadView(root)
        assert view.scan("purchases") is None
        assert view.read_blob("receipts/o1") is None
        assert view.table_names() == ()


def test_transaction_limit_uses_arrow_buffer_bytes(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        store.table(
            "samples",
            primary_key=("id",),
            schema=pa.schema([("id", pa.int64()), ("payload", pa.binary())]),
        )
        transaction = store.transaction(max_bytes=150)
        transaction.table("samples").add({"id": 0, "payload": b"x" * 50})
        with pytest.raises(TransactionTooLarge):
            transaction.table("samples").add({"id": 1, "payload": b"y" * 50})
        transaction.commit()

        assert ReadView(root).scan("samples", columns=["id"]).to_pylist() == [{"id": 0}]


def test_transaction_counts_chunk_arrow_buffers_toward_payload_bound(archive_root):
    root = archive_root
    payload = b"x" * (OBJECT_PART_BYTES + 1)
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        with pytest.raises(TransactionTooLarge):
            with store.transaction(max_bytes=1024 * 1024) as transaction:
                transaction.write_object("large", payload)

        assert ReadView(root).read_blob("large") is None
        assert ReadView(root).scan(BlobTables.PARTS) is None


def test_transaction_lookup_is_pinned_to_its_starting_commit(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="first", flush_interval=3600) as first:
        transaction = first.transaction()
        with DataStore.open(root, writer_id="second", flush_interval=3600) as second:
            second.write_object("new", b"value")
            second.flush()
        assert transaction.lookup("new") is None
        transaction.commit()


def test_failed_multi_table_flush_restores_every_buffer(monkeypatch, archive_root):
    root = archive_root
    payload = b"x" * (OBJECT_PART_BYTES + 1)
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        store.table("purchases", primary_key=("order_id",)).append({"order_id": "o1"})
        store.table("refunds", primary_key=("refund_id",)).append({"refund_id": "r1"})
        store.write_object("receipt", payload)

        real_write = DataTable._write
        failed = False

        def fail_blob_write(table, pending):
            nonlocal failed
            if table.name == BlobTables.DESCRIPTORS and not failed:
                failed = True
                raise OSError("injected shard failure")
            return real_write(table, pending)

        monkeypatch.setattr(DataTable, "_write", fail_blob_write)
        with pytest.raises(OSError, match="injected"):
            store.flush()
        assert ReadView(root).scan("purchases") is None
        assert ReadView(root).scan("refunds") is None
        assert ReadView(root).read_blob("receipt") is None
        assert ReadView(root).scan(BlobTables.PARTS) is None

        monkeypatch.setattr(DataTable, "_write", real_write)
        token = store.flush()
        assert token is not None
        assert ReadView(root).point("purchases", order_id="o1") is not None
        assert ReadView(root).point("refunds", refund_id="r1") is not None
        assert ReadView(root).read_blob("receipt") == payload


def test_maintenance_compacts_after_shard_threshold(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600, compaction_levels=(2,)) as store:
        table = store.table("samples", primary_key=("doc_id",))
        for index in range(3):
            table.append({"doc_id": str(index)})
            store.flush()
        assert len(ReadView(root).list_shards("samples")) == 3

        store.maintain()
        shards = ReadView(root).list_shards("samples")
        assert len(shards) == 1
        assert shards[0].generation == 1


def test_close_compacts_small_blob_archive_and_preserves_pinned_view(archive_root):
    root = archive_root
    expected = {str(index): bytes([index]) * 4096 for index in range(22)}
    with DataStore.open(root, flush_interval=3600) as store:
        for start in range(0, 22, 2):
            with store.transaction() as transaction:
                for index in range(start, start + 2):
                    transaction.write_object(str(index), expected[str(index)])
        pinned = store.read_view()
        assert len(pinned.list_shards(BlobTables.DESCRIPTORS)) == 11
        store.write_object("tail", b"final buffered value")

    final = ReadView(root)
    assert len(final.list_shards(BlobTables.DESCRIPTORS)) == 1
    assert final.read_blobs([*expected, "tail"]) == {**expected, "tail": b"final buffered value"}
    assert pinned.read_blobs([*expected, "tail"]) == expected
    assert all(StoragePath(shard.path).exists() for shard in pinned.list_shards(BlobTables.DESCRIPTORS))

    store.close()
    with DataStore.open(root, flush_interval=3600) as reader:
        assert reader.read_view().read_blobs(list(expected)) == expected
    assert ReadView(root).token == final.token


def test_concurrent_closes_preserve_every_value(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="seed", flush_interval=3600) as seed:
        for name in ("seed-a", "seed-b"):
            seed.write_object(name, name.encode())
            seed.flush()

    with (
        DataStore.open(root, writer_id="first", flush_interval=3600) as first,
        DataStore.open(root, writer_id="second", flush_interval=3600) as second,
    ):
        for store, payload in ((first, b"older"), (second, b"newer")):
            store.write_object("shared", payload)
            store.flush()
            store.write_object(store.writer_id, payload)
            store.flush()
        second.table("unrelated", primary_key=("id",)).append({"id": "retained"})
        second.flush()
        pinned = ReadView(root)
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(store.close) for store in (first, second)]
            for future in futures:
                future.result(timeout=10)

    final = ReadView(root)
    expected = {"seed-a": b"seed-a", "seed-b": b"seed-b", "first": b"older", "second": b"newer", "shared": b"newer"}
    assert final.read_blobs(list(expected)) == expected
    assert pinned.read_blobs(list(expected)) == expected
    assert final.scan("unrelated", columns=["id"]).to_pylist() == [{"id": "retained"}]


def test_close_does_not_shadow_newer_foreign_level_zero_value(archive_root):
    root = archive_root
    with (
        DataStore.open(root, writer_id="first", flush_interval=3600) as first,
        DataStore.open(root, writer_id="second", flush_interval=3600) as second,
    ):
        first.write_object("shared", b"older")
        first.flush()
        first.write_object("first-only", b"retained")
        first.flush()
        second.write_object("shared", b"newer")
        second.flush()
        first.close()
        view = ReadView(root)
        assert view.read_blobs(["shared", "first-only"]) == {"shared": b"newer", "first-only": b"retained"}


@pytest.mark.parametrize("budget", ["bytes", "rows"])
def test_close_budget_skips_large_group_and_continues_with_smaller_table(monkeypatch, budget, archive_root):
    root = archive_root
    payload = random.Random(0).randbytes(4096)
    with DataStore.open(root, flush_interval=3600) as store:
        for name, batch_rows in (("c", 1), ("b", 2), ("a", 1)):
            table = store.table(name, primary_key=("id",))
            for batch in range(2):
                table.extend(
                    {"id": batch * batch_rows + index, "value": payload if name == "b" else b"small"}
                    for index in range(batch_rows)
                )
                store.flush()
        before = ReadView(root)
        if budget == "bytes":
            limit = sum(shard.size_bytes for name in ("a", "c") for shard in before.list_shards(name))
            monkeypatch.setattr(store_module, "_CLOSE_COMPACTION_MAX_INPUT_BYTES", limit)
        else:
            monkeypatch.setattr(store_module, "_CLOSE_COMPACTION_MAX_INPUT_ROWS", 4)

    final = ReadView(root)
    for name in ("a", "c"):
        assert len(final.list_shards(name)) == 1
        assert final.scan(name, columns=["id", "value"]).to_pylist() == [
            {"id": index, "value": b"small"} for index in range(2)
        ]
    assert final.list_shards("b") == before.list_shards("b")
    assert final.scan("b", columns=["id", "value"]).to_pylist() == [
        {"id": index, "value": payload} for index in range(4)
    ]


def test_close_compaction_failure_leaves_flushed_data_readable(tmp_path, monkeypatch):
    root = str(tmp_path / "run")
    store = DataStore.open(root, flush_interval=3600)
    real_open = LocalFileSystem.open

    def fail_compaction_write(filesystem, path, mode="rb", *args, **kwargs):
        if "/w=compactor/" in str(path) and "w" in mode:
            raise OSError("injected compaction storage failure")
        return real_open(filesystem, path, mode, *args, **kwargs)

    with pytest.raises(OSError, match="injected compaction storage failure"), store:
        store.write_object("first", b"committed")
        store.flush()
        store.write_object("last", b"buffered")
        monkeypatch.setattr(LocalFileSystem, "open", fail_compaction_write)
    view = ReadView(root)
    assert view.read_blobs(["first", "last"]) == {"first": b"committed", "last": b"buffered"}
    assert len(view.list_shards(BlobTables.DESCRIPTORS)) == 2


def test_close_prioritizes_descriptors_over_chunked_payloads(monkeypatch, archive_root):
    root = archive_root
    monkeypatch.setattr(store_module, "INLINE_BLOB_BYTES", 64)
    monkeypatch.setattr(store_module, "OBJECT_PART_BYTES", 64)
    payload = random.Random(0).randbytes(128)
    with DataStore.open(root, flush_interval=3600) as store:
        for name in ("first", "last"):
            store.write_object(name, payload)
            store.flush()
        before = ReadView(root)
        # Either group fits, but both together exceed the close budget.
        limit = max(
            sum(shard.size_bytes for shard in before.list_shards(table))
            for table in (BlobTables.DESCRIPTORS, BlobTables.PARTS)
        )
        monkeypatch.setattr(store_module, "_CLOSE_COMPACTION_MAX_INPUT_BYTES", limit)
    final = ReadView(root)
    assert len(final.list_shards(BlobTables.DESCRIPTORS)) == 1
    assert final.list_shards(BlobTables.PARTS) == before.list_shards(BlobTables.PARTS)
    assert final.read_blobs(["first", "last"]) == {"first": payload, "last": payload}


@pytest.mark.parametrize("failures", [1, 100], ids=["recovers", "exhausted"])
def test_close_retries_transient_storage_and_propagates_exhaustion(tmp_path, monkeypatch, failures):
    root = str(tmp_path / "run")
    slowdown = ClientError({"Error": {"Code": "SlowDown", "Message": "reduce request rate"}}, "PutObject")
    real_open = LocalFileSystem.open
    attempts = 0

    def flaky_compaction_write(filesystem, path, mode="rb", *args, **kwargs):
        nonlocal attempts
        if "/w=compactor/" in str(path) and "w" in mode:
            attempts += 1
            if attempts <= failures:
                raise slowdown
        return real_open(filesystem, path, mode, *args, **kwargs)

    with DataStore.open(root, flush_interval=3600) as store:
        store.write_object("first", b"committed")
        store.flush()
        store.write_object("last", b"buffered")
        monkeypatch.setattr(LocalFileSystem, "open", flaky_compaction_write)
        if failures == 1:
            store.close()
        else:
            with pytest.raises(ClientError):
                store.close()
    view = ReadView(root)
    assert view.read_blobs(["first", "last"]) == {"first": b"committed", "last": b"buffered"}
    assert len(view.list_shards(BlobTables.DESCRIPTORS)) == (1 if failures == 1 else 2)


def test_maintenance_compaction_levels_are_terminal(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600, compaction_levels=(2, 1, 1)) as store:
        table = store.table("samples", primary_key=("doc_id",))
        next_id = 0
        for _ in range(4):
            for _ in range(3):
                table.append({"doc_id": str(next_id)})
                next_id += 1
                store.flush()
            store.maintain()

        terminal = ReadView(root)
        terminal_token = terminal.token
        terminal_shards = terminal.list_shards("samples")
        assert len(terminal_shards) == 1
        assert terminal_shards[0].generation == 3

        store.maintain()
        store.maintain()
        stable = ReadView(root)
        assert stable.token == terminal_token
        assert stable.list_shards("samples") == terminal_shards


def test_background_maintenance_recovers_from_transient_s3_failure(monkeypatch, archive_root):
    root = archive_root
    persisted = threading.Event()
    attempts = 0
    slowdown = ClientError({"Error": {"Code": "SlowDown", "Message": "reduce request rate"}}, "PutObject")
    monkeypatch.setattr(store_module, "_MAINTENANCE_BACKOFF_INITIAL", 0.001)
    monkeypatch.setattr(store_module, "_MAINTENANCE_BACKOFF_MAXIMUM", 0.001)

    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("doc_id",))
        head_type = type(store._commits._head)
        real_write = head_type.write

        def flaky_write(head, data, *, expected_version):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise slowdown
            version = real_write(head, data, expected_version=expected_version)
            persisted.set()
            return version

        monkeypatch.setattr(head_type, "write", flaky_write)
        table.append({"doc_id": "1"})
        store.request_flush()
        assert persisted.wait(timeout=3)
        assert ReadView(root).point("samples", doc_id="1") is not None


def test_compaction_losing_an_input_race_is_a_benign_noop(archive_root):
    root = archive_root
    real = CommitCoordinator(FineStoreLayout(root))

    class LosingCoordinator:
        def snapshot(self):
            return real.snapshot()

        def commit(self, _delta, *, base=None):
            raise CommitConflict("inputs changed")

    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("doc_id",))
        table.append({"doc_id": "1"})
        store.flush()
        table.append({"doc_id": "2"})
        store.flush()
        assert compact_table(root, "samples", coordinator=LosingCoordinator()).written == 0
        assert len(ReadView(root).list_shards("samples")) == 2


def test_manifest_migration_publishes_existing_shards_through_head(tmp_path):
    root = tmp_path / "run"
    shard = root / "samples" / "w=legacy" / "g=0" / "0000000000000000-old.parquet"
    shard.parent.mkdir(parents=True)
    (root / "_archive.json").write_text('{"format_version": 1}')
    (root / "SEALED").write_text('{"writer": "legacy", "superseded": {}}')
    (root / "samples" / "_schema.json").write_text(
        '{"primary_key": ["doc_id"], "schema_version": 3, "on_conflict": "error"}'
    )
    pq.write_table(
        pa.Table.from_pylist([{"doc_id": "1", "score": 0.5, "_seq": 7, "_writer": "legacy"}]),
        shard,
    )

    result = migrate(root.as_uri())
    token = result.token
    assert result.applied == ("0001_manifest",)
    assert token is not None
    view = ReadView(str(root))
    assert view.token == token
    assert view.is_sealed()
    assert view.schema_version("samples") == 3
    assert view.point("samples", doc_id="1")["score"] == 0.5
    migrated_shard = view.list_shards("samples")[0]
    shard_bytes = shard.read_bytes()
    assert migrated_shard.max_seq == 7
    assert migrated_shard.size_bytes == len(shard_bytes)
    assert migrated_shard.content_sha256 == hashlib.sha256(shard_bytes).hexdigest()
    assert shard.exists()
    assert (root / "samples" / "_schema.json").exists()
    repeated = migrate(root.as_uri())
    assert repeated.applied == ()
    assert repeated.token == token


def test_legacy_read_view_reads_an_unsealed_listing_snapshot(tmp_path):
    root = tmp_path / "run"
    old_shard = root / "samples" / "w=legacy" / "g=0" / "0000000000000000-old.parquet"
    new_shard = root / "samples" / "w=legacy" / "g=1" / "0000000000000001-new.parquet"
    old_shard.parent.mkdir(parents=True)
    new_shard.parent.mkdir(parents=True)
    (root / "_archive.json").write_text('{"format_version": 1}')
    (root / "samples" / "_schema.json").write_text(
        '{"primary_key": ["doc_id"], "schema_version": 3, "on_conflict": "supersede"}'
    )
    pq.write_table(
        pa.Table.from_pylist([{"doc_id": "1", "score": 0.5, "_seq": 0, "_writer": "legacy"}]),
        old_shard,
    )
    pq.write_table(
        pa.Table.from_pylist([{"doc_id": "1", "score": 0.7, "_seq": 1, "_writer": "legacy"}]),
        new_shard,
    )

    view = LegacyReadView(str(root))

    assert not view.is_sealed()
    assert view.schema_version("samples") == 3
    assert view.point("samples", doc_id="1")["score"] == 0.7
    assert view.scan("samples", where=[("score", "==", 0.5)]).num_rows == 0


def test_write_open_migrates_a_sealed_legacy_archive(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "_archive.json").write_text('{"format_version": 1}')
    (root / "SEALED").write_text('{"writer": "legacy", "superseded": {}}')

    with DataStore.open(str(root), writer_id="new") as store:
        view = store.read_view()
        assert view.token is not None
        assert view.token.sequence == 2
        assert not view.is_sealed()

    archive = ArchiveMetadata.model_validate_json((root / "_archive.json").read_bytes())
    assert archive.format_version == FORMAT_VERSION


@pytest.mark.parametrize("open_archive", [migrate, DataStore.open], ids=["explicit", "write-open"])
def test_manifest_migration_requires_a_sealed_archive(tmp_path, open_archive):
    root = tmp_path / "run"
    root.mkdir()
    (root / "_archive.json").write_text('{"format_version": 1}')

    with pytest.raises(ValueError, match="not sealed"):
        open_archive(str(root))


@dataclass(frozen=True)
class _BoundedShard:
    key_range: KeyRange | None
    path: str = "shard"
    generation: int = 0
    commit_sequence: int = 1
    primary_key_sorted: bool = True


@pytest.mark.parametrize(
    ("bounds", "where", "expected"),
    [
        ((("b", 1), ("d", 9)), [("name", "==", "c")], True),
        ((("b", 1), ("d", 9)), [("name", "==", "e")], False),
        ((("b", 1), ("d", 9)), [("name", "==", "b"), ("part", "==", 0)], False),
        ((("b", 1), ("d", 9)), [("name", "==", "d"), ("part", "==", 9)], True),
        ((("b", 1), ("d", 9)), [("part", "==", 50)], True),
        ((("b", 1), ("d", 9)), [("name", "in", ["a", "e"])], False),
        ((("b", 1), ("d", 9)), [("name", "in", ["a", "c"])], True),
        ((("b", 1), ("d", 9)), [("name", "==", 3)], True),
        ((None, None), [("name", "==", "z")], True),
    ],
)
def test_shard_bounds_prune_only_lookups_outside_a_typed_key_prefix(bounds, where, expected):
    shard = _BoundedShard(key_range=None if bounds[0] is None else KeyRange(bounds[0], bounds[1]))
    assert shard_may_contain(shard, ("name", "part"), [FilterClause.parse(clause) for clause in where]) is expected


def test_flushed_and_compacted_shards_record_primary_key_bounds(archive_root):
    with DataStore.open(archive_root, writer_id="w1", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("id",))
        table.extend({"id": value} for value in (7, 3, 5))
        store.flush()
        table.extend({"id": value} for value in (None, 1))
        store.flush()
        (first, second) = ReadView(archive_root).list_shards("samples")
        assert (first.min_key, first.max_key) == ((3,), (7,))
        assert (second.min_key, second.max_key) == (None, None)
        store.compact("samples")
        (compacted,) = ReadView(archive_root).list_shards("samples")
        assert (compacted.min_key, compacted.max_key) == (None, None)
        found = ReadView(archive_root).point("samples", id=1)
        assert found is not None and found["id"] == 1
        assert ReadView(archive_root).scan("samples", where=[("id", "in", [5, 7])]).num_rows == 2


def _overfill_level_zero(store: DataStore, table: str, shards: int) -> None:
    handle = store.table(table, primary_key=("id",))
    for index in range(shards):
        handle.append({"id": index})
        store.flush()


def test_only_the_maintenance_lease_holder_compacts(archive_root):
    root = archive_root
    holder = DataStore.open(root, writer_id="holder", flush_interval=3600)
    other = DataStore.open(root, writer_id="other", flush_interval=3600)
    _overfill_level_zero(holder, "samples", 2)
    holder.maintain()
    _overfill_level_zero(other, "samples", 17)

    other.maintain()
    assert len(ReadView(root).list_shards("samples")) == 19

    holder.maintain()
    assert len(ReadView(root).list_shards("samples")) == 1
    holder.close()

    _overfill_level_zero(other, "samples", 17)
    other.maintain()
    assert [shard.generation for shard in ReadView(root).list_shards("samples")] == [1, 1]
    other.close()


def test_compaction_prepared_under_an_older_epoch_is_rejected(archive_root):
    root = archive_root
    with DataStore.open(root, writer_id="w1", flush_interval=3600) as store:
        _overfill_level_zero(store, "samples", 3)
        stale = CommitCoordinator(FineStoreLayout(root))
        stale_snapshot = stale.snapshot()
        store.maintain()  # acquires the lease and announces a new maintainer epoch
        shards_before = ReadView(root).list_shards("samples")

        result = _compact_shards(
            root,
            "samples",
            shards_before,
            snapshot=stale_snapshot,
            coordinator=stale,
            target_bytes=COMPACTION_TARGET_BYTES,
        )
        assert result.written == 0
        assert ReadView(root).list_shards("samples") == shards_before


def test_transaction_author_and_message_are_recorded_only_on_their_commit(archive_root):
    with DataStore(archive_root, writer_id="w", flush_interval=3600) as store:
        store.table("tasks", primary_key=("task_id",), on_conflict=OnConflict.SUPERSEDE)
        with store.transaction(author="ana", message="fix a") as transaction:
            transaction.table("tasks").add({"task_id": "a", "n": 1})
        first = ReadView(archive_root).commit_info
        with store.transaction() as transaction:
            transaction.table("tasks").add({"task_id": "b", "n": 2})
        second = read_snapshot(FineStoreLayout(archive_root)).manifest
    assert (first.author, first.message) == ("ana", "fix a")
    # The next manifest is copied from this one and must not inherit its author.
    assert second.commit_info is None


def test_commit_info_an_older_writer_copies_forward_reads_as_absent(archive_root):
    with DataStore(archive_root, writer_id="w", flush_interval=3600) as store:
        store.table("tasks", primary_key=("task_id",), on_conflict=OnConflict.SUPERSEDE)
        with store.transaction(author="ana", message="fix a") as transaction:
            transaction.table("tasks").add({"task_id": "a", "n": 1})
    snapshot = read_snapshot(FineStoreLayout(archive_root))
    # An older writer publishes the next commit with the parent's record unchanged.
    child = snapshot.manifest.model_copy(update={"sequence": snapshot.manifest.sequence + 1})
    assert ReadView(archive_root, ArchiveSnapshot(manifest=child, token=snapshot.token)).commit_info is None


def test_transaction_author_defaults_to_the_launching_user(archive_root, monkeypatch):
    monkeypatch.delenv(LAUNCH_PROVENANCE_ENV, raising=False)
    monkeypatch.setenv("LOGNAME", "ana")
    with DataStore(archive_root, writer_id="w", flush_interval=3600) as store:
        store.table("tasks", primary_key=("task_id",), on_conflict=OnConflict.SUPERSEDE)
        with store.transaction(message="fix a") as transaction:
            transaction.table("tasks").add({"task_id": "a", "n": 1})
    info = ReadView(archive_root).commit_info
    assert (info.author, info.message) == ("ana", "fix a")
