# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Request budgets and concurrency behaviour on the simulated S3 backend."""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from finestore.commit import initialize_archive, write_schema
from finestore.compaction import CompactionResult, compact_table
from finestore.layout import ArchiveMetadata, BlobTables, FineStoreLayout, TableMetadata
from finestore.reader import ReadView
from finestore.store import DataStore, OnConflict
from finestore.testing.simulated_s3 import Request, SimulatedConditionalObject, simulated_s3
from rigging.filesystem.conditional_object import ConditionalWriteError
from rigging.filesystem.storage_path import StoragePath

ROOT = "s3://finestore-tests/run"
CONCURRENCY_TIMEOUT = 5
SCHEMA = TableMetadata(primary_key=("id",))


def publish_schema(layout: FineStoreLayout) -> tuple[str, bytes]:
    return write_schema(layout, SCHEMA), SCHEMA.model_dump_json(indent=2).encode()


def publish_archive_marker(layout: FineStoreLayout) -> tuple[str, bytes]:
    initialize_archive(layout)
    return layout.archive_path, ArchiveMetadata().model_dump_json(indent=2).encode()


def test_overlapping_conditional_writes_let_exactly_one_writer_win():
    with simulated_s3(latency=0.01) as fs:
        head = SimulatedConditionalObject(f"{ROOT}/HEAD", fs)
        version = head.write(b"v0", expected_version=None)
        barrier = threading.Barrier(2)
        outcomes = []

        def attempt(payload: bytes) -> None:
            barrier.wait(timeout=CONCURRENCY_TIMEOUT)
            try:
                outcomes.append(head.write(payload, expected_version=version))
            except ConditionalWriteError as error:
                outcomes.append(error)

        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in [pool.submit(attempt, b"a"), pool.submit(attempt, b"b")]:
                future.result(timeout=CONCURRENCY_TIMEOUT)

    assert sum(isinstance(outcome, str) for outcome in outcomes) == 1
    assert fs.log.cas_conflicts == 1
    with pytest.raises(ConditionalWriteError):
        head.write(b"c", expected_version=version)


@pytest.mark.parametrize("publish", [publish_schema, publish_archive_marker], ids=["schema", "archive"])
def test_concurrent_creators_wait_for_in_flight_publish(monkeypatch, publish):
    layout = FineStoreLayout(ROOT)
    winner_in_flight = threading.Event()
    loser_read_missing_object = threading.Event()
    release_winner = threading.Event()

    with simulated_s3(latency=0.0) as fs:
        charge = fs.charge
        conditional_read = fs.conditional_read

        def hold_first_conditional_write(request, *, nbytes=0):
            if request == Request.CAS_PUT and not winner_in_flight.is_set():
                winner_in_flight.set()
                assert release_winner.wait(timeout=CONCURRENCY_TIMEOUT)
            charge(request, nbytes=nbytes)

        def observe_missing_object(path):
            result = conditional_read(path)
            if result is None and fs.log.cas_conflicts:
                loser_read_missing_object.set()
            return result

        monkeypatch.setattr(fs, "charge", hold_first_conditional_write)
        monkeypatch.setattr(fs, "conditional_read", observe_missing_object)
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                winner = pool.submit(publish, layout)
                assert winner_in_flight.wait(timeout=CONCURRENCY_TIMEOUT)
                loser = pool.submit(publish, layout)
                assert loser_read_missing_object.wait(timeout=CONCURRENCY_TIMEOUT)
                release_winner.set()
                path, data = winner.result(timeout=CONCURRENCY_TIMEOUT)
                assert loser.result(timeout=CONCURRENCY_TIMEOUT) == (path, data)
            finally:
                release_winner.set()

        assert StoragePath(path).read_bytes() == data


def test_single_row_flush_fits_the_request_budget(simulated_bucket):
    fs = simulated_bucket
    with DataStore.open(ROOT, writer_id="w1", flush_interval=3600) as store:
        table = store.table("samples", primary_key=("id",))
        table.append({"id": 1})
        before = fs.log.snapshot()
        store.flush()
        delta = fs.log.delta(before)
    # The shard PUT, the manifest PUT, and the compare-and-swap.
    assert delta.requests[Request.CAS_PUT] == 1
    assert delta.total() <= 3, dict(delta.requests)


def test_read_view_costs_two_requests(simulated_bucket):
    fs = simulated_bucket
    with DataStore.open(ROOT, writer_id="w1", flush_interval=3600) as store:
        store.table("samples", primary_key=("id",)).append({"id": 1})
        store.flush()
    before = fs.log.snapshot()
    ReadView(ROOT)
    # HEAD and the manifest it names.
    delta = fs.log.delta(before)
    assert delta.total() <= 2, dict(delta.requests)


def test_shard_batches_fetch_small_shards_once_and_skip_large_unselected_payloads(simulated_bucket):
    payload = hashlib.shake_256(b"payload").digest(512 * 1024)
    with DataStore.open(ROOT) as store:
        store.table("samples", primary_key=("id",)).append({"id": 7, "score": 42, "payload": payload})

    def score_read_cost(view: ReadView):
        [shard] = view.shard_batches("samples", columns=["score"], batch_size=1)
        before = simulated_bucket.log.snapshot()
        [batch] = shard
        assert batch.rows.to_pylist() == [{"score": 42}]
        assert batch.identity["id"].to_pylist() == [7]
        return simulated_bucket.log.delta(before)

    assert score_read_cost(ReadView(ROOT)).requests[Request.GET] == 1
    assert score_read_cost(ReadView(ROOT, cache_bytes=128 * 1024)).bytes_read < len(payload)


@pytest.mark.parametrize("payload_bytes", [0, 16 * 1024])
def test_small_compaction_fetches_shards_concurrently_once_and_preserves_latest_rows(
    simulated_bucket, monkeypatch, payload_bytes
):
    fs = simulated_bucket
    store = DataStore.open(ROOT, writer_id="w1", flush_interval=3600, compaction_levels=(1000,))
    table = store.table("samples", primary_key=("id",), on_conflict=OnConflict.SUPERSEDE)
    for revision in range(17):
        rows = [
            {"id": index, "revision": revision, "payload": hashlib.shake_256(str(index).encode()).digest(payload_bytes)}
            for index in range(8)
        ]
        table.extend(rows)
        store.flush()
    store.request_stop()
    inputs = ReadView(ROOT).list_shards("samples")
    assert len(inputs) == 17

    concurrent_paths = {shard.path for shard in inputs[:2]}
    barrier = threading.Barrier(2)
    cat_file = fs.cat_file

    def read(path, **kwargs):
        if path in concurrent_paths:
            barrier.wait(timeout=CONCURRENCY_TIMEOUT)
        return cat_file(path, **kwargs)

    monkeypatch.setattr(fs, "cat_file", read)
    before = fs.log.snapshot()
    result = compact_table(ROOT, "samples")
    delta = fs.log.delta(before)

    assert result == CompactionResult(written=8, superseded=128)
    # Two snapshot GETs, table metadata, one GET per input, and three publication writes.
    assert delta.total() <= len(inputs) + 6, dict(delta.requests)
    assert delta.requests[Request.HEAD] == 0
    assert list(ReadView(ROOT).iter_rows("samples", columns=["id", "revision", "payload"])) == rows


def test_listing_a_simulated_bucket_returns_reopenable_s3_paths(simulated_bucket):
    with DataStore.open(ROOT, writer_id="w1", flush_interval=3600) as store:
        store.table("samples", primary_key=("id",)).append({"id": 1})
        store.flush()
    entries = StoragePath(ROOT).ls()
    assert entries and all(str(entry).startswith(f"{ROOT}/") for entry in entries)
    assert (
        StoragePath(f"{ROOT}/HEAD").read_bytes() == next(entry for entry in entries if entry.name == "HEAD").read_bytes()
    )


def test_point_lookup_reads_only_shards_whose_bounds_match(simulated_bucket):
    fs = simulated_bucket
    store = DataStore.open(ROOT, writer_id="w1", flush_interval=3600)
    table = store.table("samples", primary_key=("id",))
    for first in (0, 100, 200, 300):
        table.extend({"id": first + offset} for offset in range(10))
        store.flush()
    store.request_stop()
    view = ReadView(ROOT)
    assert len(view.list_shards("samples")) == 4
    before = fs.log.snapshot()
    found = view.point("samples", id=205)
    assert found is not None and found["id"] == 205
    delta = fs.log.delta(before)
    # The table metadata plus the footer and rows of the one shard that can hold the key;
    # manifest shards are never stat'ed before they are opened.
    assert delta.requests[Request.HEAD] == 0
    assert delta.total() <= 3, dict(delta.requests)
    assert view.point("samples", id=999) is None


def test_point_lookups_skip_old_rows_in_a_later_compaction(simulated_bucket):
    store = DataStore.open(ROOT, flush_interval=3600)
    for value in (b"oldest", b"old"):
        store.write_object("kernel", value)
        store.flush()
        store.compact(BlobTables.DESCRIPTORS, generation=0)
    store.write_object("kernel", b"new")
    store.flush()
    store.compact(BlobTables.DESCRIPTORS, generation=1)
    store.request_stop()
    later_compaction = max(ReadView(ROOT).list_shards(BlobTables.DESCRIPTORS), key=lambda shard: shard.commit_sequence)
    StoragePath(later_compaction.path).rm()

    view = ReadView(ROOT)
    assert view.read_blob("kernel") == b"new"
    # A scan still requires the entire committed table; only a resolved point lookup can stop early.
    with pytest.raises(FileNotFoundError):
        view.scan(BlobTables.DESCRIPTORS)


def test_concurrent_writers_publish_every_row_through_conflicts():
    writers = 6
    commits = 3
    with simulated_s3(latency=0.002, time_scale=0.001) as fs:

        def run(index: int) -> None:
            with DataStore.open(ROOT, writer_id=f"w{index}", flush_interval=3600) as store:
                table = store.table("samples", primary_key=("writer", "row"))
                for row in range(commits):
                    table.append({"writer": index, "row": row})
                    store.flush()

        with ThreadPoolExecutor(max_workers=writers) as pool:
            for future in [pool.submit(run, index) for index in range(writers)]:
                future.result(timeout=60)

        rows = ReadView(ROOT).scan("samples", columns=["writer", "row"]).to_pylist()
    assert sorted((row["writer"], row["row"]) for row in rows) == [
        (index, row) for index in range(writers) for row in range(commits)
    ]
    assert fs.log.cas_successes >= writers * commits
