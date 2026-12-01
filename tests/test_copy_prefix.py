# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import click
import hf_xet
import pytest
import rigging.fsutil.huggingface as huggingface_module
from click.testing import CliRunner
from huggingface_hub import BucketFile
from iris.rpc import job_pb2
from rigging.filesystem.transfer import TransferError
from rigging.fsutil.verified_copy import SourceCheck, SourceUncheckedReason, SourceVerification

from scripts.ops.storage import copy_prefix
from scripts.ops.storage.copy_prefix import (
    CopiedObject,
    CopyShard,
    Progress,
    SourceFile,
    _copy_job,
    _copy_shard,
    _pending_shards,
    destination_prefix,
    pack_shards,
    progress_line,
    shard_id,
    shard_is_copied,
    source_etag_forms_line,
    source_files,
    storage_prefix,
    worker_resources,
)


def test_shards_cover_every_file_once_in_key_order_and_close_at_the_byte_target() -> None:
    files = [SourceFile("d", 4, "e4"), SourceFile("a", 6, "e1"), SourceFile("c", 5, "e3"), SourceFile("b", 1, "e2")]

    shards = pack_shards(files, target_bytes=7, max_files=10)

    assert [[f.path for f in shard] for shard in shards] == [["a", "b"], ["c", "d"]]


def test_splitting_a_run_of_tiny_files_keeps_the_later_shards_unchanged() -> None:
    tiny = [SourceFile(f"a-{i}", 1, f"t{i}") for i in range(7)]
    large = [SourceFile(f"b-{i}", 5, f"l{i}") for i in range(4)]

    capped = pack_shards(tiny + large, target_bytes=10, max_files=3)
    uncapped = pack_shards(tiny + large, target_bytes=10, max_files=len(tiny) + len(large))

    assert [[f.path for f in shard] for shard in capped] == [
        ["a-0", "a-1", "a-2"],
        ["a-3", "a-4", "a-5"],
        ["a-6", "b-0"],
        ["b-1", "b-2"],
        ["b-3"],
    ]
    assert capped[-2:] == uncapped[-2:]


def test_a_run_of_tiny_files_splits_at_the_file_cap() -> None:
    files = [SourceFile("big", 100, "e0")] + [SourceFile(f"tiny-{i}", 1, f"e{i}") for i in range(1, 6)]

    shards = pack_shards(files, target_bytes=100, max_files=2)

    assert [[f.path for f in shard] for shard in shards] == [
        ["big"],
        ["tiny-1", "tiny-2"],
        ["tiny-3", "tiny-4"],
        ["tiny-5"],
    ]


def test_a_rewritten_source_file_renames_its_shard_so_a_rerun_recopies_it() -> None:
    shard = (SourceFile("a", 10, "ETag=1"), SourceFile("b", 20, "ETag=2"))
    relisted = (SourceFile("a", 10, "ETag=1"), SourceFile("b", 20, "ETag=2"))
    rewritten = (SourceFile("a", 10, "ETag=1"), SourceFile("b", 20, "ETag=3"))

    assert shard_id(relisted) == shard_id(shard)
    assert shard_id(rewritten) != shard_id(shard)


def test_a_recorded_shard_is_copied_again_when_a_destination_object_no_longer_matches() -> None:
    files = (SourceFile("a", 10, "ETag=src-a"), SourceFile("b", 20, "ETag=src-b"))
    shard = CopyShard(shard_id(files), "s3://src/p", "s3://dst/p", files)
    record = [CopiedObject("a", 10, "ETag=src-a", "etag=dst-a"), CopiedObject("b", 20, "ETag=src-b", "etag=dst-b")]
    destination = {"a": {"size": 10, "ETag": '"dst-a"'}, "b": {"size": 20, "ETag": '"dst-b"'}}
    overwritten = {**destination, "b": {"size": 20, "ETag": '"other"'}}
    expired = {"a": destination["a"]}

    assert shard_is_copied(shard, record, destination)
    assert not shard_is_copied(shard, record, overwritten)
    assert not shard_is_copied(shard, record, expired)
    assert not shard_is_copied(shard, None, destination)


def test_progress_line_reports_share_done_and_time_left() -> None:
    progress = Progress(
        done_bytes=20 * 2**40,
        total_bytes=80 * 2**40,
        done_files=246512,
        total_files=985945,
        done_shards=500,
        total_shards=2000,
    )

    line = progress_line(progress, rate=2**30)

    assert line == ("progress: 20.0 TB / 80.0 TB (25.0%), 246512/985945 files, 500/2000 shards, 1.0 GB/s, ETA 17h04m")


def test_progress_line_for_a_source_of_only_empty_files_counts_files_and_shards() -> None:
    progress = Progress(done_bytes=0, total_bytes=0, done_files=3, total_files=10, done_shards=1, total_shards=4)

    assert progress_line(progress, rate=0) == "progress: 0 B / 0 B, 3/10 files, 1/4 shards"


def test_a_prefix_with_an_empty_path_segment_is_rejected_and_a_trailing_slash_is_dropped() -> None:
    with pytest.raises(click.BadParameter, match="s3://marin-us-east-02a/a//b"):
        storage_prefix("s3://marin-us-east-02a/a//b")

    assert storage_prefix("s3://marin-us-east-02a/a/b/") == "s3://marin-us-east-02a/a/b"


class FakeBucketApi:
    """An in-memory Hugging Face bucket that hashes what it stores, as the real one does."""

    files: dict[str, bytes]
    uploads: list[str]
    stored_as: Callable[[bytes], bytes]

    def __init__(self, tmp_path: Path, stored_as: Callable[[bytes], bytes] = lambda content: content):
        self.files = {}
        self.uploads = []
        self.stored_as = stored_as
        self.scratch = tmp_path / "bucket-scratch"
        self.scratch.mkdir()

    def get_bucket_paths_info(self, bucket_id: str, paths: Iterable[str]) -> Iterator[BucketFile]:
        for path in paths:
            if path not in self.files:
                continue
            stored = self.scratch / "stored"
            stored.write_bytes(self.files[path])
            yield BucketFile(
                type="file",
                path=path,
                size=len(self.files[path]),
                xetHash=hf_xet.hash_files([str(stored)])[0].hash,
                uploadedAt="2026-01-02T03:04:05.000Z",
            )

    def batch_bucket_files(self, bucket_id: str, *, add=(), delete=()) -> None:
        for source, destination in add:
            self.files[destination] = self.stored_as(source if isinstance(source, bytes) else Path(source).read_bytes())
            self.uploads.append(destination)
        for path in delete:
            del self.files[path]

    def download_bucket_files(self, bucket_id: str, files, *, raise_on_missing_files: bool) -> None:
        for remote, local in files:
            Path(local).write_bytes(self.files[remote])


def _made_up_shard(tmp_path: Path) -> CopyShard:
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    (source / "a.bin").write_bytes(b"made-up bytes " * 1000)
    (source / "nested" / "b.bin").write_bytes(b"other made-up bytes")
    (source / "empty").write_bytes(b"")
    files = tuple(source_files(str(source)))
    return CopyShard(shard_id(files), str(source), "hf://buckets/owner/archive/run/step-1", files)


def test_a_shard_copied_to_a_bucket_is_recorded_by_xet_hash_and_a_rerun_uploads_nothing(tmp_path, monkeypatch) -> None:
    bucket = FakeBucketApi(tmp_path)
    monkeypatch.setattr(huggingface_module, "HfApi", lambda: bucket)
    shard = _made_up_shard(tmp_path)

    _copy_shard(shard)

    assert bucket.files["run/step-1/a.bin"] == b"made-up bytes " * 1000
    assert bucket.files["run/step-1/nested/b.bin"] == b"other made-up bytes"
    assert bucket.files["run/step-1/empty"] == b""
    record = [
        CopiedObject(**item) for item in json.loads(bucket.files[f"run/step-1.copy-status/shards/{shard.shard_id}.json"])
    ]
    by_path = {item.path: item for item in record}
    assert by_path["nested/b.bin"].sha256 == hashlib.sha256(b"other made-up bytes").hexdigest()
    assert by_path["nested/b.bin"].destination_identity.startswith("xet_hash=")
    # The made-up source is a local directory, which has no ETag to check the bytes against.
    assert by_path["nested/b.bin"].source == SourceVerification(SourceCheck.UNCHECKED, SourceUncheckedReason.NO_ETAG)
    assert _pending_shards([shard], shard.destination_url) == []

    data_uploads = len([path for path in bucket.uploads if ".copy-status" not in path])
    _copy_shard(shard)
    assert len([path for path in bucket.uploads if ".copy-status" not in path]) == data_uploads

    bucket.files["run/step-1/nested/b.bin"] = b"written by someone else"
    assert _pending_shards([shard], shard.destination_url) == [shard]
    with pytest.raises(TransferError, match=r"not replaced: nested/b\.bin"):
        _copy_shard(shard)
    assert bucket.files["run/step-1/nested/b.bin"] == b"written by someone else"
    assert len([path for path in bucket.uploads if ".copy-status" not in path]) == data_uploads


def test_a_bucket_file_that_differs_after_upload_fails_the_shard_and_is_removed(tmp_path, monkeypatch) -> None:
    bucket = FakeBucketApi(
        tmp_path, stored_as=lambda content: content[:-1] if content == b"other made-up bytes" else content
    )
    monkeypatch.setattr(huggingface_module, "HfApi", lambda: bucket)
    shard = _made_up_shard(tmp_path)

    with pytest.raises(TransferError, match=r"nested/b\.bin"):
        _copy_shard(shard)

    assert sorted(bucket.files) == ["run/step-1/a.bin", "run/step-1/empty"]
    assert _pending_shards([shard], shard.destination_url) == [shard]


def test_destinations_accept_coreweave_and_bucket_prefixes_and_sources_stay_coreweave_only() -> None:
    assert destination_prefix("s3://marin-us-east-08a/a/b/") == "s3://marin-us-east-08a/a/b"
    assert destination_prefix("hf://buckets/owner/archive/run/step-1/") == "hf://buckets/owner/archive/run/step-1"

    for refused in ("gs://marin-us-central2/a/b", "hf://owner/model/a", "hf://buckets/owner/archive"):
        with pytest.raises(click.BadParameter):
            destination_prefix(refused)
    with pytest.raises(click.BadParameter, match="only s3:// CoreWeave URLs"):
        storage_prefix("hf://buckets/owner/archive/run/step-1")


def test_only_a_bucket_copy_gets_more_worker_memory_and_disk_for_its_largest_shard() -> None:
    files = (SourceFile("a", 3 * 1024**3, "ETag=src-a"),)
    to_store = CopyShard(shard_id(files), "s3://src/p", "s3://dst/p", files)
    to_bucket = CopyShard(shard_id(files), "s3://src/p", "hf://buckets/owner/archive/p", files)

    store = worker_resources(to_store.destination_url, [to_store])
    bucket = worker_resources(to_bucket.destination_url, [to_bucket])

    assert (store.cpu, store.ram, store.disk) == (2, "8g", "10g")
    assert (bucket.cpu, bucket.ram, bucket.disk) == (2, "32g", "11g")


def test_an_object_store_shard_recorded_before_sha256_was_stored_still_counts_as_copied(tmp_path, monkeypatch) -> None:
    def list_with_etags(url: str) -> dict[str, dict]:
        # A local directory stands in for a bucket; object stores also list an ETag for each object.
        root = Path(url)
        return {
            str(path.relative_to(root)): {"size": path.stat().st_size, "ETag": f'"{path.read_bytes().hex()[:8]}"'}
            for path in root.rglob("*")
            if path.is_file()
        }

    monkeypatch.setattr(copy_prefix, "list_objects", list_with_etags)
    destination = tmp_path / "destination"
    destination.mkdir()
    (destination / "a").write_bytes(b"made-up a")
    (destination / "b").write_bytes(b"made-up b")
    etags = {path: entry["ETag"].strip('"') for path, entry in list_with_etags(str(destination)).items()}
    files = (SourceFile("a", 9, "ETag=src-a"), SourceFile("b", 9, "ETag=src-b"))
    shard = CopyShard(shard_id(files), "s3://src/p", str(destination), files)
    records = tmp_path / "destination.copy-status" / "shards"
    records.mkdir(parents=True)
    old_record = [
        {"path": f.path, "size": f.size, "source_identity": f.identity, "destination_identity": f"etag={etags[f.path]}"}
        for f in files
    ]
    (records / f"{shard.shard_id}.json").write_text(json.dumps(old_record))

    assert _pending_shards([shard], str(destination)) == []

    (destination / "b").write_bytes(b"rewritten")
    assert _pending_shards([shard], str(destination)) == [shard]


def test_a_finished_copy_counts_files_not_checked_against_the_source_in_its_record_and_last_line(
    tmp_path, monkeypatch, capsys
) -> None:
    def list_with_etags(url: str) -> dict[str, dict]:
        root = Path(url)
        return {
            str(path.relative_to(root)): {"size": path.stat().st_size, "ETag": f'"{path.read_bytes().hex()[:8]}"'}
            for path in root.rglob("*")
            if path.is_file()
        }

    files = [SourceFile(name, 9, f"ETag=src-{name}") for name in ("a", "b", "c")]
    monkeypatch.setattr(copy_prefix, "list_objects", list_with_etags)
    monkeypatch.setattr(copy_prefix, "source_files", lambda url: files)
    destination = tmp_path / "destination"
    destination.mkdir()
    for file in files:
        (destination / file.path).write_bytes(f"made-up {file.path}".encode())
    etags = {path: entry["ETag"].strip('"') for path, entry in list_with_etags(str(destination)).items()}
    shard = CopyShard(shard_id(files), "s3://src/p", str(destination), tuple(files))
    records = tmp_path / "destination.copy-status" / "shards"
    records.mkdir(parents=True)
    # "a" was recorded before the source check existed; "b" matched; "c" could not be checked.
    source_checks = {
        "a": {},
        "b": {"source_check": "matched", "source_unchecked_reason": None},
        "c": {"source_check": "unchecked", "source_unchecked_reason": "uneven_parts"},
    }
    record = [
        {
            "path": f.path,
            "size": f.size,
            "source_identity": f.identity,
            "destination_identity": f"etag={etags[f.path]}",
            **source_checks[f.path],
        }
        for f in files
    ]
    (records / f"{shard.shard_id}.json").write_text(json.dumps(record))

    _copy_job("s3://src/p", str(destination), max_workers=1)

    completion = json.loads((tmp_path / "destination.copy-status" / "complete.json").read_text())
    assert completion["source_checked_files"] == 1
    assert completion["source_unchecked_files"] == 2
    assert completion["source_unchecked_reasons"] == {"recorded_before_check": 1, "uneven_parts": 1}
    assert capsys.readouterr().out.splitlines()[-1] == (
        "checked against the source ETag: 1 files, not checked: 2 (recorded_before_check 1, uneven_parts 1)"
    )


def test_the_dry_run_line_counts_source_etags_by_how_they_can_be_checked() -> None:
    files = [
        SourceFile("a", 1, 'ETag="a925576942e94b2ef57a066101b48876"'),
        SourceFile("b", 1, 'ETag="446feba4c1b5cc7ad93bf4d44a0e36ac-3"'),
        SourceFile("c", 1, 'ETag="446feba4c1b5cc7ad93bf4d44a0e36ac-12"'),
        SourceFile("d", 1, "ETag=composite"),
    ]

    assert source_etag_forms_line(files).startswith("source ETags: 1 single upload, 2 multipart, 1 other.")


@pytest.mark.parametrize(
    ("arguments", "band"),
    [([], job_pb2.PRIORITY_BAND_INHERIT), (["--priority", "batch"], job_pb2.PRIORITY_BAND_BATCH)],
)
def test_the_job_is_submitted_in_the_inherited_band_unless_batch_is_requested(monkeypatch, arguments, band) -> None:
    submitted = {}

    class FakeJob:
        job_id = "/made-up/copy-prefix"

        def wait(self, **_: object) -> None:
            pass

    class FakeClient:
        def submit(self, **kwargs: object) -> FakeJob:
            submitted.update(kwargs)
            return FakeJob()

    @contextmanager
    def fake_iris_client(**_: object) -> Iterator[FakeClient]:
        yield FakeClient()

    monkeypatch.setattr(copy_prefix, "open_iris_client", fake_iris_client)

    result = CliRunner().invoke(
        copy_prefix.main,
        ["--from", "s3://marin-us-east-02a/made-up/a", "--to", "s3://marin-us-east-08a/made-up/a", *arguments],
    )

    assert result.exit_code == 0, result.output
    # Before the option existed the script passed no band, which the client sends as INHERIT.
    assert submitted.get("priority_band", job_pb2.PRIORITY_BAND_INHERIT) == band
