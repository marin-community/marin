# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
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
    ListedObject,
    Progress,
    SourceFile,
    _copy_job,
    _copy_shard,
    _shard_records,
    _unmatched_shards,
    destination_for,
    destination_prefix,
    pack_shards,
    progress_line,
    shard_id,
    shard_is_copied,
    source_etag_forms_line,
    source_files,
    storage_prefix,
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
    destination = {"a": ListedObject(10, "etag=dst-a", None), "b": ListedObject(20, "etag=dst-b", None)}
    overwritten = {**destination, "b": ListedObject(20, "etag=other", None)}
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


def _shards_to_copy(shards: Sequence[CopyShard], destination_url: str) -> list[CopyShard]:
    """The shards a plan would copy: read the records, then match every file, as ``_plan`` does."""
    destination = destination_for(destination_url)
    return _unmatched_shards(shards, _shard_records(shards, destination), destination)


class FakeBucketApi:
    """An in-memory Hugging Face bucket that hashes what it stores, as the real one does."""

    files: dict[str, bytes]
    uploads: list[str]
    requests: list[str]
    stored_as: Callable[[bytes], bytes]

    def __init__(self, tmp_path: Path, stored_as: Callable[[bytes], bytes] = lambda content: content):
        self.files = {}
        self.uploads = []
        self.requests = []
        self.stored_as = stored_as
        self.scratch = tmp_path / "bucket-scratch"
        self.scratch.mkdir()

    def get_bucket_paths_info(self, bucket_id: str, paths: Iterable[str]) -> Iterator[BucketFile]:
        self.requests.append("paths_info")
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
        self.requests.append("download")
        for remote, local in files:
            Path(local).write_bytes(self.files[remote])


def _made_up_source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    (source / "a.bin").write_bytes(b"made-up bytes " * 1000)
    (source / "nested" / "b.bin").write_bytes(b"other made-up bytes")
    (source / "empty").write_bytes(b"")
    return source


def _made_up_shard(tmp_path: Path) -> CopyShard:
    source = _made_up_source(tmp_path)
    files = tuple(source_files(str(source)))
    return CopyShard(shard_id(files), str(source), "hf://buckets/owner/archive/run/step-1", files)


# What the copy wrote for ``_pinned_source`` when this record was first stored. A record already at a
# destination must keep loading and matching, so it is kept here as text, not regenerated.
_PINNED_SHARD_ID = "b83a812993c074494cf698f2cc5a0d7e"
_PINNED_SHA256 = {
    "a.bin": "2b2b6cb9b47350de5edc451e5c7e473c52d718743640716b6543e30590219fd7",
    "empty": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "nested/b.bin": "73346cbce1cd3323c205f05ad20d0413bf9d6feeb9a3805a63d709f1535b3665",
}
_PINNED_XET_HASH = {
    "a.bin": "2107dc264e9f50c74d9e88efe366e99310efd7b9decb770826d4897df65a5d0a",
    "empty": "0000000000000000000000000000000000000000000000000000000000000000",
    "nested/b.bin": "ee150f6b55f06cd96a9db344d7aedf1117f93a50da55364043c89b819382aed3",
}
_PINNED_SIZES = {"a.bin": 14000, "empty": 0, "nested/b.bin": 19}


def _pinned_record(destination_identities: dict[str, str]) -> str:
    """The exact text of the shard record for ``_pinned_source``, given each file's destination identity."""
    return (
        "["
        + ", ".join(
            f'{{"path": "{path}", "size": {_PINNED_SIZES[path]}, "source_identity": "mtime=1700000000.0", '
            f'"destination_identity": "{destination_identities[path]}", "sha256": "{_PINNED_SHA256[path]}", '
            '"source_check": "unchecked", "source_unchecked_reason": "no_etag"}'
            for path in ("a.bin", "empty", "nested/b.bin")
        )
        + "]"
    )


_PINNED_BUCKET_RECORD = _pinned_record({path: f"xet_hash={value}" for path, value in _PINNED_XET_HASH.items()})
_BUCKET_URL = "hf://buckets/owner/archive/run/step-1"
_NOTHING_CHECKED_LINE = "checked against the source ETag: 0 files, not checked: 3 (no_etag 3)"


def _pinned_source(tmp_path: Path) -> Path:
    """The made-up source with fixed modification times, so its files' identities do not vary."""
    source = _made_up_source(tmp_path)
    for path in source.rglob("*"):
        if path.is_file():
            os.utime(path, (1_700_000_000, 1_700_000_000))
    return source


def test_a_bucket_copy_records_its_files_and_matches_a_record_already_stored(tmp_path, monkeypatch, capsys) -> None:
    bucket = FakeBucketApi(tmp_path)
    monkeypatch.setattr(huggingface_module, "HfApi", lambda: bucket)
    source = _pinned_source(tmp_path)
    record_path = f"run/step-1.copy-status/shards/{_PINNED_SHARD_ID}.json"

    _copy_job(str(source), _BUCKET_URL, max_workers=1)

    # A record written today holds the stored one's fields, plus the part layout of a multipart source.
    assert json.loads(bucket.files[record_path]) == [
        {**item, "source_part_size": None, "source_parts": None} for item in json.loads(_PINNED_BUCKET_RECORD)
    ]
    completion = json.loads(bucket.files["run/step-1.copy-status/complete.json"])
    del completion["completed_at"]
    assert completion == {
        "source": str(source),
        "destination": _BUCKET_URL,
        "total_files": 3,
        "total_bytes": 14019,
        "shards": [_PINNED_SHARD_ID],
        "source_checked_files": 0,
        "source_unchecked_files": 3,
        "source_unchecked_reasons": {"no_etag": 3},
    }
    assert capsys.readouterr().out.splitlines()[-1] == _NOTHING_CHECKED_LINE

    # A bucket that holds the data and a record stored earlier, as text: nothing is copied again.
    earlier = FakeBucketApi(tmp_path / "source")
    earlier.files = {
        f"run/step-1/{path}": (source / path).read_bytes() for path in ("a.bin", "empty", "nested/b.bin")
    } | {record_path: _PINNED_BUCKET_RECORD.encode()}
    monkeypatch.setattr(huggingface_module, "HfApi", lambda: earlier)

    _copy_job(str(source), _BUCKET_URL, max_workers=1)

    assert earlier.uploads == ["run/step-1.copy-status/complete.json"]
    # With nothing to copy, the records are read once, not again for a second check.
    assert earlier.requests.count("download") == 1
    assert capsys.readouterr().out.splitlines()[-1] == _NOTHING_CHECKED_LINE


def test_an_object_store_shard_written_by_a_copy_is_matched_on_a_rerun_until_an_object_changes(
    tmp_path, monkeypatch
) -> None:
    source = _made_up_source(tmp_path)
    destination = tmp_path / "destination"
    (tmp_path / "destination.copy-status" / "shards").mkdir(parents=True)
    files = tuple(sorted(source_files(str(source))))
    shard = CopyShard(shard_id(files), str(source), str(destination), files)
    route = copy_prefix.filesystem_for

    class WithEtags:
        """A local filesystem whose ``info`` reports an ETag, as an object store's does."""

        def __init__(self, filesystem):
            self.filesystem = filesystem

        def __getattr__(self, name):
            return getattr(self.filesystem, name)

        def info(self, path):
            info = self.filesystem.info(path)
            if info["type"] == "file":
                info["ETag"] = f'"{_content_etag(Path(path))}"'
            return info

    def route_with_etags(url, **options):
        filesystem, path = route(url, **options)
        return WithEtags(filesystem), path

    monkeypatch.setattr(copy_prefix, "filesystem_for", route_with_etags)
    monkeypatch.setattr(copy_prefix, "list_objects", _list_local_with_etags)

    _copy_shard(shard)

    record = json.loads((tmp_path / "destination.copy-status" / "shards" / f"{shard.shard_id}.json").read_text())
    assert [item["destination_identity"] for item in record] == [
        f"etag={_content_etag(source / file.path)}" for file in files
    ]
    assert _shards_to_copy([shard], str(destination)) == []

    (destination / "nested" / "b.bin").write_bytes(b"rewritten by someone")
    assert _shards_to_copy([shard], str(destination)) == [shard]


def test_checking_a_finished_bucket_copy_costs_the_same_requests_for_one_shard_or_many(tmp_path, monkeypatch) -> None:
    bucket = FakeBucketApi(tmp_path)
    monkeypatch.setattr(huggingface_module, "HfApi", lambda: bucket)
    source = _made_up_source(tmp_path)
    destination_url = "hf://buckets/owner/archive/run/step-1"
    shards = [CopyShard(shard_id((file,)), str(source), destination_url, (file,)) for file in source_files(str(source))]
    for shard in shards:
        _copy_shard(shard)

    bucket.requests.clear()
    assert _shards_to_copy(shards[:1], destination_url) == []
    one_shard = list(bucket.requests)
    bucket.requests.clear()
    assert _shards_to_copy(shards, destination_url) == []

    # The Hub limits requests per five minutes, so reading records one call each stalls a large copy.
    assert len(shards) == 3
    assert bucket.requests == one_shard
    assert bucket.requests.count("download") == 1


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
    assert by_path["nested/b.bin"].source_verification == SourceVerification(
        SourceCheck.UNCHECKED, SourceUncheckedReason.NO_ETAG
    )
    assert _shards_to_copy([shard], shard.destination_url) == []

    data_uploads = len([path for path in bucket.uploads if ".copy-status" not in path])
    _copy_shard(shard)
    assert len([path for path in bucket.uploads if ".copy-status" not in path]) == data_uploads

    bucket.files["run/step-1/nested/b.bin"] = b"written by someone else"
    assert _shards_to_copy([shard], shard.destination_url) == [shard]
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
    assert _shards_to_copy([shard], shard.destination_url) == [shard]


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

    store = destination_for(to_store.destination_url).worker_resources([to_store])
    bucket = destination_for(to_bucket.destination_url).worker_resources([to_bucket])

    assert (store.cpu, store.ram, store.disk) == (2, "8g", "10g")
    assert (bucket.cpu, bucket.ram, bucket.disk) == (2, "32g", "11g")


def test_a_matched_multipart_source_file_records_the_part_size_and_count_it_was_uploaded_with(
    tmp_path, monkeypatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "weights").write_bytes(b"abcdefghij")
    destination = tmp_path / "destination"
    (tmp_path / "destination.copy-status" / "shards").mkdir(parents=True)
    # The S3 ETag of those ten bytes uploaded in parts of 4, 4 and 2 bytes.
    etag = '"446feba4c1b5cc7ad93bf4d44a0e36ac-3"'
    files = (SourceFile("weights", 10, f"ETag={etag}"),)
    shard = CopyShard(shard_id(files), str(source), str(destination), files)
    route = copy_prefix.filesystem_for

    class MultipartSource:
        """A local file served as an S3 object that was uploaded in three parts."""

        protocol = "s3"

        def __init__(self, filesystem):
            self.filesystem = filesystem

        def __getattr__(self, name):
            return getattr(self.filesystem, name)

        def info(self, path):
            return {**self.filesystem.info(path), "ETag": etag}

        def call_s3(self, method, *, Bucket, Key, PartNumber):
            return {"ContentLength": [4, 4, 2][PartNumber - 1], "PartsCount": 3}

    def route_source(url, **options):
        filesystem, path = route(url, **options)
        return (MultipartSource(filesystem), path) if url == str(source) else (filesystem, path)

    monkeypatch.setattr(copy_prefix, "filesystem_for", route_source)

    _copy_shard(shard)

    [record] = json.loads((tmp_path / "destination.copy-status" / "shards" / f"{shard.shard_id}.json").read_text())
    assert (record["source_check"], record["source_part_size"], record["source_parts"]) == ("matched", 4, 3)
    assert (destination / "weights").read_bytes() == b"abcdefghij"


def _content_etag(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def _list_local_with_etags(url: str) -> dict[str, dict]:
    """List a local directory standing in for a bucket; object stores also list an ETag for each object."""
    root = Path(url)
    return {
        str(path.relative_to(root)): {"size": path.stat().st_size, "ETag": f'"{_content_etag(path)}"'}
        for path in root.rglob("*")
        if path.is_file()
    }


def test_an_object_store_shard_recorded_before_sha256_was_stored_still_counts_as_copied(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(copy_prefix, "list_objects", _list_local_with_etags)
    destination = tmp_path / "destination"
    destination.mkdir()
    (destination / "a").write_bytes(b"made-up a")
    (destination / "b").write_bytes(b"made-up b")
    etags = {path: entry["ETag"].strip('"') for path, entry in _list_local_with_etags(str(destination)).items()}
    files = (SourceFile("a", 9, "ETag=src-a"), SourceFile("b", 9, "ETag=src-b"))
    shard = CopyShard(shard_id(files), "s3://src/p", str(destination), files)
    records = tmp_path / "destination.copy-status" / "shards"
    records.mkdir(parents=True)
    old_record = [
        {"path": f.path, "size": f.size, "source_identity": f.identity, "destination_identity": f"etag={etags[f.path]}"}
        for f in files
    ]
    (records / f"{shard.shard_id}.json").write_text(json.dumps(old_record))

    assert _shards_to_copy([shard], str(destination)) == []

    (destination / "b").write_bytes(b"rewritten")
    assert _shards_to_copy([shard], str(destination)) == [shard]


def test_a_finished_copy_counts_files_not_checked_against_the_source_in_its_record_and_last_line(
    tmp_path, monkeypatch, capsys
) -> None:
    files = [SourceFile(name, 9, f"ETag=src-{name}") for name in ("a", "b", "c")]
    monkeypatch.setattr(copy_prefix, "list_objects", _list_local_with_etags)
    monkeypatch.setattr(copy_prefix, "source_files", lambda url: files)
    destination = tmp_path / "destination"
    destination.mkdir()
    for file in files:
        (destination / file.path).write_bytes(f"made-up {file.path}".encode())
    etags = {path: entry["ETag"].strip('"') for path, entry in _list_local_with_etags(str(destination)).items()}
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
    del completion["completed_at"]
    assert completion == {
        "source": "s3://src/p",
        "destination": str(destination),
        "total_files": 3,
        "total_bytes": 27,
        "shards": [shard.shard_id],
        "source_checked_files": 1,
        "source_unchecked_files": 2,
        "source_unchecked_reasons": {"recorded_before_check": 1, "uneven_parts": 1},
    }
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
    # Without --priority the client sends INHERIT and Iris chooses the band.
    assert submitted.get("priority_band", job_pb2.PRIORITY_BAND_INHERIT) == band
