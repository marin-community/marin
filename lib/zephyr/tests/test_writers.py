# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for writers module."""

import http.server
import os
import subprocess
import sys
import tempfile
import threading
import uuid
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import fsspec
import fsspec.config
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import vortex
from pyarrow import fs as pa_fs
from rigging.secrets import secret_file_contents, secret_file_environment
from zephyr.readers import load_jsonl
from zephyr.writers import (
    ThreadedBatchWriter,
    _pyarrow_filesystem,
    _s3_filesystem_kwargs,
    infer_arrow_schema,
    write_jsonl_file,
    write_parquet_file,
    write_vortex_file,
)

# zstandard frame magic number: the first four bytes of any zstd-compressed stream.
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def test_write_vortex_file_basic():
    """Test basic vortex file writing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "test.vortex")
        records = [
            {"id": 1, "name": "Alice", "age": 30},
            {"id": 2, "name": "Bob", "age": 25},
            {"id": 3, "name": "Charlie", "age": 35},
        ]

        result = write_vortex_file(records, output_path)

        assert result["path"] == output_path
        assert result["count"] == 3
        assert Path(output_path).exists()

        # Verify we can read it back
        vf = vortex.open(output_path)
        reader = vf.to_arrow()
        table = reader.read_all()

        assert len(table) == 3
        assert table.column("name").to_pylist() == ["Alice", "Bob", "Charlie"]


def test_write_vortex_file_empty():
    """Test writing an empty vortex file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "empty.vortex")
        records = []

        result = write_vortex_file(records, output_path)

        assert result["path"] == output_path
        assert result["count"] == 0
        assert Path(output_path).exists()

        # Verify we can read it back
        vf = vortex.open(output_path)
        reader = vf.to_arrow()
        table = reader.read_all()
        assert len(table) == 0


def test_write_vortex_file_single_record():
    """Test writing a single record."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "single.vortex")
        records = [{"id": 1, "name": "Alice"}]

        result = write_vortex_file(records, output_path)

        assert result["path"] == output_path
        assert result["count"] == 1

        vf = vortex.open(output_path)
        reader = vf.to_arrow()
        table = reader.read_all()
        assert len(table) == 1
        assert table.column("name").to_pylist() == ["Alice"]


@pytest.mark.parametrize("ext", [".jsonl.zst", ".jsonl.zstd"])
def test_write_jsonl_file_zstd_compresses(tmp_path, ext):
    """Both ``.zst`` and ``.zstd`` must produce a genuinely zstd-compressed file.

    Asserting the on-disk magic bytes (rather than only a round-trip) catches the
    silent case where the extension is unrecognized and records are written raw.
    """
    output_path = str(Path(tmp_path) / f"data{ext}")
    records = [{"id": i, "name": f"row{i}"} for i in range(5)]

    result = write_jsonl_file(records, output_path)

    assert result == {"path": output_path, "count": len(records)}
    with open(output_path, "rb") as f:
        assert f.read(4) == _ZSTD_MAGIC
    assert list(load_jsonl(output_path)) == records


def test_write_jsonl_file_xz_round_trips(tmp_path):
    output_path = str(tmp_path / "data.jsonl.xz")
    records = [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}]

    result = write_jsonl_file(records, output_path)

    assert result == {"path": output_path, "count": len(records)}
    assert list(load_jsonl(output_path)) == records


def test_write_parquet_file_basic():
    """Test basic parquet file writing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "test.parquet")
        records = [
            {"id": 1, "name": "Alice", "age": 30},
            {"id": 2, "name": "Bob", "age": 25},
        ]

        result = write_parquet_file(records, output_path)

        assert result["path"] == output_path
        assert result["count"] == 2
        assert Path(output_path).exists()

        # Verify we can read it back
        table = pq.read_table(output_path)
        assert len(table) == 2


def test_write_parquet_file_accepts_record_batches(tmp_path):
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("name", pa.string())])
    batches = [
        pa.RecordBatch.from_pylist([{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}], schema=schema),
        pa.RecordBatch.from_pylist([{"id": 3, "name": "Charlie"}], schema=schema),
    ]
    output_path = str(tmp_path / "batches.parquet")

    result = write_parquet_file(batches, output_path, target_buffer_bytes=1)

    assert result == {"path": output_path, "count": 3}
    assert pq.read_table(output_path).equals(pa.Table.from_batches(batches))


def test_write_parquet_file_preserves_typed_empty_record_batch(tmp_path):
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("name", pa.string())])
    empty_batch = pa.RecordBatch.from_arrays(
        [pa.array([], type=pa.int64()), pa.array([], type=pa.string())],
        schema=schema,
    )
    output_path = str(tmp_path / "empty-batch.parquet")

    result = write_parquet_file([empty_batch], output_path)

    table = pq.read_table(output_path)
    assert result == {"path": output_path, "count": 0}
    assert table.schema.equals(schema, check_metadata=True)
    assert len(table) == 0


def test_write_parquet_file_rejects_record_batch_schema_drift(tmp_path):
    integer_batch = pa.RecordBatch.from_pylist([{"value": 1}])
    string_batch = pa.RecordBatch.from_pylist([{"value": "one"}])

    with pytest.raises(pa.ArrowInvalid, match="RecordBatch schema mismatch"):
        write_parquet_file([integer_batch, string_batch], str(tmp_path / "schema-drift.parquet"))


@pytest.mark.parametrize(
    "records",
    [
        [pa.RecordBatch.from_pylist([{"value": 1}]), {"value": 2}],
        [{"value": 1}, pa.RecordBatch.from_pylist([{"value": 2}])],
    ],
)
def test_write_parquet_file_rejects_mixed_rows_and_record_batches(tmp_path, records):
    with pytest.raises(TypeError, match="cannot mix"):
        write_parquet_file(records, str(tmp_path / "mixed.parquet"))


def test_write_parquet_file_widens_null_to_concrete_type():
    """First batch pins a field as null; a later batch with a concrete type widens cleanly.

    This is the stackv2 failure mode: the first ``_MICRO_BATCH_SIZE`` (=8)
    records all had ``None`` for a field, pinning it to ``pa.null()`` —
    later records with real values would fail without schema widening.
    Behavior must: (a) succeed, (b) land the widened schema on disk, (c)
    preserve all values from both batches.
    """
    records = [{"x": None}] * 8 + [{"x": "hello"}]
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "test.parquet")
        result = write_parquet_file(records, output_path)
        assert result["count"] == 9

        table = pq.read_table(output_path)
        assert len(table) == 9
        assert pa.types.is_string(table.schema.field("x").type)
        xs = table.column("x").to_pylist()
        assert xs[:8] == [None] * 8
        assert xs[8] == "hello"


@pytest.mark.parametrize("intro_index", [1, 8, 9])
def test_write_parquet_file_captures_fields_appearing_after_first_row(tmp_path, intro_index):
    records = [{"x": "a"}] * intro_index + [{"x": "b", "z": 42}]
    output_path = str(tmp_path / "test.parquet")
    result = write_parquet_file(records, output_path)
    assert result["count"] == len(records)

    table = pq.read_table(output_path)
    assert table.to_pylist() == [{"x": "a", "z": None}] * intro_index + [{"x": "b", "z": 42}]


@pytest.mark.parametrize(
    ("early", "late"),
    [
        ({"x": 1}, {"x": 0.5}),
        ({"x": Decimal("10000000000000000.5")}, {"x": 0.5}),
        ({"meta": {"x": Decimal("10000000000000000.5")}}, {"meta": {"x": 0.5}}),
        ({"x": "text"}, {"x": b"bytes"}),
    ],
)
def test_write_parquet_file_rejects_cross_batch_type_coercions(tmp_path, early, late):
    """Cross-batch type mismatches raise instead of silently truncating, rounding, or retyping."""
    output_path = str(tmp_path / "test.parquet")
    with pytest.raises(pa.ArrowTypeError):
        write_parquet_file([early] * 8 + [late], output_path)


@pytest.mark.parametrize(
    ("early", "late", "early_read_back"),
    [
        (
            {"meta": {"source": "a"}},
            {"meta": {"source": "b", "license": "cc-by"}},
            {"meta": {"source": "a", "license": None}},
        ),
        (
            {"spans": [{"start": 0}]},
            {"spans": [{"start": 1, "label": "x"}]},
            {"spans": [{"start": 0, "label": None}]},
        ),
    ],
)
def test_write_parquet_file_captures_nested_fields_appearing_after_first_batch(tmp_path, early, late, early_read_back):
    output_path = str(tmp_path / "test.parquet")
    write_parquet_file([early] * 8 + [late], output_path)

    assert pq.read_table(output_path).to_pylist() == [early_read_back] * 8 + [late]


@pytest.mark.parametrize(
    ("early_tz", "late_tz"),
    [
        (UTC, timezone(timedelta(hours=1))),
        (timezone(timedelta(hours=1)), UTC),
    ],
)
def test_write_parquet_file_keeps_instants_when_a_later_batch_has_another_utc_offset(tmp_path, early_tz, late_tz):
    records = [{"t": datetime(2026, 1, 1, hour, tzinfo=early_tz)} for hour in range(8)]
    records.append({"t": datetime(2026, 1, 1, 12, tzinfo=late_tz)})
    output_path = str(tmp_path / "test.parquet")
    write_parquet_file(records, output_path)

    table = pq.read_table(output_path)
    assert table.schema.field("t").type.tz == "UTC"
    assert table.column("t").to_pylist() == [record["t"] for record in records]


@pytest.mark.parametrize(
    ("writer_fn", "ext", "exc_type"),
    [
        (write_parquet_file, ".parquet", pa.ArrowInvalid),
        (write_vortex_file, ".vortex", RuntimeError),
    ],
)
@pytest.mark.parametrize(
    "records",
    [
        [{"x": 1}] * 8 + [{"x": 0.5}],
        [{"meta": {"a": 1}}] * 8 + [{"meta": {"a": 2, "b": "late"}}],
    ],
)
def test_writers_raise_on_widening_after_file_schema_is_fixed(tmp_path, writer_fn, ext, exc_type, records):
    """Once the first table is written the file schema is fixed; a later widening or type mismatch raises."""
    with pytest.raises(exc_type, match="after first flush"):
        writer_fn(records, str(tmp_path / f"test{ext}"), target_buffer_bytes=1)


def test_write_parquet_file_fills_missing_optional_fields_after_first_flush(tmp_path):
    """Post-flush rows missing optional top-level or nested fields still conform to the locked schema."""
    records = [{"id": i, "meta": {"a": i, "b": "x"}} for i in range(8)]
    records.extend([{"id": 8, "meta": {"a": 8}}, {"id": 9}])
    output_path = str(tmp_path / "test.parquet")
    write_parquet_file(records, output_path, target_buffer_bytes=1)

    table = pq.read_table(output_path)
    assert table.schema.names == ["id", "meta"]
    assert table.to_pylist() == [
        *[{"id": i, "meta": {"a": i, "b": "x"}} for i in range(8)],
        {"id": 8, "meta": {"a": 8, "b": None}},
        {"id": 9, "meta": None},
    ]


def test_write_parquet_file_preserves_first_seen_column_order(tmp_path):
    records = [{"z": 1, "a": 2}, {"a": 3, "m": 4, "z": 5}]
    output_path = str(tmp_path / "ordered.parquet")
    write_parquet_file(records, output_path)

    assert pq.read_table(output_path).schema.names == ["z", "a", "m"]


def test_write_parquet_file_raises_on_incompatible_type_conflict():
    """Genuine type conflicts (e.g. int vs string) must still raise a clear error."""
    records = [{"x": i} for i in range(8)] + [{"x": "stringy"}]
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "test.parquet")
        with pytest.raises((pa.ArrowInvalid, pa.ArrowTypeError)) as excinfo:
            write_parquet_file(records, output_path)
    msg = str(excinfo.value)
    assert "int" in msg.lower() or "int64" in msg.lower()
    assert "string" in msg.lower()


def test_write_parquet_file_empty():
    """Test writing an empty parquet file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "empty.parquet")
        records = []

        result = write_parquet_file(records, output_path)

        assert result["path"] == output_path
        assert result["count"] == 0
        assert Path(output_path).exists()

        table = pq.read_table(output_path)
        assert len(table) == 0


def test_write_parquet_file_unaddressable_protocol_falls_back_to_fsspec():
    """Protocols pyarrow cannot address still round-trip via the fsspec handle."""
    bucket = f"zephyr-writers-{uuid.uuid4().hex}"
    output_path = f"memory://{bucket}/out.parquet"
    records = [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]

    result = write_parquet_file(iter(records), output_path)

    assert result["count"] == 2
    with fsspec.filesystem("memory").open(f"/{bucket}/out.parquet", "rb") as f:
        table = pq.read_table(f)
    assert table.to_pylist() == records


def test_pyarrow_filesystem_selection():
    """Local paths get a native LocalFileSystem; unknown protocols return None."""
    fs, path = _pyarrow_filesystem("/tmp/out.parquet")
    assert isinstance(fs, pa_fs.LocalFileSystem)
    assert path == "/tmp/out.parquet"

    fs, path = _pyarrow_filesystem("file:///tmp/out.parquet")
    assert isinstance(fs, pa_fs.LocalFileSystem)
    assert path == "/tmp/out.parquet"

    assert _pyarrow_filesystem("memory://bucket/out.parquet") is None


def test_pyarrow_filesystem_cached_per_config(monkeypatch):
    """One S3 filesystem per process, not one per file (#8402).

    Each filesystem owns a connection pool that dies with the object, so a
    per-file client parks a local port in TIME_WAIT for every file a task
    writes. A changed endpoint must still build a new filesystem.
    """
    monkeypatch.setitem(
        fsspec.config.conf,
        "s3",
        {"endpoint_url": "https://object.example.com", "client_kwargs": {"region_name": "auto"}},
    )
    first, path = _pyarrow_filesystem("s3://bucket/a.parquet")
    second, _ = _pyarrow_filesystem("s3://bucket/b.parquet")
    assert path == "bucket/a.parquet"
    assert first is second

    monkeypatch.setitem(
        fsspec.config.conf,
        "s3",
        {"endpoint_url": "https://other.example.com", "client_kwargs": {"region_name": "auto"}},
    )
    assert _pyarrow_filesystem("s3://bucket/a.parquet")[0] is not first


def test_s3_filesystem_kwargs_from_fsspec_conf(monkeypatch):
    """The iris-exported FSSPEC_S3 block maps onto native S3FileSystem kwargs.

    CoreWeave object storage rejects path-style requests with HTTP 400, so
    the virtual addressing style configured for s3fs must translate to
    ``force_virtual_addressing`` on the native filesystem.
    """
    monkeypatch.setitem(
        fsspec.config.conf,
        "s3",
        {
            "endpoint_url": "https://object.example.coreweave.com",
            "client_kwargs": {"region_name": "auto"},
            "config_kwargs": {"s3": {"addressing_style": "virtual"}},
        },
    )
    kwargs = _s3_filesystem_kwargs()
    assert kwargs["endpoint_override"] == "https://object.example.coreweave.com"
    assert kwargs["region"] == "auto"
    assert kwargs["force_virtual_addressing"] is True
    assert kwargs["connect_timeout"] > 0
    assert kwargs["request_timeout"] > 0

    monkeypatch.setitem(fsspec.config.conf, "s3", {})
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    assert "endpoint_override" not in _s3_filesystem_kwargs()
    assert "force_virtual_addressing" not in _s3_filesystem_kwargs()


_SIGNED_HEAD_SCRIPT = """
import sys

import fsspec.config
from zephyr.writers import _pyarrow_filesystem

fsspec.config.conf["s3"] = {"endpoint_url": sys.argv[1], "client_kwargs": {"region_name": "auto"}}
fs, path = _pyarrow_filesystem("s3://bucket/data/shard.parquet")
fs.get_file_info(path)
"""


def test_native_s3_filesystem_signs_with_the_iris_credential_bundle(tmp_path):
    """Iris delivers CoreWeave keys only as a ``credential_process`` profile. The AWS C++
    SDK under pyarrow reads that setting only from ``AWS_CONFIG_FILE``; without it, parquet
    writes went out unsigned and CoreWeave refused them with 403. The SDK reads its config
    once per process, so the writer runs in a fresh process with the task environment.
    """
    auth_headers: list[str] = []

    class _StubS3Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            auth_headers.append(self.headers.get("Authorization", ""))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.send_header("Last-Modified", "Wed, 09 Dec 2026 00:00:00 GMT")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _StubS3Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    bundle = {"CW_KEY_ID": "AKIA_BUNDLE", "CW_KEY_SECRET": "bundle-secret"}
    for name, content in secret_file_contents(bundle, directory=tmp_path).items():
        (tmp_path / name).write_text(content)
    env = {name: value for name, value in os.environ.items() if not name.startswith(("AWS_", "FSSPEC_"))}
    env |= secret_file_environment(bundle, directory=tmp_path)
    env |= {"AWS_PROFILE": "default", "AWS_EC2_METADATA_DISABLED": "true"}

    try:
        subprocess.run(
            [sys.executable, "-c", _SIGNED_HEAD_SCRIPT, f"http://127.0.0.1:{server.server_address[1]}"],
            env=env,
            check=True,
            timeout=60,
        )
    finally:
        server.shutdown()

    assert "Credential=AKIA_BUNDLE/" in auth_headers[-1]


def test_infer_arrow_schema_basic():
    """Test schema inference with basic Python types."""
    records = [{"id": 1, "name": "Alice", "score": 95.5, "active": True}]
    schema = infer_arrow_schema(records)
    assert schema.field("id").type == pa.int64()
    assert schema.field("score").type == pa.float64()
    assert schema.field("active").type == pa.bool_()
    assert len(schema) == 4


def test_infer_arrow_schema_none_in_first_row():
    """Schema inference resolves None from non-None values in later rows."""
    records = [
        {"id": 1, "name": "Alice", "score": None},
        {"id": 2, "name": "Bob", "score": 95.5},
    ]
    schema = infer_arrow_schema(records)
    assert schema.field("score").type == pa.float64()


def test_infer_arrow_schema_all_none():
    """When all values for a field are None, the type is null."""
    records = [
        {"id": 1, "value": None},
        {"id": 2, "value": None},
    ]
    schema = infer_arrow_schema(records)
    assert schema.field("value").type == pa.null()


def test_infer_arrow_schema_nested_dict():
    """Schema inference handles nested dicts."""
    records = [{"id": 1, "meta": {"key": "val", "count": 3}}]
    schema = infer_arrow_schema(records)
    meta_type = schema.field("meta").type
    assert isinstance(meta_type, pa.StructType)
    assert meta_type.get_field_index("key") >= 0
    assert meta_type.get_field_index("count") >= 0


def test_infer_arrow_schema_mixed_types_fails():
    """Schema inference fails when a column has incompatible types (float then string)."""
    records = [
        {"id": 1, "foo": None},
        {"id": 2, "foo": 1.5},
        {"id": 3, "foo": 2.5},
        {"id": 4, "foo": "bar"},
    ]
    with pytest.raises(pa.lib.ArrowInvalid):
        infer_arrow_schema(records)


def test_threaded_batch_writer_close_raises_when_writer_fails_with_full_queue():
    got_first = threading.Event()
    may_fail = threading.Event()

    def write_fn(items):
        for _ in items:
            got_first.set()
            may_fail.wait()
            raise ValueError("writer failed")

    writer = ThreadedBatchWriter(write_fn, maxsize=1)
    writer.submit(1)
    got_first.wait()
    writer.submit(2)  # fills the queue while the writer thread is still alive
    may_fail.set()

    with pytest.raises(ValueError, match="writer failed"):
        writer.close()


def test_threaded_batch_writer_discards_partial_output_when_producer_fails(tmp_path):
    output_path = str(tmp_path / "out.parquet")

    with pytest.raises(RuntimeError, match="producer failed"):
        with ThreadedBatchWriter(lambda items: write_parquet_file(items, output_path)) as writer:
            writer.submit({"id": 1})
            writer.submit({"id": 2})
            raise RuntimeError("producer failed")

    assert list(tmp_path.iterdir()) == []
