# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Finelog query and namespace-inspection commands.

RPC commands use a fake client at the network boundary. GCS query helpers run
against a local parquet directory.
"""

import json
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import duckdb
import fsspec
import jwt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from finelog.client.log_client import NamespaceInfo
from finelog.deploy import connect as deploy_connect
from finelog.deploy.cli import (
    _list_namespace_dirs,
    _list_namespace_segments,
    _register_namespace_views,
    cli,
)
from finelog.deploy.config import load_finelog_config
from finelog.errors import SchemaValidationError
from finelog.policy import StoragePolicy
from finelog.rpc import finelog_stats_pb2 as stats_pb2
from finelog.schema import Column, Schema
from rigging import credentials as rigging_credentials
from rigging.auth import (
    CF_ACCESS_CLIENT_ID_ENV,
    CF_ACCESS_CLIENT_SECRET_ENV,
    MARIN_DESKTOP_OAUTH_CLIENT,
    CfAccessLoginRequired,
    IapServiceAccountTokenProvider,
)
from rigging.connect import DirectTransport, Endpoint


def _write_segment(path: Path, level: int, seq: int, rows: list[dict[str, object]]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    out = path / f"seg_L{level}_{seq:019d}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), out)
    return out


class _FakeLogClient:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.query_error: Exception | None = None

    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        del max_rows
        self.queries.append(sql)
        if self.query_error is not None:
            raise self.query_error
        return pa.table({"task_id": ["task-1"], "memory_mb": [42]})

    def list_namespaces(self) -> list[NamespaceInfo]:
        task = NamespaceInfo(
            namespace="iris.task",
            schema=Schema(
                columns=(
                    Column(name="task_id", type=stats_pb2.COLUMN_TYPE_STRING, nullable=False),
                    Column(name="memory_mb", type=stats_pb2.COLUMN_TYPE_INT64),
                ),
                key_column="task_id",
            ),
            row_count=7,
            byte_size=128,
            min_seq=1,
            max_seq=7,
            segment_count=2,
            storage_policy=StoragePolicy(max_bytes=1024),
            segment_count_by_level=(1, 1),
        )
        return [task, replace(task, namespace="iris.worker", row_count=3)]

    def get_table_schema(self, namespace: str) -> Schema:
        assert namespace == "iris.task"
        return self.list_namespaces()[0].schema

    def close(self) -> None:
        pass


@contextmanager
def _fake_log_client(client: _FakeLogClient):
    yield client


def _patch_cli_client(client: _FakeLogClient):
    return patch("finelog.deploy.cli.open_client", return_value=_fake_log_client(client))


def test_query_reads_multiline_sql_from_stdin_without_shell_escaping() -> None:
    client = _FakeLogClient()
    sql = "SELECT task_id, memory_mb\nFROM \"iris.task\"\nWHERE task_id = 'task-1'\n"

    with _patch_cli_client(client):
        result = CliRunner().invoke(cli, ["query", "marin"], input=sql)

    assert result.exit_code == 0, result.output
    assert client.queries == [sql]
    assert result.output == '{"task_id": "task-1", "memory_mb": 42}\n'


def test_query_reports_sql_errors_without_python_traceback() -> None:
    client = _FakeLogClient()
    client.query_error = SchemaValidationError('query failed: table "iris.task" not found')

    with _patch_cli_client(client):
        result = CliRunner().invoke(cli, ["query", "marin", 'SELECT * FROM "iris.task"'])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert result.output.startswith("Error: ")
    assert "Traceback" not in result.output


def test_namespaces_defaults_to_jsonl_with_schema_metadata() -> None:
    with _patch_cli_client(_FakeLogClient()):
        result = CliRunner().invoke(cli, ["namespaces", "marin"])

    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in result.output.splitlines()]
    assert [record["namespace"] for record in records] == ["iris.task", "iris.worker"]
    payload = records[0]
    assert payload["namespace"] == "iris.task"
    assert payload["row_count"] == 7
    assert payload["segment_count_by_level"] == [1, 1]
    assert payload["storage_policy"]["max_bytes"] == 1024
    assert payload["schema"]["columns"][1]["type"] == "int64"
    assert payload["schema"]["implicit_columns"] == [
        {"name": "seq", "type": "int64", "nullable": False, "server_assigned": True}
    ]


def test_schema_returns_one_machine_readable_schema() -> None:
    with _patch_cli_client(_FakeLogClient()):
        result = CliRunner().invoke(cli, ["schema", "marin", "iris.task"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["namespace"] == "iris.task"
    assert payload["schema"]["columns"][0] == {
        "name": "task_id",
        "type": "string",
        "nullable": False,
        "trigram_index": False,
        "exact_values": [],
        "value_counts": False,
        "catalog_bounds": False,
    }


@contextmanager
def _stub_file_timestamps(timestamps: dict[str, int]):
    """Stub _info_time_created_ms to return fixed epoch_ms values keyed by filename.

    os.utime controls mtime but not ctime on Linux (the kernel always resets ctime
    to now on any metadata change), so tests that rely on time-window filtering must
    inject timestamps at the abstraction boundary instead of via the filesystem.
    """

    def _stubbed(info: dict) -> int | None:
        return timestamps.get(Path(str(info.get("name", ""))).name)

    with patch("finelog.deploy.cli._info_time_created_ms", side_effect=_stubbed):
        yield


def test_list_namespace_dirs_keeps_only_dirs_with_segments(tmp_path: Path) -> None:
    """Discovery returns directories that actually hold ``seg_L*.parquet`` —
    not stray top-level files (REGISTRY.json) and not empty subdirs."""
    _write_segment(tmp_path / "log", level=1, seq=1, rows=[{"key": "/u/0", "data": "x"}])
    _write_segment(tmp_path / "iris.worker", level=1, seq=1, rows=[{"worker_id": "w-1"}])
    (tmp_path / "REGISTRY.json").write_text("{}")
    (tmp_path / "empty_ns").mkdir()

    fs, _ = fsspec.url_to_fs(str(tmp_path))
    assert _list_namespace_dirs(str(tmp_path), fs) == ["iris.worker", "log"]


def test_register_namespace_views_query_roundtrip(tmp_path: Path) -> None:
    """A registered view round-trips through SELECT, including dotted names
    that require the double-quoted-identifier escape."""
    _write_segment(tmp_path / "log", level=1, seq=1, rows=[{"key": "/u/0:0", "data": "hello"}])
    _write_segment(tmp_path / "iris.worker", level=1, seq=1, rows=[{"worker_id": "w-1", "rss_bytes": 42}])

    conn = duckdb.connect()
    _register_namespace_views(conn, str(tmp_path), ["log", "iris.worker"])
    assert conn.execute("SELECT key, data FROM log").fetchall() == [("/u/0:0", "hello")]
    assert conn.execute('SELECT worker_id, rss_bytes FROM "iris.worker"').fetchall() == [("w-1", 42)]


def test_list_namespace_segments_filters_by_time_created(tmp_path: Path) -> None:
    """``created_since_ms`` drops files older than the threshold."""
    ns_dir = tmp_path / "log"
    old = _write_segment(ns_dir, level=1, seq=1, rows=[{"x": 1}])
    new = _write_segment(ns_dir, level=1, seq=2, rows=[{"x": 2}])

    fs, _ = fsspec.url_to_fs(str(tmp_path))
    with _stub_file_timestamps({old.name: 1_700_000_000_000, new.name: 1_800_000_000_000}):
        after = _list_namespace_segments(
            str(tmp_path), "log", fs, created_since_ms=1_750_000_000 * 1000, created_until_ms=None
        )
    assert [p.split("/")[-1] for p in after] == [new.name]


def test_register_namespace_views_with_time_window_only_reads_matching_files(tmp_path: Path) -> None:
    """View body contains only files passing the time-window filter — the
    SELECT must not return rows from the dropped file."""
    ns_dir = tmp_path / "log"
    old = _write_segment(ns_dir, level=1, seq=1, rows=[{"key": "/old", "data": "old"}])
    new = _write_segment(ns_dir, level=1, seq=2, rows=[{"key": "/new", "data": "new"}])

    fs, _ = fsspec.url_to_fs(str(tmp_path))
    conn = duckdb.connect()
    with _stub_file_timestamps({old.name: 1_700_000_000_000, new.name: 1_800_000_000_000}):
        _register_namespace_views(
            conn,
            str(tmp_path),
            ["log"],
            fs=fs,
            created_since_ms=1_750_000_000 * 1000,
            created_until_ms=None,
        )
    assert conn.execute("SELECT key FROM log").fetchall() == [("/new",)]


def test_register_namespace_views_empty_filter_skips_view(tmp_path: Path) -> None:
    """When the filter drops every file, no view is created and a SELECT
    fails — better than silently scanning all files."""
    f = _write_segment(tmp_path / "log", level=1, seq=1, rows=[{"key": "/k", "data": "v"}])

    fs, _ = fsspec.url_to_fs(str(tmp_path))
    conn = duckdb.connect()
    with _stub_file_timestamps({f.name: 1_700_000_000_000}):
        _register_namespace_views(
            conn,
            str(tmp_path),
            ["log"],
            fs=fs,
            created_since_ms=1_800_000_000 * 1000,
            created_until_ms=None,
        )
    with pytest.raises(duckdb.CatalogException):
        conn.execute("SELECT * FROM log").fetchall()


def test_iap_client_mints_a_service_account_token_without_a_cached_login(monkeypatch) -> None:
    """With no cached desktop login, the IAP client mints its edge token for the
    Marin desktop client id. open_client used to raise IapLoginRequired here, so
    an unattended caller could not reach an IAP-fronted deployment at all."""
    monkeypatch.setattr(rigging_credentials, "load_credentials", lambda cluster: None)
    minted_for: list[str] = []

    class _RecordingProvider(IapServiceAccountTokenProvider):
        def __init__(self, audience: str) -> None:
            minted_for.append(audience)
            super().__init__(audience)

    monkeypatch.setattr(rigging_credentials, "IapServiceAccountTokenProvider", _RecordingProvider)
    monkeypatch.setattr(deploy_connect.LogClient, "connect", lambda url, **kw: _FakeLogClient())

    with deploy_connect.open_client(load_finelog_config("marin"), "marin"):
        pass

    assert minted_for == [MARIN_DESKTOP_OAUTH_CLIENT.client_id]


def test_marin_cw_client_uses_cloudflare_access_instead_of_iap(monkeypatch) -> None:
    """``open_client`` against ``marin-cw`` sends ``cf-access-token`` minted for
    ``https://iris.oa.dev`` over the wire and omits Google IAP ``proxy-authorization``."""
    monkeypatch.delenv(CF_ACCESS_CLIENT_ID_ENV, raising=False)
    monkeypatch.delenv(CF_ACCESS_CLIENT_SECRET_ENV, raising=False)
    token = jwt.encode({"exp": int(time.time()) + 3600}, "test-secret-with-at-least-32-bytes!", algorithm="HS256")
    cloudflared_calls: list[list[str]] = []
    received_requests: list[tuple[str, dict[str, str]]] = []
    opened_transport_urls: list[str] = []

    def fake_run(argv, **_kwargs):
        cloudflared_calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout=f"{token}\n", stderr="")

    monkeypatch.setattr("rigging.auth.subprocess.run", fake_run)

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            received_requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
            payload = stats_pb2.ListNamespacesResponse().SerializeToString()
            self.send_response(200)
            self.send_header("Content-Type", "application/proto")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        local_base_url = f"http://127.0.0.1:{server.server_port}"
        orig_open = DirectTransport.open

        def _redirect_to_local_http(self: DirectTransport, stack, timeout: float) -> Endpoint:
            opened_transport_urls.append(orig_open(self, stack, timeout).url)
            return Endpoint(local_base_url)

        monkeypatch.setattr(DirectTransport, "open", _redirect_to_local_http)

        with deploy_connect.open_client(load_finelog_config("marin-cw"), "marin-cw") as client:
            assert client.list_namespaces() == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert opened_transport_urls == ["https://iris.oa.dev"]
    assert cloudflared_calls == [["cloudflared", "access", "token", "-app=https://iris.oa.dev"]]
    assert len(received_requests) == 1
    path, headers = received_requests[0]
    assert path == "/proxy/system.log-server/finelog.stats.StatsService/ListNamespaces"
    assert headers.get("cf-access-token") == token
    assert "proxy-authorization" not in headers


def test_query_reports_cf_access_login_required_without_python_traceback() -> None:
    @contextmanager
    def _unauthenticated(*args, **kwargs):
        raise CfAccessLoginRequired(
            "no cached Cloudflare Access token; run `cloudflared access login https://iris.oa.dev`"
        )
        yield  # pragma: no cover

    with patch("finelog.deploy.cli.open_client", side_effect=_unauthenticated):
        result = CliRunner().invoke(cli, ["query", "marin-cw", "SELECT 1"])

    assert result.exit_code == 1
    assert "cloudflared access login https://iris.oa.dev" in result.output
    assert "Traceback" not in result.output
